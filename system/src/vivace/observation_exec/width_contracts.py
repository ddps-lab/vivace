"""Check variable-width columns against the limits used for memory admission. Readers enforce the
declared widths on actual values."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json

from .algebra import NotAdmitted

ERROR = 'WIDTH_CONTRACT'
VIEW_BYTES = 16
VALIDITY_BYTES = 0.125
SCAN, DECLARED, FOOTER = 'certified_width', 'declared_schema_width', 'footer_chunk_value_bound'
KIND = 'declared_column_widths_v1'


def declared_widths(dataset_id):
    """{column: maximum UTF-8 bytes of one value} declared for a registered dataset ({} when none)."""
    if not dataset_id:
        return {}
    from vivace.core.config import DATASETS
    spec = DATASETS.get(dataset_id)
    return dict(spec.column_byte_widths) if spec is not None else {}


# Datasets whose declarations the memory admission ignores in this context
# (suspended): the client's replan after WIDTH_CONTRACT re-admits its pool here.
_SUSPENDED = ContextVar('vivace_width_declarations_suspended', default=frozenset())


@contextmanager
def suspended(datasets):
    """Admit without the declared widths of `datasets` (readers and contract digests are unaffected).

    Use a fresh derivation cache for the admissions made inside.
    """
    token = _SUSPENDED.set(_SUSPENDED.get() | frozenset(datasets))
    try:
        yield
    finally:
        _SUSPENDED.reset(token)


def admission_widths(dataset_id):
    """The declared widths the memory admission may use for a dataset ({} when none or suspended)."""
    return {} if dataset_id in _SUSPENDED.get() else declared_widths(dataset_id)


def contract(dataset_id):
    """The declared contract of a dataset with its digest, or None."""
    widths = declared_widths(dataset_id)
    if not widths:
        return None
    body = dict(kind=KIND, dataset=dataset_id, max_utf8_bytes=dict(sorted(widths.items())))
    digest = sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(body, sha256=digest)


# The declared contracts a running graph task enforces (graph['width_contracts'],
# set by the task handler). None outside a graph task: readers then enforce
# every registry declaration.
_ACTIVE = ContextVar('vivace_width_contracts', default=None)


def check_contracts(contracts):
    """Validate a plan's {dataset: digest} against the deployed registry; return it normalized."""
    if contracts is None:
        return {}
    if not isinstance(contracts, dict):
        raise NotAdmitted('WIDTH_CONTRACT_BINDING', 'Declared width contracts must map dataset to digest')
    for dataset, digest in contracts.items():
        current = contract(dataset)
        if current is None or current['sha256'] != digest:
            raise NotAdmitted('WIDTH_CONTRACT_BINDING',
                              'Planned declared widths differ from the deployed registry: ' + str(dataset))
    return dict(sorted(contracts.items()))


def attach(graph, candidate):
    """Carry the declared contracts the candidate's admission used into its graph (bound by plain_binding)."""
    contracts = check_contracts((candidate.estimate or {}).get('declared_width_contracts'))
    if contracts:
        graph['width_contracts'] = contracts
    return graph


def activate(contracts):
    """Enforce exactly the plan's declared contracts in this task; returns a token for deactivate."""
    return _ACTIVE.set(check_contracts(contracts))


def deactivate(token):
    _ACTIVE.reset(token)


def enforced(dataset_id):
    """The declared contract a reader enforces for `dataset_id` in the current task, or None."""
    current = contract(dataset_id)
    active = _ACTIVE.get()
    if current is None or active is None:
        return current
    return current if active.get(dataset_id) == current['sha256'] else None


def decoded_width(value_bytes):
    """Decoded bytes of one row of a string column whose values have at most `value_bytes` bytes."""
    return VIEW_BYTES + value_bytes + VALIDITY_BYTES


def footer_value_bytes(metadata, column, row_groups):
    """The largest uncompressed chunk of `column` over `row_groups`: a bound on one value's bytes."""
    position = None
    for index in range(metadata.num_columns):
        if metadata.schema.column(index).path == column:
            position = index
            break
    if position is None:
        return None
    sizes = [metadata.row_group(i).column(position).total_uncompressed_size for i in row_groups]
    return max(sizes) if sizes else 0


def _lengths(frame, name):
    import polars as pl
    dtype = frame.schema[name]
    if dtype == pl.String:
        return pl.col(name).str.len_bytes()
    if dtype == pl.Binary:
        return pl.col(name).bin.size('b')
    if isinstance(dtype, (pl.Categorical, pl.Enum)):
        return pl.col(name).cast(pl.String).str.len_bytes()
    return None


class WidthGuard:
    """Checks decoded frames against the declared value widths of their dataset.

    `observe` raises NotAdmitted(WIDTH_CONTRACT) at the first value longer than
    its declaration and keeps the largest observed length of every declared
    column; `metrics` is the task record (None without a declaration).
    """

    def __init__(self, dataset_id):
        self.contract = enforced(dataset_id)
        self.widths = dict(self.contract['max_utf8_bytes']) if self.contract else {}
        self.observed = {}
        self.rows = 0

    def observe(self, frame):
        if not self.widths or not frame.height:
            return
        expressions = []
        for name, limit in self.widths.items():
            if name in frame.columns:
                expression = _lengths(frame, name)
                if expression is not None:
                    expressions.append(expression.max().alias(name))
        if not expressions:
            return
        self.rows += frame.height
        for name, value in frame.select(expressions).row(0, named=True).items():
            value = int(value or 0)
            self.observed[name] = max(self.observed.get(name, 0), value)
            if value > self.widths[name]:
                raise NotAdmitted(ERROR, f'{name} has a {value}-byte value; dataset '
                                         f'{self.contract["dataset"]} declares at most {self.widths[name]} bytes')

    __call__ = observe

    def metrics(self):
        if not self.contract:
            return None
        return dict(dataset=self.contract['dataset'], contract_sha256=self.contract['sha256'],
                    rows_checked=self.rows,
                    columns={name: dict(declared_max_bytes=limit, observed_max_bytes=self.observed.get(name))
                             for name, limit in sorted(self.widths.items())})


def merge_metrics(records):
    """One task record from several objects' WidthGuard records (largest observed length per column)."""
    records = [r for r in records if r]
    if not records:
        return None
    first = records[0]
    columns = {}
    for record in records:
        for name, entry in record['columns'].items():
            current = columns.setdefault(name, dict(entry))
            values = [v for v in (current.get('observed_max_bytes'), entry.get('observed_max_bytes')) if v is not None]
            current['observed_max_bytes'] = max(values) if values else None
    return dict(dataset=first['dataset'], contract_sha256=first['contract_sha256'],
                rows_checked=sum(r['rows_checked'] for r in records), columns=columns)
