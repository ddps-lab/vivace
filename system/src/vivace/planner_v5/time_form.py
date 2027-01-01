"""Estimate task and result delivery time for the Metadata-Based Selector.

`planner_fast.settings.with_profile` loads this model from the file named in
the planner profile. The task model predicts

    t0 * R + max(0, B - burst_bytes) / sustained_bytes_per_second + W * slowdown(M)
    W = w0 + k_byte * (B + B_out) + k_row * N + k_event * E + k_x * X

R counts source request rounds, B counts compressed bytes read and B_out
counts bytes written by a join producer. X counts inputs fetched from storage.
A task that reads source bytes counts its rows
in N. A task with no source bytes counts them in E. A task run in the
invocation that closed the previous stage omits w0.

The profile records fitted and measured coefficients separately. The fitted
factor `slowest` scales the longest task for estimating stage latency in
`model.predict`. Billing uses the individual task times. The client adds
a0 plus u1 per result object read from storage.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

SCHEMA = 'vivace_planner_time_form_v1'
FITTED = ('w0', 'k_byte', 'k_row', 'k_event', 'sigma', 't_x', 'd0', 'u1')
INPUT_AS_WORK = 'refit_v3'      # document form whose input term is one-core work: k_x in place of t_x
STAGE_SLOWEST = 'refit_v4'      # refit_v3 with the stage of a measured d0 and a fitted factor on its slowest task
EARLIER_FITTED = ('u0',)  # Optional intercept for profiles with a separate client cost per stored answer.
MEASURED = ('t0', 'burst_bytes', 'sustained_bytes_per_second', 's1', 'a0')
STRUCTURE = ('core_mb', 'cores_limit')
EVENT_COUNTS = ('rows', 'summed', 'merged')
ROW_COUNTS = ('kept', 'passed')
SPREAD_OFFSET = 16
SPREAD_THRESHOLD = 32


@dataclass(frozen=True)
class TimeForm:
    w0: float
    k_byte: float
    k_row: float
    k_event: float
    sigma: float
    t_x: float
    d0: float
    u1: float
    t0: float
    burst_bytes: float
    sustained_bytes_per_second: float
    s1: float
    a0: float
    core_mb: float = 1769.
    cores_limit: float = 6.
    u0: float | None = None         # only in a document of the earlier form
    k_x: float | None = None        # only in a document of form refit_v3 or refit_v4: one-core seconds per fetched input (t_x is 0)
    slowest: float = 1.             # form refit_v4: the slowest task of a stage over the forecast of a task (1 in every other form)
    # what k_event counts for the leaf of an instant aggregation (document: structure.event_count).  `rows`: the rows its
    # reader keeps.  `summed`: the rows of the leaf's summed events (the distinct instants of its read less the pairs it
    # leaves out, from the declared bins).  A join task counts the endpoints of the rows it goes through under both
    # `merged`: the rows a task without a source read merges, at a cost of their own; a source read counts none
    event_count: str = 'rows'
    # what k_row counts for a source-reading task (document: structure.row_count).  `kept`: the rows of the row groups
    # its reader keeps, plus its output.  `passed`: of those rows, the ones that can pass the predicate the reader
    # applies before the kernel (bounded by the declared value bins), plus its output
    row_count: str = 'kept'

    # names the stage code of model.predict and planner_fast.candidates.predict reads
    d1 = 0.
    control_job_s = 0.
    form = 'refit_v1'
    reader = 'whole_copy_v1'        # request counts of source reads follow the executor's reader path

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name in ('u0', 'k_x') and value is None:
                continue
            if name == 'event_count':
                if value not in EVENT_COUNTS:
                    raise ValueError('Time-form event count required: one of ' + ', '.join(EVENT_COUNTS))
                continue
            if name == 'row_count':
                if value not in ROW_COUNTS:
                    raise ValueError('Time-form row count required: one of ' + ', '.join(ROW_COUNTS))
                continue
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError('Finite nonnegative time-form constant required: ' + name)
        if (self.sigma > 1 or self.sustained_bytes_per_second <= 0 or self.core_mb <= 0 or self.cores_limit < 1
                or self.slowest <= 0):
            raise ValueError('Time-form constants out of range')

    @property
    def c_row(self):
        """Row constant of the client work proxies terminal_delivery reports (not part of the latency)."""
        return self.k_row

    def dispatch(self, width):
        return self.d0 if width > 0 else 0.

    def spread(self, width):
        return self.s1 * (width - SPREAD_OFFSET) if width > SPREAD_THRESHOLD else 0.

    def slowdown(self, memory_mb):
        cores = min(self.cores_limit, memory_mb / self.core_mb)
        return self.sigma + (1. - self.sigma) / cores if cores >= 1. else 1. / cores

    def task_seconds(self, *, memory_mb, read_rounds, source_bytes, written_bytes, row_units, event_rows,
                     fetched_inputs, fused=False):
        network = self.t0 * read_rounds + max(0., source_bytes - self.burst_bytes) / self.sustained_bytes_per_second
        if self.event_count == 'merged':        # a task that reads no source merges its rows (planner_fast.terms.rows_counted)
            row_units, event_rows = (row_units, 0.) if source_bytes > 0 else (0., row_units)
        work = self.k_byte * (source_bytes + written_bytes) + self.k_row * row_units + self.k_event * event_rows
        if self.k_x is not None:        # form refit_v3: the inputs it fetches are one-core work
            work = work + self.k_x * fetched_inputs
            return network + (work if fused else self.w0 + work) * self.slowdown(memory_mb)
        if not fused:
            work = self.w0 + work
        return network + self.t_x * fetched_inputs + work * self.slowdown(memory_mb)

    def answer_seconds(self, result_objects):
        """Seconds between the job's stages and the answer: submit, status and the result the client reads."""
        if not result_objects:
            return self.a0
        return (self.a0 if self.u0 is None else self.u0) + self.u1 * result_objects


def load(path):
    """(TimeForm, accounting values or None, provenance) of a time-form document."""
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    if doc.get('schema') != SCHEMA:
        raise ValueError('Time-form document required (schema %s)' % SCHEMA)
    values = {name: record['value'] for name, record in doc['constants'].items()}
    kinds = {name: record.get('kind') for name, record in doc['constants'].items()}
    earlier = tuple(n for n in EARLIER_FITTED if n in values)
    staged = doc.get('form') == STAGE_SLOWEST
    as_work = staged or doc.get('form') == INPUT_AS_WORK
    fitted = tuple('k_x' if as_work and n == 't_x' else n for n in FITTED)
    measured = MEASURED
    if staged:      # d0 is measured and the factor on the slowest task is fitted in its place
        fitted = tuple('slowest' if n == 'd0' else n for n in fitted)
        measured = (*MEASURED, 'd0')
    elif 'slowest' in values:
        raise ValueError('Time-form document of form %s holds slowest' % doc.get('form'))
    if ('t_x' if as_work else 'k_x') in values:
        raise ValueError('Time-form document of form %s holds %s' % (doc.get('form'), 't_x' if as_work else 'k_x'))
    for names, kind in ((fitted + earlier, 'fitted'), (measured, 'measured')):
        wrong = [n for n in names if kinds.get(n) != kind]
        if wrong:
            raise ValueError('Time-form constants of kind %s required: %s' % (kind, ', '.join(wrong)))
    structure = doc.get('structure') or {}
    form = TimeForm(**{name: float(values[name]) for name in (*fitted, *earlier, *measured)},
                    **({'t_x': 0.} if as_work else {}),
                    **{name: float(structure[name]) for name in STRUCTURE if name in structure},
                    **({'event_count': structure['event_count']} if 'event_count' in structure else {}),
                    **({'row_count': structure['row_count']} if 'row_count' in structure else {}))
    accounting = (doc.get('accounting') or {}).get('values')
    return form, accounting, dict(time_form=str(path), time_form_sha256=sha256(raw).hexdigest(),
                                  time_form_receipt_sets=doc.get('receipt_sets'),
                                  form=doc.get('form') if as_work else TimeForm.form)
