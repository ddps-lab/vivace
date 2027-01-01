"""Assign key ranges using Parquet footer metadata. Each range belongs to one reader. An object may
contribute overlapping row groups to several ranges, so the reader still checks key membership."""
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import polars as pl
from .algebra import NotAdmitted
from .original_scd2 import raw_key_columns

INDEX_KIND = 'parquet_footer_index_v1'
BINDING_KIND = 'parquet_footer_key_bounds_v1'
_HEX = frozenset('0123456789abcdef')
# Leading bounds use the first key column. A constant prefix permits tighter bounds on later columns.
LEADING = 'leading'
CONSTANT_PREFIX = 'constant_prefix'
PREFIX_RULES = (LEADING, CONSTANT_PREFIX)


def json_digest(value):
    """SHA-256 of a canonical JSON document (sorted keys, no NaN)."""
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _digest(value):
    return type(value) is str and len(value) == 64 and set(value) <= _HEX


def key_source_identity(source):
    return source.get('s3_uri') or source.get('local_path')


def footer_digest(file):
    """SHA-256 of the Thrift footer bytes (excluding the length and magic tail)."""
    pos = file.tell()
    try:
        file.seek(-8, 2)
        tail = file.read(8)
        if tail[4:] != b'PAR1':
            raise ValueError('Invalid Parquet footer')
        length = int.from_bytes(tail[:4], 'little')
        file.seek(-8-length, 2)
        return sha256(file.read(length)).hexdigest()
    finally:
        file.seek(pos)


def _native_type(arrow_type):
    import pyarrow as pa
    if pa.types.is_dictionary(arrow_type):
        arrow_type = arrow_type.value_type
    if pa.types.is_integer(arrow_type):
        return 'int'
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return 'str'
    return None


def footer_key_bounds(parquet, column, *, kind=None):
    """[[index, rows, min, max], ...] from the exact non-null footer statistics of `column`.

    Missing statistics, a known null count, or a non-integer/string value is a
    planning rejection: such a footer cannot bound which owners may need a row
    group, and a read never silently widens to compensate.
    """
    names = parquet.schema_arrow.names
    if column not in names:
        raise NotAdmitted('NATIVE_INDEX', 'Footer key column is missing')
    index = names.index(column)
    expected = {'int': int, 'str': str}.get(kind)
    groups = []
    for i in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(i)
        if not group.num_rows:
            groups.append([i, 0, None, None])
            continue
        stats = group.column(index).statistics
        if stats is None or not stats.has_min_max or (stats.has_null_count and stats.null_count):
            raise NotAdmitted('NATIVE_INDEX', 'Footer key ranges need exact non-null leading-key statistics')
        low, high = stats.min, stats.max
        if (type(low) not in (int, str) or type(high) is not type(low)
                or expected is not None and type(low) is not expected or low > high):
            raise NotAdmitted('NATIVE_INDEX', 'Unsupported leading-key footer statistics')
        groups.append([i, group.num_rows, low, high])
    return groups


def footer_prefix_bounds(parquet, columns, kinds):
    """[[index, rows, lo, hi], ...] of the constant-prefix rule (lo, hi: native tuples as lists).

    The leading column needs exact non-null statistics (as for the leading
    rule). A group's prefix grows while the current column is constant in the
    group and the next column has exact non-null statistics of its type.
    """
    names = parquet.schema_arrow.names
    if any(c not in names for c in columns) or len(kinds) != len(columns):
        raise NotAdmitted('NATIVE_INDEX', 'Footer key columns are missing')
    positions = [names.index(c) for c in columns]
    expected = [{'int': int, 'str': str}.get(k) for k in kinds]
    groups = []
    for i in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(i)
        if not group.num_rows:
            groups.append([i, 0, None, None])
            continue
        lo, hi = [], []
        for depth, (position, kind) in enumerate(zip(positions, expected)):
            stats = group.column(position).statistics
            exact = (stats is not None and stats.has_min_max and not (stats.has_null_count and stats.null_count)
                     and type(stats.min) is kind and type(stats.max) is kind and stats.min <= stats.max)
            if not exact:
                if depth == 0:
                    raise NotAdmitted('NATIVE_INDEX', 'Footer key ranges need exact non-null leading-key statistics')
                break
            lo.append(stats.min)
            hi.append(stats.max)
            if stats.min != stats.max:
                break
        groups.append([i, group.num_rows, lo, hi])
    return groups


def prefix_rule_of(footer):
    rule = footer.get('prefix_rule', LEADING) if isinstance(footer, dict) else LEADING
    if rule not in PREFIX_RULES:
        raise NotAdmitted('NATIVE_INDEX', 'Unknown footer key-bound rule')
    return rule


def _compare_prefix(a, b):
    """-1/0/1 comparing native tuples on their common prefix."""
    for x, y in zip(a, b):
        if x < y:
            return -1
        if x > y:
            return 1
    return 0


def prefix_overlaps(rows, lo, hi, cut_lo, cut_hi, width):
    """Whether a group with tuple-prefix bounds [lo, hi] can hold a key tuple of [cut_lo, cut_hi).

    A bound of width p shorter than the cut width spans every extension of its
    prefix, so equality on the common prefix keeps the group (both sides).
    """
    if not rows:
        return False
    if cut_lo is not None:
        order = _compare_prefix(hi, cut_lo)
        if order < 0:
            return False
    if cut_hi is not None:
        order = _compare_prefix(lo, cut_hi)
        if order > 0 or (order == 0 and len(lo) >= len(cut_hi)):
            return False
    return True


def group_bounds_overlap(group, lo, hi, width):
    """Overlap of one footer-index row group with [lo, hi) under the index's bound form."""
    if isinstance(group.get('key_min'), list):
        return prefix_overlaps(group['rows'], group['key_min'], group['key_max'], lo, hi, width)
    return group_overlaps(group['rows'], group['key_min'], group['key_max'], lo, hi, width)


def digest_bounds(bounds):
    from .runtime_common import json_bytes
    return sha256(json_bytes(bounds)).hexdigest()


def index_from_parquet(parquet, key_columns, *, footer_sha256, object_bytes, etag=None, prefix_rule=LEADING):
    """The footer index of an already opened Parquet object (`prefix_rule`: see PREFIX_RULES)."""
    columns = list(key_columns)
    if prefix_rule not in PREFIX_RULES:
        raise NotAdmitted('NATIVE_INDEX', 'Unknown footer key-bound rule')
    schema = parquet.schema_arrow
    if not columns or len(set(columns)) != len(columns) or any(c not in schema.names for c in columns):
        raise NotAdmitted('NATIVE_INDEX', 'A footer index needs present, distinct key columns')
    types = [_native_type(schema.field(c).type) for c in columns]
    if None in types:
        raise NotAdmitted('NATIVE_INDEX', 'Only integer/string native keys support footer key ranges')
    if type(object_bytes) is not int or object_bytes < 0 or not _digest(footer_sha256):
        raise NotAdmitted('NATIVE_INDEX', 'A footer index needs the object size and footer digest')
    bounds = (footer_key_bounds(parquet, columns[0], kind=types[0]) if prefix_rule == LEADING
              else footer_prefix_bounds(parquet, columns, types))
    metadata = parquet.metadata
    groups = []
    for i, rows, low, high in bounds:
        group = metadata.row_group(i)
        groups.append(dict(index=i, rows=rows, key_min=low, key_max=high,
            compressed_bytes=sum(group.column(j).total_compressed_size for j in range(group.num_columns)),
            uncompressed_bytes=sum(group.column(j).total_uncompressed_size for j in range(group.num_columns))))
    return dict(kind=INDEX_KIND, key_columns=columns, key_types=types, footer_key_column=columns[0],
                rows=metadata.num_rows, row_group_count=len(groups), bytes=object_bytes, etag=etag,
                footer_sha256=footer_sha256, key_bounds_sha256=digest_bounds(bounds), row_groups=groups,
                **({'prefix_rule': prefix_rule} if prefix_rule != LEADING else {}))


def footer_index(path, key_columns, *, etag=None, prefix_rule=LEADING):
    """Index one immutable local Parquet object from its footer only (no data pages)."""
    import pyarrow.parquet as pq
    path = Path(path)
    with path.open('rb') as file:
        footer = footer_digest(file)
        parquet = pq.ParquetFile(file)
        try:
            return index_from_parquet(parquet, key_columns, footer_sha256=footer,
                                      object_bytes=path.stat().st_size, etag=etag, prefix_rule=prefix_rule)
        finally:
            parquet.close()


def index_from_descriptor(descriptor, *, key_columns=None, key_types=None):
    """Build the index from the descriptor's recorded footer statistics."""
    obj, recorded = descriptor['object'], descriptor['row_groups']
    columns = list(key_columns or descriptor['keys']['physical_columns'])
    if not columns or descriptor['keys']['physical_columns'][:1] != columns[:1]:
        raise NotAdmitted('NATIVE_INDEX', 'Descriptor leading key differs from the source key')
    bounds, groups = [], []
    for position, group in enumerate(recorded):
        if group['index'] != position or type(group['rows']) is not int or group['rows'] < 0:
            raise NotAdmitted('NATIVE_INDEX', 'Descriptor row groups are incomplete')
        low, high = group.get('leading_key_min'), group.get('leading_key_max')
        if not group['rows']:
            low = high = None
        elif (type(low) not in (int, str) or type(high) is not type(low) or low > high
              or group.get('leading_key_null_count') not in (None, 0)):
            raise NotAdmitted('NATIVE_INDEX', 'Descriptor lacks exact non-null leading-key footer bounds')
        bounds.append([position, group['rows'], low, high])
        groups.append(dict(index=position, rows=group['rows'], key_min=low, key_max=high,
                           compressed_bytes=group['compressed_bytes'],
                           uncompressed_bytes=group['uncompressed_bytes']))
    types = list(key_types or descriptor['keys'].get('physical_types') or ())
    if not types:
        found = {type(b[2]) for b in bounds if b[1]}
        if len(columns) != 1 or len(found) != 1:
            raise NotAdmitted('NATIVE_INDEX', 'Composite or empty descriptors need declared key types')
        types = ['int' if found.pop() is int else 'str']
    if len(types) != len(columns) or any(t not in ('int', 'str') for t in types):
        raise NotAdmitted('NATIVE_INDEX', 'Descriptor key types differ from the source key')
    expected = int if types[0] == 'int' else str
    if any(b[1] and type(b[2]) is not expected for b in bounds):
        raise NotAdmitted('NATIVE_INDEX', 'Descriptor bounds differ from the declared leading key type')
    if sum(b[1] for b in bounds) != obj['rows']:
        raise NotAdmitted('NATIVE_INDEX', 'Descriptor row groups do not cover the object')
    return dict(kind=INDEX_KIND, key_columns=columns, key_types=types, footer_key_column=columns[0],
                rows=obj['rows'], row_group_count=len(groups), bytes=obj['bytes'], etag=obj.get('etag'),
                footer_sha256=obj['footer_sha256'], key_bounds_sha256=digest_bounds(bounds), row_groups=groups)


def binding(footer):
    """The compact runtime form of a footer index: identity and the bounds digest, no row groups."""
    return {**{k: v for k, v in footer.items() if k != 'row_groups'}, 'kind': BINDING_KIND}


def validate_footer(footer, obj, columns):
    """Header checks of a footer index or binding against its object; returns the native key types.

    The worker later compares footer_sha256 and key_bounds_sha256 with the
    footer it opens. These checks bind the planner's footer evidence to the
    object identity (bytes, ETag, footer digest) and to the source's key.
    """
    def reject(reason):
        raise NotAdmitted('NATIVE_INDEX', 'Invalid footer key evidence: ' + reason)

    if not isinstance(footer, dict) or footer.get('kind') not in (INDEX_KIND, BINDING_KIND):
        reject('missing footer evidence')
    columns = list(columns)
    if not columns or footer.get('key_columns') != columns or footer.get('footer_key_column') != columns[0]:
        reject('key binding')
    types = footer.get('key_types')
    if not isinstance(types, list) or len(types) != len(columns) or any(t not in ('int', 'str') for t in types):
        reject('native key types')
    if (any(type(footer.get(k)) is not int or footer[k] < 0 for k in ('rows', 'row_group_count', 'bytes'))
            or footer['rows'] and not footer['row_group_count']):
        reject('dimensions')
    if not _digest(footer.get('footer_sha256')) or not _digest(footer.get('key_bounds_sha256')):
        reject('digest')
    if footer['footer_sha256'] != obj.get('footer_sha256') or footer['bytes'] != obj.get('bytes'):
        reject('object identity')
    if (footer.get('etag') or None) != (obj.get('etag') or None):
        reject('ETag identity')
    if footer['kind'] == BINDING_KIND:
        if 'row_groups' in footer:
            reject('compact binding with row groups')
        return tuple(types)
    try:
        rule = prefix_rule_of(footer)
    except NotAdmitted:
        reject('key-bound rule')
    groups = footer.get('row_groups')
    if not isinstance(groups, list) or len(groups) != footer['row_group_count']:
        reject('row-group coverage')
    expected = int if types[0] == 'int' else str
    kinds = [int if t == 'int' else str for t in types]
    bounds = []
    for position, group in enumerate(groups):
        if (not isinstance(group, dict) or group.get('index') != position
                or type(group.get('rows')) is not int or group['rows'] < 0
                or any(type(group.get(k)) is not int or group[k] < 0
                       for k in ('compressed_bytes', 'uncompressed_bytes'))):
            reject('row-group coverage')
        low, high = group.get('key_min'), group.get('key_max')
        if not group['rows']:
            if low is not None or high is not None:
                reject('empty row-group bounds')
        elif rule == CONSTANT_PREFIX:
            if (type(low) is not list or type(high) is not list or not low or len(low) != len(high)
                    or len(low) > len(kinds) or any(type(v) is not k for v, k in zip(low, kinds))
                    or any(type(v) is not k for v, k in zip(high, kinds))
                    or low[:-1] != high[:-1] or low[-1] > high[-1]):
                reject('constant-prefix key bounds')
        elif type(low) is not expected or type(high) is not expected or low > high:
            reject('leading-key bounds')
        bounds.append([position, group['rows'], low, high])
    if sum(b[1] for b in bounds) != footer['rows'] or digest_bounds(bounds) != footer['key_bounds_sha256']:
        reject('row groups differ from the bounds digest')
    return tuple(types)


class FooterMemo:
    """Identity-keyed footer validations within one metadata pass.

    Every time tile of a key range presents the same footer object (time
    refinement copies sources shallowly). A result is reused only for the
    identical object (``is``) with identical object identity fields; the memo
    keeps its objects alive so an id cannot be recycled. Rejections are never
    cached; callers start one memo per pass.
    """

    def __init__(self):
        self._types = {}
        self._sources = {}
        self._checked = {}          # id(contract) -> the contract, once its own form was checked
        self._bound = {}            # the objects and footers one contract was derived from -> that contract and they

    def contract(self, contract):
        """Check a contract's own form once a pass."""
        if self._checked.get(id(contract)) is not contract:
            contract.validate(contract.units)
            self._checked[id(contract)] = contract

    def bound(self, contract, source, objects, names, footers, derive):
        """`derive()`, once for the same contract, objects and footers. Every key range and time piece of a layout
        reads the same files: 128 tasks over 33 files derived one contract 128 times, a third of their graph's build."""
        key = (id(contract), *(id(source.get(k)) for k in ('schema_adapter', 'pk_columns')),
               *((name, id(footers[name]), obj.get('bytes'), obj.get('etag'), obj.get('footer_sha256'),
                  id(obj.get('schema_adapter', source.get('schema_adapter'))), id(obj.get('pk_columns', source.get('pk_columns'))))
                 for name, obj in zip(names, objects)))
        hit = self._bound.get(key)
        if hit is None:
            hit = self._bound[key] = derive(), contract, source, objects, dict(footers)     # (kept, so that no id is used again)
        return hit[0]

    def accepted(self, contract, source, units):
        """Check whether the same ownership contract and units apply to this source."""
        key = (id(contract), frozenset(units), tuple((name, id(value)) for name, value in source.items()
                                                     if name not in ('start', 'end')))
        hit = self._sources.get(key)
        if hit is not None and hit[0] is contract and all(
                name in ('start', 'end') or hit[1].get(name, hit) is value for name, value in source.items()):
            return True, key
        return False, key

    def accept(self, key, contract, source):
        self._sources[key] = (contract, source)

    def validate(self, footer, obj, columns):
        try:
            key = (id(footer), obj.get('bytes'), obj.get('etag'), obj.get('footer_sha256'), tuple(columns))
            hit = self._types.get(key)
        except TypeError:  # an unhashable binding is checked (and rejected) directly
            return validate_footer(footer, obj, columns)
        if hit is None or hit[0] is not footer:
            hit = self._types[key] = (footer, validate_footer(footer, obj, columns))
        return hit[1]


def group_overlaps(rows, key_min, key_max, lo, hi, width):
    """Whether a row group with leading-key bounds [key_min, key_max] can hold a key in [lo, hi).

    lo and hi are native tuples over the first `width` key columns; only the
    leading column is bounded by the footer. For a one-column range the
    half-open upper bound is exact. For a composite cut a group whose minimum
    equals hi[0] can still hold a smaller tuple, so that comparison is
    inclusive (lo is inclusive by construction).
    """
    if not rows:
        return False
    if lo is not None and key_max < lo[0]:
        return False
    if hi is not None and (key_min >= hi[0] if width == 1 else key_min > hi[0]):
        return False
    return True


def footer_groups(footer, lo, hi, width):
    """Indices of a footer index's row groups that can hold keys of [lo, hi)."""
    return [g['index'] for g in footer['row_groups'] if group_bounds_overlap(g, lo, hi, width)]


@dataclass(frozen=True)
class KeyRangeOwnership:
    """A single native-key partition shared by every footer-bound source object.

    ``columns`` is a leading prefix of the full physical primary key. Bounds
    are native tuples in that prefix; equal tuples always have one owner.
    Footer references are (object identity, footer SHA-256, leading-key bounds
    SHA-256); they are checked against each object's footer evidence again at
    the source boundary and by the worker against the footer it opens.
    """
    columns: tuple[str, ...]
    cuts: tuple[tuple[int | str, ...], ...]
    footer_refs: tuple[tuple[str, str, str], ...]
    key_columns: tuple[str, ...]
    key_types: tuple[str, ...]
    key_encoding: str = 'json_struct'
    # Use the same key-bound rule for each referenced footer.
    prefix_rule: str = LEADING

    @property
    def units(self):
        return tuple(f'kr{i}' for i in range(len(self.cuts) + 1))

    def bounds(self, unit):
        if type(unit) is not str or unit not in self.units:
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Unknown native key-range owner')
        index = self.units.index(unit)
        edges = (None, *self.cuts, None)
        return edges[index:index + 2]

    @classmethod
    def from_footers(cls, sources, footers, cuts, *, columns=None, memo=None):
        if not sources:
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Key ranges need footer-bound source objects')
        rules = {prefix_rule_of(footers.get(key_source_identity(s)) or {}) for s in sources}
        if len(rules) != 1:
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Source footers use different key-bound rules')
        first = sources[0]
        full_columns = tuple(raw_key_columns(first))
        types = None
        refs = []
        memo = memo or FooterMemo()
        for source in sources:
            identity = key_source_identity(source)
            footer = footers.get(identity)
            if (tuple(raw_key_columns(source)) != full_columns
                    or source.get('schema_adapter') != first.get('schema_adapter')
                    or source.get('schema_adapter') is not None and source.get('pk_columns') != ['key']):
                raise NotAdmitted('SOURCE_OWNERSHIP', 'Key ranges require one physical key per relation')
            found = memo.validate(footer, source, full_columns)
            if types is not None and types != found:
                raise NotAdmitted('SOURCE_OWNERSHIP', 'Source files have different native key domains')
            types = found
            refs.append((identity, footer['footer_sha256'], footer['key_bounds_sha256']))
        result = cls(tuple(columns) if columns is not None else full_columns,
                     tuple(tuple(c) for c in cuts), tuple(sorted(refs)), full_columns,
                     types, 'tpcbih_scd2_v1' if first.get('schema_adapter') else 'json_struct',
                     rules.pop())
        result.validate(result.units)
        return result

    def validate(self, units):
        if any(type(value) is not tuple for value in
               (self.columns, self.cuts, self.footer_refs, self.key_columns, self.key_types)):
            raise NotAdmitted('OWNERSHIP', 'Key-range contracts require immutable tuples')
        if (not self.columns or not self.key_columns
                or any(type(c) is not str or not c for c in self.key_columns)
                or len(set(self.key_columns)) != len(self.key_columns)
                or self.columns != self.key_columns[:len(self.columns)]
                or len(self.key_types) != len(self.key_columns)
                or any(t not in ('int', 'str') for t in self.key_types)
                or self.key_encoding not in ('json_struct', 'tpcbih_scd2_v1')
                or self.prefix_rule not in PREFIX_RULES
                or self.key_encoding == 'tpcbih_scd2_v1' and set(self.key_types) != {'int'}
                or units != self.units):
            raise NotAdmitted('OWNERSHIP', 'Invalid native key-range domain or units')
        for cut in self.cuts:
            if (type(cut) is not tuple or len(cut) != len(self.columns)
                    or any(type(v) is not (int if kind == 'int' else str)
                           for v, kind in zip(cut, self.key_types))):
                raise NotAdmitted('OWNERSHIP', 'Cuts must be native non-null key tuples')
        if any(a >= b for a, b in zip(self.cuts, self.cuts[1:])):
            raise NotAdmitted('OWNERSHIP', 'Key cuts must be strictly increasing')
        if (not self.footer_refs
                or any(type(r) is not tuple or len(r) != 3 or not isinstance(r[0], str) or not r[0]
                       or not all(_digest(h) for h in r[1:]) for r in self.footer_refs)
                or len({r[0] for r in self.footer_refs}) != len(self.footer_refs)):
            raise NotAdmitted('OWNERSHIP', 'Key ranges need unique immutable footer references')

    def unit_of(self, key):
        try:
            fields = json.loads(key)
            if self.key_encoding == 'tpcbih_scd2_v1':
                if set(fields) != {'key'} or type(fields['key']) is not str:
                    raise ValueError('Invalid original key identity')
                values = fields['key'].split('|')
            else:
                if set(fields) != set(self.key_columns):
                    raise ValueError('Primary key fields differ')
                values = [fields[c] for c in self.key_columns]
            if len(values) != len(self.key_columns):
                raise ValueError('Primary key arity differs')
            native = []
            for value, kind in zip(values, self.key_types):
                if kind == 'int':
                    number = int(value)
                    if type(value) not in (int, str) or str(number) != str(value):
                        raise ValueError('Noncanonical native integer key')
                    value = number
                elif type(value) is not str:
                    raise ValueError('Native string key required')
                native.append(value)
        except (ValueError, TypeError, KeyError) as error:
            raise NotAdmitted('OWNERSHIP', 'Identity is outside the native key domain') from error
        return self.units[bisect_right(self.cuts, tuple(native[:len(self.columns)]))]

    def validate_source(self, source, units, *, memo=None):
        """Every time tile reads all declared objects for this one key range.

        A record whose reads the plan named (planned_reads.attach) lists the objects that hold something for the task.
        The rule over all of them held where the reads were planned; here each listed object is one of the contract's.
        """
        memo = memo or FooterMemo()
        seen, memo_key = memo.accepted(self, source, units)
        if seen:
            return
        memo.contract(self)
        owner = source.get('key_range_owner')
        lo, hi = self.bounds(owner)
        if units != {owner} or source.get('owner_unit') is not None:
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Native key range differs from the task owner')
        objects = [*source.get('carry_sources', ()), source]
        expected = {name: (footer, bounds) for name, footer, bounds in self.footer_refs}
        names = [key_source_identity(obj) for obj in objects]
        part = source.get('read') is not None and set(names) < set(expected)
        if len(names) != len(set(names)) or not part and set(names) != set(expected):
            raise NotAdmitted('SOURCE_COVERAGE', 'Every key owner must read every footer-bound source object once')
        full_sources, footers = [], {}
        for obj in objects:
            descriptor = range_descriptor(obj, source)
            if (descriptor is None or tuple(descriptor['columns']) != self.columns
                    or descriptor.get('lo') != (list(lo) if lo is not None else None)
                    or descriptor.get('hi') != (list(hi) if hi is not None else None)):
                raise NotAdmitted('SOURCE_COVERAGE', 'Source bounds differ from the common key cuts')
            footer = descriptor.get('footer')
            name = key_source_identity(obj)
            if (not isinstance(footer, dict)
                    or (footer.get('footer_sha256'), footer.get('key_bounds_sha256')) != expected[name]):
                raise NotAdmitted('SOURCE_OWNERSHIP', 'Source differs from its footer reference')
            piece = obj.get('row_group_range')
            if piece is not None:
                if not isinstance(footer.get('row_groups'), list):
                    raise NotAdmitted('SOURCE_COVERAGE', 'A row-group hint needs the full footer index')
                total = len(footer['row_groups'])
                if (not isinstance(piece, dict)
                        or any(type(piece.get(k)) is not int for k in ('start', 'stop', 'total'))
                        or piece['total'] != total
                        or not 0 <= piece['start'] <= piece['stop'] <= total):
                    raise NotAdmitted('SOURCE_COVERAGE', 'Invalid row-group hint for a key owner')
                needed = footer_groups(footer, lo, hi, len(self.columns))
                if any(not piece['start'] <= i < piece['stop'] for i in needed):
                    raise NotAdmitted('SOURCE_COVERAGE', 'Row-group hint omits part of its key range')
            full_sources.append({**source, **obj})
            footers[name] = footer
        bound = self if part else memo.bound(self, source, objects, names, footers, lambda: self.from_footers(
            full_sources, footers, self.cuts, columns=self.columns, memo=memo))
        if bound != self:
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Source key interpretation differs from its range contract')
        memo.accept(memo_key, self, source)


def tuple_predicate(columns, bound, *, lower):
    """Lexicographic >= (lower) or < (upper); no string casts."""
    equal, less = pl.lit(True), pl.lit(False)
    for name, value in zip(columns, bound):
        less = less | (equal & (pl.col(name) < pl.lit(value)))
        equal = equal & (pl.col(name) == pl.lit(value))
    return ~less if lower else less


def range_descriptor(obj, source):
    descriptor = obj.get('key_range')
    if descriptor is None:
        return None
    if not isinstance(descriptor, dict):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Key range must bind a leading physical key prefix')
    if 'certificate' in descriptor:
        raise NotAdmitted('NATIVE_INDEX', 'Key-range certificates are not read; bind the object footer')
    columns = descriptor.get('columns')
    if (not isinstance(columns, list) or not columns
            or columns != raw_key_columns(source)[:len(columns)]):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Key range must bind a leading physical key prefix')
    if source.get('pk_bucket_partition') or source.get('physical_hash_bucket'):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Key ranges cannot be combined with bucket ownership')
    if not columns or len(set(columns)) != len(columns):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Invalid key range columns')
    for label in ('lo', 'hi'):
        bound = descriptor.get(label)
        if bound is not None and (not isinstance(bound, (list, tuple)) or len(bound) != len(columns)
                                  or any(type(v) not in (int, str) for v in bound)):
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Key range bounds must be native non-null tuples')
    lo, hi = descriptor.get('lo'), descriptor.get('hi')
    if lo is not None and hi is not None:
        if any(type(a) is not type(b) for a, b in zip(lo, hi)) or tuple(lo) >= tuple(hi):
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Key range requires lo < hi in the native tuple domain')
    return descriptor


def non_null_key_columns(metadata, kept, descriptor):
    """Key columns whose non-nullness is proved by the opened Parquet footer.

    A lazy scan would otherwise read the key columns again to validate
    them. Require a flat, unambiguous column and a zero null count for
    every decoded row group, including any partial groups at either edge.
    """
    if descriptor is None:
        return frozenset()
    return non_null_columns(metadata, kept, descriptor["columns"])


def non_null_columns(metadata, kept, names):
    """The footer must prove zero nulls for every selected flat column chunk."""
    if not kept:
        return frozenset()
    schema = metadata.schema
    columns = [schema.column(i).path for i in range(metadata.num_columns)]
    proven = set()
    for name in names:
        if columns.count(name) != 1:
            continue
        index = columns.index(name)
        if schema.column(index).max_repetition_level or schema.column(index).max_definition_level > 1:
            continue
        for i in kept:
            group = metadata.row_group(i)
            chunk = group.column(index)
            stats = chunk.statistics
            if (chunk.num_values != group.num_rows or stats is None or not stats.has_null_count
                    or stats.null_count != 0):
                break
        else:
            proven.add(name)
    return frozenset(proven)


def filter_key_range(frame, descriptor, *, non_null=frozenset()):
    if descriptor is None:
        return frame
    expr = pl.lit(True)
    for label, lower in (('lo', True), ('hi', False)):
        if descriptor.get(label) is not None:
            expr = expr & tuple_predicate(descriptor['columns'], descriptor[label], lower=lower)
    # A null key has no range owner. Check before filtering, including
    # rows the predicate itself would drop.
    schema = frame.collect_schema() if isinstance(frame, pl.LazyFrame) else frame.schema
    for i, name in enumerate(descriptor['columns']):
        if name not in schema or not (schema[name].is_integer() or schema[name] == pl.String):
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Unsupported native key type')
        for label in ('lo', 'hi'):
            if descriptor.get(label) is not None:
                expected = str if schema[name] == pl.String else int
                if type(descriptor[label][i]) is not expected:
                    raise NotAdmitted('SOURCE_OWNERSHIP', 'Key bound type differs from physical key')
    unknown = [pl.col(c).is_null() for c in descriptor['columns'] if c not in non_null]
    if not unknown:
        return frame.filter(expr)
    nulls = frame.select(pl.any_horizontal(unknown).any())
    if isinstance(nulls, pl.LazyFrame):
        nulls = nulls.collect(engine='streaming')
    if nulls.item():
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Null physical keys have no range owner')
    return frame.filter(expr)


def _object_size(file):
    pos = file.tell()
    try:
        return file.seek(0, 2)
    finally:
        file.seek(pos)


def check_footer_identity(obj, parquet, file, *, remote=False):
    """The opened object is the planned one: same size and, when bound, the same footer.

    A remote object is already pinned by conditional (If-Match ETag) reads of
    exactly its recorded size; a local path is checked by size here.
    """
    if not remote and _object_size(file) != obj.get('bytes'):
        raise NotAdmitted('NATIVE_SNAPSHOT', 'Local source size differs from its footer identity')
    if obj.get('footer_sha256') is not None and footer_digest(file) != obj['footer_sha256']:
        raise NotAdmitted('NATIVE_SNAPSHOT', 'Source footer differs from its recorded footer digest')


def range_group_selector(obj, source, parquet, file, *, remote=False):
    """Return an overlap predicate after checking the opened footer against the planned one."""
    descriptor = range_descriptor(obj, source)
    if descriptor is None:
        check_footer_identity(obj, parquet, file, remote=remote)
        return lambda i: True
    columns = descriptor['columns']
    # Validate native bound types even if the selected range is empty.
    empty = pl.from_arrow(parquet.read_row_groups([], columns=columns))
    filter_key_range(empty, descriptor)
    footer = descriptor.get('footer')
    lo, hi, width = descriptor.get('lo'), descriptor.get('hi'), len(columns)
    if footer is None:
        # A direct read without planner footer evidence (no ownership contract
        # is validated for it) prunes by the opened footer when its leading-key
        # statistics are exact, and otherwise reads every group conservatively.
        check_footer_identity(obj, parquet, file, remote=remote)
        try:
            bounds = footer_key_bounds(parquet, columns[0])
        except NotAdmitted:
            return lambda i: True
        return lambda i: group_overlaps(bounds[i][1], bounds[i][2], bounds[i][3], lo, hi, width)
    full_columns = raw_key_columns(source)
    types = validate_footer(footer, obj, full_columns)
    check_footer_identity(obj, parquet, file, remote=remote)
    if parquet.num_row_groups != footer['row_group_count'] or parquet.metadata.num_rows != footer['rows']:
        raise NotAdmitted('NATIVE_INDEX', 'Footer binding differs from the immutable object')
    if prefix_rule_of(footer) == CONSTANT_PREFIX:
        # Recompute the planned key bounds from the opened footer.
        bounds = footer_prefix_bounds(parquet, full_columns, types)
        if digest_bounds(bounds) != footer['key_bounds_sha256']:
            raise NotAdmitted('NATIVE_INDEX', 'Footer row-group bounds differ from the planned footer')
        return lambda i: prefix_overlaps(bounds[i][1], bounds[i][2], bounds[i][3], lo, hi, width)
    bounds = footer_key_bounds(parquet, full_columns[0], kind=types[0])
    if digest_bounds(bounds) != footer['key_bounds_sha256']:
        raise NotAdmitted('NATIVE_INDEX', 'Footer row-group bounds differ from the planned footer')
    return lambda i: group_overlaps(bounds[i][1], bounds[i][2], bounds[i][3], lo, hi, width)


def _shares(group, owners, ranges, width, kind):
    """Split one row group's rows over the ranges its footer bounds can reach.

    Footers do not count rows per key. A group inside one range contributes
    exactly. Otherwise one integer key column is apportioned by the length of
    each range's intersection with [key_min, key_max] (largest remainder);
    other key shapes split evenly. The result is an estimate, labelled so.
    """
    rows = group['rows']
    if len(owners) == 1:
        return {owners[0]: rows}
    sizes = [1] * len(owners)
    if kind == 'int' and width == 1 and not isinstance(group['key_min'], list):
        low, high = group['key_min'], group['key_max'] + 1
        measured = []
        for owner in owners:
            lo, hi = ranges[owner]
            a = low if lo is None else max(low, lo[0])
            b = high if hi is None else min(high, hi[0])
            measured.append(max(0, b - a))
        if sum(measured):
            sizes = measured
    total = sum(sizes)
    exact = [rows * s / total for s in sizes]
    counts = [int(x) for x in exact]
    order = sorted(range(len(owners)), key=lambda j: (exact[j] - counts[j], -j), reverse=True)
    for j in order[:rows - sum(counts)]:
        counts[j] += 1
    return dict(zip(owners, counts))


def _owned_upper(group, bounds, width):
    """Rows of one straddling group a range can own, from its exact footer extremes."""
    lo, hi = bounds
    if isinstance(group['key_min'], list):
        return group['rows']  # constant-prefix bounds: no extreme is attributed to one side
    below = lo is not None and group['key_min'] < lo[0]
    above = hi is not None and (group['key_max'] >= hi[0] if width == 1 else group['key_max'] > hi[0])
    return group['rows'] - int(below) - int(above)


def footer_range_manifest(footer, cuts, *, columns=None):
    """Per-range row groups, decode/byte upper counts and row counts from one footer index.

    Planner metadata only. Row groups are those the reader selects for each
    range (group_overlaps). Rows are exact when every overlapping group lies
    inside one range by its footer bounds; otherwise (_shares) they are an
    estimate whose sum still equals the object's row count. `rows_upper` is a
    valid upper bound in both cases: a group that straddles a cut contributes
    its rows less one for each exact footer extreme that lies outside the range
    (a footer minimum or maximum is a value some row of the group holds).
    """
    if not isinstance(footer, dict) or footer.get('kind') != INDEX_KIND:
        raise NotAdmitted('NATIVE_INDEX', 'A range manifest needs the full footer index')
    validate_footer(footer, dict(bytes=footer['bytes'], etag=footer.get('etag'),
                                 footer_sha256=footer['footer_sha256']), footer['key_columns'])
    keys = [tuple(c) for c in cuts]
    width = len(keys[0]) if keys else len(columns or footer['key_columns'][:1])
    columns = list(columns or footer['key_columns'][:width])
    if (columns != footer['key_columns'][:len(columns)] or any(len(k) != len(columns) for k in keys)
            or keys != sorted(set(keys))):
        raise ValueError('Cuts must be strictly increasing native tuples over a leading key prefix')
    edges = [None, *keys, None]
    ranges = list(zip(edges, edges[1:]))
    entries = []
    for lo, hi in ranges:
        selected = [g for g in footer['row_groups'] if group_bounds_overlap(g, lo, hi, width)]
        entries.append(dict(key_range=dict(columns=columns, lo=list(lo) if lo is not None else None,
                                           hi=list(hi) if hi is not None else None),
                            rows=0, rows_upper=0, row_groups=[g['index'] for g in selected],
                            decoded_row_upper=sum(g['rows'] for g in selected),
                            compressed_bytes_estimate=sum(g['compressed_bytes'] for g in selected),
                            uncompressed_bytes_estimate=sum(g['uncompressed_bytes'] for g in selected),
                            rows_exact=True))
    for group in footer['row_groups']:
        if not group['rows']:
            continue
        owners = [j for j, entry in enumerate(entries) if group['index'] in entry['row_groups']]
        for owner, count in _shares(group, owners, ranges, width, footer['key_types'][0]).items():
            entries[owner]['rows'] += count
            entries[owner]['rows_upper'] += _owned_upper(group, ranges[owner], width) if len(owners) > 1 else group['rows']
            if len(owners) > 1:
                entries[owner]['rows_exact'] = False
    if sum(e['rows'] for e in entries) != footer['rows']:
        raise NotAdmitted('NATIVE_INDEX', 'Footer ranges do not cover every row')
    exact = all(e['rows_exact'] for e in entries)
    obj = dict(bytes=footer['bytes'], etag=footer.get('etag'), footer_sha256=footer['footer_sha256'])
    return dict(kind='native_key_range_manifest_v1', object=obj, key_columns=columns,
                cuts=[list(k) for k in keys], ranges=entries, rows=footer['rows'],
                coverage='exhaustive_disjoint_native_tuple_half_open',
                bytes_estimate_scope='all columns of overlapping full row groups, excluding footer/network overfetch',
                row_count_basis='footer_exact' if exact else 'footer_apportioned_estimate',
                footer_key_bounds_sha256=footer['key_bounds_sha256'],
                **({'prefix_rule': prefix_rule_of(footer)} if prefix_rule_of(footer) != LEADING else {}))


def footer_equi_cuts(footer, parts, *, width=None):
    """Place cuts at footer boundaries to balance rows across key ranges. Equal keys stay together."""
    groups = [g for g in footer['row_groups'] if g['rows']]
    total = sum(g['rows'] for g in groups)
    composite = any(isinstance(g['key_min'], list) for g in groups)
    width = (width or 2) if composite else 1
    cuts, cumulative, target = [], 0, 1
    for position, group in enumerate(groups[:-1]):
        cumulative += group['rows']
        if target < parts and cumulative >= total * target / parts:
            following = groups[position + 1]['key_min']
            if composite:
                candidate = list(following[:width]) if len(following) >= width else None
            else:
                candidate = [following]
            if candidate is not None and (not cuts or candidate > cuts[-1]):
                cuts.append(candidate)
                target += 1
            elif candidate is not None:
                target += 1
    return cuts
