"""Register the existing numeric value bins independently of future predicates.

Registration reads only metadata. One catalog document per immutable object
contains whole-file bounds and the declared key ranges of its layouts.
Time refinements use the same bins. Each lookup still intersects its bound
with the rows that the particular read can admit.
"""
from bisect import bisect_left
from dataclasses import replace
from fractions import Fraction

import numpy as np

from .engine import engine

MISSING = object()


def lookup(store, cache, source, key, expression, text, bindings):
    """Answer an indexed predicate, or return MISSING for the older metadata path.

    Only the current planning pass remembers an expression. Its column
    binding matters even when the same object and predicate occur twice.
    """
    if (source.get('format') not in ('native_icp', 'native_scd2') or source.get('schema_adapter')
            or source.get('prepared_events') or source.get('carry_sources')):
        return MISSING
    values = store.documents.get(object_key(source))
    if values is None:
        return MISSING
    if key == 'range':
        key = range_key(source)
    if isinstance(values, PackedBins):
        # every key range of the object at once: a query that asks for one asks for the others of its layouts
        token = ('packed_value_rows', id(values), text, bindings)
        if token not in cache:
            cache[token] = values.predicate_rows(expression, dict(bindings))
        slot = values.slots.get(key)
        if slot is None:
            return MISSING if key not in values.entries else None
        return cache[token][slot]
    doc = values.get(key, MISSING)
    if doc is MISSING or doc is None:
        return doc
    # Catalog documents retain these objects for the entire planning pass.
    token = ('indexed_value_rows', id(doc), text, bindings)
    if token not in cache:
        cache[token] = engine().value_histogram.predicate_rows(doc, expression, dict(bindings))
    return cache[token]


def object_key(source):
    return ('value_index_v1', source.get('sha256'), source.get('bytes'), source.get('footer_sha256'))


def range_key(source):
    bounds = source['key_range']
    return ('range', source['range_statistics']['sha256'], source['key_range_manifest']['sha256'],
            tuple(bounds['columns']), repr(bounds.get('lo')), repr(bounds.get('hi')),
            source['format'], tuple(source.get('pk_columns') or ()), source.get('group_column'),
            source.get('group_literal_value'), tuple(sorted((source.get('extra_columns') or {}).items())),
            source.get('time_unit'))


def _sources(store):
    """Registered bindings of the unrefined layouts, with no query or objective."""
    from . import layouts

    documents = store.documents
    for key in sorted(set(documents.files) | set(documents.loaded), key=repr):
        if not isinstance(key, tuple) or key[:1] != ('layout_source',):
            continue
        spec = documents.get(key)
        family = spec['family']
        if family == 'monthly':
            # A time refinement changes the window of a read, not its value bins.
            rules = replace(layouts.RULES, monthly_time_parts=())
            for binding in spec['bindings'].values():
                for layout in layouts.monthly_layouts(spec, spec['periods'][0][0], spec['periods'][-1][1],
                                                      binding, rules=rules):
                    yield layout.sources.values(), layout.declared
        elif family == 'physical_copies':
            for layout in spec['layouts']:
                yield layout['sources'].values(), layout.get('declared')
        elif family == 'ordinary':
            yield (spec['record'],), spec.get('declared')


def _compile(rows, histograms):
    index = engine().value_histogram.ColumnIndex
    return {'object': {'rows': rows},
            'columns': {key: index(col['bins'], col.get('unknown_rows', 0))
                        for key, col in histograms.items()}}


def _add(result, source, declarations, *, ranges):
    if (source.get('format') not in ('native_icp', 'native_scd2') or source.get('schema_adapter')
            or source.get('prepared_events') or not source.get('sha256')):
        return
    e = engine()
    identity = object_key(source)
    index = result.setdefault(identity, {})
    if 'implicit' not in index:
        doc = e.row_bounds._value_document(source)
        index['implicit'] = None if doc is None else _compile(doc['object']['rows'], doc['columns'])
    reference = declarations.get(source['sha256'])
    if reference is not None:
        key = ('declared', reference['sha256'])
        if key not in index:
            doc = e.value_histogram.load(source['sha256'], object_bytes=source['bytes'],
                                         footer_sha256=source.get('footer_sha256'), reference=reference)
            index[key] = _compile(doc['object']['rows'], doc['columns'])
    if not ranges or not source.get('range_statistics') or not source.get('key_range'):
        return
    key = range_key(source)
    if key in index:
        return
    from vivace.observation_exec import axis_statistics
    stats = axis_statistics.source_range_statistics(source)
    _, doc = axis_statistics._reference(source['range_statistics'])
    fields = doc.get('numeric_column_binding') or {}
    histograms = {fields[k]: col for k, col in (stats.get('numeric') or {}).items() if fields.get(k)}
    index[key] = _compile(stats['rows'], histograms) if histograms else None


def register(store):
    """Build a fresh set before publishing it. Never promote a previous predicate result to a bin."""
    result = {}
    for records, declared in _sources(store):
        declarations = (declared or {}).get('value_histograms') or {}
        for record in records:
            carry = record.get('carry_sources') or ()
            if carry:
                record = {k: v for k, v in record.items() if k != 'carry_sources'}
                for other in carry:
                    _add(result, {**record, **other}, declarations, ranges=True)
            _add(result, record, declarations, ranges=bool(carry))
    for key, index in result.items():
        store.documents.put(key, packed(index))
    for key in list(store.probes):
        if isinstance(key, tuple) and key and key[0] in ('declared_value_rows', 'range_value_rows', 'value_rows'):
            del store.probes[key]
    store.changed = True
    return len(result)


# ---------------------------------------------------------------- the saved form of one object's bins

class Edges:
    """Bin edges as a sequence of exact numbers: binary64 values, or integer pairs read as a rational."""

    __slots__ = ('first', 'second')

    def __init__(self, first, second=None):
        self.first, self.second = first, second

    def __len__(self):
        return len(self.first)

    def __getitem__(self, i):
        if self.second is None:
            return self.first[i]
        below = self.second[i]
        return self.first[i] if below == 1 else Fraction(self.first[i], below)


class Points:
    """`ColumnIndex.points` over sorted edges."""

    __slots__ = ('at', 'rows')

    def __init__(self, at, rows):
        self.at, self.rows = at, rows

    def get(self, value, default=None):
        i = bisect_left(self.at, value)
        return self.rows[i] if i < len(self.at) and self.at[i] == value else default


class PackedBins:
    """The value bins of one object and its key ranges in a few shared arrays.

    A query looks at the ranges of its own layouts and compares its constants with a few
    edges, so an entry becomes a `ColumnIndex` when a lookup first names it.  `pack`
    returns None when a number of the document has no exact place in the arrays.
    """

    def __init__(self, entries, numbers, offsets):
        self.entries, self.numbers, self.offsets = entries, numbers, offsets
        self.made = {}
        self.view = {name: memoryview(array) for name, array in numbers.items()}
        self.slots = {key: i for i, key in enumerate(k for k, v in entries.items() if v is not None)}

    def __reduce__(self):
        return PackedBins, (self.entries, self.numbers, self.offsets)

    @classmethod
    def pack(cls, document):
        numbers = dict(binary=[], above=[], below=[], count=[])
        offsets, entries, shared = [], {}, {}

        def same(value):                  # equal strings and tuples become one object, which the file holds once
            if isinstance(value, tuple):
                value = tuple(same(x) for x in value)
            return shared.setdefault((type(value), value), value) if isinstance(value, (str, tuple)) else value

        def edges(values):
            """(whether binary, first position, length) of one edge list."""
            values = list(values)
            if values and all(type(v) is float for v in values):
                numbers['binary'].extend(values)
                return 1, len(numbers['binary']) - len(values), len(values)
            for v in values:
                if type(v) not in (int, Fraction) or not (-2**63 <= v.numerator < 2**63 and v.denominator < 2**63):
                    raise OverflowError
                numbers['above'].append(v.numerator)
                numbers['below'].append(v.denominator)
            return 0, len(numbers['above']) - len(values), len(values)

        def counts(values):
            values = [int(v) for v in values]
            numbers['count'].extend(values)
            return len(numbers['count']) - len(values)
        try:
            for key, doc in document.items():
                if doc is None:
                    entries[same(key)] = None
                    continue
                if set(doc) != {'object', 'columns'} or set(doc['object']) != {'rows'}:
                    return None
                columns = []
                for name, index in doc['columns'].items():
                    points = sorted(index.points.items())
                    at = edges(k for k, _ in points)
                    columns.append((same(name), len(offsets), index.unknown_rows))
                    offsets.append((*edges(index.lo), *edges(index.hi), counts(index.starts), counts(index.ends), *at,
                                    counts(v for _, v in points)))
                entries[same(key)] = (doc['object']['rows'], tuple(columns))
            numbers = dict(binary=np.array(numbers['binary'], dtype=np.float64), above=np.array(numbers['above'], dtype=np.int64),
                           below=np.array(numbers['below'], dtype=np.int64), count=np.array(numbers['count'], dtype=np.int64))
        except (OverflowError, TypeError, AttributeError):
            return None
        return cls(entries, numbers, np.array(offsets, dtype=np.int64).reshape(len(offsets), 12))

    def get(self, key, default=None):
        if key not in self.made:
            entry = self.entries.get(key, MISSING)
            if entry is MISSING:
                return default
            self.made[key] = entry if entry is None else {
                'object': {'rows': entry[0]}, 'columns': {name: self._index(slot, unknown) for name, slot, unknown in entry[1]}}
        return self.made[key]

    def _index(self, slot, unknown):
        view = self.view

        def edges(binary, first, length):
            if binary:
                return Edges(view['binary'][first:first + length])
            return Edges(view['above'][first:first + length], view['below'][first:first + length])
        lo_kind, lo, los, hi_kind, hi, his, starts, ends, at_kind, at, ats, rows = self.offsets[slot].tolist()
        index = object.__new__(engine().value_histogram.ColumnIndex)
        index.lo, index.hi = edges(lo_kind, lo, los), edges(hi_kind, hi, his)
        index.starts, index.ends = view['count'][starts:starts + los + 1], view['count'][ends:ends + his + 1]
        index.points = Points(edges(at_kind, at, ats), view['count'][rows:rows + ats])
        index.unknown_rows = unknown
        return index

    def items(self):
        return [(key, self.get(key)) for key in self.entries]

    # -------------------------------------------------------- one predicate over every entry

    def _columns(self):
        """Per column name (the entries that hold it, their rows of `offsets`, their unknown rows)."""
        if not hasattr(self, '_by_column'):
            found = {}
            for key, slot in self.slots.items():
                for name, row, unknown in self.entries[key][1]:
                    held = found.setdefault(name, ([], [], []))
                    held[0].append(slot), held[1].append(row), held[2].append(unknown)
            self._by_column = {name: (np.array(a, dtype=np.int64), self.offsets[b], np.array(c, dtype=np.int64))
                               for name, (a, b, c) in found.items()}
            self._totals = np.array([v[0] for v in self.entries.values() if v is not None], dtype=np.int64)
        return self._by_column

    def _below(self, kind, first, length, value, equal):
        """Per edge list the edges below `value` (at or below it with `equal`), compared exactly."""
        result = np.zeros(len(first), dtype=np.int64)
        for binary in (0, 1):
            mine = np.flatnonzero((kind == binary) & (length > 0))
            if not len(mine):
                continue
            starts, sizes = first[mine], length[mine]
            at = np.repeat(starts - np.concatenate(([0], np.cumsum(sizes)[:-1])), sizes) + np.arange(int(sizes.sum()))
            if binary:
                edges = self.numbers['binary'][at]
                try:
                    near = float(value)
                except OverflowError:
                    near = np.inf if value > 0 else -np.inf
                # the binary64 numbers below a rational are those below its nearest one, and that one when it is smaller
                inclusive = equal if (np.isfinite(near) and Fraction(near) == value) else (Fraction(near) < value if np.isfinite(near) else near < 0)
                below = edges <= near if inclusive else edges < near
            else:
                above, under = self.numbers['above'][at], self.numbers['below'][at]
                p, q = value.numerator, value.denominator
                bound = 2**62
                if int(np.abs(above).max()) * q < bound and int(under.max()) * abs(p) < bound:
                    left, right = above * q, under * p
                else:                   # exact integers of any size
                    left, right = above.astype(object) * q, under.astype(object) * p
                below = (left <= right if equal else left < right).astype(bool)
            result[mine] = np.add.reduceat(below, np.concatenate(([0], np.cumsum(sizes)[:-1])), dtype=np.int64)
        return result

    def _comparison(self, column, op, constant):
        """`value_histogram.comparison_rows` per entry: (rows, whether the comparison applies there)."""
        entries = len(self.slots)
        rows, known = np.zeros(entries, dtype=np.int64), np.zeros(entries, dtype=bool)
        found = self._columns().get(column)
        if found is None or op not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne') or isinstance(constant, (bool, str)):
            return rows, known
        slots, offsets, unknown = found
        if constant is None:
            known[slots] = True
            return rows, known
        try:
            value = Fraction(str(constant)) if isinstance(constant, float) else Fraction(constant)
        except (ValueError, TypeError, OverflowError, ZeroDivisionError):
            return rows, known
        lo_kind, lo, los, hi_kind, hi, his, starts, ends, at_kind, at, ats, points = offsets.T
        count = self.numbers['count']
        total = count[starts + los]
        if op in ('lt', 'le'):
            n = count[starts + self._below(lo_kind, lo, los, value, op == 'le')]
        elif op in ('gt', 'ge'):
            n = total - count[ends + self._below(hi_kind, hi, his, value, op == 'gt')]
        elif op == 'eq':
            n = count[starts + self._below(lo_kind, lo, los, value, True)] - count[ends + self._below(hi_kind, hi, his, value, False)]
        else:
            under, upto = self._below(at_kind, at, ats, value, False), self._below(at_kind, at, ats, value, True)
            n = total - np.where(upto > under, count[np.minimum(points + under, len(count) - 1)], 0)
        rows[slots], known[slots] = unknown + n, True
        return rows, known

    def predicate_rows(self, expression, bindings):
        """`value_histogram.predicate_rows` of every entry: a list by slot, None where no comparison applies."""
        self._columns()
        rows, known = self._predicate(expression, bindings)
        return [int(r) if k else None for r, k in zip(rows.tolist(), known.tolist())]

    def _predicate(self, expression, bindings):
        op, args = expression.op, expression.args
        nothing = np.zeros(len(self.slots), dtype=np.int64), np.zeros(len(self.slots), dtype=bool)
        if op in ('and', 'or') and len(args) == 2:
            (a, known_a), (b, known_b) = (self._predicate(item, bindings) for item in args)
            a, b = np.where(known_a, a, self._totals), np.where(known_b, b, self._totals)
            return (np.minimum(a, b) if op == 'and' else np.minimum(self._totals, a + b)), known_a | known_b
        if op == 'not' and len(args) == 1:
            inner = args[0]
            inverse = {'lt': 'ge', 'le': 'gt', 'gt': 'le', 'ge': 'lt', 'eq': 'ne', 'ne': 'eq'}
            if inner.op not in inverse:
                return nothing
            return self._predicate(type(expression)(inverse[inner.op], inner.args), bindings)
        if op not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne') or len(args) != 2:
            return nothing
        left, right = args
        if left.op == 'lit' and right.op == 'field':
            left, right = right, left
            op = {'lt': 'gt', 'le': 'ge', 'gt': 'lt', 'ge': 'le', 'eq': 'eq', 'ne': 'ne'}[op]
        if left.op != 'field' or right.op != 'lit':
            return nothing
        return self._comparison(bindings.get(left.args[0]), op, right.args[0])


def packed(document):
    return document if isinstance(document, PackedBins) else PackedBins.pack(document) or document
