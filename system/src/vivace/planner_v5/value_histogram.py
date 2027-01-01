"""Declared, immutable-object value histograms; absolute predicate row bounds.

Schema 1 uses exactly 1024 consecutive equal-population slices of sorted finite
values. Each bin stores inclusive observed lower/upper bounds and its exact row
count; ties may span bins. Empty slices are [null, null, 0]. Null and nonfinite
rows are separate. Floating bounds enclose both the binary value and its decimal
round trip, matching the native reader's exact decimal-rational interpretation.

Profiles explicitly reference registered sidecars via declare_profile; merely
registering a file never changes existing plans. Planning reads only metadata.
A missing object/column declaration retains the old bound.
"""
from bisect import bisect_left, bisect_right
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path

KIND = 'vivace_source_value_histogram_v1'
SUFFIX = '.value_histogram.json'


def sidecar_path(directory, object_sha256):
    return Path(directory) / (object_sha256 + SUFFIX)


def _count(value):
    return type(value) is int and value >= 0


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate(document):
    """Reject malformed identities, unsupported policies, inverted bins and lost rows."""
    if not isinstance(document, dict) or document.get('kind') != KIND or document.get('schema') != 1:
        raise ValueError('Not a schema-1 value histogram')
    obj = document.get('object')
    if (not isinstance(obj, dict) or not _digest(obj.get('object_sha256'))
            or not all(_count(obj.get(k)) for k in ('bytes', 'rows'))
            or not _digest(obj.get('footer_sha256'))):
        raise ValueError('Invalid value-histogram object identity')
    if document.get('grid_policy') != '1024_sorted_equal_population_inclusive_extrema':
        raise ValueError('Unsupported value-histogram grid')
    columns = document.get('columns')
    if not isinstance(columns, dict) or not columns:
        raise ValueError('Value histogram requires declared columns')
    for column, histogram in columns.items():
        if (not isinstance(column, str) or not column or not isinstance(histogram, dict)
                or histogram.get('kind') not in ('integer', 'floating')
                or not all(_count(histogram.get(k)) for k in ('null_rows', 'unknown_rows'))):
            raise ValueError('Invalid value-histogram column')
        bins = histogram.get('bins')
        if not isinstance(bins, list) or len(bins) != 1024:
            raise ValueError('Value histogram requires exactly 1024 bins')
        total, previous = histogram['null_rows'] + histogram['unknown_rows'], None
        for row in bins:
            if not isinstance(row, list) or len(row) != 3 or not _count(row[2]):
                raise ValueError('Invalid value-histogram bin')
            low, high, n = row
            if n == 0:
                if low is not None or high is not None:
                    raise ValueError('Empty value-histogram bin has bounds')
                continue
            if not isinstance(low, str) or not isinstance(high, str):
                raise ValueError('Value-histogram bounds must be exact rational strings')
            try:
                lo, hi = Fraction(low), Fraction(high)
            except (ValueError, ZeroDivisionError) as error:
                raise ValueError('Invalid value-histogram boundary') from error
            if lo > hi or (previous is not None and (lo < previous[0] or hi < previous[1])):
                raise ValueError('Unordered value-histogram bins')
            previous = lo, hi
            total += n
        if total != obj['rows']:
            raise ValueError('Value-histogram row conservation failed')
    return document


@lru_cache(maxsize=256)
def _read(path, size, modified, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Value-histogram sidecar digest differs from its declaration')
    return validate(json.loads(raw))


def load(object_sha256, *, directory=None, object_bytes=None, object_rows=None, footer_sha256=None,
         reference=None):
    if not _digest(object_sha256):
        raise ValueError('Invalid value-histogram object SHA')
    expected = None
    if reference is not None:
        if (directory is not None or not isinstance(reference, dict)
                or not isinstance(reference.get('path'), str) or not _digest(reference.get('sha256'))):
            raise ValueError('Invalid value-histogram reference')
        path = Path(reference['path'])
        if not path.is_absolute():
            from .source_stats import REPOSITORY
            path = REPOSITORY / path
        expected = reference['sha256']
    else:
        if directory is None:
            from .source_stats import DEFAULT_DIRECTORY as directory
        path = sidecar_path(directory, object_sha256)
    if not path.is_file():
        if reference is not None:
            raise ValueError('Declared value-histogram sidecar is missing')
        return None
    stat = path.stat()
    document = _read(str(path.resolve()), stat.st_size, stat.st_mtime_ns, expected)
    obj = document['object']
    if obj['object_sha256'] != object_sha256:
        raise ValueError('Value histogram names a different object')
    for key, expected in (('bytes', object_bytes), ('rows', object_rows), ('footer_sha256', footer_sha256)):
        if expected is not None and obj[key] != expected:
            raise ValueError('Value-histogram object ' + key + ' disagrees with declaration')
    return document


@lru_cache(maxsize=131072)
def _number(text):
    return Fraction(text)


class ColumnIndex:
    """Weighted bounds for arbitrary comparisons on the same registered bins.

    A bin can overlap its neighbours or share an endpoint with them. Count
    lower and upper endpoints separately, retaining their *whole* bin weights.
    A not-equal comparison excludes only point bins at the given constant.
    """

    def __init__(self, bins, unknown_rows):
        lower, upper, self.points = {}, {}, {}
        for lo, hi, rows in bins:
            if not rows or lo is None:
                continue
            lo, hi = self._edge(lo), self._edge(hi)
            if hi < lo or rows < 0:
                raise ValueError('Invalid numeric value bin')
            lower[lo] = lower.get(lo, 0) + rows
            upper[hi] = upper.get(hi, 0) + rows
            if lo == hi:
                self.points[lo] = self.points.get(lo, 0) + rows
        self.lo, self.hi = sorted(lower), sorted(upper)
        self.starts = list(accumulate((lower[k] for k in self.lo), initial=0))
        self.ends = list(accumulate((upper[k] for k in self.hi), initial=0))
        self.unknown_rows = unknown_rows

    @staticmethod
    def _edge(value):
        # Hexadecimal range bounds are the exact binary values written by
        # the scan. Compare them directly with a Fraction, without converting
        # the query constant to binary64. Other bounds are rational text.
        if isinstance(value, str) and 'x' in value:
            return float.fromhex(value)
        number = _number(str(value))
        return number.numerator if number.denominator == 1 else number

    def count(self, op, value):
        total = self.starts[-1]
        if op == 'lt':
            n = self.starts[bisect_left(self.lo, value)]
        elif op == 'le':
            n = self.starts[bisect_right(self.lo, value)]
        elif op == 'gt':
            n = total - self.ends[bisect_right(self.hi, value)]
        elif op == 'ge':
            n = total - self.ends[bisect_left(self.hi, value)]
        elif op == 'eq':
            n = self.starts[bisect_right(self.lo, value)] - self.ends[bisect_left(self.hi, value)]
        elif op == 'ne':
            n = total - self.points.get(value, 0)
        else:
            raise ValueError('Unsupported comparison')
        return self.unknown_rows + n


def comparison_rows(histogram, op, constant):
    """All rows in every bin that can satisfy a numeric comparison (NULL is unknown)."""
    if op not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne'):
        return None
    if constant is None:
        return 0  # All six SQL/native comparisons with NULL are unknown.
    if isinstance(constant, (bool, str)):
        return None
    try:
        value = Fraction(str(constant)) if isinstance(constant, float) else Fraction(constant)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError):
        return None
    if isinstance(histogram, ColumnIndex):
        return histogram.count(op, value)
    return histogram['unknown_rows'] + _comparison_bins(
        tuple(tuple(row) for row in histogram['bins']), op, value)


@lru_cache(maxsize=8192)
def _comparison_bins(bins, op, value):
    count = 0
    for low, high, n in bins:
        if not n:
            continue
        lo, hi = _number(low), _number(high)
        overlap = {'lt': lambda: lo < value, 'le': lambda: lo <= value,
                   'gt': lambda: hi > value, 'ge': lambda: hi >= value,
                   'eq': lambda: lo <= value <= hi,
                   'ne': lambda: not (lo == hi == value)}[op]()
        if overlap:
            count += n
    return count


def predicate_rows(document, expression, bindings):
    """Upper bound or None when no declared column/constant comparison applies.

    AND takes min, OR takes the capped sum, and NOT of a comparison reverses
    it (NULL remains unknown). A difference encoded as left AND NOT right is
    therefore bounded by its left side even if right is unsupported. For an
    unsupported OR branch its whole-object row bound is retained.
    """
    op, args = expression.op, expression.args
    if op in ('and', 'or') and len(args) == 2:
        a, b = (predicate_rows(document, item, bindings) for item in args)
        if a is None and b is None:
            return None
        total = document['object']['rows']
        a, b = (total if value is None else value for value in (a, b))
        return min(a, b) if op == 'and' else min(total, a + b)
    if op == 'not' and len(args) == 1:
        inner = args[0]
        inverse = {'lt': 'ge', 'le': 'gt', 'gt': 'le', 'ge': 'lt', 'eq': 'ne', 'ne': 'eq'}
        if inner.op not in inverse:
            return None
        from vivace.observation_exec.algebra import Expr
        return predicate_rows(document, Expr(inverse[inner.op], inner.args), bindings)
    if op not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne') or len(args) != 2:
        return None
    left, right = args
    if left.op == 'lit' and right.op == 'field':
        left, right = right, left
        op = {'lt': 'gt', 'le': 'ge', 'gt': 'lt', 'ge': 'le', 'eq': 'eq', 'ne': 'ne'}[op]
    if left.op != 'field' or right.op != 'lit':
        return None
    column = bindings.get(left.args[0])
    histogram = document['columns'].get(column)
    return None if histogram is None else comparison_rows(histogram, op, right.args[0])


def declare_profile(profile, sources, *, directory=None, used=None):
    """Explicitly opt a profile into the registered sidecars of its bound objects.

    References bind the sidecar bytes as well as the immutable object's SHA and
    size. Default-repository paths are relative; no data is read while planning.
    Missing sidecars add nothing. Existing profiles stay byte-identical until a
    caller opts in, including profiles that reuse a D2 object in another suite.
    """
    from .source_stats import DEFAULT_DIRECTORY, REPOSITORY
    directory = Path(directory) if directory is not None else DEFAULT_DIRECTORY
    declarations = dict(profile.get('value_histograms') or {})
    stack, seen = list(sources), set()
    while stack:
        source = stack.pop()
        stack.extend({**source, **obj, 'carry_sources': []} for obj in source.get('carry_sources', ()))
        stack.extend(source.get('join_inputs', {}).values())
        digest, size = source.get('sha256'), source.get('bytes')
        identity = digest, size, source.get('footer_sha256')
        if not _digest(digest) or size is None or identity in seen:
            continue
        seen.add(identity)
        document = load(digest, directory=directory, object_bytes=size, footer_sha256=source.get('footer_sha256'))
        if document is None:
            continue
        path = sidecar_path(directory, digest).resolve()
        reference_path = path.relative_to(REPOSITORY) if path.is_relative_to(REPOSITORY) else path
        declarations[digest] = dict(path=str(reference_path), sha256=sha256(path.read_bytes()).hexdigest())
        if used is not None:
            used.add(digest)
    return {**profile, 'value_histograms': declarations} if declarations else profile


class SourceBounds:
    """Read declarations once per derivation; bind only native numeric payloads.

    Every carry object must have a compatible declaration. A key range, time
    window or row-group slice is a subset of its immutable object, so its
    histogram count is an unconditional upper; the caller also keeps the
    existing footer/time bound. No key/group string coercion is inferred.
    """
    def __init__(self, declarations=None):
        if declarations is not None and not isinstance(declarations, dict):
            raise ValueError('Value-histogram declarations must map object digests to references')
        self.declarations = declarations or {}
        self.documents = {}
        self.bounds = {}

    def document(self, source):
        digest, size = source.get('sha256'), source.get('bytes')
        if not _digest(digest) or size is None or digest not in self.declarations:
            return None
        if not isinstance(self.declarations[digest], dict):
            raise ValueError('Invalid declared value-histogram reference')
        identity = digest, size, source.get('footer_sha256')
        if identity not in self.documents:
            self.documents[identity] = load(digest, reference=self.declarations[digest], object_bytes=size,
                                            footer_sha256=source.get('footer_sha256'))
        return self.documents[identity]

    def rows(self, source, expression, excluded=frozenset(), projected=None):
        if (source is None or source.get('format') not in ('native_icp', 'native_scd2')
                or source.get('schema_adapter') or source.get('prepared_events')):
            return None
        total = 0
        for obj in [source, *source.get('carry_sources', ())]:
            effective = {**source, **obj}
            if (effective.get('format') not in ('native_icp', 'native_scd2')
                    or effective.get('schema_adapter') or effective.get('prepared_events')):
                return None
            # Carry objects may override physical column bindings.
            bindings = {'value': effective.get('value_column'), **(effective.get('extra_columns') or {})}
            bindings = {key: value for key, value in bindings.items()
                        if key not in excluded and (projected is None or key in projected)}
            if not bindings:
                return None
            document = self.document(effective)
            if document is None:
                return None
            key = document['object']['object_sha256'], expression, tuple(sorted(bindings.items()))
            if key not in self.bounds:
                self.bounds[key] = predicate_rows(document, expression, bindings)
            n = self.bounds[key]
            if n is None:
                return None
            total += n
        return total
