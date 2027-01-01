"""Opt-in, query-independent interval cardinality bounds.

These resource bounds grant no algebraic rewrite or ownership certificate.
Unknown objects, bindings, input forms and operator shapes keep the legacy
estimate. Raw object loading remains the responsibility of source_memory.
"""
from dataclasses import dataclass, replace
from functools import lru_cache

from .metadata_bounds import epoch_us, statistics_key


@dataclass(frozen=True)
class Shape:
    rows: int
    endpoints: int
    keys: int
    groups: int
    group_endpoints: int
    active: tuple = ()
    group_values: frozenset | None = None
    temporal: bool = True
    starts: int | None = None
    window: tuple | None = None
    endpoint_cap: tuple | None = None


@lru_cache(maxsize=2048)
def _window(rows, groups, starts, ends, endpoints, start, end):
    overlap = max(0, rows - sum(n for lo, hi, n in ends if hi <= start)
                  - sum(n for lo, hi, n in starts if lo >= end))
    # Strict interior endpoints; clipping supplies at most two boundaries.
    ep = sum(row[2] for row in endpoints if row[1] > start and row[0] < end)
    gep = sum(row[3] for row in endpoints if row[1] > start and row[0] < end)
    inside = min(overlap, sum(n for lo,hi,n in starts if hi > start and lo < end))
    return overlap, min(2*overlap, ep+2), min(2*overlap, gep+2*groups), inside


def source_shape(source, statistics):
    from .storage_pricing import has_read_descriptor
    descriptor = has_read_descriptor(source)
    if descriptor and source.get('format') in ('native_icp','native_scd2') and not source.get('carry_sources'):
        from .metadata_bounds import source_statistics
        stats = source_statistics(source,{})
    else:
        stats = None
    if (source.get('format') != 'native_icp' or source.get('carry_sources')
            or source.get('row_group_range') or source.get('prepared_events')) and stats is None:
        return None
    stats = stats if stats is not None else statistics.get(statistics_key(source))
    if stats is None:
        return None
    if stats.get('schema') != 1 or stats.get('object_sha256') != source.get('sha256'):
        raise ValueError('Carrier statistics must match the immutable source object and binding')
    window = epoch_us(source['start']), epoch_us(source['end'])
    n, ep, gep, starts = _window(stats['rows'], stats['groups'],
        tuple(map(tuple, stats['starts'])), tuple(map(tuple, stats['ends'])),
        tuple(map(tuple, stats['endpoints'])), *window)
    whole_key = statistics_key(source, unpartitioned=True)
    whole = statistics.get(whole_key)
    cap = None
    if whole is not None:
        if whole.get('schema') != 1 or whole.get('object_sha256') != source.get('sha256'):
            raise ValueError('Whole-object carrier statistics must match the immutable source')
        _, whole_ep, whole_gep, _ = _window(whole['rows'], whole['groups'],
            tuple(map(tuple,whole['starts'])),tuple(map(tuple,whole['ends'])),
            tuple(map(tuple,whole['endpoints'])),*window)
        cap = (whole_key, window, whole_ep, whole_gep)
    return Shape(n, ep, min(n, stats['keys']), min(n, stats['groups']), gep,
        tuple(sorted(stats.get('max_active', {}).items())),
        frozenset(stats['group_values']) if 'group_values' in stats else None,
        starts=starts, window=window, endpoint_cap=cap)


def union(shapes):
    if not shapes or any(s is None for s in shapes):
        return None
    groups = None
    if all(s.group_values is not None for s in shapes):
        groups = frozenset().union(*(s.group_values for s in shapes))
    names = set.intersection(*(set(dict(s.active)) for s in shapes))
    objects = {}
    for i, shape in enumerate(shapes):
        cap = shape.endpoint_cap
        key = cap[:2] if cap is not None else ('unknown',i)
        ep, gep = objects.get(key,(0,0))
        ep += shape.endpoints; gep += shape.group_endpoints
        objects[key] = (min(ep,cap[2]),min(gep,cap[3])) if cap is not None else (ep,gep)
    return Shape(sum(s.rows for s in shapes), sum(ep for ep,gep in objects.values()),
        sum(s.keys for s in shapes), len(groups) if groups is not None else sum(s.groups for s in shapes),
        sum(gep for ep,gep in objects.values()),
        tuple((name, sum(dict(s.active)[name] for s in shapes)) for name in sorted(names)), groups,
        all(s.temporal for s in shapes),
        sum(s.starts if s.starts is not None else s.rows for s in shapes),
        shapes[0].window if all(s.window==shapes[0].window for s in shapes) else None)


def join_shape(left, right, left_key, right_key, identity):
    """Every interval intersection starts at a left or a right endpoint.

    At each such start, at most the opposite side's maximum active count can
    intersect. Co-partitioning alone does not imply a min(left,right) bound.
    Without an active-count certificate the Cartesian bound remains safe.
    """
    if left is None or right is None or not left.temporal or not right.temporal:
        return None
    la = dict(left.active).get(left_key, left.rows)
    ra = dict(right.active).get(right_key, right.rows)
    n = min(left.rows*right.rows, left.rows*ra + right.rows*la)
    starts = None
    window = left.window if left.window is not None and left.window==right.window else None
    if window is not None and left.starts is not None and right.starts is not None:
        # Carry-in intersections at the common clip boundary are already
        # covered by one side. Only strictly interior starts add new pairs.
        n = min(n, left.rows*ra+right.starts*la, right.rows*la+left.starts*ra)
        starts = min(n, left.starts*ra+right.starts*la)
    ep = min(2*n, left.endpoints+right.endpoints)
    # Intersection preserves the left group domain. The right endpoints can
    # split every left group; left grouped endpoints already count that axis.
    gep = min(2*n, left.group_endpoints+left.groups*right.endpoints)
    keys = min(n, left.keys if identity == 'key' else left.keys*right.keys)
    active = tuple((field, value*ra) for field,value in left.active)
    return Shape(n, ep, keys, min(n,left.groups), gep, active, left.group_values,
                 starts=starts, window=window)


def group_count(shape, by):
    if by == 'all':
        return 1
    if by == 'key':
        return shape.keys
    if by == 'group':
        return shape.groups
    return None


def aggregate_shape(shape, op):
    ng = group_count(shape, op.by)
    if ng is None:
        return None
    if op.kind in ('fold', 'reduce'):
        return Shape(ng, 0, ng, ng, 0, temporal=False)
    if op.kind == 'at':
        ep = shape.endpoints + 2  # empty/all-domain initial and final boundary
        cap = ep if op.by == 'all' else shape.group_endpoints+2*ng if op.by == 'group' else ng*ep
        n = min(cap, 2*shape.rows+ng)
        return Shape(n, ep, ng, ng, n+ng, temporal=True)
    return None


class Bounds:
    """Derive each ownership scope's logical shape from immutable inputs."""
    def __init__(self, compilation, profile):
        self.compilation = compilation
        self.profile = profile
        self.statistics = profile.get('carrier_statistics', {})
        self.sources = profile.get('native_source_descriptors', {})
        self.cache = {}
        cached = profile.get('_carrier_source_cache')
        if cached is None or cached[0] is not self.statistics:
            cached = (self.statistics, {})
            profile['_carrier_source_cache'] = cached
        self.source_cache = cached[1]

    def source(self, node, name=None):
        key = (node, name)
        if key in self.cache:
            return self.cache[key]
        from .input_form_planning import selected_binding
        from .input_forms import bound_forms, INTERVAL_FORMS
        shapes = []
        for tile in self.compilation.layout.tiles:
            if tile.cells and not tile.cells & node.cells:
                continue
            source = self.sources.get(tile.name)
            if source is None:
                return None
            original = source if name is None else source.get('join_inputs', {}).get(name)
            source = selected_binding(self.compilation, source, node if not node.children else None)
            if name is not None:
                source = source.get('join_inputs', {}).get(name)
            if source is None:
                return None
            identity = (statistics_key(source), source.get('start'), source.get('end'),
                        bool(source.get('carry_sources')), bool(source.get('row_group_range')),
                        bool(source.get('prepared_events')))
            if identity not in self.source_cache:
                shape = source_shape(source, self.statistics)
                if (shape is None and source.get('selected_form') in INTERVAL_FORMS
                        and original is not None and original.get('forms')):
                    # The existing producer certificate proves the alternatives
                    # contain the same bound interval rows, keys and fields.
                    # Sorted storage changes physical loading, which retains
                    # its own descriptor in source_memory.
                    choices = bound_forms(original)
                    for alternative in INTERVAL_FORMS:
                        if alternative in choices:
                            shape = source_shape(choices[alternative], self.statistics)
                            if shape is not None:
                                break
                self.source_cache[identity] = shape
            shapes.append(self.source_cache[identity])
        result = union(shapes)
        if result is not None and name is None:
            # The profile's global key upper bound remains useful when time
            # objects repeat identities. Per-object distinct counts are additive
            # upper bounds, and need not replace a tighter global certificate.
            result = replace(result, keys=min(result.keys,self.profile['keys']))
        self.cache[key] = result
        return result

    def prefixes(self, node):
        shape = self.source(node)
        result = [shape]
        declared = {i.name:i for i in self.compilation.query.inputs}
        for at, op in enumerate(self.compilation.query.ops):
            if shape is not None:
                if op.kind in ('select','project','gate','map','extend'):
                    # Scalar value changes/fresh aliases preserve interval
                    # boundaries and the protected key/group fields. An alias
                    # used as a join key has no active-count certificate.
                    pass
                elif op.kind in ('at','fold','reduce'):
                    shape = aggregate_shape(shape, op)
                elif op.kind == 'transition':
                    from .metadata_bounds import transition_bound
                    bound = transition_bound(self.compilation, node, self.profile, at)['event_rows_upper']
                    n = min(shape.rows, bound) if bound is not None else shape.rows
                    shape = Shape(n, 0, min(shape.keys, n), min(shape.groups, n), 0, temporal=False)
                elif op.kind == 'rank':
                    ep = shape.endpoints+2 if shape.temporal else 0
                    n = op.k * (ep if shape.temporal else 1)
                    # A rank change can split other keys/groups at this
                    # endpoint, especially when a later map reads rank.
                    # Raw grouped endpoints and interior starts no longer
                    # bound those newly created fragments.
                    shape = replace(shape, rows=n, endpoints=ep, keys=min(shape.keys, n),
                        groups=min(shape.groups,n), group_endpoints=min(2*n,shape.groups*ep),
                        starts=n if shape.temporal else None, active=(), endpoint_cap=None)
                elif op.kind == 'aligned_join':
                    inp = declared.get(op.columns[0])
                    if op.aggregate or inp is None or inp.ops or inp.source or inp.kind != 'timeline':
                        shape = None
                    else:
                        shape = join_shape(shape, self.source(node, op.columns[0]), *op.columns[1:4])
                else:
                    # Transformed domains and derived/event joins need their
                    # own proof. Keep the legacy estimate beyond this point.
                    shape = None
            result.append(shape)
        return result

    @staticmethod
    def interface(shape, summary, query, prefixes):
        if summary and summary.functional:
            before = prefixes[summary.at]
            return None if before is None else group_count(before, query.ops[summary.at].by)
        if summary:
            shape = prefixes[summary.at+1]
        return None if shape is None else shape.rows
