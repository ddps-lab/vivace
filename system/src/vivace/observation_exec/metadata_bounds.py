"""Query-independent physical statistics used only as resource upper estimates.

These statistics never establish a carrier law or authorize a reduction. Each
entry belongs to one immutable interval object, binding and key partition.
Unknown predicates and transformed fields retain their previous row bound.
"""
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from .storage_pricing import has_read_descriptor


def statistics_key(source, *, unpartitioned=False):
    fields = ('sha256', 'format', 'pk_columns', 'group_column', 'value_column',
              'group_literal_value', 'extra_columns', 'pk_bucket_partition')
    identity = {k: source.get(k) for k in fields}
    if source.get('time_unit', 'seconds') != 'seconds':
        identity['time_unit'] = source['time_unit']
    if unpartitioned:
        identity['pk_bucket_partition'] = None
    elif has_read_descriptor(source) and source.get('key_range'):
        identity['key_range'] = {k:source['key_range'].get(k) for k in ('columns','lo','hi')}
        identity['key_range_manifest'] = source.get('key_range_manifest')
        if source.get('range_statistics'):
            identity['range_statistics'] = source['range_statistics']
    return sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def epoch_us(value):
    value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    delta = value - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def transition_alignment(frame, *, key_columns, fields, grids=None, from_column='From', to_column='To'):
    """Optional source statistic; no change to existing schema-1 statistics.

    ``fields`` maps logical names to physical payload columns. Input contains
    complete, single-valued key histories. Counts use true adjacent changes,
    excluding same-value fragmentation, starts, deletions and gaps.
    """
    import polars as pl
    keys, names = list(key_columns), sorted(fields)
    f = frame.sort([*keys, from_column, to_column]).with_columns(
        pl.col(to_column).shift(1).over(keys).alias('_transition_old_end'),
        *[pl.col(fields[n]).shift(1).over(keys).alias(f'_transition_old{i}') for i, n in enumerate(names)])
    changed = pl.any_horizontal([~pl.col(fields[n]).eq_missing(pl.col(f'_transition_old{i}'))
                                for i, n in enumerate(names)])
    t = pl.col(from_column)
    f = f.filter((pl.col('_transition_old_end') == t) & changed)
    if f.schema[from_column].is_temporal():
        t = t.dt.epoch('us')
    counts = f.select(t.alias('time')).group_by('time').len().sort('time')
    changes = [(int(t), int(n)) for t, n in counts.iter_rows()]
    total = sum(n for t, n in changes)
    grid_sets = {name: set(cuts) for name, cuts in (grids or {}).items()}
    aligned = {name: sum(n for t, n in changes if t in cuts) for name, cuts in grid_sets.items()}
    aligned.update(day=sum(n for t, n in changes if t % 86_400_000_000 == 0),
                   ten_minute=sum(n for t, n in changes if t % 600_000_000 == 0))
    return {'schema': 1, 'fields': names, 'changes_epoch_us': changes, 'change_count': total,
            'aligned_changes': aligned, 'alignment_ratio': {n: v / total if total else 0 for n, v in aligned.items()}}


def transition_bound(compilation, node, profile, at):
    """Logical event/boundary rows and separately charged physical scans.

    Missing alignment metadata keeps the interval-row event bound and the
    previous-object row bound. It never imputes a zero boundary charge.
    """
    from .transition_readers import boundary_names
    from .transitions import local_transition, previous_cells
    cache = profile.setdefault('_transition_bound_cache', {})
    cache_key = (compilation.query, node.cells, node.sources, bool(node.children), at, bool(local_transition(node)))
    if cache_key in cache:
        return cache[cache_key]
    sources = profile.get('native_source_descriptors', profile.get('source_descriptors', {}))
    all_stats = profile.get('transition_statistics', {})
    before = compilation.query.ops[:at]
    raw_prefix = all(op.kind in ('select', 'map', 'extend', 'project') for op in before)
    required = set(compilation.analysis.live[0]) - {'key'}
    event_rows = 0
    boundary_rows = 0
    known = raw_prefix
    previous = previous_cells(compilation.layout, node.cells) if not node.children else frozenset()
    for tile in compilation.layout.tiles:
        if not tile.cells & node.cells:
            continue
        source = sources.get(tile.name)
        stats = all_stats.get(statistics_key(source)) if source else None
        if not (stats and stats.get('schema') == 1 and stats.get('object_sha256') == source.get('sha256')):
            known = False
            continue
        choices = [s for s in stats.get('projections', ()) if required <= set(s['fields'])]
        if not choices:
            known = False
            continue
        scale = 1 if source.get('time_unit') == 'microseconds' else 1_000_000
        origin = epoch_us(source['epoch'])
        changes = min(choices, key=lambda s: s['change_count'])['changes_epoch_us']
        ts = sorted({t for k, t in tile.cells & node.cells})
        windows = [(origin + compilation.layout.cuts[t] * scale,
                    origin + compilation.layout.cuts[t+1] * scale) for t in ts]
        begin = origin + compilation.layout.cuts[0] * scale
        boundaries = {origin + compilation.layout.cuts[t+1] * scale for k, t in previous
                      if (k, t+1) in tile.cells}
        event_rows += sum(n for t, n in changes if t > begin and any(a <= t < b for a, b in windows))
        boundary_rows += sum(n for t, n in changes if t in boundaries)
    names = boundary_names(compilation, node)
    scan_rows = read_bytes = gets = 0
    for name in names:
        source = sources.get(name, {})
        p = profile.get('source_nodes', {}).get(name, {})
        scan_rows += p.get('scan_records', source.get('rows_before_admission', p.get('records', float('inf'))))
        read_bytes += p.get('source_bytes', source.get('bytes', float('inf')))
        gets += 1 + len(source.get('carry_sources', ()))
    if not known:
        event_rows = None
        boundary_rows = scan_rows
    result = {'event_rows_upper': event_rows, 'left_limit_rows_upper': boundary_rows,
            'left_limit_values_upper': boundary_rows * len(compilation.query.ops[at].fields),
            'left_limit_payload_bytes_estimate': boundary_rows * (32 + 16*len(compilation.query.ops[at].fields)),
            'payload_width_assumption': '32 bytes per identity plus 16 per payload coordinate; resource estimate',
            'previous_scan_rows': scan_rows, 'previous_read_bytes': read_bytes, 'previous_gets': gets,
            'alignment_statistics': 'true_projection_changes' if known else 'previous_object_upper_bound',
            'reader': 'previous_tile_last_row', 'physical_read_scope': 'full_projected_previous_objects'}
    cache[cache_key] = result
    return result


def overlap_rows(stats, start, end):
    """Subtract only time bins wholly outside a valid interval query window."""
    before = sum(n for lo, hi, n in stats['ends'] if hi <= start)
    after = sum(n for lo, hi, n in stats['starts'] if lo >= end)
    return max(0, stats['rows'] - before - after)


def endpoint_rows(stats, start, end, *, grouped=False):
    # Clipping can introduce both query boundaries for every retained group.
    index = 3 if grouped else 2
    groups = stats['groups'] if grouped else 1
    return sum(row[index] for row in stats['endpoints'] if row[1] >= start and row[0] <= end) + 2 * groups


def source_statistics(source, profile):
    if (has_read_descriptor(source) and source.get('format') in ('native_icp','native_scd2')
            and not source.get('carry_sources')):
        from .storage_pricing import range_statistics
        return range_statistics(source)
    if source.get('format') != 'native_icp' or source.get('carry_sources') or source.get('row_group_range'):
        return None
    stats = profile.get('physical_statistics', {}).get(statistics_key(source))
    if stats is None:
        return None
    if stats.get('schema') != 1 or stats.get('object_sha256') != source.get('sha256'):
        raise ValueError('Physical statistics must match the immutable source object')
    return stats


@lru_cache(maxsize=131072)
def _numeric(value):
    if isinstance(value, str) and value.startswith(('0x', '-0x')):
        return Fraction(float.fromhex(value))
    return Fraction(value)


def _possible(expression, field, low, high):
    """Possible three-valued outcomes for one numeric interval or NULL bin."""
    op, args = expression.op, expression.args
    if op == 'lit' and args[0] in (True, False, None):
        return {args[0]}
    if op in ('and', 'or'):
        a, b = (_possible(x, field, low, high) for x in args)
        return {(False if False in (x, y) else None if None in (x, y) else True)
                if op == 'and' else (True if True in (x, y) else None if None in (x, y) else False)
                for x in a for y in b}
    if op == 'not':
        return {None if x is None else not x for x in _possible(args[0], field, low, high)}
    if op == 'known' and args[0].op == 'field' and args[0].args[0] == field:
        return {low is not None}
    if op not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne') or len(args) != 2:
        return {True, False, None}
    a, b = args
    if b.op == 'field' and a.op == 'lit':
        a, b = b, a
        op = {'lt':'gt', 'le':'ge', 'gt':'lt', 'ge':'le', 'eq':'eq', 'ne':'ne'}[op]
    if a.op != 'field' or a.args[0] != field or b.op != 'lit':
        return {True, False, None}
    if low is None or b.args[0] is None:
        return {None}
    try:
        v = Fraction(b.args[0])
    except (TypeError, ValueError):
        return {True, False, None}
    if op in ('eq', 'ne'):
        possible = ({False} if not low <= v <= high else {True} if low == high == v else {True, False})
        return {not x for x in possible} if op == 'ne' else possible
    f = {'lt':lambda x:x < v, 'le':lambda x:x <= v,
         'gt':lambda x:x > v, 'ge':lambda x:x >= v}[op]
    return {f(low), f(high)}


def predicate_rows(stats, expression):
    """Upper count from unconditional column bins, including unknown domains."""
    upper = stats['rows']
    for field, histogram in stats.get('numeric', {}).items():
        kept = histogram.get('unknown_rows', 0) + _histogram_rows(
            expression, field, tuple(tuple(row) for row in histogram['bins']))
        upper = min(upper, kept)
    if expression.equality_membership:
        field, values = expression.equality_membership
        if field == 'key' and 'max_rows_per_key' in stats:
            upper = min(upper, len(values) * stats['max_rows_per_key'])
    if (expression.op == 'eq' and expression.args[0].op == 'field'
            and expression.args[0].args[0] == 'key' and expression.args[1].op == 'lit'
            and expression.args[1].args[0] is not None and 'max_rows_per_key' in stats):
        upper = min(upper, stats['max_rows_per_key'])
    return upper


@lru_cache(maxsize=8192)
def _histogram_rows(expression, field, bins):
    return sum(count for lo, hi, count in bins if True in _possible(expression, field,
        _numeric(lo) if lo is not None else None, _numeric(hi) if hi is not None else None))


def node_statistics(compilation, node, profile):
    """Source contributions in this ownership scope; omitted metadata is unknown."""
    entries = []
    for tile in compilation.layout.tiles:
        if tile.cells and not tile.cells & node.cells:
            continue
        source = profile.get('source_nodes', {}).get(tile.name, {})
        if 'physical_statistics' not in source:
            return None
        entries.append(source)
    return entries or None


def selected_rows(entries, expression):
    return sum(min(s['records'], predicate_rows(s['physical_statistics'], expression)) for s in entries)


def grouped_endpoint_bound(entries, by):
    """Union bound across time objects; a shared object's key shards can overlap."""
    grouped = by == 'group'
    if by not in ('all', 'group'):
        return None
    objects = {}
    for s in entries:
        identity = s['statistics_object_key'], s['statistics_start_us'], s['statistics_end_us']
        obj = objects.setdefault(identity, {'sum':0, 'whole':float('inf')})
        field = 'group_endpoint_upper' if grouped else 'endpoint_upper'
        obj['sum'] += s[field]
        if 'whole_'+field in s:
            obj['whole'] = s['whole_'+field]
    return sum(min(x['sum'], x['whole']) for x in objects.values())


def group_bound(entries):
    if all('group_values' in s['physical_statistics'] for s in entries):
        return len(set(v for s in entries for v in s['physical_statistics']['group_values']))
    return sum(s['physical_statistics']['groups'] for s in entries)


def preserves_group_domain(ops):
    return all(op.kind in ('select','project','gate','rank') or
               op.kind in ('at','fold') and op.by == 'group' for op in ops)


def projected_key_rows(entries, query, prefix):
    """Bound key-only output runs after pointwise value predicates and key gates.

    A key gate removes whole identities. A select can start a new output run
    only at an existing gap/key start or a false/NULL-to-true transition.
    Deferred gate flags are constant for each key within each source tile.
    This bound applies at a canonical output boundary, never to raw reader or
    intermediate join buffers inside the same invocation.
    """
    from .algebra import Expr
    ops = query.ops[:prefix]
    if not ops or ops[-1].kind != 'project' or set(ops[-1].columns) != {'key'}:
        return None
    if any(op.kind not in ('select','project','gate') or
           op.kind == 'gate' and op.by not in ('key','all') or
           op.kind == 'select' and op.expression.fields() - {'value'} for op in ops):
        return None
    predicate = Expr('lit',(True,))
    for op in ops:
        if op.kind == 'select':
            predicate = Expr('and',(predicate,op.expression))
    bound = 0
    for s in entries:
        runs = s['physical_statistics'].get('key_projection_runs')
        if runs is None or runs.get('admission_dataset') != s.get('statistics_dataset'):
            return None
        starts = (_histogram_rows(predicate,'value',tuple(tuple(row) for row in runs['start_value_bins']))
                  if 'start_value_bins' in runs else runs['segments'])
        bound += starts + _transition_runs(predicate,tuple(tuple(row) for row in runs['transitions']))
    return bound


def count_carrier_rows(entries, query, at):
    """Count state changes depend on membership runs, not value endpoints.

    Each selected identity run emits at most two count changes. Adjacent
    values with the same predicate truth do not add a count change. The
    existing unconditional transition synopsis bounds those runs. Grouped
    counts additionally require grouping to be constant within an identity.
    This bounds output carriers only; source scans retain all decoded rows.
    """
    from dataclasses import replace
    from .algebra import Op
    op = query.ops[at]
    if op.kind != 'at' or op.aggregate != 'count_all' or op.by not in ('all','group','key'):
        return None
    if op.by == 'group' and not all(s.get('statistics_group_is_key') for s in entries):
        return None
    projected = replace(query, ops=(*query.ops[:at], Op('project', columns=('key',))))
    runs = projected_key_rows(entries, projected, at+1)
    if runs is None:
        return None
    groups = 1 if op.by == 'all' else (group_bound(entries) if op.by == 'group'
               else sum(s['physical_statistics']['keys'] for s in entries))
    return 2*runs + groups


@lru_cache(maxsize=512)
def _transition_runs(predicate, transitions):
    return sum(n for lo,hi,clo,chi,n in transitions
        if _possible(predicate,'value',_numeric(lo) if lo is not None else None,
                     _numeric(hi) if hi is not None else None) - {True}
        and True in _possible(predicate,'value',_numeric(clo) if clo is not None else None,
                             _numeric(chi) if chi is not None else None))
