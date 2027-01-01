"""R10 discontinuities, half-open event ownership and reader left limits.

The logical operator consumes no axis. A physical local application needs
the predecessor at each owned run's left boundary. Reader halos are used
only inside that application; they never enter a published ready timeline.
"""
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction as F

from .algebra import NotAdmitted, Record


def has_transition(query):
    return any(op.kind == 'transition' for op in query.ops)


def local_transition(node):
    return next((a for a in node.actions if a.rule == 'TRANSITION'), None)


def previous_cells(layout, cells):
    return frozenset((k, t - 1) for k, t in cells if t and (k, t - 1) not in cells)


def ownership_times(cells):
    result = defaultdict(set)
    for key, time in cells:
        result[key].add(time)
    return {key: frozenset(times) for key, times in result.items()}


def boundary_obstacle(query, layout, node, at):
    from .planner import missing_axes
    if not missing_axes(node.cells, {'T'}, layout):
        return None
    if node.children or any(op.kind not in ('select', 'map', 'extend', 'project') for op in query.ops[:at]):
        return 'This prefix requires complete time ownership; a raw reader cannot reconstruct its derived left limit'
    if (len(set(ownership_times(node.cells).values())) > 1 and layout.co_partition is not None
            and dict(layout.co_partition.fields).get('history') != 'key'):
        return 'Nonuniform time scopes require ownership recoverable from the event key'
    return None


def require_boundary(compilation, node, at, provided):
    from .planner import contextual_infer, missing_axes
    obstacle = boundary_obstacle(compilation.query, compilation.layout, node, at)
    if obstacle or missing_axes(node.cells, contextual_infer(compilation.query, compilation.layout)[1][at], compilation.layout):
        raise NotAdmitted('TRANSITION_BOUNDARY', obstacle or 'Key ownership is incomplete')
    if previous_cells(compilation.layout, node.cells) and not provided:
        raise NotAdmitted('TRANSITION_BOUNDARY', 'Reader must supply the projected left limit at owned tile boundaries')


def raw_left_limits(rows, cells, layout):
    """Reference reader: last interval of each previous cell, clipped at T0."""
    from .kernels import owned_records
    previous = previous_cells(layout, cells)
    ends = {layout.cuts[t + 1] for _, t in previous}
    return [r for r in owned_records(rows, previous, layout) if r.end in ends]


def events(records, op, layout, cells, input_identity='key'):
    """NULL-safe F comparison; starts, deletions, gaps and B produce no event."""
    groups = defaultdict(list)
    for row in records:
        groups[row.data[input_identity] if input_identity != 'all' else '*'].append(row)
    result = []
    by_owner = ownership_times(cells)
    uniform = len(set(by_owner.values())) <= 1
    times = sorted({t for _, t in cells})
    for key, rows in groups.items():
        owned_times = times if uniform else by_owner.get(layout.unit_of(key, values={'key': key}), ())
        rows.sort(key=lambda r: (r.start, r.end))
        previous = None
        for row in rows:
            if previous is not None and row.start < previous.end:
                raise NotAdmitted('TRANSITION_OVERLAP', 'Transition projection must be single-valued')
            owned = any(layout.cuts[t] <= row.start < layout.cuts[t + 1] for t in owned_times)
            if (previous is not None and previous.end == row.start
                    and layout.cuts[0] < row.start < layout.cuts[-1] and owned
                    and any(previous.data[f] != row.data[f] for f in op.fields)):
                result.append(Record(None, None, {'key': key, op.time: row.start,
                    **{f: row.data[f] for f in op.fields},
                    **{op.prefix + f: previous.data[f] for f in op.fields}}))
            previous = row
    return result


def from_ready(compilation, node, table, description, index, action, *,
               boundary_provided=False, columnar_ready=False, trace=None, join_inputs=None):
    """Vectorized lag of adjacent F projections, followed by scalar kernels."""
    import polars as pl
    from .algebra import infer
    from .fast import bindings, Column
    from .ready_merge import ColumnarReady
    from .scalar_kernels import continue_scalar
    from .planner import Interface
    from .codec import decode_records
    from .kernels import Message, execute_node, query_id
    require_boundary(compilation, node, action.at, boundary_provided)
    op = compilation.query.ops[action.at]
    before = infer(compilation.query)[0][action.at]
    env = bindings(table, description, before.types)
    if before.identity != 'key':
        env['key'] = env[before.identity] if before.identity != 'all' else Column(pl.lit('*'), 'string')
    scale = env['$from'].scale
    if env['$to'].scale != scale:
        from .fast import Unavailable
        raise Unavailable('Transition time scales differ')
    names = ['key', '$from', '$to', *op.fields]
    physical = {name: f'_tr{i}' for i, name in enumerate(names)}
    frame = table.select([env[name].expression.alias(physical[name]) for name in names])
    k, a, b = (physical[n] for n in ('key', '$from', '$to'))
    # With rows sorted by key and time, compare a row with its predecessor within the same key.
    same = pl.col(k).eq_missing(pl.col(k).shift(1))
    frame = frame.sort([k, a, b]).with_columns(
        pl.when(same).then(pl.col(b).shift(1)).alias('_prev_end'),
        *[pl.when(same).then(pl.col(physical[f]).shift(1)).alias(f'_old{i}') for i, f in enumerate(op.fields)])
    if frame.select((pl.col(a) < pl.col('_prev_end')).any()).item():
        raise NotAdmitted('TRANSITION_OVERLAP', 'Transition projection must be single-valued')
    first = compilation.layout.cuts[0] * scale
    last = compilation.layout.cuts[-1] * scale
    changed = pl.any_horizontal([~pl.col(physical[f]).eq_missing(pl.col(f'_old{i}')) for i, f in enumerate(op.fields)])
    frame = frame.filter((pl.col(a) > first.numerator // first.denominator)
                         & (pl.col(a) < -((-last.numerator) // last.denominator))
                         & (pl.col('_prev_end') == pl.col(a)) & changed)
    owners = ownership_times(node.cells)
    uniform = len(set(owners.values())) <= 1
    def mask(times):
        owned = pl.lit(False)
        for t in sorted(times):
            lo, hi = (v * scale for v in compilation.layout.cuts[t:t + 2])
            owned |= (pl.col(a) >= -((-lo.numerator) // lo.denominator)) & (pl.col(a) < -((-hi.numerator) // hi.denominator))
        return owned
    if uniform:
        owned = mask({t for _, t in node.cells})
    else:
        # Only candidate discontinuities need ownership lookup; source rows
        # have already been validated against their immutable tile objects.
        frame = frame.with_columns(pl.col(k).map_elements(
            lambda key: compilation.layout.unit_of(key, values={'key': key}), return_dtype=pl.String).alias('_tr_owner'))
        owned = pl.any_horizontal([(pl.col('_tr_owner') == owner) & mask(times) for owner,times in owners.items()])
    frame = frame.filter(owned)
    outputs = {'key': ('key', k), op.time: ('$from', a)}
    outputs.update({f: (f, physical[f]) for f in op.fields})
    outputs.update({op.prefix + f: (f, f'_old{i}') for i, f in enumerate(op.fields)})
    needed = compilation.analysis.live[action.at + 1]
    fields, columns = {}, []
    for name in sorted(needed):
        original, column = outputs[name]
        value = env[original]
        expression = pl.col(column)
        if value.kind == 'number':
            expression = expression.cast(pl.Int128)
            desc = {'kind': 'scaled', 'column': column, 'scale': str(value.scale)}
        else:
            desc = {'kind': value.kind, 'column': column}
        fields[name] = desc
        columns.append(expression.alias(column))
    frame = frame.select(columns)
    ready = ColumnarReady(frame, {'fields': fields, 'rows': frame.height, 'temporal': False,
        'state_width': 0, 'has_state': False, 'encoding': 'intervals'})
    remaining = replace(node, actions=node.actions[index + 1:])
    result = continue_scalar(compilation, remaining, ready, trace=trace)
    if trace is not None:
        trace.update(actual_kernel='native_transition', transition_events=frame.height,
                     transition_left_limit_provided=boundary_provided)
    if result is None:
        return execute_node(compilation, remaining, initial=(Interface(action.at + 1),
            decode_records(ready.table, ready.description)), inputs=join_inputs)
    if columnar_ready:
        return result
    return Message(node.node, node.cells, query_id(compilation.query), compilation.layout.snapshot,
                   node.interface, decode_records(result.table, result.description), result.witnesses)
