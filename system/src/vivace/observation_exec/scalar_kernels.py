"""Columnar fold states and scalar continuations at certified scopes.

The state encoder is shared with the streaming accumulator. Unsupported
programs retain the existing rational executor; plan and carrier identities
are unchanged.
"""
from dataclasses import replace
from time import perf_counter

import polars as pl

from .algebra import AGGREGATES, STATE_COMPONENTS, NotAdmitted
from .fast import Column, Unavailable, bindings
from .planner import contextual_infer, missing_axes, summary_axes
from .ready_merge import ColumnarReady
from .native import largest


def moment_state(compilation, node, index, frame, value_scale, weight_scale):
    from .stream_partials import PartialAccumulator
    action = node.actions[index]
    if action.summary.functional or not frame.height:
        return None
    moments = [n for n in ('s', 'q', 'n', 'rows') if n in frame.columns]
    order = [n for n in ('lo', 'hi') if n in frame.columns]
    scales = {'s': value_scale * weight_scale, 'q': value_scale**2 * weight_scale,
              'n': weight_scale, 'rows': weight_scale, 'lo': value_scale, 'hi': value_scale}
    accumulator = PartialAccumulator(compilation, node, (index, action))
    return accumulator.columnar_state(frame, moments, order, compilation.query.ops[action.at].by,
                                      scales, value_scale, weight_scale)


def _plain_finalize(compilation, summary, ready):
    """The registered scalar aggregate decoder, over exact state columns."""
    op = compilation.query.ops[summary.at]
    if op.aggregate not in ('count', 'count_all', 'sum', 'mean', 'min', 'max', 'stats', 'support_bounds'):
        return None
    state = {name: ready.description['fields'][f'$s{i}'] for i, name in enumerate(AGGREGATES[op.aggregate].fields)}
    def expression(name):
        desc = state[name]
        return pl.lit(None, dtype=pl.Int128) if desc['kind'] == 'null' else pl.col(desc['column'])
    def scale(name):
        return int(state[name].get('scale', 1))
    columns, fields = [], {}
    if op.by != 'all':
        group = ready.description['fields'][op.by]
        columns.append(pl.col(group['column']).alias('_identity'))
        fields[op.by] = {'kind': 'string', 'column': '_identity'}
    known = expression('rows') > 0 if op.aggregate == 'count_all' else expression('n') > 0 if 'n' in state else expression('first_time' if op.aggregate == 'support_bounds' else op.aggregate).is_not_null()
    if op.aggregate == 'support_bounds':
        for name in ('first_time', 'last_time'):
            columns.append(expression(name).alias('_' + name))
            fields[name] = {'kind': 'scaled', 'column': '_' + name, 'scale': str(scale(name))}
    elif op.aggregate in ('mean', 'stats'):
        for name, factor in (('s', scale('n')), ('n', scale('s'))):
            desc = state[name]
            if desc['kind'] == 'scaled' and (largest(ready.table[desc['column']])) * factor >= 2**126:
                raise Unavailable('Scalar ratio output exceeds Int128')
        columns.extend([
            pl.when(known).then(expression('s') * pl.lit(scale('n'), dtype=pl.Int128)).otherwise(None).cast(pl.String).alias('_value_n'),
            pl.when(known).then(expression('n') * pl.lit(scale('s'), dtype=pl.Int128)).otherwise(None).cast(pl.String).alias('_value_d')])
        fields['value'] = {'kind': 'fraction', 'numerator': '_value_n', 'denominator': '_value_d'}
    else:
        coordinate = {'count': 'n', 'count_all': 'rows', 'sum': 's'}.get(op.aggregate, op.aggregate)
        value = expression(coordinate)
        if op.aggregate == 'sum':
            value = pl.when(known).then(value).otherwise(None)
        columns.append(value.alias('_value'))
        fields['value'] = {'kind': 'scaled', 'column': '_value', 'scale': str(scale(coordinate))}
    if op.aggregate == 'stats':
        for name, coordinate in (('weight', 'n'), ('min_value', 'min'), ('max_value', 'max')):
            columns.append(expression(coordinate).alias('_' + name))
            fields[name] = {'kind': 'scaled', 'column': '_' + name, 'scale': str(scale(coordinate))}
    frame = ready.table
    if op.domain == 'observed' and op.by != 'all':
        frame = frame.filter(known)
    frame = frame.select(columns)
    fields = {n: d for n, d in fields.items() if n in compilation.analysis.live[summary.end]}
    keep = [d[k] for d in fields.values() for k in ('column', 'numerator', 'denominator') if k in d]
    return ColumnarReady(frame.select(keep), {'fields': fields, 'rows': frame.height, 'temporal': False,
        'state_width': 0, 'has_state': False, 'encoding': 'intervals'}, ready.witnesses)


def finalize_state(compilation, summary, ready, trace):
    from .fold_merge import _coordinate_kinds, try_scalar_finalize
    op = compilation.query.ops[summary.at]
    kinds = _coordinate_kinds(summary, op)
    if kinds is None:
        return None
    if summary.observation is None:
        return _plain_finalize(compilation, summary, ready)
    columns, scales = [], {}
    fields = ready.description['fields']
    if op.by == 'all':
        columns.append(pl.lit('*').alias('__group'))
    else:
        group = fields[op.by]
        if group['kind'] != 'string':
            return None
        columns.append(pl.col(group['column']).alias('__group'))
    for i, (name, kind) in enumerate(kinds):
        field = fields[f'$s{i}']
        if field['kind'] == 'null':
            value, scale = pl.lit(None, dtype=pl.Int128), 1
        elif field['kind'] == 'scaled':
            value, scale = pl.col(field['column']).cast(pl.Int128), int(field['scale'])
        elif field['kind'] == 'bool' and kind == 'flag':
            value, scale = pl.col(field['column']), 1
        else:
            return None
        columns.append(value.alias('__' + name))
        scales[name] = scale
    frame = ready.table.select(columns)
    return try_scalar_finalize(compilation, summary, frame, kinds, scales, op.by, trace)


def _complete_scope(compilation, node, summary):
    if summary not in compilation.analysis.summaries[summary.at]:
        raise NotAdmitted('UNCERTIFIED_STATE', 'Scalar state was not derived')
    _, needs = contextual_infer(compilation.query, compilation.layout)
    if missing_axes(node.cells, summary_axes(summary, needs), compilation.layout):
        raise NotAdmitted('INCOMPLETE_SCOPE', 'Scalar finalization needs complete ownership')


def repeats(names):
    """Whether a column holds a value twice. The groups of a leaf arrive sorted, where equal values are neighbours."""
    if names.null_count() > 1:
        return True
    if names.null_count() == 0 and names.is_sorted():
        return bool((names == names.shift(1)).any())
    return bool(names.is_duplicated().any())


def _rank(compilation, node, ready, summary, *, complete=True):
    schemas, _ = contextual_infer(compilation.query, compilation.layout)
    schema = schemas[summary.at]
    if schema.kind == 'timeline' or schema.identity not in ('key', 'group'):
        return None
    op = compilation.query.ops[summary.at]
    env = bindings(ready.table, ready.description, schema.types)
    if env['value'].kind != 'number' or env[schema.identity].kind != 'string':
        return None
    frame = ready.table.with_columns(env['value'].expression.alias('_scalar_score'),
                                     env[schema.identity].expression.alias('_scalar_identity'))
    if repeats(frame['_scalar_identity']):
        raise NotAdmitted('CANDIDATE_IDENTITY', 'Scalar rank candidates repeat an identity')
    frame, order = frame.filter(pl.col('_scalar_score').is_not_null()), ['_scalar_score', '_scalar_identity']
    if frame.height > 4 * op.k:     # the order of the few that are kept is all a rank needs
        frame = frame.bottom_k(op.k, by=order, reverse=[op.descending, False])
    frame = frame.sort(order, descending=[op.descending, False]).head(op.k)
    required = compilation.analysis.live[summary.end]
    if not complete:
        # The candidate carrier still needs its score and tie-breaking
        # identity, even when the completed query observes only rank numbers.
        required = required | {schema.identity, 'value'}
    fields = {name: desc for name, desc in ready.description['fields'].items() if name in required}
    if complete:
        frame = frame.with_row_index('_scalar_rank', offset=1)
        fields['rank'] = {'kind': 'scaled', 'column': '_scalar_rank', 'scale': '1'}
    keep = list(dict.fromkeys(desc[key] for desc in fields.values()
                             for key in ('column', 'numerator', 'denominator') if key in desc))
    return ColumnarReady(frame.select(keep), {'fields': fields, 'rows': frame.height,
        'temporal': False, 'state_width': 0, 'has_state': False, 'encoding': 'intervals'}, ready.witnesses)


def _reduce(compilation, node, index, ready, trace, *, complete=True):
    action = node.actions[index]
    summary = action.summary
    op = compilation.query.ops[action.at]
    if summary.functional or not ready.table.height:
        return None
    schemas, _ = contextual_infer(compilation.query, compilation.layout)
    env = bindings(ready.table, ready.description, schemas[action.at].types)
    value = env.get('value')
    if value is None and op.aggregate == 'count_all':
        value = Column(pl.lit(1), 'number', 1, 1)
    if value is None or value.kind != 'number':
        return None
    needed = {'n', 'rows'}
    if summary.observation is not None:
        projection = summary.observation.projection
        needed.update((*projection.atoms, *projection.supports))
        needed.update(name for row in projection.basis for name, coefficient in zip(projection.names, row) if coefficient)
    else:
        needed.update(STATE_COMPONENTS[name].moment for name in AGGREGATES[op.aggregate].fields)
    bound = max(1, value.bound) ** (2 if 'q' in needed else 1) * ready.table.height
    if bound >= 2**126:
        raise Unavailable('Scalar reducer exceeds Int128 accumulator bound')
    group = pl.lit('*') if op.by == 'all' else env[op.by].expression
    # count_all can have two literal expressions after value projection.
    # Broadcast them over the existing rows before selecting the state input.
    frame = ready.table.with_columns(group.alias('_g'), value.numerator().alias('_v')).select('_g', '_v')
    aggregations = [pl.col('_v').is_not_null().cast(pl.Int128).sum().alias('n'),
                    pl.len().cast(pl.Int128).alias('rows')]
    if 's' in needed:
        aggregations.append(pl.col('_v').sum().alias('s'))
    if 'q' in needed:
        aggregations.append((pl.col('_v') * pl.col('_v')).sum().alias('q'))
    if 'lo' in needed:
        aggregations.append(pl.col('_v').min().alias('lo'))
    if 'hi' in needed:
        aggregations.append(pl.col('_v').max().alias('hi'))
    reduced = frame.group_by('_g').agg(aggregations)
    state = moment_state(compilation, node, index, reduced, value.scale, 1)
    if state is None:
        return None
    state.witnesses = ready.witnesses
    return finalize_state(compilation, summary, state, trace) if complete else state


def _pointwise(compilation, action, ready):
    """Materialize scalar expressions as exact integer columns after a fold."""
    from .fast import evaluate
    op = compilation.query.ops[action.at]
    schemas, _ = contextual_infer(compilation.query, compilation.layout)
    env = bindings(ready.table, ready.description, schemas[action.at].types)
    frame = ready.table
    if op.kind == 'select':
        frame = frame.filter(evaluate(op.expression, env).expression)
    elif op.kind == 'map':
        env['value'] = evaluate(op.expression, env)
    elif op.kind == 'extend':
        env.update({name: evaluate(expression, env) for name, expression in op.assignments})
    elif op.kind != 'project':
        return None
    fields, columns = {}, []
    for i, name in enumerate(sorted(compilation.analysis.live[action.at + 1])):
        value = env[name]
        column = f'_scalar_field_{i}'
        expression = value.expression
        if value.kind == 'number':
            expression = expression.cast(pl.Int128)
            desc = {'kind': 'scaled', 'column': column, 'scale': str(value.scale)}
        elif value.kind in ('string', 'bool'):
            desc = {'kind': value.kind, 'column': column}
        else:
            return None
        fields[name] = desc
        columns.append(expression.alias(column))
    if not columns:
        return None  # Retain the reference's cardinality for a zero-field carrier.
    frame = frame.with_columns(columns).select([d['column'] for d in fields.values()])
    return ColumnarReady(frame, {'fields': fields, 'rows': frame.height, 'temporal': False,
        'state_width': 0, 'has_state': False, 'encoding': 'intervals'}, ready.witnesses)


def continue_scalar(compilation, node, ready, *, trace=None):
    """Run scalar pointwise steps and rank/reduce lifts, completing only when certified."""
    trace = trace if trace is not None else {}
    if ready.description.get('temporal'):
        return None
    try:
        index = 0
        while index < len(node.actions):
            action = node.actions[index]
            if action.rule == 'POINTWISE':
                result = _pointwise(compilation, action, ready)
                if result is None:
                    return None
                ready = result
                index += 1
                continue
            if action.rule != 'LIFT':
                return None
            if action.summary not in compilation.analysis.summaries[action.at]:
                raise NotAdmitted('UNCERTIFIED_STATE', 'Scalar state was not derived')
            finish = node.actions[index + 1] if index + 1 < len(node.actions) else None
            complete = finish is not None and finish.rule == 'FINALIZE' and finish.summary == action.summary
            if finish is not None and not complete:
                return None
            if complete:
                _complete_scope(compilation, node, action.summary)
            kind = compilation.query.ops[action.at].kind
            if kind == 'rank':
                result = _rank(compilation, node, ready, action.summary, complete=complete)
            elif kind == 'reduce':
                result = _reduce(compilation, node, index, ready, trace, complete=complete)
            else:
                return None
            if result is None:
                return None
            result.witnesses = ready.witnesses
            ready = result
            index += 2 if complete else 1
        trace['native_scalar_continuation'] = True
        return ready
    except Unavailable as error:
        trace['native_scalar_fallback_reason'] = str(error)
        return None


def try_fold(compilation, node, index, frame, value_scale, weight_scale, *, trace=None, witnesses=None):
    """Keep a fold's moment states, optional FINALIZE, and scalar suffix columnar."""
    trace = trace if trace is not None else {}
    began = perf_counter()
    try:
        state = moment_state(compilation, node, index, frame, value_scale, weight_scale)
        if state is None:
            return None
        state.witnesses = dict(witnesses or {})
        remaining = node.actions[index + 1:]
        if not remaining:
            result = state
        else:
            summary = node.actions[index].summary
            if remaining[0].rule != 'FINALIZE' or remaining[0].summary != summary:
                return None
            _complete_scope(compilation, node, summary)
            ready = finalize_state(compilation, summary, state, trace)
            if ready is None:
                return None
            ready.witnesses = state.witnesses
            result = continue_scalar(compilation, replace(node, actions=remaining[1:]), ready, trace=trace)
        if result is not None:
            trace.update(native_fold_leaf_seconds=perf_counter() - began, python_record_rows=0,
                         native_fold_actual='columnar_fold_and_scalar_suffix')
        return result
    except Unavailable as error:
        trace['native_fold_leaf_fallback_reason'] = str(error)
        return None
