"""Prepared, query-independent additive event input for native snapshot leaves.

The layout stores exact signed (sum, known count, row count) coordinates and
prefix coordinates per declared categorical slice. Queries still choose the
predicate, projection basis, NULL/support policy, cuts and continuation.
Unsupported shapes retain the original interval reader and kernels.
"""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .algebra import NotAdmitted

EVENT_FORMAT = 'additive_moment_events_v1'
COMPONENTS = ('s', 'n', 'rows')
DELTA = ('_ds', '_dn', '_dr')
PREFIX = ('_cs', '_cn', '_cr')


def _predicate_supported(e, dimensions):
    if e.op == 'lit':
        return isinstance(e.args[0], bool)
    if e.op in ('and', 'or'):
        return all(_predicate_supported(a, dimensions) for a in e.args)
    if e.op == 'not':
        return _predicate_supported(e.args[0], dimensions)
    if e.op in ('eq', 'ne'):
        a, b = e.args
        return (a.op == 'field' and a.args[0] in dimensions and b.op == 'lit'
                and (isinstance(b.args[0], str) or b.args[0] is None))
    return False


def projection_coefficients(projection, form):
    """Same exact linear coordinates and bounds as projected_event_records."""
    if projection.atoms or set(projection.supports) - {'n', 'rows'}:
        return None
    if projection.cap is not None and (len(projection.basis) != 1 or projection.cap < 0):
        return None
    rows, bound, value_scale = int(form['interval_rows']), int(form['value_bound']), int(form['value_scale'])
    coefficients, scales = [], []
    for vector in projection.basis:
        terms = dict(zip(projection.names, vector))
        if any(c and k not in COMPONENTS for k, c in terms.items()):
            return None
        cs = Fraction(terms.get('s', 0)) / value_scale
        cn, cr = Fraction(terms.get('n', 0)), Fraction(terms.get('rows', 0))
        scale = lcm(cs.denominator, cn.denominator, cr.denominator,
                    projection.cap.denominator if projection.cap is not None else 1)
        a, b, c = (int(x * scale) for x in (cs, cn, cr))
        if (any(not -(2**127) <= x < 2**127 for x in (a, b, c))
                or 2 * rows * (abs(a) * bound + abs(b) + abs(c)) >= 2**126
                or projection.cap is not None and not 0 <= int(projection.cap * scale) < 2**127):
            return None
        coefficients.append((a, b, c)); scales.append(scale)
    return coefficients, scales


def compatibility(compilation, node, source):
    """Metadata-only selection, shared by execution and resource prediction."""
    form = source.get('prepared_events')
    if not form:
        return None, 'no_prepared_event_form'
    if source.get('event_kernel', 'projected') != 'projected':
        return None, 'explicit_nonprojected_kernel'
    if source.get('group_literal_value') is not None:
        return None, 'runtime_group_override'
    if source.get('format') != 'native_icp' or source.get('carry_sources'):
        return None, 'interval_input_requires_carry_or_scd2'
    if any(source.get(k) for k in ('pk_bucket_partition', 'physical_hash_bucket', 'row_group_range')):
        return None, 'runtime_key_or_row_partition'
    if (node.children or len(node.sources) != 1 or compilation.layout.universal_key_unit is None
            or compilation.layout.contribution_partition):
        return None, 'requires_one_complete_key_tile'
    if compilation.query.inputs:
        return None, 'join_input_dependency'
    if (form.get('format') != EVENT_FORMAT or form.get('schema_version') != 1
            or form.get('source_sha256') != source.get('sha256')
            or form.get('interval_rows') != source.get('rows_before_admission')
            or form.get('epoch') != source.get('epoch')
            or form.get('time_scale') != 1_000_000
            or form.get('components') != list(COMPONENTS)
            or form.get('delta_columns') != dict(zip(COMPONENTS, DELTA))
            or form.get('prefix_columns') != dict(zip(COMPONENTS, PREFIX))
            or form.get('admission') != 'valid_intervals_known_group_exact_numeric'
            or not form.get('query_independent')):
        return None, 'incompatible_prepared_event_certificate'
    dimensions = form.get('dimensions', [])
    from .native_objects import resolve_dataset_spec
    if (form.get('source_binding') != {k: source.get(k) for k in ('pk_columns', 'group_column', 'value_column')}
            or 'Ceased' in form.get('source_columns', [])
            or resolve_dataset_spec(source['dataset']).sentinel_columns
            or any(source.get('extra_columns', {}).get(d, d) != d for d in dimensions if d != 'group')):
        return None, 'prepared_event_admission_or_binding'
    if (not dimensions or form.get('sorted_by') != [*dimensions, '_event_t']
            or any(form.get('dimension_types', {}).get(d) != 'string' for d in dimensions)
            or type(form.get('value_scale')) is not int or form['value_scale'] < 1
            or type(form.get('decoded_bytes')) is not int or form['decoded_bytes'] < 0):
        return None, 'incompatible_prepared_event_schema'
    from .native import to_utc
    if not to_utc(form['start']) <= to_utc(source['start']) < to_utc(source['end']) <= to_utc(form['end']):
        return None, 'prepared_event_coverage'
    predicates = []
    for index, action in enumerate(node.actions):
        if action.rule == 'READ':
            continue
        op = compilation.query.ops[action.at]
        if action.rule == 'POINTWISE' and op.kind == 'select':
            if not _predicate_supported(op.expression, set(dimensions)):
                return None, 'predicate_needs_unretained_or_numeric_field'
            predicates.append(op.expression)
            continue
        if action.rule != 'LIFT' or op.kind != 'at' or op.by != 'all':
            return None, 'prefix_needs_gate_join_fold_or_identity'
        summary = action.summary
        if (summary not in compilation.analysis.summaries[action.at] or summary.functional
                or summary.observation is None):
            return None, 'nonadditive_or_functional_summary'
        coefficients = projection_coefficients(summary.observation.projection, form)
        if coefficients is None:
            return None, 'unsupported_or_oversized_projection'
        return {'action_index': index, 'summary': summary, 'predicates': predicates,
                'coefficients': coefficients}, None
    return None, 'no_snapshot_lift_at_leaf'


def read_form(compilation, node, source):
    selected, reason = compatibility(compilation, node, source)
    return (source['prepared_events'] if selected else source), reason


def query_compatible(compilation, source):
    """Preview a leading lift using the existing event certificate check.

    The executing leaf still checks its actual actions, ownership and
    projection with ``compatibility``. No plan is selected or changed here.
    """
    from types import SimpleNamespace
    from .planner import Action

    prefix = []
    for at, op in enumerate(compilation.query.ops):
        if op.kind == 'select':
            prefix.append(Action('POINTWISE', at))
            continue
        if op.kind != 'at' or op.by != 'all':
            return False
        for summary in compilation.analysis.summaries[at]:
            preview = SimpleNamespace(children=(), sources=('form',),
                                      actions=(*prefix, Action('LIFT', at, summary)))
            if compatibility(compilation, preview, source)[0] is not None:
                return True
        return False
    return False


def source_profile(compilation, node, source, original):
    """Replace physical input statistics, retaining the caller's coefficients."""
    selected, _ = compatibility(compilation, node, source)
    if not selected:
        return original
    form = source['prepared_events']; rows = form['rows']
    return {**original, 'records': rows, 'scan_records': rows, 'source_bytes': form['bytes'],
            'resident_rows': rows, 'resident_input_bytes': form['bytes'] + form['decoded_bytes'],
            'endpoints': form['endpoint_count'] + 2, 'layout_form': EVENT_FORMAT,
            'interval_rows_represented': form['interval_rows']}


def project_base_events(frame, selection, compilation, node, source, trace):
    """Apply the query's basis to prepared coordinates, then reuse the sweep."""
    import polars as pl
    from .native import to_utc
    from .native_objects import _microseconds
    from .native_predicate import predicate
    from .projected_events import sweep_events, projected_active_frame
    form = source['prepared_events']; dimensions = form['dimensions']
    began = perf_counter()
    for expression in selection['predicates']:
        frame = frame.filter(predicate(expression, frame, source).fill_null(False))
    epoch = to_utc(form['epoch'])
    a, b = (_microseconds(to_utc(source[k]) - epoch) for k in ('start', 'end'))
    # Prefix coordinates are query independent. Restrict their categorical
    # slices first, then take each slice's last state before the window.
    carry = (frame.filter(pl.col('_event_t') < a).group_by(dimensions, maintain_order=True)
             .agg(*(pl.col(k).last() for k in PREFIX)))
    entered = frame.filter((pl.col('_event_t') >= a) & (pl.col('_event_t') < b)).select(
        pl.col('_event_t').alias('_t'), *(pl.col(k).cast(pl.Int128) for k in DELTA))
    carry = carry.select(pl.lit(a, dtype=pl.Int64).alias('_t'),
                         *(pl.col(p).cast(pl.Int128).alias(d) for p, d in zip(PREFIX, DELTA)))
    zero = pl.DataFrame({'_t': [a, b], **{d: [0, 0] for d in DELTA}},
                        schema={'_t': pl.Int64, **{d: pl.Int128 for d in DELTA}})
    base = pl.concat([entered, carry, zero]).group_by('_t').agg(pl.all().sum()).sort('_t')
    coefficients, scales = selection['coefficients']
    working = {f'b{i}': sum((pl.col(d) * pl.lit(c, dtype=pl.Int128) for d, c in zip(DELTA, row)),
                             pl.lit(0, dtype=pl.Int128)) for i, row in enumerate(coefficients)}
    projection = selection['summary'].observation.projection
    working['_rows'] = pl.col('_dr')
    if 'n' in projection.supports:
        working['_n'] = pl.col('_dn')
    events = base.select(pl.lit('*').alias('_g'), '_t', *(e.alias(k) for k, e in working.items()))
    spans = tuple((compilation.layout.cuts[t], compilation.layout.cuts[t+1])
                  for t in sorted({t for _, t in node.cells}))
    trace.update(source_rows=form['interval_rows'], source_event_rows=form['rows'],
                 endpoint_rows=events.height, event_projection_sort_seconds=perf_counter()-began,
                 layout_event_projection=True, accumulator_columns=list(working),
                 arithmetic_dtype='Int128', accumulator_dtypes={k: str(events.schema[k]) for k in working})
    active = sweep_events(events, projection, scales, list(working), form['time_scale'], spans, 'all', trace, records=False)
    active, bounds = projected_active_frame(active, projection, scales)
    return active, bounds, scales


def try_execute(compilation, node, source, *, s3_client=None, columnar_ready=False):
    selection, reason = compatibility(compilation, node, source)
    if selection is None:
        return None
    import polars as pl
    from .fast import Unavailable, try_leaf
    from .codec import decode_records
    from .kernels import Message, execute_node, query_id
    from .planner import Interface, contextual_infer, missing_axes, summary_axes
    from .partial_columnar import decode_observer
    from .projected_events import state_table
    from .ready_merge import ColumnarReady
    began = perf_counter(); form = source['prepared_events']
    with TemporaryDirectory(prefix='vivace-layout-events-') as temporary:
        path = Path(form['local_path'])
        digest = sha256(); size = 0
        if s3_client is not None:
            bucket, key = form['s3_uri'].removeprefix('s3://').split('/', 1)
            body = s3_client.get_object(Bucket=bucket, Key=key)['Body']
            path = Path(temporary) / 'events.parquet'
            try:
                with path.open('wb') as stream:
                    for chunk in body.iter_chunks(chunk_size=1024*1024):
                        stream.write(chunk); digest.update(chunk); size += len(chunk)
            finally:
                body.close()
        else:
            with path.open('rb') as stream:
                while chunk := stream.read(1024*1024):
                    digest.update(chunk); size += len(chunk)
        if size != form['bytes'] or digest.hexdigest() != form['sha256']:
            raise NotAdmitted('NATIVE_DIGEST', 'Prepared event object differs from its layout certificate')
        table = pl.read_parquet(path)
    columns = ['_event_t', *DELTA, *PREFIX]
    if (table.height != form['rows'] or any(table.schema.get(k) != pl.Int64 for k in columns)
            or any(table.schema.get(d) != pl.String for d in form['dimensions'])):
        raise NotAdmitted('LAYOUT_FORM_SCHEMA', 'Prepared event physical schema differs')
    read_seconds = perf_counter() - began
    trace = {}; active, bounds, scales = project_base_events(table, selection, compilation, node, source, trace)
    summary = selection['summary']; remaining = node.actions[selection['action_index']+1:]
    def reference(state, description):
        return execute_node(compilation, replace(node, actions=remaining),
                            initial=(Interface(summary.end, summary), decode_records(state, description)))
    if remaining and remaining[0].rule == 'FINALIZE' and remaining[0].summary == summary:
        needs = contextual_infer(compilation.query, compilation.layout)[1]
        if missing_axes(node.cells, summary_axes(summary, needs), compilation.layout):
            raise NotAdmitted('INCOMPLETE_SCOPE', 'Prepared events do not complete this ownership')
        try:
            ready, header = decode_observer(compilation, summary, active, scales, form['time_scale'], bounds,
                                             active_sorted_by=('_g', '_t'))
        except Unavailable:
            ready = None
        if ready is not None:
            after = replace(node, actions=remaining[1:])
            if not after.actions:
                result = (ColumnarReady(ready, header['records']) if columnar_ready else
                          Message(node.node, node.cells, query_id(compilation.query), compilation.layout.snapshot,
                                  node.interface, decode_records(ready, header['records'])))
            else:
                result = try_leaf(compilation, after, ready, header, columnar_ready=columnar_ready,
                                  initial_prefix=summary.end, trace=trace) if ready.height else None
                if result is None:
                    result = execute_node(compilation, after,
                                          initial=(Interface(summary.end), decode_records(ready, header['records'])))
        else:
            state, desc = state_table(active, scales, len(summary.observation.projection.fields), form['time_scale'], 'all')
            result = reference(state, desc)
    else:
        state, desc = state_table(active, scales, len(summary.observation.projection.fields), form['time_scale'], 'all')
        result = ColumnarReady(state, desc) if columnar_ready and not remaining else reference(state, desc)
    return result, {'native_layout_form': EVENT_FORMAT,
        **({'native_selected_form': source['selected_form'],
            'native_form_selection_score': source['form_selection_score']}
           if source.get('selected_form') else {}),
        'native_rows': form['rows'],
        'native_prepared_event_rows': form['rows'], 'native_interval_rows_represented': form['interval_rows'],
        'native_source_bytes': form['bytes'], 'native_source_gets': int(s3_client is not None),
        'source_object_count': 1, 'native_read_seconds': read_seconds,
        'native_binding_seconds': 0.0, 'native_kernel_seconds': perf_counter() - began - read_seconds,
        'native_frame_bytes': table.estimated_size(), 'native_read_mode': 'verified_prepared_events',
        'native_kernel_trace': trace}
