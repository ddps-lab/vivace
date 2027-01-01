"""Read previous tile objects for R10; retain only their boundary rows.

The physical read charge includes the complete projected object scan. The
logical boundary state is the changed key's F projection, separately counted.
No previous values are stored in the dataset or carried in ready messages.
"""
from dataclasses import replace

from .algebra import NotAdmitted
from .transitions import local_transition, previous_cells


def boundary_names(compilation, node):
    if node.children or not local_transition(node):
        return ()
    wanted = previous_cells(compilation.layout, node.cells)
    return tuple(t.name for t in compilation.layout.tiles if t.cells & wanted and t.name not in node.sources)


def task_boundary(compilation, node, sources):
    if not local_transition(node) or node.children:
        return {}
    names = boundary_names(compilation, node)
    missing = set(names) - sources.keys()
    if missing:
        raise NotAdmitted('TRANSITION_BOUNDARY', 'Missing previous tile objects: ' + str(sorted(missing)))
    return {'transition_sources': {n: sources[n] for n in names}}


def check_boundary(compilation, node, sources):
    if set(sources) != set(boundary_names(compilation, node)):
        raise NotAdmitted('TRANSITION_BOUNDARY', 'Previous tile set differs from certified ownership')


def retain_left(table, header, boundaries):
    """Filter a projected previous-tile scan down to rows ending at T0."""
    import polars as pl
    from .fast import bindings
    if not table.height:
        return table
    env = bindings(table, header['records'])
    end = env['$to']
    times = [t * end.scale for t in boundaries]
    integers = [t.numerator for t in times if t.denominator == 1]
    return table.filter(end.expression.is_in(integers))


def changed_left(compilation, node, table, header, main_rows):
    """Retain one raw predecessor only when its transformed F value changes.

    Predicates and derived fields are evaluated on both sides. They are
    replayed by the actual operator pipeline after this reader projection.
    """
    import polars as pl
    from .fast import bindings, evaluate, Unavailable
    from .algebra import infer
    action = local_transition(node)
    if table.height == main_rows or not action:
        return table, 0
    op = compilation.query.ops[action.at]
    if any(p.kind not in ('select', 'map', 'extend', 'project') for p in compilation.query.ops[:action.at]):
        raise NotAdmitted('TRANSITION_BOUNDARY', 'Reader cannot reconstruct a nonpointwise prefix')
    try:
        env = bindings(table, header['records'], infer(compilation.query)[0][0].types)
        frame = table.with_row_index('_transition_row')
        for before in compilation.query.ops[:action.at]:
            if before.kind == 'select':
                frame = frame.filter(evaluate(before.expression, env).expression.fill_null(False))
            elif before.kind == 'map':
                env['value'] = evaluate(before.expression, env)
            elif before.kind == 'extend':
                env.update({n: evaluate(e, env) for n, e in before.assignments})
        names = ['key', '$from', '$to', *op.fields]
        cols = {n: f'_cb{i}' for i, n in enumerate(names)}
        projected = frame.select(pl.col('_transition_row'),
            *[env[n].expression.alias(cols[n]) for n in names]).sort([cols['key'], cols['$from'], cols['$to']])
        key = cols['key']
        # Sorted by key: the next row of the same key is the next row whenever
        # the key repeats (equals shift(-1).over(key) without per-key groups).
        same = pl.col(key).eq_missing(pl.col(key).shift(-1))
        def following(column):
            return pl.when(same).then(pl.col(column).shift(-1))
        changed = pl.any_horizontal([~pl.col(cols[f]).eq_missing(following(cols[f])) for f in op.fields])
        keep = projected.filter((pl.col('_transition_row') >= main_rows)
            & (following('_transition_row') < main_rows)
            & (pl.col(cols['$to']) == following(cols['$from'])) & changed)['_transition_row']
        return table.with_row_index('_transition_row').filter(
            (pl.col('_transition_row') < main_rows) | pl.col('_transition_row').is_in(keep.implode())).drop('_transition_row'), len(keep)
    except Unavailable:
        from .codec import decode_records, encode_records
        records = decode_records(table, header['records'])
        retained = changed_left_records(compilation, node, records[:main_rows], records[main_rows:])
        encoded, desc = encode_records(retained)
        header['records'] = desc
        return encoded, len(retained) - main_rows


def changed_left_records(compilation, node, main, previous):
    if not previous:
        return list(main)
    from .kernels import apply_pointwise
    action = local_transition(node)
    op = compilation.query.ops[action.at]
    inputs = [*main, *previous]
    transformed = []
    for i, record in enumerate(inputs):
        rows = [record]
        for before in compilation.query.ops[:action.at]:
            rows = apply_pointwise(before, rows)
        transformed.extend((i, r) for r in rows)
    ends = {(r.data['key'], r.end): (i, r) for i, r in transformed if i >= len(main)}
    keep = set()
    for i, r in transformed:
        old = ends.get((r.data['key'], r.start))
        if i < len(main) and old and any(old[1].data[f] != r.data[f] for f in op.fields):
            keep.add(old[0])
    return [*main, *(inputs[i] for i in sorted(keep))]


def native_leaf(compilation, node, sources, boundary_sources, *, s3_client=None, columnar_ready=False):
    from .native_objects import read_source, validate_source_task
    from .input_forms import select_source_form
    from .read_bundle import combine
    from .codec import decode_records
    from .fast import try_leaf
    from .kernels import execute_node
    from .planner import Interface
    check_boundary(compilation, node, boundary_sources)
    tiles = {t.name: t for t in compilation.layout.tiles}
    previous = previous_cells(compilation.layout, node.cells)
    tables, headers, parts = [], [], []
    extra_rows = 0
    main_rows = 0
    for name, original in [*sources.items(), *boundary_sources.items()]:
        tile = tiles[name]
        one = replace(node, cells=tile.cells, sources=(name,), actions=())
        source = select_source_form(compilation, original, node=one)
        validate_source_task(compilation, one, source)
        table, header, measured = read_source(source, s3_client=s3_client,
            required_fields=compilation.analysis.live[0])
        is_left = name in boundary_sources
        if is_left:
            ends = {compilation.layout.cuts[t + 1] for k, t in tile.cells & previous}
            table = retain_left(table, header, ends)
            extra_rows += table.height
        else:
            main_rows += table.height
        tables.append(table)
        headers.append(header)
        parts.append({**measured, 'transition_previous_scan': is_left})
    from time import perf_counter
    kernel_at = perf_counter()
    combined = combine(compilation, tables, headers)
    trace = {}
    join_inputs = None
    if compilation.query.inputs:
        from .native_join import union_binding
        join_inputs = union_binding(compilation, sources, s3_client=s3_client)
    if combined is not None:
        table, header = combined
        table, retained_left = changed_left(compilation, node, table, header, main_rows)
        header['transition_boundary'] = True
        result = try_leaf(compilation, node, table, header, columnar_ready=columnar_ready, trace=trace,
                          join_inputs=join_inputs)
    else:
        result = None
        retained_left = 0
    if result is None:
        if combined is not None:
            records = decode_records(table, header['records'])
        else:
            records = [r for t, h in zip(tables, headers) for r in decode_records(t, h['records'])]
            records = changed_left_records(compilation, node, records[:main_rows], records[main_rows:])
            retained_left = len(records) - main_rows
        from .fast import _resolver
        result = execute_node(compilation, node, initial=(Interface(0), records), transition_boundary=True,
                              inputs=_resolver(join_inputs))
    kernel_seconds = perf_counter() - kernel_at
    additive = ('native_rows', 'native_source_bytes', 'native_source_gets', 'source_object_count',
                'source_transfer_and_digest_seconds', 'native_read_seconds', 'native_binding_seconds',
                'native_pointwise_seconds')
    metrics = {k: sum(p.get(k, 0) for p in parts) for k in additive}
    metrics['native_kernel_seconds'] = kernel_seconds
    metrics.update(native_bundle_sources=len(sources), native_parts=parts,
        native_max_source_rows=max((p.get('native_rows', 0) for p in parts), default=0),
        native_frame_bytes=sum(p.get('native_frame_bytes', 0) for p in parts), native_kernel_trace=trace,
        transition_previous_scan_rows=sum(p['native_rows'] for p in parts if p['transition_previous_scan']),
        transition_previous_read_bytes=sum(p['native_source_bytes'] for p in parts if p['transition_previous_scan']),
        transition_left_candidate_rows=extra_rows, transition_left_limit_rows=retained_left)
    if join_inputs is not None:
        metrics['native_join_inputs'] = join_inputs.metrics
    from .width_contracts import merge_metrics as merge_width_metrics
    width_record = merge_width_metrics([p.get('source_width_contract') for p in parts])
    if width_record:
        metrics['source_width_contract'] = width_record
    return result, metrics
