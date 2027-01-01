"""Opt-in bounded sort-merge filtering join for original integer timelines.

The filtering contract consumes RHS values before the first aggregate. Sort
runs, hot keys and pair enumeration all have explicit row limits. Reduced
event state retains its own budget; it is never replaced by a chunk row count.
"""
from dataclasses import replace
from tempfile import TemporaryDirectory
from time import perf_counter
import json

import polars as pl

from .algebra import NotAdmitted
from .key_exchange_sort import Runs, sort_key, merge_join


def memory_contract(memory_mb, options, operator_kinds,*,sorted_runs=0,footer_bytes=0):
    from .structural_memory import chunk_memory_contract, KERNEL_BYTES
    kinds = [k for k in operator_kinds if k != 'aligned_join']
    memory = chunk_memory_contract(memory_mb, kinds, max_chunk_rows=options['chunk_rows'])
    # f decode buffers, f selected prefixes, merged prefixes, pair indices,
    # two join inputs and their output. Byte coefficients remain the frozen
    # empirical structural_memory constants, with a fixed 128-byte payload.
    fan_in=max(options['merge_fan_in'],sorted_runs)
    coefficient = memory['input_bytes_per_row'] + (3 * fan_in + 6) * (
        KERNEL_BYTES['merge'] + 128)
    maximum = min(memory['max_chunk_rows'], (memory['input_budget_bytes']-footer_bytes) // coefficient)
    if maximum < 1:
        raise NotAdmitted('KEY_JOIN_MEMORY', 'Tier cannot hold one sorted-merge chunk')
    return {**memory, 'max_chunk_rows': maximum, 'input_bytes_per_row': coefficient,
        'merge_fan_in': fan_in, 'payload_row_bytes': 128,
        **({'sorted_producer_runs':sorted_runs,'retained_footer_bytes':footer_bytes} if sorted_runs else {}),
        'Q1': 'physical decoded batch rows <= C; total decoded rows reported separately',
        'Q2': '(3*fan_in+6)*C merge/pair rows plus aggregate chunk workspace',
        'Q3': 'all retained reduced event state, completion and output; independently capped',
        'basis': 'enforced chunk/state limits; structural_memory empirical workspace constants'}


def write_parts(store, prefix, parts, *, producer, partitions, binding, row_group_rows,
                producer_sort=False,join_field=None):
    """Write Arrow-readable partition segments while preserving wide integers."""
    from .key_exchange_objects import arrow_wire,native_key
    from .native_objects import EXCHANGE_ZSTD_LEVEL, EXCHANGE_ENCODE_PARALLELISM, PACK, EMPTY_SEGMENT
    from .runtime_common import json_bytes
    from .exchange_io import ordered_map
    import pyarrow.parquet as pq
    import io
    filled = [u for u in partitions if parts[u][0].height]
    empty = [u for u in partitions if not parts[u][0].height]
    if empty and any(parts[u][1] != parts[empty[0]][1] or parts[u][0].schema != parts[empty[0]][0].schema
                     for u in empty):
        filled, empty = list(partitions), []
    def write(unit):
        table, shape = parts[unit if unit is not None else empty[0]]
        if producer_sort and table.height:
            table=table.with_columns(native_key(table,shape,join_field).alias('__vivace_join_key')).sort(
                ['__vivace_join_key',shape['fields']['$from']['column'],shape['fields']['key']['column']])
        wire, schema = arrow_wire(table)
        header = dict(kind='runtime_key_exchange_part_v1', producer=producer, partition=unit,
                      binding=binding, records=shape, wire=schema)
        if unit is None:header['partitions']=list(empty)
        if producer_sort:header['sorted_by']=[join_field,'$from']
        data = wire.to_arrow()
        data = data.replace_schema_metadata({b'vivace.key_exchange': json_bytes(header)})
        output = io.BytesIO()
        pq.write_table(data, output, compression='zstd', compression_level=EXCHANGE_ZSTD_LEVEL,
                       row_group_size=row_group_rows)
        return unit, output.getvalue(), table.height
    written = list(ordered_map(write, filled + ([None] if empty else []), EXCHANGE_ENCODE_PARALLELISM))
    _, segments = store.put_pack(f'{prefix}/{PACK}', [
        (EMPTY_SEGMENT if unit is None else unit, body) for unit, body, _ in written])
    refs = {unit: {**segments[unit], 'rows': rows} for unit, _, rows in written if unit is not None}
    for unit in empty:
        refs[unit] = {**segments[EMPTY_SEGMENT], 'rows': 0}
    return dict(parts={u: refs[u] for u in partitions}, objects_put=1, empty_partitions=len(empty))


def _left_batches(graph, prior, store, contract, unit, rows, metrics, *, publications, part_references,
                   producers=None,scratch_budget=None):
    from .key_exchange_objects import iter_partition_tables, restore_wire
    from .key_exchange import validate_range_table
    from .runtime_options import reroute_payload
    reroute = reroute_payload(graph)
    producers = producers if producers is not None else graph['certificate']['coverage']['producers']
    if graph['derivation']['exchange_options']['storage'] == 'producer_row_groups':
        yield from iter_partition_tables(store, publications,
            partition=unit, producers=producers, contract=contract, binding=graph['binding'],
            batch_rows=rows, metrics=metrics,scratch_budget=scratch_budget,reroute=reroute)
        return
    import pyarrow.parquet as pq
    seen = set()
    selected = []
    expected = {'key/'+u for u in contract.ownership.units}
    for producer in producers:
        # Every producer commit covers every partition; this task reads its own.
        outputs = prior[producer]['outputs']
        if (not prior[producer].get('coverage_checked') and set(outputs) != expected) or 'key/'+unit not in outputs:
            raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Producer must commit every partition')
        output = outputs['key/'+unit]
        if output.get('task_id') != producer or output.get('format') != 'runtime_key_range_part_v1':
            raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Duplicate or foreign partition object')
        if output['rows']:
            if output.get('uri') in seen:
                raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Duplicate or foreign partition object')
            seen.add(output['uri'])
            selected.append(producer)
    metrics['key_exchange_empty_entries_skipped'] = metrics.get('key_exchange_empty_entries_skipped', 0) + (
        len(producers) - len(selected) - (0 if selected else 1))
    # An all-empty partition still reads one object for its zero-row schema.
    for producer in selected or list(producers)[:1]:
        output = prior[producer]['outputs']['key/'+unit]
        reference = part_references[producer]
        from contextlib import nullcontext
        with (scratch_budget.reserve(reference['bytes']+4096) if scratch_budget else nullcontext()), store.open_payload(reference) as handle:
            parquet = pq.ParquetFile(handle)
            try:
                header = json.loads(parquet.metadata.metadata[b'vivace.key_exchange'])
            except (TypeError, KeyError, ValueError) as error:
                raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Missing partition header') from error
            named = (header.get('partition') == unit if header.get('partition') is not None
                     else unit in (header.get('partitions') or ()))
            if (header.get('kind') != 'runtime_key_exchange_part_v1' or header.get('producer') != producer
                    or not named or header.get('binding') != graph['binding']
                    or header.get('records', {}).get('rows') != output['rows']
                    or parquet.metadata.num_rows != output['rows']):
                raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Partition header differs from its commit')
            total = 0
            found=False
            for batch in parquet.iter_batches(batch_size=rows, use_threads=False):
                found=True
                table = pl.from_arrow(batch)
                if 'wire' in header:
                    table = restore_wire(table, header['wire'])
                shape = {**header['records'], 'rows': table.height}
                if 'sorted_by' in header:shape['sorted_by']=header['sorted_by']
                if reroute:
                    validate_range_table(table, shape, contract, unit)
                total += table.height
                yield table, shape
            if not found and scratch_budget is not None:
                table=pl.from_arrow(parquet.read_row_groups([]))
                if 'wire' in header:table=restore_wire(table,header['wire'])
                yield table,{**header['records'],'rows':0,
                    **({'sorted_by':header['sorted_by']} if 'sorted_by' in header else {})}
            if total != output['rows']:
                raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Incomplete decoded partition')
            metrics['key_exchange_read_bytes'] += reference['bytes']
            metrics['key_exchange_range_gets'] += 1
            metrics['key_exchange_objects_read'] += 1
            metrics['key_exchange_partition_rows'] += total
            metrics['key_exchange_row_groups_read'] += parquet.num_row_groups


def _left_runs(batches, route, time_scale, live, predicate, metrics,*,time_order=False):
    from .key_exchange_objects import native_key
    from .fast import bindings, evaluate
    for table, shape in batches:
        metrics['key_join_max_input_batch_rows'] = max(metrics['key_join_max_input_batch_rows'], table.height)
        metrics['key_join_left_rows'] += table.height
        if not table.height:
            continue
        table = table.filter(evaluate(predicate, bindings(table, shape)).expression.fill_null(False))
        if not table.height:
            continue
        fields = shape['fields']
        columns = [native_key(table, shape, route).alias('_k'), native_key(table, shape, 'key').alias('_id')]
        for logical, target, scale in (('$from', '_from', time_scale), ('$to', '_to', time_scale),
                                       ('value', '_value', 100)):
            if logical == 'value' and logical not in live:
                columns.append(pl.lit(0, dtype=pl.Int128).alias(target)); continue
            desc = fields.get(logical, {})
            if desc.get('kind') == 'null':
                value = pl.lit(None, dtype=pl.Int128)
            elif desc.get('kind') == 'scaled' and scale % int(desc['scale']) == 0:
                factor = scale // int(desc['scale'])
                bound = max(abs(int(table[desc['column']].min() or 0)),
                            abs(int(table[desc['column']].max() or 0)))
                if bound * factor >= 2**127:
                    raise NotAdmitted('ARITHMETIC_BOUND', 'Original cents/time exceeds exact Int128')
                value = pl.col(desc['column']).cast(pl.Int128) * pl.lit(factor, dtype=pl.Int128)
            else:
                raise NotAdmitted('KEY_JOIN_SCHEMA', 'Original integer timestamps and exact cents required')
            columns.append(value.cast(pl.Int64 if logical.startswith('$') else pl.Int128).alias(target))
        frame = table.select(columns).with_columns(sort_key('_k', '_from' if time_order else '_id'))
        if frame.estimated_size() > 128 * frame.height:
            raise NotAdmitted('KEY_JOIN_MEMORY', 'Compact input exceeds its certified payload width')
        yield frame


def _right_runs(source, predicate, store, rows, metrics):
    from .native_range import open_parquet_object
    from .key_ranges import range_descriptor, filter_key_range
    from .native import to_utc
    from .native_objects import _microseconds
    from .fast import bindings, evaluate
    epoch = to_utc(source['epoch'])
    zero = to_utc('1970-01-01T00:00:00+00:00')
    shift = _microseconds(epoch-zero)
    start, end = _microseconds(to_utc(source['start'])-zero), _microseconds(to_utc(source['end'])-zero)
    handle = open_parquet_object(source, {**source, 'hedge': False}, client=getattr(store, 'client', None),
        columns=['custkey', 'acctbal_cents', 'sys_start', 'sys_end'], keys=None,
        start_transfer=False, pipelined_prefetch=False)
    try:
        descriptor = range_descriptor(handle.obj, source)
        for batch in handle.parquet.iter_batches(batch_size=rows, row_groups=handle.kept,
                columns=handle.columns, use_threads=False):
            metrics['key_join_max_input_batch_rows'] = max(metrics['key_join_max_input_batch_rows'], batch.num_rows)
            metrics['key_join_right_decoded_rows'] += batch.num_rows
            frame = filter_key_range(pl.from_arrow(batch), descriptor)
            if not frame.height:
                continue
            if (any(frame[c].dtype != pl.Int64 or frame[c].null_count() for c in ('custkey','sys_start','sys_end'))
                    or (frame['sys_start'] >= frame['sys_end']).any()):
                raise NotAdmitted('KEY_JOIN_HISTORY', 'Native RHS keys and positive endpoints required')
            frame = frame.filter((pl.col('sys_start') < end) & (pl.col('sys_end') > start))
            metrics['key_exchange_right_rows'] += frame.height
            env = bindings(frame, dict(fields={'value':dict(kind='scaled',column='acctbal_cents',scale='100')}))
            frame = frame.filter(evaluate(predicate, env).expression.fill_null(False))
            metrics['key_join_right_selected_rows'] += frame.height
            yield frame.select(pl.col('custkey').alias('_k'),
                (pl.max_horizontal(pl.col('sys_start'),pl.lit(start))-shift).alias('_from'),
                (pl.min_horizontal(pl.col('sys_end'),pl.lit(end))-shift).alias('_to')).with_columns(sort_key('_k','_from'))
        metrics['right_source_metrics'] = dict(source_row_groups_read=len(handle.kept),
            source_row_groups_pruned=getattr(handle, 'row_groups_pruned', 0),
            native_source_gets=handle.file.requests if handle.client else 0,
            native_source_bytes=handle.file.bytes_read if handle.client else source['bytes'],
            native_max_batch_rows=rows)
    finally:
        handle.file.close()


def _validate_right(runs, right):
    last = None
    for frame in runs.chunks(right):
        if last is not None and frame['_k'][0] == last[0] and frame['_from'][0] < last[1]:
            raise NotAdmitted('KEY_JOIN_HISTORY', 'Qualified RHS intervals overlap across chunks')
        if ((frame['_k'] == frame['_k'].shift(1)) &
            (frame['_from'] < frame['_to'].shift(1))).fill_null(False).any():
            raise NotAdmitted('KEY_JOIN_HISTORY', 'Qualified RHS intervals overlap within a key')
        last = (frame['_k'][-1], frame['_to'][-1])


def _bound_table(frame, time_scale):
    table = frame.select('_from', '_to', '_value', pl.struct(pl.col('_id').cast(pl.String).alias('key')).alias('_key'))
    fields = {'key':dict(kind='json_struct', column='_key'), 'group':dict(kind='literal', value='all'),
        'value':dict(kind='scaled', column='_value', scale='100'),
        '$from':dict(kind='scaled', column='_from', scale=str(time_scale)),
        '$to':dict(kind='scaled', column='_to', scale=str(time_scale))}
    return table, dict(records=dict(fields=fields, rows=table.height, temporal=True, has_state=False, state_width=0))


def _accumulate(comp, node, batches, filtering, time_scale, memory, metrics, runs):
    from .stream_partials import PartialAccumulator
    from .chunked_leaf import _EventRuns, _KeyFold, _compact_moments, _finish_batch_state
    from .fast import try_leaf
    selected = next(((i,a) for i,a in enumerate(node.actions) if a.rule == 'LIFT'
                     and a.at >= filtering['prefix']), None)
    if selected is None:
        raise NotAdmitted('KEY_JOIN_QUERY', 'Chunked join needs a registered aggregate lift')
    accumulator = PartialAccumulator(comp, node, selected)
    events = _EventRuns(accumulator) if filtering['completion'] == 'time' else None
    key_fold = _KeyFold(comp, node, selected) if events is None else None
    if key_fold:
        # The earlier COMPLETE is this already-completed join. Filtering
        # admission permits no key gate that needs a witness set here.
        key_fold.witnesses = {}
    partial = replace(accumulator.partial_node, actions=tuple(a for a in accumulator.partial_node.actions
        if a.at >= filtering['prefix'] and a.rule != 'READ'))
    if key_fold:
        # Identity affinity certifies one customer per order. Qualified orders
        # are sorted again because replay of a hot RHS can revisit earlier
        # orders. Keep one representative per identity in each bounded batch;
        # the last identity's fold state is carried across batch boundaries.
        def identities():
            for frame in batches:
                yield frame.unique('_id').with_columns(sort_key('_k','_id')).sort('_sort')
        ordered = runs.sort(identities())
        batches = runs.chunks(ordered)
    for frame in batches:
        table, header = _bound_table(frame, time_scale)
        trace = {}
        result = try_leaf(comp, partial, table, header, initial_prefix=filtering['prefix'],
            partial_frames=accumulator.frames, trace=trace, columnar_ready=True)
        if result is None or not trace.get('columnar_partial_batch'):
            raise NotAdmitted('KEY_JOIN_KERNEL', 'Exact columnar aggregate state is required: '+str(trace))
        if events:
            events.add()
            size = events.state_bytes()
        else:
            _compact_moments(accumulator)
            key_fold.consume(accumulator, '{"key":"'+str(frame['_id'][-1])+'"}')
            size = key_fold.state_bytes() + sum(f['frame'].estimated_size() for f in accumulator.frames)
        metrics['key_join_peak_state_bytes'] = max(metrics['key_join_peak_state_bytes'], size)
        if size > memory['max_state_bytes']:
            raise NotAdmitted('KEY_JOIN_STATE', 'Reduced state exceeds its separate Q3 budget')
    if events:
        events.finish()
    result = key_fold.finish(accumulator) if key_fold else _finish_batch_state(accumulator)
    metrics['key_join_event_merges'] = events.merges if events else 0
    metrics['key_join_state_rows'] = result.table.height if hasattr(result, 'table') else len(result.records)
    if hasattr(result, 'table') and result.table.estimated_size() > memory['max_state_bytes']:
        raise NotAdmitted('KEY_JOIN_STATE', 'Completed output exceeds its Q3 budget')
    return result


def execute_key(graph, node, comp, contract, prior, store, *, memory_mb, publications, part_references):
    from .broadcast_join import filtering_contract
    from .key_exchange_objects import range_metrics
    from .native_dependencies import ensure_arrow
    began = perf_counter()
    ensure_arrow(getattr(store, 'client', None))
    options = graph['derivation']['exchange_options']
    filtering = filtering_contract(comp.query)
    live = comp.analysis.live[filtering['prefix']]
    if set(live) - {'key', 'group', 'value'}:
        raise NotAdmitted('KEY_JOIN_QUERY', 'Filtering consumer requires unsupported original payload')
    presorted=options.get('producer_sort',False)
    producers=graph['certificate']['coverage']['producers']
    # C gives an exact footer-byte reference; D's small per-partition schema is
    # conservatively reserved at 64 KiB per live producer reader.
    footer_bytes=(sum(p['manifest']['bytes'] for p in publications) if publications is not None
                  else len(producers)*65536) if presorted else 0
    memory = memory_contract(memory_mb, options,
        [comp.query.ops[a.at].kind for a in node.actions if a.rule not in ('READ','FINALIZE')],
        **(dict(sorted_runs=len(producers),footer_bytes=footer_bytes) if presorted else {}))
    rows = memory['max_chunk_rows']
    metrics = {**range_metrics(), **{k:0 for k in ('key_join_max_input_batch_rows',
        'key_join_max_pair_batch_rows', 'key_join_max_merge_rows', 'key_join_candidate_pairs',
        'key_join_output_rows', 'key_join_left_rows', 'key_join_right_decoded_rows',
        'key_join_right_selected_rows', 'key_exchange_right_rows', 'key_join_hot_key_spills',
        'key_join_spill_write_bytes', 'key_join_spill_read_bytes', 'key_join_peak_spill_bytes',
        'key_join_peak_state_bytes')}}
    unit = next(iter({key for key, _ in node.cells}))
    from .reader_knobs import bind_reader
    source = bind_reader(graph['right_sources'][unit], graph.get('reader'))
    if source.get('schema_adapter',{}).get('relation') != 'customer_balance_state':
        raise NotAdmitted('KEY_JOIN_SOURCE', 'Original customer timeline required')
    scale = 1 if source.get('time_unit') == 'microseconds' else 1000000
    with TemporaryDirectory(prefix='vivace-key-join-') as root:
        # 400 MiB fits the default 512 MiB Lambda /tmp with room for source
        # range files; larger spill workloads fail explicitly until provisioned.
        runs = Runs(root, rows, options['merge_fan_in'], metrics, disk_limit_bytes=400*1024**2)
        if presorted:
            from .key_exchange_presorted import left_input
            with left_input(graph,prior,store,contract,unit,rows,metrics,publications=publications,
                part_references=part_references,route=dict(contract.fields)['history'],scale=scale,
                live=live,predicate=filtering['left_predicate'],runs=runs) as left:
                right=runs.sort(_right_runs(source,filtering['right_predicate'],store,rows,metrics))
                _validate_right(runs,right)
                result=_accumulate(comp,node,merge_join(runs,left,right,metrics),filtering,scale,memory,metrics,runs)
        else:
            left = runs.sort(_left_runs(_left_batches(graph, prior, store, contract, unit, rows, metrics,
                publications=publications, part_references=part_references),
                dict(contract.fields)['history'], scale, live, filtering['left_predicate'], metrics))
            right = runs.sort(_right_runs(source, filtering['right_predicate'], store, rows, metrics))
            _validate_right(runs, right)
            result = _accumulate(comp, node, merge_join(runs,left,right,metrics), filtering, scale, memory, metrics, runs)
    metrics.update(key_join_mode='chunked_sort_merge', key_join_memory_contract=memory,
        key_exchange_input_rows=metrics['key_join_left_rows'], native_kernel_seconds=perf_counter()-began,
        native_kernel_trace=dict(actual_kernel='chunked_sort_merge', fallback_reason=None,
            native_join=dict(rows=metrics['key_join_output_rows']),
            post_native_coalescing_rows=metrics['key_join_state_rows']), native_join_columnar=True)
    return result, metrics
