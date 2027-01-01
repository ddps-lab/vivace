"""Kind-scoped durable execution of certified original-file key range exchange."""
from dataclasses import replace
from datetime import datetime, timezone
from time import perf_counter, process_time
import os
import resource
import uuid

from .algebra import HISTORY, NotAdmitted, input_schemas
from .key_exchange import split_ranges, validate_range_table
from .serde import encode, decode, encode_cells

from .key_exchange_graph import KIND, graph_for, certify_graph


def _compilation(graph, role):
    from .analysis import analyze
    from .planner import Compilation
    query = decode(graph['producer_query' if role == 'producer' else 'query'])
    spec = decode(graph[{'producer':'producer_layout', 'key':'key_layout'}.get(role, 'layout')])
    return Compilation(query, spec, [], [], analyze(query, enabled=graph['observation_aware'],
                                                   observer_mode=graph['observer_mode']))


def _commits(graph, names, jobs, carried=None):
    """Retrieve successful child commits from the closing worker or from the job store."""
    from .async_backend import counter_stripes_for
    from .task_inputs import committed
    result = committed(names, carried)
    if result is not None:
        return result
    result = {}
    for stage in {graph['node_stage'][n] for n in names}:
        wanted = [n for n in names if graph['node_stage'][n]==stage]
        if counter_stripes_for(graph,stage)==1:
            ledger = jobs.get_stage_ledger(job_id=graph['job_id'], stage_id=stage)
            result.update({name:ledger[name] for name in wanted if name in ledger})
        else:
            result.update({c['task_id']:c for c in jobs.get_task_commits(
                job_id=graph['job_id'],stage_id=stage,task_ids=wanted)})
    if set(result) != set(names) or any(c['status'] != 'ok' for c in result.values()):
        raise NotAdmitted('COMPLETION_SET', 'All certified contributors must have successful commits')
    return result


def _publish_message(store, name, comp, node, result, inline_max_bytes=0):
    from .kernels import query_id
    from .ready_merge import ColumnarReady
    if isinstance(result, ColumnarReady):
        return store.write_columnar_message(name, result.table, result.description,
            dict(owner=node.node, cells=encode_cells(node.cells), query_id=query_id(comp.query),
                 snapshot=comp.layout.snapshot, interface=encode(node.interface)),
            inline_max_bytes=inline_max_bytes)
    return store.write_message(name, result, inline_max_bytes=inline_max_bytes)


def _row_group_publications(graph, prior, store):
    from .async_backend import object_reference, uri
    from .key_exchange_objects import OBJECT_FORMAT, MANIFEST_FORMAT, checked_publications
    producers = graph['certificate']['coverage']['producers']
    result = []
    for name in producers:
        outputs = prior[name]['outputs']
        if set(outputs) != {'range_object', 'range_manifest'}:
            raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'One object and its footer reference are required')
        obj, footer = outputs['range_object'], outputs['range_manifest']
        if (obj.get('format') != OBJECT_FORMAT or footer.get('format') != MANIFEST_FORMAT
                or obj.get('task_id') != name or footer.get('task_id') != name):
            raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Foreign producer or range encoding')
        reference = {**object_reference(store, obj), 'rows': obj['rows']}
        prefix = uri(store, reference['key']) + '#bytes='
        try:
            if not footer['uri'].startswith(prefix):
                raise ValueError('foreign object')
            bounds = [int(v) for v in footer['uri'][len(prefix):].split('-')]
        except (KeyError, ValueError) as error:
            raise NotAdmitted('KEY_EXCHANGE_OFFSET', 'Invalid footer byte-range reference') from error
        result.append(dict(producer=name, object=reference, manifest=dict(key=reference['key'],
            rows=footer['rows'], bytes=footer['bytes'], sha256=footer['schema_hash'], byte_range=bounds)))
    return checked_publications(result, producers)


def execute_task(graph, node, store, jobs, *, output_name, carried=None):
    """Run source/join kernels and the existing reducer worker under one proof.

    `carried` is the message's carried_inputs (task_inputs.carry); without it
    the task reads the commits it needs from the job store.
    """
    if graph.get('kind') == 'runtime_broadcast_exchange_v1':
        from .broadcast_exec import execute_task as broadcast_task
        return broadcast_task(graph,node,store,jobs,output_name=output_name)
    from .async_backend import object_reference
    from .codec import encode_records
    from .native_objects import execute_source, read_source, write_key_exchange_parts, read_key_exchange_parts
    from .native_join import execute_join_tables, unify_tables
    from .ready_merge import ColumnarReady
    role = graph['roles'][node.node]
    comp = _compilation(graph, role)
    contract = decode(graph['layout']).co_partition
    units, binding = contract.ownership.units, graph['binding']
    options = graph['derivation'].get('exchange_options', {})
    compact = graph['certificate'].get('compact_join')
    if role == 'producer':
        from .reader_knobs import bind_reader
        source = bind_reader(graph['sources'][node.sources[0]], graph.get('reader'))
        if compact:
            from .compact_join import read_intervals
            from .native_objects import validate_source_task
            validate_source_task(comp, node, source)
            table, header, metrics = read_intervals(source, compact, left=True, s3_client=getattr(store,'client',None))
            result = ColumnarReady(table, header['records'])
        else:
            result, metrics = execute_source(comp, node, source,
                s3_client=getattr(store, 'client', None), columnar_ready=True)
        prepared_at = perf_counter()
        table, description = ((result.table, result.description) if isinstance(result, ColumnarReady)
                              else encode_records(result.records))
        if options and table.height:
            from .fast import bindings, evaluate
            table = table.filter(evaluate(comp.query.ops[0].expression,
                bindings(table, description)).expression.fill_null(False))
            description = {**description, 'rows': table.height}
        phases = dict(key_exchange_prepare_seconds=perf_counter() - prepared_at)
        if options.get('storage') == 'producer_row_groups':
            from .key_exchange_objects import write_producer_object
            written_at = perf_counter()
            refs, manifest = write_producer_object(store, output_name, table, description,
                producer=node.node, contract=contract, binding=binding,
                row_group_rows=options['row_group_rows'],producer_sort=options.get('producer_sort',False))
            phases['key_exchange_write_seconds'] = perf_counter() - written_at
            return {'range_object': refs['object'], 'range_manifest': refs['manifest']}, {
                **metrics, **phases, 'key_exchange_objects_written': 1,
                'key_exchange_output_rows': table.height,
                'key_exchange_partition_rows': {u: p['rows'] for u, p in manifest['ranges'].items()},
                'key_exchange_write_bytes': refs['object']['bytes'],
                'key_exchange_manifest_bytes': refs['manifest']['bytes'],
                'key_exchange_output_row_groups': len(manifest['row_groups']),
                'key_exchange_output_spans': len(manifest['spans']),
                'kernel': metrics.get('native_kernel_trace', {}).get('actual_kernel', 'native_source')}
        split_at = perf_counter()
        parts = split_ranges(table, description, contract)
        phases['key_exchange_split_seconds'] = perf_counter() - split_at
        written_at = perf_counter()
        if options.get('join') == 'chunked_sort_merge':
            from .native_dependencies import ensure_arrow
            from .key_exchange_chunked import write_parts
            ensure_arrow(getattr(store, 'client', None))
            manifest = write_parts(store, output_name, parts, producer=node.node,
                partitions=units, binding=binding, row_group_rows=options['chunk_rows'],
                join_field=dict(contract.fields)['history'],producer_sort=options.get('producer_sort',False))
            phases.update(key_exchange_objects_put=manifest['objects_put'],
                          key_exchange_empty_partitions=manifest['empty_partitions'])
        else:
            manifest = write_key_exchange_parts(store, output_name, parts,
                producer=node.node, partitions=units, binding=binding, metrics=phases)
        phases['key_exchange_write_seconds'] = perf_counter() - written_at
        return {'key/'+u: ref for u, ref in manifest['parts'].items()}, {
            **metrics, **phases, 'key_exchange_objects_written': phases.get('key_exchange_objects_put', len(units)),
            'key_exchange_output_rows': table.height,
            'key_exchange_partition_rows': {u: p['rows'] for u, p in manifest['parts'].items()},
            # Each distinct payload once: pack segments share their object key.
            'key_exchange_write_bytes': sum({(p['key'], tuple(p.get('segment') or ())): p['bytes']
                                             for p in manifest['parts'].values()}.values()),
            'kernel': metrics.get('native_kernel_trace', {}).get('actual_kernel', 'native_source')}
    if role == 'key':
        from .runtime_options import reroute_payload
        unit = next(iter({key for key, _ in node.cells}))
        producers = graph['certificate']['coverage']['producers']
        read_at = perf_counter()
        prior = _commits(graph, producers, jobs, carried)
        # The task record states which payload check ran (receipts and smokes read it).
        phases = dict(prior_commit_read_seconds=perf_counter() - read_at,
                      prior_commit_source='message' if carried else 'store',
                      payload_validation_mode='rederive' if reroute_payload(graph) else 'identity')
        if options.get('join') == 'chunked_sort_merge':
            from .async_backend import task_memory_mb
            from .key_exchange_chunked import execute_key
            one = options.get('storage') == 'producer_row_groups'
            publications = _row_group_publications(graph, prior, store) if one else None
            references = ({name: object_reference(store, prior[name]['outputs']['key/'+unit])
                for name in producers if 'key/'+unit in prior[name]['outputs']} if not one else None)
            result, metrics = execute_key(graph, node, comp, contract, prior, store,
                memory_mb=task_memory_mb(graph, node.node), publications=publications,
                part_references=references)
            measured = metrics
            right_metrics = metrics.get('right_source_metrics', {})
            right_rows = metrics.get('key_exchange_right_rows', 0)
            return _finish_key(graph, node, store, output_name, comp, result, {**metrics, **phases}, measured,
                               right_metrics, right_rows, unit)
        # The right range is read while the left exchange objects download.
        from concurrent.futures import ThreadPoolExecutor
        right_pool = ThreadPoolExecutor(max_workers=1)
        right_at = perf_counter()
        from .reader_knobs import bind_reader
        source = bind_reader(graph['right_sources'][unit], graph.get('reader'))
        if compact:
            from .compact_join import read_intervals
            right_read = right_pool.submit(read_intervals, source, compact, left=False, s3_client=getattr(store,'client',None))
        else:
            right_read = right_pool.submit(read_source, source, s3_client=getattr(store,'client',None))
        try:
            manifest_at = perf_counter()
            entries = {}
            expected_outputs = {'key/'+u for u in units}
            for name in (() if options.get('storage') == 'producer_row_groups' else producers):
                # Every producer commit covers every partition (checked here, or by
                # the closer that carried this task's entries); this task reads its own.
                outputs = prior[name]['outputs']
                if not prior[name].get('coverage_checked') and set(outputs) != expected_outputs:
                    raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Producer commit omits a partition')
                if 'key/'+unit not in outputs:
                    raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Producer commit omits a partition')
                output = outputs['key/'+unit]
                if output.get('format') != 'runtime_key_range_part_v1' or output.get('task_id') != name:
                    raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Commit contains a foreign exchange object')
                entries[name] = {**object_reference(store, output), 'rows': output['rows']}
            phases['key_exchange_manifest_seconds'] = perf_counter() - manifest_at
            reroute = reroute_payload(graph)
            read_at = perf_counter()
            if options.get('storage') == 'producer_row_groups':
                from .key_exchange_objects import read_partition_tables
                pairs, metrics = read_partition_tables(store, _row_group_publications(graph, prior, store),
                    partition=unit, producers=producers, contract=contract, binding=binding, reroute=reroute)
            else:
                from .native_objects import read_partition_entries
                pairs, metrics = read_partition_entries(store, entries, partition=unit, binding=binding)
            phases['key_exchange_read_seconds'] = perf_counter() - read_at
            validated_at = perf_counter()
            for table, description in (pairs if reroute else ()):
                validate_range_table(table, description, contract, unit)
            if compact:
                from .compact_join import concatenate
                table = concatenate(pairs, compact)
            else:
                table, description = unify_tables(pairs, input_schemas(comp.query)[HISTORY].types)
            phases['key_exchange_validate_seconds'] = perf_counter() - validated_at
            waited_at = perf_counter()
            right, header, right_metrics = right_read.result()
            phases.update(right_read_wait_seconds=perf_counter() - waited_at,
                          right_read_wall_seconds=perf_counter() - right_at)
        finally:
            right_pool.shutdown(wait=True)
        name = comp.query.inputs[0].name
        validated_at = perf_counter()
        validate_range_table(right, header['records'], contract, unit, name)
        phases['right_validate_seconds'] = perf_counter() - validated_at
        if compact:
            from .compact_join import finish
            result, measured = finish(comp, node, compact, table, right)
        else:
            result, measured = execute_join_tables(comp, node, table, description,
                {name: (right, header['records'])}, columnar_ready=True)
        return _finish_key(graph, node, store, output_name, comp, result, {**metrics, **phases}, measured,
                           right_metrics, right.height, unit)
    return execute_reducer(graph,node,store,jobs,output_name=output_name,carried=carried)


def _finish_key(graph, node, store, output_name, comp, result, metrics, measured, right_metrics, right_rows, unit):
    from .codec import write_profile_mark, write_profile_since
    published_at = perf_counter()
    write_mark = write_profile_mark(store)
    if node.node in graph['time_outputs']:
        from .time_exchange_transport import publish
        from .exchange_io import RUNTIME_WRITER_PARALLELISM
        reference, rows = publish(store, output_name, comp, node, result, graph['time_outputs'][node.node],
                                  max_workers=RUNTIME_WRITER_PARALLELISM)
        outputs = {'time/'+alias: ref for alias, ref in reference['exchange_parts'].items()}
        metrics.update(time_exchange_rows=rows, time_exchange_payload_bytes=reference['payload_bytes'],
                       time_exchange_parts=len(outputs))
    else:
        from .async_backend import inline_output_limit
        limit = inline_output_limit(graph, graph['node_stage'][node.node], node.node)
        outputs = {'message': _publish_message(store, output_name, comp, node, result, inline_max_bytes=limit)}
    metrics['output_publish_seconds'] = perf_counter() - published_at
    # The publish's parts (encode summed over slices, object wait, requests).
    output_profile = write_profile_since(store, write_mark)
    if output_profile:
        metrics['output_write_profile'] = output_profile
    return outputs, {**metrics, **measured, 'right_source_metrics': right_metrics,
        'key_exchange_range': unit, 'key_exchange_right_rows': right_rows,
        'kernel': measured['native_kernel_trace'].get('actual_kernel', 'general_exact')}


def execute_reducer(graph,node,store,jobs,*,output_name,carried=None):
    from .task_exec import worker
    from .async_backend import object_reference, inline_output_limit
    # A small result travels in the commit (a striped reducer's, and the root's final result).
    limit = inline_output_limit(graph, graph['node_stage'][node.node], node.node)
    physical = {c.node: graph['routes'].get(c.node, c.node) for c in node.children}
    read_at = perf_counter()
    prior = _commits(graph, list(set(physical.values())), jobs, carried)
    inputs = [object_reference(store, prior[physical[c.node]]['outputs'][
        'time/'+c.node if c.node in graph['routes'] else 'message']) for c in node.children]
    read_seconds = perf_counter() - read_at
    worker_at = perf_counter()
    result = worker('', None, object_store=store, task_document=dict(
        job_id=graph['job_id'], stage_id=graph['node_stage'][node.node], task_id=node.node,
        query_id=graph['query_id'], query=graph['query'], layout=graph['layout'],
        node=encode(replace(node, children=tuple(replace(c, children=(), actions=()) for c in node.children))),
        observation_aware=graph['observation_aware'], observer_mode=graph['observer_mode'],
        inputs=inputs, vectorized=True, output_name=output_name,
        **({'inline_output_max_bytes': limit} if limit else {}),
        **{k:graph[k] for k in ('observer_decode','profile_runtime','payload_validation') if k in graph}))
    return {'message': result['output']}, {**result['metrics'], 'prior_commit_read_seconds': read_seconds,
                                            'prior_commit_source': 'message' if carried else 'store',
                                            'reducer_worker_seconds': perf_counter() - worker_at}


def handle_task(message, store, jobs, queue, *, invocation_id=None, graph_document=None,
                loaded=None, started=None,continuation=None,pacing=None,started_cpu=None,request_mark=None):
    from .async_backend import (read_worker_graph, select_task_node, task_memory_mb,
                                exchange_reference, uri, advance, counter_stripes_for,commit_result,
                                task_queue_for)
    from vivace.lambda_exec.dag_async import AsyncTaskCommit
    from vivace.lambda_exec.protocol import ExchangeRef
    began = started if started is not None else perf_counter()
    cpu_began = started_cpu if started_cpu is not None else process_time()
    # This task's S3 requests: timed, with SDK attempts and hedges (exchange_io.RequestLog).
    requests = getattr(store, 'requests', None)
    if request_mark is None and requests is not None:
        request_mark = requests.mark()
    graph, document, graph_metrics = loaded or read_worker_graph(store, message.graph_ref, graph_document)
    from .runtime_options import certify_task
    certification = certify_task(graph,message,store,jobs,certify_graph)
    # A task-document graph adds this task's own part to the shared core (graph_parts).
    from .graph_parts import task_view
    from .async_backend import message_document
    graph, document_metrics = task_view(store, graph, message.task_id, frame=message_document(message))
    if document_metrics:
        graph_metrics = {**graph_metrics, **document_metrics}
    if message.job_id != graph['job_id'] or message.stage_id not in graph['stages']:
        raise NotAdmitted('JOB_IDENTITY', 'Task differs from its certified graph')
    node = select_task_node(graph['stages'][message.stage_id], message.task_id)
    memory = task_memory_mb(graph, node.node)
    from .root_continuation import physical_memory,annotate as annotate_continuation
    actual_tier=physical_memory(graph,message,continuation)
    stripes = counter_stripes_for(graph,message.stage_id)
    actual = os.environ.get('AWS_LAMBDA_FUNCTION_MEMORY_SIZE')
    if message.memory_mb != memory or actual and int(actual) != actual_tier:
        raise NotAdmitted('MEMORY_TIER_MISMATCH', 'Task, graph and Lambda tier must agree')
    owner = invocation_id or uuid.uuid4().hex
    completed = entries = arrival = None
    committed=False
    settled_ok=True
    commit_seconds = 0.0
    from .async_backend import StageAhead
    ahead = StageAhead(graph, message.stage_id, store)
    from .aws_connections import barrier_ahead
    barrier_ahead(jobs)
    if graph['roles'].get(node.node) == 'producer':
        from .s3_store import open_ahead
        open_ahead(store)
    checked_at = perf_counter()
    # as an ordinary task does (async_backend), the first direct delivery starts without this read (two requests,
    # one after the other); its commit is conditional, so a task that ran twice is still committed once.
    first_direct = message.attempt == 0 and graph.get('dispatch') == 'invoke'
    done = not first_direct and jobs.has_task_commit(job_id=message.job_id, stage_id=message.stage_id, task_id=node.node)
    check_seconds = perf_counter() - checked_at
    if not done:
        cpu = process_time()
        try:
            executed_at = perf_counter()
            # The task's own memory peak (VmHWM reset before the task); a reducer's nested worker shares
            # this record.
            from .runtime_common import task_memory_begin, task_memory_end, mark_rss
            memory_state = task_memory_begin()
            try:
                references, metrics = execute_task(graph, node, store, jobs,
                    output_name=f'jobs/{message.job_id}/attempts/{node.node}/{owner}',
                    carried=getattr(message, 'carried_inputs', None))
                mark_rss('write')
            finally:
                memory_record = task_memory_end(memory_state)
            if memory_record is not None:
                metrics.update(memory_record)
            execute_seconds = perf_counter() - executed_at
            def output_reference(name, ref):
                if name in ('range_object', 'range_manifest'):
                    from .key_exchange_objects import OBJECT_FORMAT, MANIFEST_FORMAT
                    target = uri(store, ref['key'])
                    if name == 'range_manifest':
                        start, stop = ref['byte_range']
                        target += f'#bytes={start}-{stop}'
                    return ExchangeRef(target, ref['rows'], ref['bytes'], ref['sha256'],
                        format=OBJECT_FORMAT if name == 'range_object' else MANIFEST_FORMAT, task_id=node.node)
                from .object_packs import fragment
                return (ExchangeRef(uri(store, ref['key']) + fragment(ref), ref['rows'], ref['bytes'], ref['sha256'],
                        format=('runtime_broadcast_parquet_v1' if name=='broadcast' else 'runtime_key_range_part_v1'),
                        task_id=node.node) if name.startswith('key/') or name=='broadcast'
                        else exchange_reference(store, ref, node.node))
            outputs = {name: output_reference(name, ref) for name, ref in references.items()}
            metrics.update(graph_metrics, **certification, role=graph['roles'][node.node], owner=node.node,
                memory_mb=actual_tier, runtime_mode=graph['runtime_mode'], lambda_request_id=invocation_id,
                task_commit_check_seconds=check_seconds, task_execute_seconds=execute_seconds,
                worker_seconds=perf_counter()-began, cpu_seconds=process_time()-cpu,
                handler_cpu_seconds=process_time()-cpu_began,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if requests is not None:
                metrics['s3_requests'] = requests.summary(request_mark)
            if graph.get('kind') == 'runtime_key_exchange_v1':
                # The record declares the class of each of its phase timers.
                from .timer_classes import declare
                metrics.update(declare(metrics, wall='worker_seconds', role=graph['roles'][node.node]))
            from .execution_path import annotate
            annotate(metrics)
            annotate_continuation(metrics,continuation,memory)
            if pacing is not None:
                metrics['dispatch_pacing'] = dict(pacing)
            commit = AsyncTaskCommit(message.job_id, message.stage_id, node.node, message.attempt,
                'ok', outputs, '', metrics, datetime.now(timezone.utc).isoformat(), counter_stripes=stripes)
        except NotAdmitted as error:
            commit = AsyncTaskCommit(message.job_id, message.stage_id, node.node, message.attempt,
                'error', {}, '', {}, datetime.now(timezone.utc).isoformat(),
                dict(code=error.code, detail=error.detail), counter_stripes=stripes)
        commit_at = perf_counter()
        from .async_backend import arrivals_of, commit_arriving
        positions = arrivals_of(graph, message.stage_id, jobs) if commit.status == 'ok' else None
        if positions is not None:
            (committed, arrival), completed, entries = commit_arriving(graph, commit, jobs, positions, owner), None, None
        else:
            committed,completed,entries=commit_result(graph,commit,jobs)
        commit_seconds = perf_counter() - commit_at
        settled_ok=commit.status=='ok'
        done = settled_ok and committed is False        # another delivery had committed the task
    # The commit carries the task record, so the post-commit phases (commit,
    # paced claim, barrier and next-stage dispatch) travel in the handler
    # report and its log line instead.
    phases = dict(commit_seconds=commit_seconds)
    if graph.get('dispatch_pacing') and settled_ok:
        from .paced_dispatch import successor, closer_resume
        claim_at = perf_counter()
        following=successor(graph,message,jobs,context=pacing)
        if following is None and done:
            # A redelivered closer resumes the task it claimed for the next stage.
            following = closer_resume(graph, message, jobs)
        phases['paced_claim_seconds'] = perf_counter() - claim_at
        if following is not None:
            # A worker that claimed a pending task cannot close the barrier.
            from .async_backend import record_stripe
            record_stripe(graph, message.stage_id, jobs, node.node)
            following['document']=document
            ahead.close()
            return dict(task_id=node.node, handler_seconds=perf_counter()-began, object_operations=store.metrics(),
                        **phases, paced_next=following)
    advance_at = perf_counter()
    closer_next = advance(graph, message.graph_ref, message.stage_id, store, jobs, queue,
        lease_owner=owner, invocation_id=invocation_id, graph_document=document,
        completed=completed, entries=entries, current_memory_mb=actual_tier, task_handler=handle_task,
        committed=committed,current_task_id=node.node, succeeded=committed is True and settled_ok, ahead=ahead,
        arrival=arrival)
    ahead.close()
    phases['advance_seconds'] = perf_counter() - advance_at
    take = getattr(task_queue_for(graph, queue), 'take_dispatch', None)
    dispatched = take() if callable(take) else None
    if dispatched:
        # Record the time spent dispatching the next stage.
        phases['next_stage_dispatch'] = dispatched
    return dict(task_id=node.node, handler_seconds=perf_counter()-began, object_operations=store.metrics(),
                **phases, **({'paced_next': closer_next} if closer_next is not None else {}))
