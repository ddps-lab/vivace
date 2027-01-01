"""Core execution of one certified task, independent of research controls.

Entrypoint adapters may inject a native source executor. The default executes
only the compiled query and has no dependency on experiment catalogs/baselines.
"""
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time
import json
import os

from .algebra import NotAdmitted
from .analysis import analyze
from .planner import Compilation, Interface
from .kernels import Message, query_id, owned_records, validate_history, execute_node
from .codec import ObjectStore, decode_records
from .serde import encode, decode, encode_cells
from .runtime_common import json_bytes, process_peak_rss
from .execution_path import report_worker


@report_worker
def worker(root, task_reference, *, object_store=None, task_document=None, native_source_executor=None,
           witness_sets=None):
    """Execute a task from immutable child results, checking digests and ownership before using the
    input."""
    from .runtime_common import task_memory_begin, task_memory_end
    state = task_memory_begin()
    try:
        result = _worker(root, task_reference, object_store=object_store, task_document=task_document,
                         native_source_executor=native_source_executor, witness_sets=witness_sets)
    except BaseException:
        task_memory_end(state)
        raise
    memory = task_memory_end(state)
    if memory is not None:
        metrics = result['metrics']
        before = memory['process_peak_rss_before_task_kib']
        if before is not None:
            metrics['base_rss_kib'] = before
            metrics['peak_rss_kib'] = max(before, metrics.get('peak_rss_kib') or 0)
        metrics.update(memory)
    return result


def _worker(root, task_reference, *, object_store=None, task_document=None, native_source_executor=None,
            witness_sets=None):
    from .fast import try_leaf
    from .runtime_common import mark_rss

    began = perf_counter()
    cpu = process_time()
    base_rss = process_peak_rss()
    store = object_store if object_store is not None else ObjectStore(Path(root))
    if (task_reference is None) == (task_document is None):
        raise NotAdmitted('TASK_INPUT', 'Supply exactly one task reference or local task document')
    # Async dispatch has already read and verified the immutable graph. Preserve
    # the same JSON value boundary without a PUT/GET inside this invocation.
    task = json.loads(store.get(task_reference) if task_document is None else json_bytes(task_document))
    # The phase marks of this task log its identity on Lambda (runtime_common.mark_rss).
    from .runtime_common import task_memory_identify
    task_memory_identify(task.get("job_id"), task.get("stage_id"), task.get("task_id"))
    query, spec, node = (
        decode(task["query"]),
        decode(task["layout"]),
        decode(task["node"]),
    )
    comp = Compilation(
        query, spec, [], [], analyze(query, enabled=task["observation_aware"], observer_mode=task.get("observer_mode", "finite"))
    )
    # Trusted in-process bundle refinement already holds the verified gate
    # identities. This is a Python argument, never an unverified task field.
    comp.witness_sets = dict(witness_sets or {})
    if node.node != task["task_id"] or task["query_id"] != query_id(query):
        raise NotAdmitted("TASK_IDENTITY", "Task identity changed")
    # Measure document decoding, operator execution and output publication separately.
    phases = {"task_document_seconds": perf_counter() - began}
    # This flag enforces a physical path, without claiming an allocator/RSS
    # proof. Validate before eager side readers or an injected source executor.
    streaming_required = bool(task.get('require_streaming') or task.get('resource_grade') == 'strict')
    if streaming_required:
        if task.get('vectorized', True) is not True:
            raise NotAdmitted('STRICT_RESOURCE', 'Streaming requires vectorized execution')
        if node.children and (type(task.get('batch_rows')) is not int or task['batch_rows'] < 1):
            raise NotAdmitted('STRICT_RESOURCE', 'Streaming merge requires positive batch_rows')
        if (query.inputs or task.get('side_inputs') or task.get('publish_witness_slices')
                or task.get('manual_functional_sources')):
            raise NotAdmitted('STRICT_RESOURCE', 'The selected reader has no enforced streaming contract')
        if not node.children:
            options = task.get('leaf_execution')
            if options is None and len(task.get('inputs', ())) == 1:
                options = task['inputs'][0].get('leaf_execution')
            if (not isinstance(options, dict) or options.get('mode') != 'chunked'
                    or not task['inputs']
                    or task['inputs'][0].get('format') not in ('native_scd2', 'native_icp')):
                raise NotAdmitted('STRICT_RESOURCE', 'Streaming leaf requires an explicit native chunk contract')
    side_metrics = {}
    if task.get("side_inputs"):
        from .side_witness import read_side_reference

        witness_started = perf_counter()
        details = []
        for at, reference in task['side_inputs'].items():
            values, measured = read_side_reference(comp, int(at), reference, store, node.cells)
            comp.witness_sets[int(at)] = values
            details.append({'gate': int(at), **measured})
        side_metrics = {key: sum(d[key] for d in details) for key in
            ('side_input_keys', 'side_input_global_keys', 'side_input_fragments', 'side_input_read_bytes', 'side_input_gets')}
        side_metrics.update(side_input_seconds=perf_counter() - witness_started,
                            side_input_partitioned=all(d['side_input_partitioned'] for d in details),
                            side_input_details=details)
    if task.get('publish_witness_slices'):
        from .side_witness import is_witness_union
        from .terminal_delivery import write_union
        if not is_witness_union(comp, node):
            raise NotAdmitted('SIDE_INPUT', 'The witness output lacks complete co-partitioned shards')
        reference = write_union(comp, node, store, task['inputs'], task['output_name'])
        header = json.loads(store.get(reference))
        reference = {**reference, 'payload_bytes': 0}
        metrics = {**store.metrics(), **side_metrics, 'worker_seconds': perf_counter() - began,
            'cpu_seconds': process_time() - cpu, 'peak_rss_kib': process_peak_rss(), 'base_rss_kib': base_rss,
            'rows': header['records']['rows'], 'kernel': 'co_partition_witness_manifest', 'owner': node.node,
            'output_interface': encode(node.interface), 'output_payload_bytes': 0,
            'output_message_bytes': reference['bytes'], 'witness_fragments': len(node.children)}
        return {'job_id': task['job_id'], 'task_id': node.node, 'stage_id': task['stage_id'],
                'status': 'ok', 'query_id': query_id(query), 'snapshot': spec.snapshot,
                'output': reference, 'metrics': metrics}
    kernel = "general_exact"
    native_metrics = {}
    from .ready_merge import ColumnarReady, try_merge
    from .chunked_leaf import PublishedReady

    join_inputs = None
    executed_at = perf_counter()
    if query.inputs and task.get("join_sources"):
        from .native_join import union_binding

        join_inputs = union_binding(comp, task["join_sources"], s3_client=getattr(store, "client", None))
    if node.children:
        if len(task["inputs"]) != len(node.children):
            raise NotAdmitted("COMPLETION_SET", "Missing input references")
        result = (
            try_merge(comp, node, store, task["inputs"])
            if task.get("vectorized", True) and not streaming_required
            else None
        )
        if result is None and task.get("vectorized", True):
            from .partial_columnar import try_complete
            try:
                result = try_complete(comp,node,store,task["inputs"],trace=native_metrics,
                                      batch_rows=task.get('batch_rows'),require_streaming=streaming_required,
                                      observer_decode=task.get('observer_decode','legacy'),
                                      profile_runtime=task.get('profile_runtime',False),
                                      partial_checks=task.get('payload_validation','rederive')=='rederive')
            except NotAdmitted as error:
                if streaming_required and error.code == 'MERGE_MEMORY':
                    raise NotAdmitted('STRICT_RESOURCE', str(error)) from error
                raise
            if streaming_required and result is None:
                raise NotAdmitted('STRICT_RESOURCE', 'Selected node cannot use the required streaming merge')
            if result is not None:
                kernel = "columnar_partial_completion"
        if result is None and task.get("vectorized", True):
            from .partial_columnar import try_merge_partial
            result = try_merge_partial(comp, node, store, task["inputs"], trace=native_metrics,
                                       partial_checks=task.get('payload_validation', 'rederive') == 'rederive')
            if result is not None:
                kernel = "columnar_partial_merge"
        if result is None and task.get("vectorized", True):
            from .fold_merge import try_fold_merge
            result = try_fold_merge(comp, node, store, task["inputs"], trace=native_metrics)
            if result is not None:
                kernel = "columnar_fold_merge"
        if result is None and task.get("vectorized", True) and query.inputs:
            from .native_join import try_bin_merge
            result = try_bin_merge(comp, node, store, task["inputs"], trace=native_metrics)
            if result is not None:
                kernel = "columnar_bin_merge"
        if result is None and task.get("vectorized", True):
            from .ready_merge import try_merge_then_leaf
            result = try_merge_then_leaf(comp, node, store, task["inputs"], trace=native_metrics, join_inputs=join_inputs)
            if result is not None:
                kernel = "columnar_merge_then_leaf"
        if result is None and task.get("vectorized", True):
            from .native_rank import finalize_rank_root
            result = finalize_rank_root(comp, node, store, task["inputs"], trace=native_metrics)
            if result is not None:
                kernel = "columnar_rank_root"
        if result is None:
            messages = store.read_messages(task["inputs"])
            result = execute_node(comp, node, messages=messages, inputs=join_inputs)
        elif isinstance(result, ColumnarReady) and kernel == "general_exact":
            kernel = "columnar_ready_merge"
    elif task["inputs"] and task["inputs"][0].get("format") in (
        "native_scd2",
        "native_icp",
    ):
        from .native_objects import execute_native_leaf

        if len(task["inputs"]) != len(node.sources):
            raise NotAdmitted(
                "NATIVE_PLAN", "Native input set differs from its planned sources"
            )
        override = (native_source_executor(comp, node, task, store)
                    if native_source_executor is not None and not streaming_required else None)
        if override is not None:
            result, native_metrics, kernel = override
        else:
            from .chunked_leaf import try_execute
            try:
                result, execution_metrics = try_execute(comp, node, task, store)
            except NotAdmitted as error:
                if streaming_required and error.code in ('CHUNK_OPTIONS', 'CHUNK_ROWS', 'CHUNK_STATE', 'CHUNK_KERNEL'):
                    raise NotAdmitted('STRICT_RESOURCE', str(error)) from error
                raise
            if result is None:
                if streaming_required:
                    raise NotAdmitted('STRICT_RESOURCE', 'Streaming leaf unavailable: ' +
                        str(execution_metrics.get('leaf_execution_fallback',
                            execution_metrics.get('chunked_fallback_reason', 'missing chunk contract'))))
                result, native_metrics = execute_native_leaf(
                    comp,
                    node,
                    dict(zip(node.sources, task["inputs"])),
                    s3_client=getattr(store, "client", None),
                    columnar_ready=task.get("vectorized", True),
                    transition_sources=task.get('transition_sources'),
                )
                kernel = "native_object_exact"
            else:
                kernel = 'native_chunked_exact'
            native_metrics.update(execution_metrics)

    else:
        from .read_bundle import combine

        sources = node.sources or (node.node,)
        if len(task["inputs"]) != len(sources):
            raise NotAdmitted("SOURCE", "Source object set differs from the plan")
        tiles = {t.name: t for t in spec.tiles}
        tables = []
        headers = []
        covered = set()
        for source, ref in zip(sources, task["inputs"]):
            table, header = store.read_table(ref)
            cells = decode(header["cells"])
            if (
                source not in tiles
                or header["owner"] != source
                or cells != tiles[source].cells
                or covered & cells
                or decode(header["interface"]) != Interface(0)
                or header["query_id"] != ""
                or header["snapshot"] != spec.snapshot
            ):
                raise NotAdmitted(
                    "SOURCE_IDENTITY",
                    "Source object differs from its certified source tile",
                )
            covered.update(cells)
            tables.append(table)
            headers.append(header)
        if covered != node.cells:
            raise NotAdmitted("SOURCE_COVERAGE", "Source objects do not cover the task")
        from .transitions import local_transition, previous_cells
        transition_main_rows = sum(t.height for t in tables)
        if local_transition(node):
            from .transition_readers import check_boundary, retain_left
            boundary = task.get('transition_sources', {})
            check_boundary(comp, node, boundary)
            previous = previous_cells(spec, node.cells)
            for name, reference in boundary.items():
                table, header = store.read_table(reference)
                if (name not in tiles or header['owner'] != name
                        or decode(header['cells']) != tiles[name].cells
                        or decode(header['interface']) != Interface(0)
                        or header['query_id'] != '' or header['snapshot'] != spec.snapshot):
                    raise NotAdmitted('TRANSITION_BOUNDARY', 'Previous tile identity changed')
                ends = {spec.cuts[t + 1] for k, t in tiles[name].cells & previous}
                tables.append(retain_left(table, header, ends))
                headers.append(header)
        bundled = combine(comp, tables, headers)
        if bundled and local_transition(node):
            from .transition_readers import changed_left
            table, header = bundled
            table, count = changed_left(comp, node, table, header, transition_main_rows)
            bundled = table, header
            native_metrics['transition_left_limit_rows'] = count
            bundled[1]['transition_boundary'] = True
        result = (
            try_leaf(comp, node, *bundled, columnar_ready=True)
            if task.get("vectorized", True) and bundled
            else None
        )
        if result is not None:
            kernel = "columnar_exact_int128"
        else:
            records = decode_records(bundled[0], bundled[1]['records']) if bundled and local_transition(node) else [
                r
                for t, h in zip(tables, headers)
                for r in decode_records(t, h["records"])
            ]
            if not bundled and local_transition(node):
                from .transition_readers import changed_left_records
                records = changed_left_records(comp, node, records[:transition_main_rows], records[transition_main_rows:])
            # Source preparation validated original ownership and overlap. The
            # clipped records are already within this task's declared cells.
            result = execute_node(comp, node, initial=(Interface(0), records),
                                  transition_boundary=bool(local_transition(node)))
    phases["reducer_merge_seconds" if node.children else "leaf_execute_seconds"] = perf_counter() - executed_at
    mark_rss('compute')
    published_at = perf_counter()
    from .codec import write_profile_mark, write_profile_since
    write_mark = write_profile_mark(store)
    if (
        isinstance(result, Message)
        and query.inputs
        and result.interface.summary is not None
        and query.ops[result.interface.summary.at].kind == "aligned_join"
    ):
        # Bin partial states travel as interval-encoded state tables so the
        # next node merges them columnar; the exact records are the same.
        from .codec import encode_records

        table, description = encode_records(result.records)
        result = ColumnarReady(table, {**description, "encoding": "intervals"}, result.witnesses)
    exchange_parts={}
    if isinstance(result, PublishedReady):
        reference, result_rows = result.reference, result.rows
    elif task.get('time_exchange_output'):
        from .time_exchange_transport import publish
        # Encode independent time slices in parallel.
        reference,result_rows=publish(store,task['output_name'],comp,node,result,task['time_exchange_output'],
                                      max_workers=min(6,os.cpu_count() or 1))
        exchange_parts=reference.pop('exchange_parts')
    elif task.get('key_exchange_output'):
        # A time producer's partial state, split by key bucket.
        from .bucket_exchange_transport import publish as publish_buckets
        reference,result_rows=publish_buckets(store,task['output_name'],comp,node,result,task['key_exchange_output'])
        exchange_parts=reference.pop('exchange_parts')
    elif isinstance(result, ColumnarReady):
        metadata = {
            "owner": node.node,
            "cells": encode_cells(node.cells),
            "query_id": query_id(query),
            "snapshot": spec.snapshot,
            "interface": encode(node.interface),
        }
        if result.witnesses:
            metadata["witnesses"] = {str(k): sorted(v) for k, v in result.witnesses.items()}
        if task.get('result_part'):
            reference = store.write_result_part(task['output_name'], result.table, result.description, metadata)
        else:
            reference = store.write_columnar_message(
                task["output_name"], result.table, result.description, metadata,
                inline_max_bytes=task.get("inline_output_max_bytes", 0),
            )
        result_rows = result.table.height
    else:
        reference = store.write_message(task["output_name"], result,
                                        inline_max_bytes=task.get("inline_output_max_bytes", 0))
        result_rows = len(result.records)
    payload_bytes = reference["payload_bytes"]
    phases["output_write_seconds"] = perf_counter() - published_at
    mark_rss('write')
    # The output write's parts (Parquet encode summed over encoders, header framing, the wait for the
    # object after the last byte, the object's requests); none for an output published during execution.
    output_profile = write_profile_since(store, write_mark)
    metrics = {
        **store.metrics(),
        **side_metrics,
        **native_metrics,
        **phases,
        "worker_seconds": perf_counter() - began,
        "cpu_seconds": process_time() - cpu,
        "peak_rss_kib": process_peak_rss(),
        "base_rss_kib": base_rss,
        "rows": result_rows,
        "kernel": kernel,
        "owner": node.node,
        "output_interface": encode(node.interface),
        "output_payload_bytes": payload_bytes,
        "terminal_result_part": bool(task.get("result_part")),
        "output_message_bytes": reference.get('message_bytes',payload_bytes + reference["bytes"]),
        **({"output_write_profile": output_profile} if output_profile else {}),
    }
    return {
        "job_id": task["job_id"],
        "task_id": node.node,
        "stage_id": task["stage_id"],
        "status": "ok",
        "query_id": query_id(query),
        "snapshot": spec.snapshot,
        "output": reference,
        **({'exchange_parts':exchange_parts} if exchange_parts else {}),
        "metrics": metrics,
    }
