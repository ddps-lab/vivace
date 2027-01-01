"""Rootless delivery of certified ready outputs; metadata-only admission and price.

The logical root remains the proof of union/coalescing. Physical tasks end at
its children. The client materializes the result. Client CPU and transfer use
explicit reference-machine proxies; the AWS bill and client imputed cost are
reported separately. Selection cost is AWS billing only. Selection opts in with terminal_delivery='ready_union'
or 'either'; existing materialized callers keep their return contract.
"""
from collections import Counter
from dataclasses import replace
from math import ceil, isfinite, log2

from vivace.observation_exec.terminal_delivery import delivery_kind, producers
from vivace.observation_exec.exchange_io import MULTIPART_PART_BYTES, MULTIPART_PART_WORKERS
from vivace.observation_exec.model_physical import PHYSICAL

PART_WRITE_BUFFER_BYTES = MULTIPART_PART_BYTES * (MULTIPART_PART_WORKERS + 2)


def variant(candidate, *, memory_limit_bytes=None, derivation_cache=None):
    """(new candidate, None), or (None, reason). Never changes the source pool."""
    from .model import memory_limit_of
    memory_limit_bytes = memory_limit_of(candidate) if memory_limit_bytes is None else memory_limit_bytes
    execution = candidate.execution or {}
    if execution.get('terminal_delivery') == 'ready_union':
        return candidate, None
    # Each exchange has a separate physical ownership/transport admission.
    # Its root cannot be removed by the ordinary tree admission below.
    if any(execution.get(k) for k in ('key_exchange', 'exchange_key', 'exchange_time')):
        return None, 'exchange_transport_requires_delivery_admission'
    comp, root = candidate.compilation, candidate.plan
    kind = delivery_kind(comp.query, comp.layout, root) if comp is not None else None
    if kind is None:
        return None, 'result_not_complete_before_root'
    from vivace.observation_exec.side_witness import side_plans
    if side_plans(comp, root):
        return None, 'side_round_delivery_requires_admission'
    from vivace.observation_exec.structural_memory import admit_candidate, KERNEL_BYTES
    from vivace.observation_exec.serde import encode
    from vivace.observation_exec.runtime_common import json_bytes
    from .memory_admission import _before_report_floor
    base = admit_candidate(_before_report_floor(candidate), memory_limit_bytes=memory_limit_bytes, fused=False,
                           derivation_cache=derivation_cache)
    old = base.estimate
    removed = root.node if kind == 'union' else None
    nodes = [dict(n) for n in old['invocations'] if n['node_id'] != removed]
    quantities = old['structural_quantities']['nodes']
    terminal = {c.node for c in producers(root)}
    if not nodes or not terminal <= {n['node_id'] for n in nodes}:
        return None, 'missing_final_tasks'
    if any(n.get('structural_admission', {}).get('status') != 'bounded' for n in nodes):
        return None, 'unbounded_remaining_task'
    shallow = replace(root, children=tuple(replace(c, children=(), actions=()) for c in root.children))
    # Manifest framing and JSON copies in the last stage's closing invocation.
    manifest = len(json_bytes(dict(query=encode(comp.query), layout=encode(comp.layout), node=encode(shallow))))
    manifest = 4 * (manifest + len(terminal) * 1024)
    parts, rows, total_bytes, max_part_bytes = 0, 0, 0, 0
    for n in nodes:
        if n['node_id'] in terminal:
            q = quantities[n['node_id']]
            count = q['sent_rows']
            width = q.get('certified_wire_row_bytes') or KERNEL_BYTES['encode']
            if count is None:
                return None, 'unbounded_final_part_bytes'
            chunk = execution.get('leaf_execution', {}).get(n['node_id'], {}).get('max_chunk_rows')
            chunks = max(1, ceil(count / chunk)) if chunk else 1
            size = count * width + chunks * 4096
            parts += chunks; rows += count; total_bytes += size
            max_part_bytes = max(max_part_bytes, size / chunks)
            # Encode/resident rows are already in the structural envelope.
            # Add the bounded writer's in-flight buffers and manifest framing.
            extra = PART_WRITE_BUFFER_BYTES + manifest
            n.update(predicted_memory_bytes=n['predicted_memory_bytes'] + extra,
                     required_memory_bytes=n['required_memory_bytes'] + extra,
                     result_part_write_bytes=PART_WRITE_BUFFER_BYTES,
                     result_manifest_workspace_bytes=manifest,
                     result_part_objects=chunks, result_part_gets=(1 + 2 * chunks if chunk else 2),
                     result_part_rows_upper=count,
                     result_part_bytes_estimate=size)
        n['fits_tier'] = (n['required_memory_bytes'] <= n['memory_mb'] * 1024**2
                          and n['predicted_memory_bytes'] <= memory_limit_bytes)
    peak = max(nodes, key=lambda n: n['predicted_memory_bytes'])
    detail = dict(part_count=parts, terminal_tasks=len(terminal), part_rows_upper=rows,
                  part_bytes_estimate=total_bytes, max_part_bytes_estimate=max_part_bytes,
                  part_write_buffer_bytes=PART_WRITE_BUFFER_BYTES,
                  manifest_workspace_bytes=manifest, removed_root=removed, delivery_kind=kind,
                  client_memory_bytes_estimate=4 * total_bytes + manifest,
                  part_bytes_basis='decoded width proxy; empirical encode coefficient when no certified width',
                  memory_basis='structural row/width bounds plus empirical kernel workspace and writer buffers')
    estimate = {**old, 'invocations': nodes,
                'node_memory_mb': {k: v for k, v in old['node_memory_mb'].items() if k != removed},
                'peak_node': peak['node_id'], 'peak_node_memory_bytes': peak['predicted_memory_bytes'],
                'fits_memory': all(n['fits_tier'] for n in nodes),
                'structural_fits_memory': all(n['fits_tier'] for n in nodes), 'ready_union': detail,
                'structural_quantities': {**old['structural_quantities'],
                    'nodes': {k: v for k, v in quantities.items() if k != removed},
                    'final_output_contract': 'ready_union_client_materialization'}}
    options = {**execution.get('runtime_options', {}), 'root_continuation': False}
    return replace(base, estimate=estimate, ownership=candidate.ownership + '/ready_union',
                   execution={**execution, 'terminal_delivery': 'ready_union', 'runtime_options': options},
                   time_fallbacks=None), None


def expand(candidates, delivery, *, memory_limit_bytes, origins=None):
    if delivery not in ('materialized', 'ready_union', 'either'):
        raise ValueError('terminal_delivery must be materialized, ready_union or either')
    result, counts, cache = [], Counter(), {}
    def add(candidate, index):
        result.append(candidate)
        if origins is not None:
            origins.append(index)
    for index, candidate in enumerate(candidates):
        ready = (candidate.execution or {}).get('terminal_delivery') == 'ready_union'
        if delivery in ('materialized', 'either') and not ready:
            add(replace(candidate, estimate={**candidate.estimate, 'price_client_result': True})
                if delivery == 'either' else candidate, index)
        if delivery == 'materialized':
            continue
        built, reason = variant(candidate, memory_limit_bytes=memory_limit_bytes, derivation_cache=cache)
        counts[reason or 'generated'] += 1
        if built is not None:
            add(built, index)
    return result, dict(counts)


def client_terms(rows, parts, part_bytes, fragment_gets, constants, *, parallelism=None):
    """Reference-CPU work proxy and GET dependency envelope of a ready result.

    N*(2+log2(P)) models validation/coalescing plus merging P sorted parts.
    It is an empirical work proxy: the current columnar runtime concatenates
    and calls a general Polars sort, so this is not a worst-case complexity
    guarantee for that implementation.

    read_tables runs one worker per fragment (up to its runtime limit). A
    worker reads that fragment's header and payloads serially, including the
    nested headers of columnar_parts. Sum batch maxima for a conservative
    dependency envelope; the union manifest precedes every fragment.
    """
    from vivace.observation_exec.exchange_io import RUNTIME_READER_PARALLELISM
    width = RUNTIME_READER_PARALLELISM if parallelism is None else parallelism
    if type(width) is not int or width < 1:
        raise ValueError('Positive client reader parallelism required')
    if type(parts) is not int or parts < 1 or not isfinite(rows) or rows < 0 or not isfinite(part_bytes) or part_bytes < 0:
        raise ValueError('Nonnegative result counts and at least one typed part required')
    chains = list(fragment_gets)
    if not chains or any(type(n) is not int or n < 1 for n in chains):
        raise ValueError('Every result fragment needs a positive GET chain')
    waves = 1 + sum(max(chains[i:i+width]) for i in range(0, len(chains), width))
    return dict(client_merge_seconds=constants.c_row * rows * (2 + log2(parts)),
                client_read_seconds=PHYSICAL.t_req * waves + PHYSICAL.beta * part_bytes,
                client_get_requests=1 + sum(chains), client_read_request_waves=waves,
                client_reader_parallelism=width, client_fragment_get_chains=chains,
                client_merge_rows_upper=rows, client_merge_parts=parts,
                client_merge_model='sorted_part_merge_reference_cpu_proxy',
                client_read_model='manifest_then_serial_fragment_get_chains_at_runtime_reader_width')


def price(work, candidate, constants, *, accounting, slots, prices):
    """AWS requests/part writes plus measured-model client read/sort/coalesce work."""
    from .model import predict, Accounting, GB_SECOND_USD, REQUEST_RATES, MULTIPART_THRESHOLD_BYTES
    detail = candidate.estimate['ready_union']
    nodes = {n['node_id']: n for n in candidate.estimate['invocations']}
    terminal = [c.node for c in producers(candidate.plan)]
    # Time form: the requests of a published part follow the executor's writes in the receipts.  A publishing
    # task writes each part object with one PUT and its reference with another, and the client reads the
    # manifest and one object per part (42 receipts of 11 plans, 9 to 64 parts of 3 KB to 1.5 MB).  The
    # certified part bytes are a bound of the result rows at the wire width (aws q3_u: 1.2-1.5 GB a part
    # against 0.9 MB written), and the planner has no estimate of the result size, so the upload parts of
    # an object that reaches the multipart minimum are not counted.
    form = getattr(constants, 'form', None)
    for name in terminal:
        task, n = work['tasks'][name], nodes[name]
        part = n['result_part_bytes_estimate'] / n['result_part_objects']
        task.update(output_objects=n['result_part_objects'] + 1,
                    output_bytes=n['result_part_bytes_estimate'], force_output_put=True,
                    multipart_output=True,
                    output_object_bytes=[min(part, MULTIPART_THRESHOLD_BYTES) if form else part] * n['result_part_objects'] + [4096])
        puts = sum(2 + ceil(size / MULTIPART_PART_BYTES) if size > MULTIPART_THRESHOLD_BYTES else 1
                   for size in task['output_object_bytes'])
        task['request_waves'] += ceil(puts / MULTIPART_PART_WORKERS)
        task['output_transfer_seconds'] = PHYSICAL.beta * n['result_part_bytes_estimate']
    close = PHYSICAL.t_req * (ceil(len(terminal) / 16) + 1)
    work['terminal_completion_seconds'] = close
    work['terminal_request_units'] = dict(s3_get=len(terminal), s3_put=1)
    work['terminal_result_objects'] = len(terminal)     # time form: the result objects the client reads
    out = predict(work, constants, accounting=accounting or Accounting(), slots=slots, prices=prices)
    rates = {**REQUEST_RATES, **(prices or {})}
    cpu_rate = rates.get('client_cpu_second', 5 * GB_SECOND_USD)
    if not isfinite(cpu_rate) or cpu_rate < 0:
        raise ValueError('Finite nonnegative client CPU price required')
    count, tasks, rows = detail['part_count'], detail['terminal_tasks'], detail['part_rows_upper']
    # One fragment header per terminal task, its parts, and the union manifest.
    terms = client_terms(rows, count, detail['part_bytes_estimate'],
                         [nodes[n]['result_part_objects' if form else 'result_part_gets'] for n in terminal], constants)
    client_gets, cpu, read = (terms[k] for k in ('client_get_requests', 'client_merge_seconds', 'client_read_seconds'))
    # Only client GETs and imputed client CPU are appended to physical AWS cost.
    # The manifest publisher is already part of predict() and duration admission.
    aws_extra = client_gets * rates['s3_get']
    out['request_units']['s3_get'] += client_gets
    out['predicted_request_usd'] += aws_extra
    out.update(predicted_aws_usd=out['predicted_total_usd'] + aws_extra,
               client_compute_usd=cpu * cpu_rate, client_merge_seconds=cpu,
               client_read_seconds=read, client_get_requests=client_gets,
               predicted_client_merge_seconds=cpu, predicted_client_read_seconds=read,
               selection_cost_basis='aws_billed',
               terminal_manifest_seconds=close, terminal_delivery='ready_union', latency_boundary='client_answer_ready',
               client_cost_basis='5120 MB reference CPU and S3 transfer proxy; imputed CPU seconds',
               client_cpu_usd_per_second=cpu_rate,
               client_memory_bytes_estimate=detail['client_memory_bytes_estimate'])
    out.update(terms)
    out['predicted_total_with_client_usd'] = out['predicted_aws_usd'] + out['client_compute_usd']
    out['predicted_total_usd'] = out['predicted_aws_usd']
    if getattr(constants, 'form', None) is None:
        out['predicted_seconds'] += read + cpu
    # time form: predict already holds the client end of the latency (u0 + u1 x result objects)
    return out



def price_materialized(out, candidate, constants, prices):
    """The same client-answer boundary for materialized alternatives in 'either'.

    Default materialized-only selection retains the frozen v5 price. Opting
    into comparison models final header/payload reading, decoding and audit
    on both contracts; ready_union additionally performs union/sort/coalescing.
    """
    from .model import GB_SECOND_USD, REQUEST_RATES
    from vivace.observation_exec.structural_memory import KERNEL_BYTES
    node = next(n for n in candidate.estimate['invocations'] if n['node_id'] == candidate.plan.node)
    quantity = candidate.estimate.get('structural_quantities', {}).get('nodes', {}).get(candidate.plan.node, {})
    rows = quantity.get('output_rows')
    rows = node.get('predicted_rows', 0) if rows is None else rows
    width = quantity.get('certified_wire_row_bytes') or KERNEL_BYTES['encode']
    size = rows * width + 4096
    rates = {**REQUEST_RATES, **(prices or {})}
    rate = rates.get('client_cpu_second', 5 * GB_SECOND_USD)
    if not isfinite(rate) or rate < 0:
        raise ValueError('Finite nonnegative client CPU price required')
    cpu = constants.c_row * rows * 2
    read = 2 * PHYSICAL.t_req + PHYSICAL.beta * size
    gets = 2  # header/payload transport estimate, including legacy two-object results
    aws = gets * rates['s3_get']
    out['request_units']['s3_get'] += gets
    out['predicted_request_usd'] += aws
    out.update(predicted_aws_usd=out['predicted_total_usd'] + aws,
               client_compute_usd=cpu * rate, client_decode_seconds=cpu, client_merge_seconds=0.,
               client_read_seconds=read, client_get_requests=gets, terminal_delivery='materialized',
               predicted_client_merge_seconds=0., predicted_client_decode_seconds=cpu,
               predicted_client_read_seconds=read, selection_cost_basis='aws_billed',
               latency_boundary='client_answer_ready', client_cpu_usd_per_second=rate,
               client_cost_basis='5120 MB reference CPU and S3 transfer proxy; imputed CPU seconds',
               client_memory_bytes_estimate=4 * size)
    if getattr(constants, 'form', None) is None:
        out['predicted_seconds'] += read + cpu
    # time form: predict already holds the client end of the latency (a0, or u0 + u1 for a result object)
    out['predicted_total_with_client_usd'] = out['predicted_aws_usd'] + out['client_compute_usd']
    out['predicted_total_usd'] = out['predicted_aws_usd']
    return out
