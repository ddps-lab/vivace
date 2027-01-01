"""Dispatch an execution graph and commit each task result to the stage barrier."""

from dataclasses import dataclass, replace
from hashlib import sha256
from datetime import datetime, timezone
from time import time, perf_counter, process_time
import base64
import json
import os
import uuid

from vivace.lambda_exec.dag_async import AsyncJobStore, AsyncTaskCommit
from vivace.lambda_exec.protocol import ExchangeRef
from .algebra import NotAdmitted
from .serde import encode, decode
from .reader_knobs import READER_IDENTITY_KEYS, bind_reader, checked_reader  # kept importable from here
from .task_inputs import part_prefix
from .planner import compile_query
from .kernels import query_id
from .dag import json_bytes, worker
from .side_witness import round_plans
from .runtime_common import store_uri as uri


def encoded_node_id(node):
    if (
        not isinstance(node, dict)
        or node.get("$type") != "Plan"
        or not isinstance(node.get("node"), str)
    ):
        raise NotAdmitted("TASK_IDENTITY", "Graph entry is not an encoded plan")
    return node["node"]


def select_task_node(encoded_nodes, task_id, definitions=None):
    """Check identity on the immutable validated graph, decode only this task."""
    names = [encoded_node_id(n) for n in encoded_nodes]
    if len(set(names)) != len(names):
        raise NotAdmitted("TASK_IDENTITY", "Duplicate graph task identity")
    try:
        index = names.index(task_id)
    except ValueError as error:
        raise NotAdmitted("TASK_IDENTITY", "Unknown task") from error
    if definitions is not None:
        from .graph_codec import decode_node
        return decode_node(encoded_nodes[index],definitions)
    return decode(encoded_nodes[index])


def decode_stage(encoded_nodes, definitions=None):
    """Decode every task of one stage once, with the same identity checks.

    select_task_node rescans the stage per task; decoding a whole stage that
    way is quadratic in its width (1024 aliases of a time exchange).
    """
    names = [encoded_node_id(n) for n in encoded_nodes]
    if len(set(names)) != len(names):
        raise NotAdmitted("TASK_IDENTITY", "Duplicate graph task identity")
    if definitions is not None:
        from .graph_codec import decode_node
        return [decode_node(n, definitions) for n in encoded_nodes]
    return [decode(n) for n in encoded_nodes]


_worker_graph_cache = {}


def read_worker_graph(store, reference, document=None):
    """Cache a verified, immutable graph in a warm worker. Reuse it only for the same graph
    reference."""
    from .codec import decompress_control

    began = perf_counter()
    # An approved identity must verify even a freshly supplied inline document
    # on a warm cache hit. Default graph-cache behavior remains unchanged.
    if document is not None and '/graph.' in reference['key'] and reference['key'].split('/graph.',1)[1][:64] == reference['sha256']:
        if len(document) != int(reference['bytes']) or sha256(document).hexdigest() != reference['sha256']:
            raise NotAdmitted('GRAPH_DIGEST', 'Inline graph document differs from its approved reference')
    key = (uri(store, reference["key"]), reference["sha256"], int(reference["bytes"]))
    cached = _worker_graph_cache.get(key)
    if cached is not None:
        graph, size, stored, encoding = cached
        return graph, stored, {
            **encoding,
            "graph_json_parse_seconds": 0.,
            "graph_dictionary_decode_seconds": 0.,
            "graph_cache_hit": True,
            "graph_load_seconds": perf_counter() - began,
            "graph_json_bytes": size,
            "graph_transfer_bytes": 0,
        }
    _worker_graph_cache.clear()
    inline = False
    if document is not None:
        if len(document) != int(reference["bytes"]) or sha256(document).hexdigest() != reference["sha256"]:
            raise NotAdmitted("GRAPH_DIGEST", "Inline graph document differs from its reference")
        stored, inline = bytes(document), True
    else:
        stored = store.get_bytes(reference) if hasattr(store, "get_bytes") else None
    if stored is None:
        from .graph_parts import once_written
        payload = once_written(lambda: store.get(reference))  # ObjectStore verifies the content digest.
        stored = None
    else:
        payload = decompress_control(reference["key"], stored)
    loaded = perf_counter()
    from .graph_transport import decode_graph
    graph, encoding = decode_graph(payload)
    encoding['graph_wire_format']=encoding.pop('wire_format')
    encoding['graph_source_dictionary_values']=encoding.pop('source_dictionary_values')
    _worker_graph_cache[key] = (graph, encoding['graph_json_bytes'], stored, encoding)
    return graph, stored, {
        **encoding,
        "graph_cache_hit": False,
        "graph_inline": inline,
        "graph_load_seconds": perf_counter() - began,
        "graph_json_seconds": perf_counter() - loaded,
        "graph_json_bytes": encoding['graph_json_bytes'],
        "graph_transfer_bytes": 0 if inline else int(reference["bytes"]),
    }


def exchange_reference(store, ref, task):
    if 'time_partition' in ref:
        from .time_exchange_objects import encode_reference,FORMAT
        return ExchangeRef(encode_reference(uri(store,ref['key']),ref),ref['rows'],ref['bytes'],
            ref['sha256'],format=FORMAT,task_id=ref['producer'])
    if ref.get('time_exchange_object'):
        from .time_exchange_objects import OBJECT_FORMAT
        return ExchangeRef(uri(store,ref['key']),0,ref['bytes'],ref['sha256'],format=OBJECT_FORMAT,task_id=task)
    if ref.get('time_pack') or ref.get('key_pack'):
        # The producer's pack supplies all of its exchange slices.
        from .object_packs import PACK_FORMAT
        return ExchangeRef(uri(store, ref['key']), 0, ref['bytes'], ref['sha256'], format=PACK_FORMAT, task_id=task)
    if ref.get('segment') is not None or ref.get('message_object'):
        # Inline messages carry both header and payload in the commit.
        from .object_packs import MESSAGE_FORMAT, fragment
        inline = base64.b64encode(ref['inline']).decode() if ref.get('inline') is not None else None
        # A bucket part carries its row count (the reducer barrier guard reads it).
        return ExchangeRef(uri(store, ref['key']) + fragment(ref), int(ref.get('rows', 0)), ref['bytes'], ref['sha256'],
                           format=MESSAGE_FORMAT, task_id=task, inline=inline)
    return ExchangeRef(
        uri(store, ref["key"]),
        0,
        ref["bytes"],
        ref["sha256"],
        format="observation_header_json",
        task_id=task,
    )


def object_reference(store, exchange):
    if exchange.get('format')=='observation_time_partition_v1':
        from .time_exchange_objects import decode_reference
        base,proof=decode_reference(exchange)
        return {**object_reference(store,{**exchange,'uri':base,'format':'observation_time_object_v1'}),**proof}
    prefix = uri(store, "")
    if not prefix.endswith("/"):
        prefix += "/"
    if not exchange["uri"].startswith(prefix):
        raise NotAdmitted(
            "OBJECT_NAMESPACE", "Committed object belongs to another source namespace"
        )
    # A pack segment carries its range as a URI fragment.
    from .object_packs import parse_key
    reference = parse_key(exchange["uri"][len(prefix) :], int(exchange["bytes"]), exchange["schema_hash"])
    if exchange.get("inline") is not None:
        # The committed bytes of an object that was never stored; the store serves them for this key
        # after checking size and digest.
        try:
            body = base64.b64decode(exchange["inline"], validate=True)
        except ValueError as error:
            raise NotAdmitted("OBJECT_DIGEST", "Invalid inline object bytes") from error
        store.register_inline(reference, body)
    return reference


# Small outputs can travel with striped commits. The limit keeps the commit within the DynamoDB item
# budget.
INLINE_MESSAGE_MAX_BYTES = 8192
# The root publishes its result once. Larger answers use the object store.
FINAL_INLINE_MAX_BYTES = 32768


def inline_output_limit(graph, stage, task_id):
    """Maximum output size that this task can include in its commit, in bytes."""
    if (graph.get("terminal_union") is not None and stage == max(graph["stages"])):
        return 0
    if task_id == graph.get("root"):
        return FINAL_INLINE_MAX_BYTES
    if (counter_stripes_for(graph, stage) <= 1
            or task_id in graph.get("exchange_producers", ()) or task_id in graph.get("time_outputs", {})):
        return 0
    return INLINE_MESSAGE_MAX_BYTES


@dataclass(frozen=True)
class QueueMessage:
    job_id: str
    stage_id: str
    task_id: str
    graph_ref: dict
    attempt: int = 0
    memory_mb: int | None = None
    approved_graph_sha256: str | None = None
    # Direct invocations can include the job and graph metadata needed for the first read.
    task_document: str | None = None
    carried_inputs: dict | None = None

    def to_dict(self):
        return dict(
            job_id=self.job_id,
            stage_id=self.stage_id,
            task_id=self.task_id,
            graph_ref=self.graph_ref,
            attempt=self.attempt,
            **({'memory_mb': self.memory_mb} if self.memory_mb is not None else {}),
            **({'approved_graph_sha256': self.approved_graph_sha256} if self.approved_graph_sha256 is not None else {}),
            **({'task_document': self.task_document} if self.task_document is not None else {}),
            **({'carried_inputs': self.carried_inputs} if self.carried_inputs is not None else {}),
        )

    def without_extras(self):
        return replace(self, task_document=None, carried_inputs=None)


def scoped(plan, scope):
    return replace(plan, node=scope + plan.node, children=tuple(scoped(c, scope) for c in plan.children))


def exchange_contract(graph):
    """The producer-side contract of a routed exchange graph (time or key exchange)."""
    return graph.get('exchange_key') or graph['exchange_time']


def side_reference(graph, roots, at, store, jobs):
    """The committed final message of the plan that completed gate `at`."""
    root = roots.get(str(at))
    if root is None:
        raise NotAdmitted("SIDE_INPUT", "The graph names no witness plan for this gate")
    job, stage, task_id = graph["job_id"], root["stage"], root["task_id"]
    if counter_stripes_for(graph, stage) == 1:
        commit = jobs.get_stage_ledger(job_id=job, stage_id=stage).get(task_id)
    else:
        commit = next(iter(jobs.get_task_commits(job_id=job, stage_id=stage, task_ids=[task_id])), None)
    if commit is None or commit["status"] != "ok":
        raise NotAdmitted("COMPLETION_SET", "The witness plan did not commit its result")
    return object_reference(store, commit["outputs"]["message"])


def with_planned_reads(sources, reads):
    from .planned_reads import attach
    return attach(sources, reads)


def graph_for(
    compilation,
    plan,
    source_manifest,
    *,
    memory_mb=1024,
    node_memory_mb=None,
    deployment_versions=None,
    job_id=None,
    terminal_delivery="materialized",
    node_encoding="full",
    dispatch="sqs",
    reader=None,
    fused_root=True,
    merge_options=None,
    exchange_time=None,
    leaf_execution=None,
    time_exchange_objects='partition_objects',
    exchange_key=None,
    root_continuation=False,
    dispatch_workers=16,
    observer_decode='bounded_scan',
    profile_runtime=False,
    dispatch_pacing='on',
    dispatch_capacity=None,
    control_validation=None,
    from_time_exchange=False,
):
    # User-facing compact spelling retains the existing canonical wire label.
    if node_encoding == 'compact':node_encoding = 'shared_summaries_v1'
    if exchange_key is not None:
        if exchange_time is not None or leaf_execution:
            raise NotAdmitted('KEY_EXCHANGE_OPTIONS', 'A time-to-key exchange has ordinary message transport only')
        from .bucket_exchange_async import graph_for as bucket_graph
        result = bucket_graph(compilation,plan,source_manifest,exchange_key,memory_mb=memory_mb,
            node_memory_mb=node_memory_mb,deployment_versions=deployment_versions,job_id=job_id,
            terminal_delivery=terminal_delivery,node_encoding=node_encoding,dispatch=dispatch,
            reader=reader,fused_root=fused_root,merge_options=merge_options,time_exchange_objects=time_exchange_objects,
            root_continuation=root_continuation,dispatch_workers=dispatch_workers,
            observer_decode=observer_decode,profile_runtime=profile_runtime,
            dispatch_pacing=dispatch_pacing,dispatch_capacity=dispatch_capacity)
        from .plain_binding import bind, unbind
        return bind(result) if control_validation == 'binding' else unbind(result) if control_validation == 'rederive' else result
    if exchange_time is not None:
        if leaf_execution:
            raise NotAdmitted('CHUNK_OPTIONS', 'Chunk leaves require ordinary message transport')
        from .time_exchange_async import graph_for as exchange_graph
        result = exchange_graph(compilation,plan,source_manifest,exchange_time,memory_mb=memory_mb,
            node_memory_mb=node_memory_mb,deployment_versions=deployment_versions,job_id=job_id,
            terminal_delivery=terminal_delivery,node_encoding=node_encoding,dispatch=dispatch,
            reader=reader,fused_root=fused_root,merge_options=merge_options,time_exchange_objects=time_exchange_objects,
            root_continuation=root_continuation,dispatch_workers=dispatch_workers,
            observer_decode=observer_decode,profile_runtime=profile_runtime,
            dispatch_pacing=dispatch_pacing,dispatch_capacity=dispatch_capacity)
        from .plain_binding import bind, unbind
        return bind(result) if control_validation == 'binding' else unbind(result) if control_validation == 'rederive' else result
    if time_exchange_objects!='partition_objects':
        raise NotAdmitted('TIME_EXCHANGE_OPTIONS','Single objects require a time exchange')
    job_id = job_id or "obs-" + uuid.uuid4().hex
    reader = checked_reader(reader)
    reads = reader.pop('reads', None)       # per source, what the plan names of its objects (planned_reads)
    if dispatch not in ("sqs", "invoke"):
        raise NotAdmitted("DISPATCH", "Unknown task dispatch transport")
    if not job_id.startswith("obs-"):
        raise NotAdmitted("JOB_NAMESPACE", "Use the observation job namespace")
    if encode(compilation.layout) != source_manifest["layout"]:
        raise NotAdmitted("SOURCE_LAYOUT", "Source and compilation differ")
    # The time exchange passes the layout and sources its derivation has just validated against their snapshot
    # digest (time_tiling.refine_native_time), after checking that they are the manifest's.
    if not from_time_exchange and any(
        s.get("format") in ("native_scd2", "native_icp")
        for s in source_manifest["sources"].values()
    ):
        from .native_objects import validate_sources

        validate_sources(compilation.layout, source_manifest["sources"],
                         snapshot_digest=source_manifest.get("snapshot_digest"))
    if plan.fingerprint not in {p.fingerprint for p in compilation.plans}:
        raise NotAdmitted("PLAN", "Plan was not admitted")
    stages = {}
    node_stage = {}
    if node_encoding not in ('full','shared_summaries_v1'):
        raise NotAdmitted('GRAPH_ENCODING','Unknown node representation')
    definitions,summary_ids={},{}
    offset = 0

    def visit(node):
        level = 1 + max((visit(c) for c in node.children), default=-1)
        stage = f"observation-{offset + level:03d}"
        if from_time_exchange:
            # The time exchange replaces the alias stage by its producers and encodes the stages it keeps
            # once: it takes the plan nodes as they are.
            body=node
        elif node_encoding=='shared_summaries_v1':
            from .graph_codec import encode_node
            body=encode_node(node,definitions,summary_ids)
        else:body=encode(node)
        stages.setdefault(stage, []).append(body)
        node_stage[node.node] = stage
        return level

    # Plans whose final messages a later plan consumes (completed gate
    # witnesses) run first, as earlier stages of the same job; their node
    # names carry the scope so every task id stays unique in the graph.
    scopes, node_scope = {}, {}
    rounds = list(round_plans(compilation, plan))

    def located(roots):
        return {at: {"stage": node_stage[name], "task_id": name} for at, name in roots.items()}

    for scope, comp_s, plan_s, roots in reversed(rounds):
        if not scope:
            continue
        renamed = scoped(plan_s, scope)
        offset += 1 + visit(renamed)
        stack = [renamed]
        while stack:
            n = stack.pop()
            node_scope[n.node] = scope
            stack.extend(n.children)
        scopes[scope] = {
            "query": encode(comp_s.query),
            "query_id": query_id(comp_s.query),
            "observation_aware": bool(plan_s.compression),
            "observer_mode": comp_s.analysis.observer_mode,
            "side_roots": located(roots),
        }
        from .side_witness import is_witness_union
        if is_witness_union(comp_s, plan_s):
            scopes[scope]['witness_union_root'] = renamed.node
    visit(plan)
    if node_memory_mb is not None:
        node_memory_mb = dict(node_memory_mb)
        if any(type(t) is not int or t <= 0 for t in node_memory_mb.values()):
            raise NotAdmitted('MEMORY_TIERS', 'Positive memory tier required for every scoped graph node')
    merge_options = dict(merge_options or {})
    leaf_execution = dict(leaf_execution or {})
    for name, options in leaf_execution.items():
        from .streaming_io import BUFFER_BYTES
        if (name not in node_stage or not isinstance(options, dict)
                or options.get('mode') != 'chunked'
                or type(options.get('max_chunk_rows')) is not int or options['max_chunk_rows'] < 1
                or ('io_buffer_bytes' in options and (type(options['io_buffer_bytes']) is not int
                    or not 0 <= options['io_buffer_bytes'] <= BUFFER_BYTES))
                or set(options) - {'mode', 'max_chunk_rows', 'io_buffer_bytes'}):
            # No ordering catalog option; key order is checked while streaming.
            raise NotAdmitted('CHUNK_OPTIONS', 'Chunk options must name a graph task and positive row target')
    for name, options in merge_options.items():
        if name not in node_stage or not isinstance(options, dict) or set(options) - {"batch_rows", "require_streaming"}:
            raise NotAdmitted("MERGE_OPTIONS", "Merge options must name a graph node and supported execution knobs")
        if "batch_rows" in options and (type(options["batch_rows"]) is not int or options["batch_rows"] < 1):
            raise NotAdmitted("MERGE_OPTIONS", "Positive integer merge batch size required")
        if "require_streaming" in options and type(options["require_streaming"]) is not bool:
            raise NotAdmitted("MERGE_OPTIONS", "require_streaming must be Boolean")
    rounds_document = (
        {"scopes": scopes, "node_scope": node_scope, "side_roots": located(rounds[0][3])}
        if scopes
        else {}
    )
    from .terminal_delivery import eligible, delivery_kind

    if terminal_delivery not in ("materialized", "snapshot_equivalent", "ready_union"):
        raise NotAdmitted("TERMINAL_DELIVERY", "Unknown return contract")
    removable = eligible(compilation.query, compilation.layout, plan)
    union = (terminal_delivery == 'snapshot_equivalent' and removable
             or terminal_delivery == 'ready_union' and delivery_kind(compilation.query, compilation.layout, plan) is not None)
    if terminal_delivery == "ready_union" and not union:
        raise NotAdmitted("TERMINAL_DELIVERY", "The result still needs computation")
    if union:
        if root_continuation:
            raise NotAdmitted("TERMINAL_DELIVERY", "A ready union has no root continuation")
        fused_root = False
        if removable:
            last = node_stage.pop(plan.node)
            if len(stages[last]) != 1:
                raise NotAdmitted(
                    "TERMINAL_DELIVERY", "Terminal stage is not an isolated ready merge"
                )
            del stages[last]
            if node_memory_mb is not None:
                node_memory_mb.pop(plan.node, None)
    if node_memory_mb is not None and set(node_memory_mb) != set(node_stage):
        raise NotAdmitted('MEMORY_TIERS', 'Memory tier map must cover exactly the scoped graph nodes')
    if deployment_versions is not None:
        deployment_versions = {str(k): str(v) for k, v in deployment_versions.items()}
        used = set((node_memory_mb or {}).values()) or {memory_mb}
        if (any(str(t) not in deployment_versions for t in used)
                or any(not v.isdecimal() or int(v) < 1 for v in deployment_versions.values())):
            raise NotAdmitted('DEPLOYMENT_VERSIONS', 'Every worker tier requires a published numeric version')
    graph = {
        **({'node_memory_mb': node_memory_mb} if node_memory_mb is not None else {}),
        **({'deployment_versions': deployment_versions} if deployment_versions is not None else {}),
        **({'read_bundle_sizes': list(compilation.read_bundle_sizes)} if compilation.read_bundle_sizes else {}),
        **({"merge_options": merge_options} if merge_options else {}),
        **({'leaf_execution': leaf_execution} if leaf_execution else {}),
        **({'node_encoding':node_encoding,'summary_definitions':definitions}
           if node_encoding!='full' else {}),
        **rounds_document,
        # The submit endpoint recompiles with the client's candidate space.
        "witness_rounds": compilation.witness_rounds,
        "job_id": job_id,
        "query_id": query_id(compilation.query),
        "query": encode(compilation.query),
        "layout": encode(compilation.layout),
        "sources": with_planned_reads(source_manifest["sources"], reads),
        "stages": stages,
        "node_stage": node_stage,
        "plan_id": plan.fingerprint,
        "root": plan.node,
        "terminal_union": encode(plan) if union else None,
        "terminal_delivery": "ready_union" if union else "materialized",
        "dispatch": dispatch,
        "counter_stripes": stage_stripes(stages, union=union),
        "reader": reader,
        "fused_root": bool(fused_root),
        "memory_mb": memory_mb,
        "observation_aware": bool(plan.compression),
        "observer_mode": compilation.analysis.observer_mode,
        "layout_inputs": list(compilation.layout.inputs),
        "runtime_mode": "async_dag_remote",
        "submitted_at_epoch_s": time(),
    }
    from .root_continuation import configure
    from .runtime_options import configure as runtime_options
    return runtime_options(configure(graph,root_continuation),dispatch_workers=dispatch_workers,
                           observer_decode=observer_decode,profile_runtime=profile_runtime,
                           dispatch_pacing=dispatch_pacing,dispatch_capacity=dispatch_capacity,
                           control_validation=control_validation)


def task_memory_mb(graph, task_id):
    """Legacy graphs retain their uniform tier; tiered graphs require coverage."""
    tiers = graph.get('node_memory_mb')
    return graph['memory_mb'] if tiers is None else tiers[task_id]


def with_documents(messages, frames):
    """Messages whose tasks have a stored frame in `frames` carry it (base64)."""
    import base64
    return [replace(m, task_document=base64.b64encode(frames[m.task_id]).decode()) if m.task_id in frames else m
            for m in messages]


def message_document(message):
    """The stored frame bytes a task message carries, or None."""
    if getattr(message, 'task_document', None) is None:
        return None
    import base64
    import binascii
    try:
        return base64.b64decode(message.task_document, validate=True)
    except (binascii.Error, ValueError) as error:
        raise NotAdmitted('GRAPH_TRANSPORT', 'Invalid task document encoding') from error


def task_message(graph, stage, task_id, reference):
    return QueueMessage(graph['job_id'], stage, task_id, reference,
                        memory_mb=task_memory_mb(graph, task_id) if 'node_memory_mb' in graph else None,
                        approved_graph_sha256=reference['sha256'] if graph.get('graph_validation')=='identity' else None)


# A small stage can share one ledger. Every commit rewrites the item, so large stages use separate
# counters.
from .key_exchange_graph import SMALL_STAGE_TASKS, stage_stripes  # noqa: E402 - 16


def stripe_expected(task_ids, stripes):
    """{stripe: task count} of a striped stage's task ids (the commit's _stage_counter_stripe)."""
    from collections import Counter
    from vivace.lambda_exec.dag_async import _stage_counter_stripe
    return dict(Counter(_stage_counter_stripe(task, stripes) for task in task_ids))


def record_stripe(graph, stage, jobs, task_id):
    """Record a completion before transferring the available slot to a pending task."""
    if "counter_stripes" not in graph or arrivals_of(graph, stage, jobs) is not None:
        return
    stripes = counter_stripes_for(graph, stage)
    expected = {encoded_node_id(n) for n in graph["stages"][stage]}
    if stripes > 1 and task_id in expected:
        jobs.close_stripe(job_id=graph["job_id"], stage_id=stage, task_id=task_id, counter_stripes=stripes,
                          stripe_expected=stripe_expected(expected, stripes))


def counter_stripes_for(graph, stage):
    """Completion counters of a stage with at most SMALL_STAGE_TASKS tasks live
    on one partition key, so a task learns the stage's progress with one small
    read; wider stages keep the striped counters that E7-scale fan-out needs."""
    recorded = graph.get("counter_stripes", {}).get(stage)
    if recorded is not None:
        return int(recorded)
    return 1 if len(graph["stages"][stage]) <= SMALL_STAGE_TASKS else 64


def task_queue_for(graph, queue):
    """Physical dispatch is a graph property; routers expose one queue per transport."""
    if hasattr(queue, "for_dispatch"):
        queue = queue.for_dispatch(graph.get("dispatch", "sqs"))
    if graph.get('deployment_versions') and hasattr(queue, 'versions_by_memory_mb'):
        queue.versions_by_memory_mb = {int(k): str(v) for k, v in graph['deployment_versions'].items()}
    if hasattr(queue, 'wave_kind'):
        # A call that is answered when its task ends starts the task at once; one that Lambda queues (Event) starts it
        # 60 to 70 ms later (measured 12/22: from the end of the closing task's work to the median start 48 and 117 ms).
        queue.wave_kind = (graph.get('reader') or {}).get('wave_kind', 'RequestResponse')
    if 'dispatch_workers' in graph and getattr(queue,'supports_dispatch_workers',False):
        from .dispatch import DispatchWidthQueue
        queue = DispatchWidthQueue(queue,graph['dispatch_workers'])
    return queue


INLINE_GRAPH_MAX_BYTES = 180_000  # asynchronous invoke payloads are capped at 256KB


def _enqueue(queue, pairs, document):
    """Queue tasks; a transport that accepts the stored graph bytes gets them.

    Only a transport that carries task extras (direct invoke) keeps a message's
    task_document and carried_inputs; queue transports get the plain message.
    """
    if not getattr(queue, "carries_task_extras", False):
        pairs = [(m.without_extras() if isinstance(m, QueueMessage) else m, t) for m, t in pairs]
    if document is not None and len(document) <= INLINE_GRAPH_MAX_BYTES and getattr(queue, "inline_graph", False):
        queue.enqueue_many(pairs, graph_document=document)
    else:
        queue.enqueue_many(pairs)


def _stored_graph(graph, graph_transport, graph_compression):
    """Return the stored graph's name, payload, extra objects, encoding and compression time."""
    from . import graph_parts
    from .codec import compress_control
    from .graph_transport import encode_graph, PARTS, DICTIONARY_V2
    job = graph["job_id"]
    if graph_transport == PARTS and not isinstance(graph, graph_parts.SplitGraph) and graph_parts.eligible(graph):
        began = perf_counter()
        core, parts = graph_parts.split(graph)
        split_graph = graph_parts.SplitGraph(core)
        split_graph.parts = {task: json_bytes(part) for task, part in parts.items()}
        graph = split_graph
        split_seconds = perf_counter() - began
    else:
        split_seconds = 0.
    if isinstance(graph, graph_parts.SplitGraph):
        name, document, parts_name, parts_body, stored = graph_parts.stored_documents(graph)
        encoding = dict(wire_format=PARTS, graph_json_bytes=stored['store_core_json_bytes'],
                        graph_serialize_seconds=stored['store_core_serialize_seconds'] + split_seconds,
                        source_dictionary_seconds=0., source_dictionary_values=0, task_documents=stored)
        return (name, document, [(parts_name, parts_body)], encoding, len(document),
                stored['store_parts_compress_seconds'] + stored['store_core_compress_seconds'], graph)
    xz = graph_transport == PARTS or graph_compression == 'xz'
    body, encoding = encode_graph(graph, DICTIONARY_V2 if graph_transport == PARTS else graph_transport)
    # The stored object is the deterministic compression of the same bytes;
    # its reference (key, digest) is known before the put completes, so the
    # graph put, the job row and the stage rows are written concurrently and
    # all are durable before the first task is dispatched.
    name = f"jobs/{job}/graph.json"
    compressed = perf_counter()
    if xz:
        name, document = name + '.xz', graph_parts.compress(body)
    elif encoding['wire_format'] == 'source_dictionary_v1':
        import gzip
        name, document = name+'.gz', gzip.compress(body,compresslevel=1,mtime=0)
    else:
        name, document = compress_control(name, body)
    compressed_seconds = perf_counter()-compressed
    if graph.get('graph_validation') == 'identity':
        # A second submit for the same job cannot overwrite its approved object
        # before the insert-only job record rejects the duplicate job ID.
        suffix = next((s for s in ('.gz', '.xz', '.zz') if name.endswith(s)), '')
        name = f"jobs/{job}/graph.{sha256(document).hexdigest()}.json{suffix}"
    return name, document, [], encoding, len(body), compressed_seconds, graph


def submit(graph, store, jobs, queue, *, graph_transport='plain_json', profile=None, _graph_certified=False,
           graph_compression=None, stored_document=None):
    """Store the approved graph and job records, then dispatch the first stage. A client may supply
    the encoded document to avoid serializing it again."""
    from concurrent.futures import ThreadPoolExecutor

    job = graph["job_id"]
    if graph.get('graph_validation') == 'identity' and not _graph_certified:
        from .key_exchange_async import certify_graph
        from .key_exchange_graph import certify_submission
        from .runtime_options import collector_paused
        with collector_paused():
            certify_submission(graph, certify_graph)
    queue = task_queue_for(graph, queue)
    began = perf_counter()
    if stored_document is not None:
        if graph.get('kind') or graph.get('graph_validation') == 'identity':
            raise NotAdmitted('GRAPH_TRANSPORT', 'Only ordinary graphs are stored as submitted')
        document, received = stored_document
        stored_name, extra, compressed_seconds = f"jobs/{job}/graph.json.xz", [], 0.
        encoding = dict(graph_serialize_seconds=0., source_dictionary_seconds=0.,
                        graph_json_bytes=received.get('graph_json_bytes'), wire_format=received['wire_format'])
        body_bytes = received.get('graph_wire_json_bytes')
    else:
        stored_name, document, extra, encoding, body_bytes, compressed_seconds, graph = _stored_graph(
            graph, graph_transport, graph_compression)
    # Already-compressed names bypass ObjectStore's compression in both calls.
    # Reference verification and the durable-before-dispatch barrier stay intact.
    hashed = perf_counter()
    reference = store.reference(stored_name, document)
    extra_references = [store.reference(n, b) for n, b in extra]
    hashed_seconds = perf_counter()-hashed
    first = min(graph["stages"])
    stages = graph["stages"]
    writes = {}
    def timed(label, method, *args, **kwargs):
        started=perf_counter()
        try:return method(*args,**kwargs)
        finally:writes[label]=perf_counter()-started
    pairs = [(task_message(graph, first, encoded_node_id(node), reference), task_memory_mb(graph, encoded_node_id(node)))
             for node in stages[first]]
    if getattr(graph, 'frames', None) and getattr(queue, 'carries_task_extras', False):
        # The control holds every stored frame: each first-stage task gets its own.
        pairs = [(m, t) for m, t in zip(with_documents([m for m, _ in pairs], graph.frames),
                                        (t for _, t in pairs))]
    pacers = []
    if graph.get('dispatch_pacing'):
        from .dispatch_pacing import first_wave, create as create_pacers
        pairs, pacers = first_wave(graph, first, pairs)
    persisted = perf_counter()
    with ThreadPoolExecutor(max_workers=2 + len(extra) + len(stages) + bool(pacers)) as pool:
        put = pool.submit(timed, 'graph_put', store.put, stored_name, document)
        extra_puts = [pool.submit(timed, 'graph_parts_put', store.put, n, b) for n, b in extra]
        job_row = pool.submit(
            timed, 'job_record', jobs.create_job,
            job_id=job,
            request_manifest_uri=uri(store, reference["key"]),
            plan_manifest_uri=uri(store, reference["key"]),
            expected_worker_count=len(stages[first]),
            has_merge_tasks=len(stages) > 1,
        )
        stage_rows = [
            pool.submit(
                timed, 'stage/'+stage, jobs.create_stage,
                job_id=job, stage_id=stage, expected_task_count=len(nodes),
                counter_stripes=counter_stripes_for(graph, stage),
            )
            for stage, nodes in stages.items()
        ]
        paced = pool.submit(timed, 'dispatch_pacers', create_pacers, graph, pacers, jobs) if pacers else None
        stored = put.result()
        extra_stored = [f.result() for f in extra_puts]
        job_row.result()
        for row in stage_rows:
            row.result()
        if paced is not None:
            paced.result()
    if stored != reference or extra_stored != extra_references:
        raise NotAdmitted("GRAPH_REFERENCE", "Stored graph reference differs from its computed reference")
    persisted_seconds = perf_counter()-persisted
    dispatch_epoch_s = time()
    dispatched = perf_counter()
    _enqueue(queue, pairs, document)
    if profile is not None:
        profile.update(store_graph_serialize_seconds=encoding['graph_serialize_seconds'],
            store_graph_dictionary_seconds=encoding['source_dictionary_seconds'],
            store_graph_gzip_seconds=compressed_seconds,store_graph_hash_seconds=hashed_seconds,
            store_graph_json_bytes=encoding['graph_json_bytes'],store_graph_wire_json_bytes=body_bytes,
            store_graph_bytes=len(document),store_graph_wire_format=encoding['wire_format'],
            store_graph_compression=('xz' if stored_name.endswith('.xz') else 'zlib' if stored_name.endswith('.zz')
                                     else 'gzip' if stored_name.endswith('.gz')
                                     else 'none'),
            store_graph_as_submitted=stored_document is not None,
            **({'store_task_documents': encoding['task_documents'],
                'graph_parts_put_seconds': writes['graph_parts_put']} if extra else {}),
            graph_put_seconds=writes['graph_put'],job_record_seconds=writes['job_record'],
            stage_record_seconds={stage:writes['stage/'+stage] for stage in stages},
            record_persistence_seconds=persisted_seconds,task_record_writes_at_submit=0,
            first_stage_tasks=len(stages[first]),dispatch_workers=getattr(queue,'max_workers',None),
            first_dispatch_seconds=perf_counter()-dispatched,store_and_dispatch_seconds=perf_counter()-began,
            **({'first_dispatch': queue.take_dispatch()} if getattr(queue, 'last_dispatch', None) else {}))
        if graph.get('dispatch_pacing'):
            from .dispatch_pacing import rule, submit_profile
            profile['dispatch_pacing_rule'] = rule(graph)
            if pacers:
                profile.update(first_stage_dispatched=len(pairs),dispatch_pacing=submit_profile(pacers),
                               dispatch_pacer_seconds=writes['dispatch_pacers'])
        # The first dispatch on the epoch clock (its end from the recorded wall time).
        profile.update(first_dispatch_started_epoch_s=dispatch_epoch_s,
                       first_dispatch_finished_epoch_s=dispatch_epoch_s + profile['first_dispatch_seconds'])
    return reference


def prewarm_after_submit(graph, queue, request, profile=None):
    """Prepare the second stage after submitting the first stage."""
    if request is None:
        return None
    from .prewarm import after_first_wave
    record = after_first_wave(graph, task_queue_for(graph, queue), request,
                              dispatch_epoch_s=(profile or {}).get('first_dispatch_started_epoch_s'))
    if profile is not None:
        profile['prewarm'] = record
    return record


class StageAhead:
    """What closing a stage will need, fetched while the task still computes.

    Any task of a stage may be the one that closes it and starts the next stage. Where that stage has several tasks,
    every task therefore reads their documents (one ranged GET) and has a connection to Lambda open by the time it
    commits. Both are best effort: what is missing or failed is asked for when the stage closes.
    """

    def __init__(self, graph, stage, store):
        from concurrent.futures import ThreadPoolExecutor
        self.stage, self.documents, self.connections, self.pool = None, None, None, None
        order = sorted(graph['stages'])
        following = order[order.index(stage) + 1] if stage != order[-1] else None
        if following is None or len(graph['stages'][following]) < 2 or graph.get('dispatch') != 'invoke':
            return
        self.stage = following
        self.pool = ThreadPoolExecutor(max_workers=2)
        if graph.get('task_documents') is not None:
            from .graph_parts import frames_span, stage_frames
            start, stop = frames_span(graph, following)
            store.gets += 1                     # counted here: this thread owns the task's counters
            store.read_bytes += stop - start
            self.documents = self.pool.submit(stage_frames, store, graph, following, count=False)
        if os.environ.get('AWS_LAMBDA_FUNCTION_NAME'):
            from . import wave_calls
            self.connections = self.pool.submit(
                wave_calls.PROCESS.open, wave_calls.connections_for(len(graph['stages'][following])))

    def frames(self, graph, stage, store):
        """`graph_parts.stage_frames` of the stage that follows, from the read made ahead where it succeeded."""
        from .graph_parts import stage_frames
        if self.documents is not None and stage == self.stage:
            try:
                return self.documents.result()
            except Exception:  # noqa: BLE001 - read again below, where a failure is the closer's own
                pass
        return stage_frames(store, graph, stage)

    def ready(self):
        """Wait for a connection that is still being opened."""
        if self.connections is not None:
            self.connections.exception()

    def close(self):
        """No thread of this task outlives its invocation."""
        if self.pool is not None:
            self.pool.shutdown(wait=True)


ARRIVAL_WAIT_SECONDS = 5.       # for the commits of tasks that are on the list of arrivals


def arrivals_of(graph, stage, jobs):
    """{task id: position} where the tasks of a striped stage arrive on a list beside their commits, else None."""
    if (counter_stripes_for(graph, stage) < 2 or "counter_stripes" not in graph
            or getattr(type(jobs), 'arrive', AsyncJobStore.arrive) is AsyncJobStore.arrive
            or not (graph.get('reader') or {}).get('commit_beside', 1)):
        return None
    return {encoded_node_id(n): i for i, n in enumerate(graph["stages"][stage])}


def commit_arriving(graph, commit, jobs, positions, owner):
    """(whether this attempt committed the task, what the last task to arrive has of its closed stage or False).

    A commit was a transaction of the task's record and its stripe's counter; reading the counters, joining the closed
    stripes and asking for the lease and the commits followed it one after another. Here the record is one write and
    the arrival one update beside it. The last task to arrive asks for the lease and for the other commits while its
    own is written; it returns when that is durable, so nothing of the next stage is sent before every commit of this
    one can be read. Where the last task dies in between, the redelivery or the failure record counts the commits.
    """
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep
    job, stage, task = commit.job_id, commit.stage_id, commit.task_id
    with ThreadPoolExecutor(max_workers=1) as pool:
        writing = pool.submit(jobs.commit_task_record, commit)
        if jobs.arrive(job_id=job, stage_id=stage, position=positions[task]) < len(positions):
            return writing.result(), False
        others = set(positions) - {task}
        epoch, commits = _claim_closed_stage(jobs, job, stage, others, owner, int(time()), count=len(positions))
        committed = writing.result()
    if epoch is None:
        return committed, False
    limit, missing = perf_counter() + ARRIVAL_WAIT_SECONDS, others - {c['task_id'] for c in commits}
    if not committed:
        missing.add(task)           # another delivery of this task committed it: its outputs count
    while missing:
        found = jobs.get_task_outputs(job_id=job, stage_id=stage, task_ids=sorted(missing))
        commits += found
        missing -= {c['task_id'] for c in found}
        if missing:
            if perf_counter() > limit:
                break               # `advance` rejects the incomplete set
            sleep(.004)
    if committed:
        commits.append(dict(job_id=job, stage_id=stage, task_id=task, status=commit.status, attempt=commit.attempt,
                            outputs=json.loads(json.dumps({name: ref.to_dict() for name, ref in commit.outputs.items()})),
                            metrics={}))
    return committed, (epoch, sorted(commits, key=lambda c: c['task_id']))


def _claim_closed_stage(jobs, job, stage, expected, owner, now, count=None):
    """(schedule epoch, commits) of a stage whose tasks have all committed; (None, None) without the lease.

    More than one task may find the stage closed; the lease admits one of them.
    """
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        reading = pool.submit(jobs.get_task_outputs, job_id=job, stage_id=stage, task_ids=sorted(expected))
        epoch = jobs.claim_next_stage_schedule(
            job_id=job, stage_id=stage, owner=owner, now_epoch_s=now, lease_until_epoch_s=now + 60,
            completed_task_count=len(expected) if count is None else count,
        )
        return (None, None) if epoch is None else (epoch, reading.result())


def advance(
    graph, graph_ref, stage, store, jobs, queue, *, lease_owner, invocation_id=None, graph_document=None,
    completed=None, entries=None, task_handler=None,
    current_memory_mb=None,
    committed=None, current_task_id=None, succeeded=False, ahead=None, arrival=None,
):
    """Close the stage if every task of it has committed, and start the next one (or finish the job).

    `succeeded`: this invocation has just committed `current_task_id` successfully.
    `ahead`: the `StageAhead` this task started when it began.
    `arrival`: what `commit_arriving` found: False for a task that was not the last one of its stage, else the
    lease and the commits of the closed stage; None where the task did not commit in this call.
    """
    if arrival is False:
        return
    job = graph["job_id"]
    queue = task_queue_for(graph, queue)
    expected = {encoded_node_id(n) for n in graph["stages"][stage]}
    from .root_continuation import predecessor
    closing_root=predecessor(graph,stage)
    # The ledger's own update names the closer; a striped stage's is the task that gets the schedule lease below.
    if (closing_root and counter_stripes_for(graph,stage)==1
            and (committed is not True or completed!=len(expected))):
        return
    now = int(time())
    if arrival is not None:
        epoch, commits = arrival
    elif completed is not None and entries is not None:
        # Ledger stage: the commit already returned the stage's count and every
        # committed task's outputs. A task that did not close the barrier is
        # done; the one that did takes the lease in one update and needs no
        # further read of the stage row or of the commits.
        if completed < len(expected):
            return
        epoch = jobs.claim_next_stage_schedule(
            job_id=job, stage_id=stage, owner=lease_owner, now_epoch_s=now,
            lease_until_epoch_s=now + 60, completed_task_count=len(expected),
        )
        if epoch is None:
            return
        commits = [entries[t] for t in sorted(expected) if t in entries]
    else:
        closed = False
        if "counter_stripes" in graph:
            # Striped stage: a task that did not complete the stage learns so
            # from the completion counters alone; only the closer folds the row.
            stripes = counter_stripes_for(graph, stage)
            if arrivals_of(graph, stage, jobs) is not None:
                # a redelivery or a recovery: the tasks have no counter, their commits are counted
                closed = len(jobs.get_task_outputs(job_id=job, stage_id=stage, task_ids=sorted(expected))) == len(expected)
                if not closed:
                    return
            elif stripes > 1 and current_task_id in expected:
                # Check the stripe selected by the same hash as the graph builder.
                if not jobs.close_stripe(job_id=job, stage_id=stage, task_id=current_task_id,
                                         counter_stripes=stripes, stripe_expected=stripe_expected(expected, stripes),
                                         committed=succeeded):
                    return
                closed = True
            else:
                done = jobs.completed_task_count(job_id=job, stage_id=stage, counter_stripes=stripes)
                if done < len(expected):
                    return
        if closed:
            # every stripe holds all of its tasks' successful commits, so the stage's count is known, as a
            # ledger's closer knows it. The lease (its condition refuses a failed or scheduled stage) and the commits
            # are asked for together; before, the stage row, all the counters, an update of the row, the lease and
            # the commits were five requests in a row.
            epoch, commits = _claim_closed_stage(jobs, job, stage, expected, lease_owner, now)
            if epoch is None:
                return
        else:
            # The DynamoDB store commits to striped counters. get_stage folds those
            # counters into the stage row before the schedule lease can be acquired.
            status = jobs.get_stage(job_id=job, stage_id=stage)
            if status.get("status") == "failed" or int(status["completed_task_count"]) != int(
                status["expected_task_count"]
            ):
                return
            epoch = jobs.claim_next_stage_schedule(
                job_id=job,
                stage_id=stage,
                owner=lease_owner,
                now_epoch_s=now,
                lease_until_epoch_s=now + 60,
            )
            if epoch is None:
                return
            commits = jobs.get_task_commits(
                job_id=job, stage_id=stage, task_ids=sorted(expected)
            )
    if {c["task_id"] for c in commits} != expected or any(
        c["status"] != "ok" for c in commits
    ):
        raise NotAdmitted(
            "COMPLETION_SET",
            "Barrier commits do not match the expected successful contributors",
        )
    stages = sorted(graph["stages"])
    index = stages.index(stage)
    if graph.get('exchange_key') and index + 1 < len(stages):
        from .bucket_exchange_async import producer_stage, barrier_violation, BOUND_ERROR
        if stage == producer_stage(graph):
            # The committed part rows of every key-bucket reducer against the planner's memory
            # inequality, before any reducer is dispatched.
            violation = barrier_violation(graph, commits)
            if violation is not None:
                following = stages[index + 1]
                jobs.commit_task_once(AsyncTaskCommit(job, following, violation['reducer'], 0, 'failed', {}, '',
                    {'key_bucket_guard': violation, 'lambda_request_id': invocation_id},
                    datetime.now(timezone.utc).isoformat(), {'code': BOUND_ERROR, 'detail': violation['detail']},
                    counter_stripes=counter_stripes_for(graph, following)))
                if not jobs.complete_next_stage_schedule(job_id=job, stage_id=stage, owner=lease_owner, epoch=epoch):
                    raise RuntimeError("Stage scheduling lease expired before the bucket guard failure")
                return
    if index + 1 < len(stages):
        following = stages[index + 1]
        messages = [
            task_message(graph, following, encoded_node_id(node), graph_ref)
            for node in graph["stages"][following]
        ]
        if closing_root and task_memory_mb(graph,messages[0].task_id)<=current_memory_mb:
            continuation=dict(task_id=current_task_id,memory_mb=current_memory_mb)
            print(json.dumps({'root_in_place':dict(job_id=job,task_id=graph['root'],
                predecessor=current_task_id,lambda_request_id=invocation_id,memory_mb=current_memory_mb)}),flush=True)
            try:
                # The root takes the commits this closer holds, as a fused root does.
                root=replace(messages[0],carried_inputs={c['task_id']:c['outputs'] for c in commits})
                (task_handler or handle_task)(root,store,jobs,queue,invocation_id=invocation_id,
                    graph_document=graph_document,continuation=continuation)
            except Exception as error:
                fail_root(graph,messages[0],jobs,error,invocation_id=invocation_id)
            if not jobs.complete_next_stage_schedule(job_id=job,stage_id=stage,owner=lease_owner,epoch=epoch):
                raise RuntimeError('Root continuation lost its scheduling lease')
            return
        same_tier = (len(messages) == 1 and ('node_memory_mb' not in graph
                     or task_memory_mb(graph, messages[0].task_id) == current_memory_mb))
        if len(messages) == 1 and graph.get("fused_root", True) and same_tier and not graph.get('root_continuation'):
            # The final task can run inside the invocation that closes the previous stage if its memory
            # allocation permits it.
            root = replace(messages[0], carried_inputs={c["task_id"]: c["outputs"] for c in commits})
            (task_handler or handle_task)(root, store, jobs, queue, invocation_id=invocation_id, graph_document=graph_document)
            return
        if getattr(queue, 'carries_task_extras', False):
            frames = None
            if graph.get('task_documents') is not None:
                # One range read of the next stage's frames; each task message then carries its own
                # frame instead of every task reading it.
                from .graph_parts import stage_frames
                frames = (ahead.frames(graph, following, store) if ahead is not None
                          else stage_frames(store, graph, following))
                messages = with_documents(messages, frames)
            # The commits this closer holds travel to the tasks that read them.
            from .task_inputs import carry
            messages = carry(graph, stage, messages, commits, frames)
        pairs = [(m, task_memory_mb(graph, m.task_id)) for m in messages]
        if graph.get('dispatch_pacing'):
            from .dispatch_pacing import first_wave, create as create_pacers
            pairs, pacers = first_wave(graph, following, pairs)
            create_pacers(graph, pacers, jobs)
        if ahead is not None:
            ahead.ready()
        _enqueue(queue, pairs, graph_document)
        if graph.get('dispatch_pacing') and current_task_id is not None:
            # The first wave left this invocation's own slot free of a task of
            # its tier (dispatch_pacing `held`): run the first pending one here.
            from .paced_dispatch import closer_successor
            claimed = closer_successor(graph, following, current_task_id, current_memory_mb, graph_ref, jobs)
            if claimed is not None:
                claimed['document'] = graph_document
                # The claimed task runs here with the extras its message would carry.
                built = {m.task_id: m for m in messages}
                claimed['message'] = built.get(claimed['message'].task_id, claimed['message'])
            return claimed
    else:
        if graph.get("terminal_union") is not None:
            from .terminal_delivery import write_union, producers
            from .planner import Compilation
            from .analysis import analyze

            q, spec, root = (
                decode(graph["query"]),
                decode(graph["layout"]),
                decode(graph["terminal_union"]),
            )
            compilation = Compilation(
                q,
                spec,
                [],
                [],
                analyze(
                    q,
                    enabled=graph["observation_aware"],
                    observer_mode=graph.get("observer_mode", "finite"),
                ),
            )
            by_task = {c["task_id"]: c for c in commits}
            ref = write_union(
                compilation,
                root,
                store,
                [
                    object_reference(store, by_task[c.node]["outputs"]["message"])
                    for c in producers(root)
                ],
                f"jobs/{job}/final_union",
            )
            final = exchange_reference(store, ref, root.node).to_dict()
        else:
            final = next(c for c in commits if c["task_id"] == graph["root"])[
                "outputs"
            ]["message"]
        result = {
            "output": object_reference(store, final),
            "query_id": graph["query_id"],
            "plan_id": graph["plan_id"],
            "runtime_mode": graph["runtime_mode"],
            "terminal_delivery": graph.get("terminal_delivery", "materialized"),
            "elapsed_seconds": time() - graph["submitted_at_epoch_s"],
        }
        # The result manifest is a convenience copy of the job row's final
        # reference; it is written concurrently with the completion mark and
        # the lease bookkeeping, all joined before this invocation returns.
        from concurrent.futures import ThreadPoolExecutor

        result_name = f"jobs/{job}/result.json"
        result_body = json_bytes(result)
        with ThreadPoolExecutor(max_workers=3) as pool:
            manifest = pool.submit(store.put, result_name, result_body)
            marked = pool.submit(
                jobs.mark_job_complete,
                job_id=job,
                result_manifest_uri=uri(store, store.reference(result_name, result_body)["key"]),
                final_results={"message": final},
            )
            released = pool.submit(
                jobs.complete_next_stage_schedule, job_id=job, stage_id=stage, owner=lease_owner, epoch=epoch
            )
            manifest.result()
            marked.result()
            if not released.result():
                raise RuntimeError("Stage scheduling lease expired before completion")
        return
    if not jobs.complete_next_stage_schedule(
        job_id=job, stage_id=stage, owner=lease_owner, epoch=epoch
    ):
        raise RuntimeError("Stage scheduling lease expired before completion")


def fail_root(graph,message,jobs,error,*,invocation_id=None):
    """An in-place failure is terminal; never enqueue the root as a rescue."""
    task=message.task_id
    if jobs.has_task_commit(job_id=graph['job_id'],stage_id=message.stage_id,task_id=task):
        # Keep an already-published root result immutable. A separate failure
        # receipt settles a failure between its commit and job completion.
        task+='~continuation_failure'
    return jobs.commit_task_once(AsyncTaskCommit(graph['job_id'],message.stage_id,task,
        message.attempt,'failed',{},'',{'execution_path_grade':'root_in_place',
            'root_task_id':message.task_id,'lambda_request_id':invocation_id},datetime.now(timezone.utc).isoformat(),
        {'code':getattr(error,'code','ROOT_CONTINUATION_FAILED'),
         'detail':getattr(error,'detail',str(error))},counter_stripes=1))


def commit_result(graph,commit,jobs):
    from .root_continuation import predecessor,check_ledger_entry
    if commit.status=='ok' and predecessor(graph,commit.stage_id) and counter_stripes_for(graph,commit.stage_id)==1:
        try:check_ledger_entry(graph,commit)
        except NotAdmitted as error:
            commit=replace(commit,status='error',outputs={},error=dict(code=error.code,detail=error.detail))
        else:return jobs.commit_root_predecessor(commit)
    if commit.status=='ok' and counter_stripes_for(graph,commit.stage_id)==1:
        return jobs.commit_task_ledger(commit)
    return jobs.commit_task_once(commit),None,None


def handle_task(message, store, jobs, queue, *, invocation_id=None, graph_document=None,continuation=None,
                pacing=None, remaining_ms=None):
    """Run a delivered task; a paced stage tier then runs its claimed successors in place."""
    report = _handle_task(message, store, jobs, queue, invocation_id=invocation_id, graph_document=graph_document,
                          continuation=continuation, pacing=pacing)
    following = report.pop('paced_next', None)
    if following is None:
        return report
    from .paced_dispatch import run_successors
    document = following['document']
    return run_successors(report, following, lambda next_message, pacing: _handle_task(
        next_message, store, jobs, queue, invocation_id=invocation_id, graph_document=document, pacing=pacing),
        queue, document=document, remaining_ms=remaining_ms)


def _handle_task(message, store, jobs, queue, *, invocation_id=None, graph_document=None,continuation=None,
                 pacing=None):
    started = perf_counter()
    started_cpu = process_time()
    requests = getattr(store, 'requests', None)
    request_mark = requests.mark() if requests is not None else None
    graph, graph_document, graph_metrics = read_worker_graph(store, message.graph_ref, graph_document)
    if graph.get('kind') in ('runtime_key_exchange_v1','runtime_broadcast_exchange_v1'):
        from .key_exchange_async import handle_task as exchange_task
        return exchange_task(message, store, jobs, queue, invocation_id=invocation_id,
            loaded=(graph, graph_document, graph_metrics), started=started,continuation=continuation,
            pacing=pacing, started_cpu=started_cpu, request_mark=request_mark)
    job = graph["job_id"]
    if message.job_id != job or not job.startswith("obs-"):
        raise NotAdmitted("JOB_IDENTITY", "Message does not match its graph")
    if message.stage_id not in graph["stages"]:
        raise NotAdmitted("STAGE_IDENTITY", "Unknown stage")
    if graph.get('task_documents') is not None:
        from .graph_parts import task_view
        graph, part_metrics = task_view(store, graph, message.task_id, message_document(message))
        graph_metrics = {**graph_metrics, **part_metrics}
        # Keep document decoding in the existing fixed graph-load timer.
        graph_metrics['graph_load_seconds'] += part_metrics.get('graph_part_seconds', 0.)
    node = select_task_node(graph["stages"][message.stage_id], message.task_id,graph.get('summary_definitions'))
    requested_memory = task_memory_mb(graph, node.node)
    from .root_continuation import physical_memory,annotate as annotate_continuation
    actual_tier=physical_memory(graph,message,continuation)
    # Emit identity before reading inputs: an OOM may leave no task commit.
    # The runner can still bind its Lambda REPORT to the attempted graph node.
    if invocation_id:
        print(json.dumps({"observation_task_start": {
            "job_id": job, "task_id": node.node, "stage_id": message.stage_id,
            "lambda_request_id": invocation_id,
        }}, separators=(",", ":")), flush=True)
    owner = invocation_id or uuid.uuid4().hex
    committed=False
    ahead = StageAhead(graph, message.stage_id, store)
    from .aws_connections import barrier_ahead
    barrier_ahead(jobs)
    if not node.children:
        from .s3_store import open_ahead
        open_ahead(store)
    # A first direct-invoke delivery is not a redelivery: the commit itself is
    # conditional (idempotent), so the pre-check's two reads are skipped; a
    # queue transport or a retried attempt keeps them to avoid re-running work.
    first_direct = message.attempt == 0 and graph.get("dispatch") == "invoke"
    checked_at = perf_counter()
    pending = first_direct or not jobs.has_task_commit(
        job_id=job, stage_id=message.stage_id, task_id=node.node
    )
    check_seconds = perf_counter() - checked_at
    if pending:
        inputs = []
        bucket_rows = None
        read_at = perf_counter()
        if node.children:
            routes=graph.get('exchange_routes',{})
            physical={c.node:routes.get(c.node,c.node) for c in node.children}
            # A fused root gets the closer's commits; otherwise read them.
            from .task_inputs import committed
            prior = committed(sorted(set(physical.values())), getattr(message, 'carried_inputs', None)) or {}
            for stage in ({graph["node_stage"][physical[c.node]] for c in node.children} if not prior else ()):
                wanted = [
                    physical[c.node]
                    for c in node.children
                    if graph["node_stage"][physical[c.node]] == stage
                ]
                if counter_stripes_for(graph, stage) == 1:
                    # Ledger stage: outputs come from the ledger item, the
                    # durable commit; the per-task records may still be landing.
                    ledger = jobs.get_stage_ledger(job_id=job, stage_id=stage)
                    for task in wanted:
                        if task in ledger:
                            prior[task] = ledger[task]
                    continue
                for c in jobs.get_task_commits(
                    job_id=job, stage_id=stage, task_ids=wanted
                ):
                    prior[c["task_id"]] = c
            bucket_rows = 0 if graph.get('exchange_key') else None
            for child in node.children:
                producer=physical[child.node]
                if producer not in prior or prior[producer]["status"] != "ok":
                    raise NotAdmitted(
                        "COMPLETION_SET", "Child not committed successfully"
                    )
                if child.node in routes and graph.get('exchange_key'):
                    bucket_rows += int(prior[producer]['outputs'][part_prefix(graph)+child.node].get('rows', 0))
                inputs.append(
                    object_reference(store, prior[producer]['outputs'][
                        part_prefix(graph)+child.node if child.node in routes else 'message'])
                )
        else:
            inputs = [
                bind_reader(graph["sources"][s], graph.get("reader"))
                for s in (node.sources or (node.node,))
            ]
        read_seconds = perf_counter() - read_at
        shallow = replace(
            node,
            children=tuple(replace(c, children=(), actions=()) for c in node.children),
        )
        # A task of an earlier round runs its own plan's query.
        scope = graph.get("node_scope", {}).get(node.node)
        plan_document = graph["scopes"][scope] if scope is not None else graph
        task = {
            "job_id": job,
            "stage_id": message.stage_id,
            "task_id": node.node,
            **({'memory_mb': actual_tier} if 'node_memory_mb' in graph or continuation else {}),
            "query_id": plan_document["query_id"],
            "query": plan_document["query"],
            "layout": (exchange_contract(graph)['source_layout'] if node.node in graph.get('exchange_producers',())
                       else graph["layout"]),
            "node": encode(shallow),
            "inputs": inputs,
            "observation_aware": plan_document["observation_aware"],
            "observer_mode": plan_document.get("observer_mode", "finite"),
            "vectorized": True,
            "manual_functional_sources": bool(graph.get("manual_functional_sources")),
            "output_name": f"jobs/{job}/attempts/{node.node}/{owner}",
            "result_part": graph.get("terminal_union") is not None and message.stage_id == max(graph["stages"]),
            **({"inline_output_max_bytes": limit}
               if (limit := inline_output_limit(graph, message.stage_id, node.node)) else {}),
            **graph.get("merge_options", {}).get(node.node, {}),
            # payload_validation: an ordinary graph's reducers skip their inputs' transport checks under 'identity'.
            **{k:graph[k] for k in ('observer_decode','profile_runtime','payload_validation') if k in graph},
            **({'leaf_execution': graph['leaf_execution'][node.node]}
               if node.node in graph.get('leaf_execution', {}) else {}),
        }
        from .transitions import local_transition
        if local_transition(node) and not node.children:
            from .transition_readers import task_boundary
            from .planner import Compilation
            from .analysis import analyze
            tq, tl = decode(task['query']), decode(task['layout'])
            tc = Compilation(tq, tl, [], [], analyze(tq))
            task.update(task_boundary(tc, node, {n: bind_reader(s, graph.get('reader'))
                                                 for n, s in graph['sources'].items()}))
        if node.node in graph.get('exchange_producers',()):
            from .planner import Plan
            target=decode(graph['layout'])
            aliases={name for name,producer in graph['exchange_routes'].items() if producer==node.node}
            output={'layout':graph['layout'],
                'source_snapshot':decode(exchange_contract(graph)['source_layout']).snapshot,
                'targets':[encode(Plan(t.name,t.cells,node.interface,sources=(t.name,)))
                           for t in target.tiles if t.name in aliases]}
            if graph.get('exchange_key'):
                task['key_exchange_output']=output
            else:
                task['time_exchange_output']=output
                if graph.get('time_exchange_objects')=='single':
                    task['time_exchange_output']['time_exchange_objects']='single'
        if plan_document.get('witness_union_root') == node.node:
            task['publish_witness_slices'] = True
        consumed = sorted({a.at for a in node.actions if a.rule == "WITNESS"})
        if consumed:
            roots = plan_document.get("side_roots", {})
            task["side_inputs"] = {
                str(at): side_reference(graph, roots, at, store, jobs) for at in consumed
            }
        if node.children and graph.get("layout_inputs"):
            # A merged node that runs a join step reads the co-located tile
            # objects its cells cover; other merged nodes read only messages.
            from .native_join import needs_join_inputs

            query, layout = decode(plan_document["query"]), decode(graph["layout"])
            if needs_join_inputs(query, node):
                task["join_sources"] = {
                    t.name: bind_reader(graph["sources"][t.name], graph.get("reader"))
                    for t in layout.tiles if t.cells <= node.cells
                }
        try:
            if 'node_memory_mb' in graph:
                actual_memory = os.environ.get('AWS_LAMBDA_FUNCTION_MEMORY_SIZE')
                if message.memory_mb != requested_memory or (actual_memory and int(actual_memory) != actual_tier):
                    raise NotAdmitted('MEMORY_TIER_MISMATCH', 'Task, graph and actual Lambda memory tier must agree')
            prepared_seconds = perf_counter() - read_at - read_seconds
            worker_at = perf_counter()
            # Readers enforce the declared widths this plan's admission used.
            from .width_contracts import activate, deactivate
            width_token = activate(graph.get('width_contracts'))
            try:
                result = worker("", None, object_store=store, task_document=task)
            finally:
                deactivate(width_token)
            metrics = {
                **result["metrics"],
                **graph_metrics,
                "task_commit_check_seconds": check_seconds,
                "prior_commit_read_seconds": read_seconds,
                "task_prepare_seconds": prepared_seconds,
                "task_execute_seconds": perf_counter() - worker_at,
                "lambda_request_id": invocation_id,
                "memory_mb": actual_tier,
                "runtime_mode": graph["runtime_mode"],
                "task_handoff": "verified_graph_document",
                "task_document_sha256": sha256(json_bytes(task)).hexdigest(),
                "task_handler_seconds_before_commit": perf_counter() - started,
                **({"s3_requests": requests.summary(request_mark)} if requests is not None else {}),
                **({'key_bucket_received_rows': bucket_rows,
                    'key_bucket_rows_upper': graph['exchange_key']['guard']['reducers'][node.node]['rows_upper']}
                   if bucket_rows is not None and node.node in graph['exchange_key']['guard']['reducers'] else {}),
            }
            # The record declares the class of each of its phase timers.
            from .timer_classes import declare
            metrics.update(declare(metrics, wall="task_handler_seconds_before_commit"))
            annotate_continuation(metrics,continuation,requested_memory)
            if pacing is not None:
                metrics['dispatch_pacing'] = dict(pacing)
            # Metrics travel inside the durable commit; a separate metrics object
            # is written only when the graph asks for one.
            metrics_uri = ""
            if graph.get("metrics_object", False):
                metrics_ref = store.put(
                    f"jobs/{job}/metrics/{node.node}/{owner}.json", json_bytes(metrics)
                )
                metrics_uri = uri(store, metrics_ref["key"])
            commit = AsyncTaskCommit(
                job,
                message.stage_id,
                node.node,
                message.attempt,
                "ok",
                {"message": exchange_reference(store, result["output"], node.node),
                 **{part_prefix(graph)+alias:exchange_reference(store,ref,alias)
                    for alias,ref in result.get('exchange_parts',{}).items()}},
                metrics_uri,
                metrics,
                datetime.now(timezone.utc).isoformat(),
                counter_stripes=counter_stripes_for(graph, message.stage_id),
            )
        except NotAdmitted as error:
            commit = AsyncTaskCommit(
                job,
                message.stage_id,
                node.node,
                message.attempt,
                "error",
                {},
                "",
                {},
                datetime.now(timezone.utc).isoformat(),
                {"code": error.code, "detail": error.detail},
                counter_stripes=counter_stripes_for(graph, message.stage_id),
            )
        commit_at, arrival = perf_counter(), None
        positions = arrivals_of(graph, message.stage_id, jobs) if commit.status == 'ok' else None
        if positions is not None:
            (committed, arrival), completed, entries = commit_arriving(graph, commit, jobs, positions, owner), None, None
        else:
            committed,completed,entries=commit_result(graph,commit,jobs)
        commit_seconds = perf_counter() - commit_at
        settled_ok = commit.status == 'ok'
    else:
        commit_seconds = 0.0
        completed = entries = arrival = None
        settled_ok = True
    claim_seconds = None
    if graph.get('dispatch_pacing') and settled_ok:
        from .paced_dispatch import successor, closer_resume
        claim_at = perf_counter()
        following = successor(graph, message, jobs, context=pacing)
        if following is None and not pending:
            # A redelivered closer resumes the task it claimed for the next stage.
            following = closer_resume(graph, message, jobs)
        claim_seconds = perf_counter() - claim_at
        if following is not None:
            # A worker that claimed a pending task cannot close the barrier.
            record_stripe(graph, message.stage_id, jobs, node.node)
            following['document'] = graph_document
            print(json.dumps({"task_phases": node.node, "commit_s": round(commit_seconds, 4),
                              "paced_successor": following['message'].task_id,
                              "handler_s": round(perf_counter() - started, 4)}))
            ahead.close()
            return {"task_id": node.node, "handler_seconds": perf_counter() - started,
                    "object_operations": store.metrics(), "commit_seconds": commit_seconds,
                    "paced_claim_seconds": claim_seconds, "paced_next": following}
    advance_at = perf_counter()
    closer_next = advance(
        graph,
        message.graph_ref,
        message.stage_id,
        store,
        jobs,
        queue,
        lease_owner=owner,
        invocation_id=invocation_id,
        graph_document=graph_document,
        completed=completed,
        entries=entries,
        current_memory_mb=actual_tier,committed=committed,current_task_id=node.node,
        succeeded=committed is True and settled_ok, ahead=ahead, arrival=arrival,
    )
    ahead.close()
    # The commit and barrier phases run after the durable metrics are written;
    # their durations are logged so the per-task fixed cost stays attributable.
    advance_seconds = perf_counter() - advance_at
    take = getattr(task_queue_for(graph, queue), 'take_dispatch', None)
    dispatched = take() if callable(take) else None
    print(json.dumps({"task_phases": node.node, "commit_s": round(commit_seconds, 4), "advance_s": round(advance_seconds, 4), "handler_s": round(perf_counter() - started, 4)}))
    return {
        "task_id": node.node,
        "handler_seconds": perf_counter() - started,
        "object_operations": store.metrics(),
        "commit_seconds": commit_seconds,
        "advance_seconds": advance_seconds,
        **({"next_stage_dispatch": dispatched} if dispatched else {}),
        **({"paced_claim_seconds": claim_seconds} if claim_seconds is not None else {}),
        **({"paced_next": closer_next} if closer_next is not None else {}),
    }


def failed_fused_root(graph, message, failure, jobs):
    """Attribute a legacy inline root failure using its persisted schedule lease.

    A destination contains the originally invoked predecessor task. Its commit
    can already exist when the inline root dies. Only the final single root at
    the same tier, bound to the failing physical request, can settle that job.
    No additional writes or fields are needed on successful executions.
    """
    request_id = failure.get('request_id')
    root = graph.get('root')
    stages = sorted(graph['stages'])
    if (not request_id or not root or graph.get('kind') or graph.get('root_continuation')
            or not graph.get('fused_root', True) or graph.get('terminal_union') is not None
            or len(stages) < 2 or message.stage_id != stages[-2]
            or [encoded_node_id(n) for n in graph['stages'][stages[-1]]] != [root]
            or task_memory_mb(graph, root) != task_memory_mb(graph, message.task_id)):
        return None
    stage = jobs.get_stage(job_id=message.job_id, stage_id=message.stage_id)
    expected = len(graph['stages'][message.stage_id])
    if (stage.get('status') == 'failed' or stage.get('schedule_state') != 'leased'
            or stage.get('scheduled_next_stage') or stage.get('schedule_owner') != request_id
            or stage.get('completed_task_count') != expected or stage.get('expected_task_count') != expected):
        return None
    task_id = root
    if jobs.has_task_commit(job_id=message.job_id, stage_id=stages[-1], task_id=root):
        # A failure after publication must preserve the immutable root output.
        task_id += '~fused_root_failure'
    error = {**failure, 'code': 'FUSED_ROOT_FAILED', 'original_task_id': message.task_id,
             'root_task_id': root, 'requested_memory_mb': task_memory_mb(graph, root)}
    committed = jobs.commit_task_once(AsyncTaskCommit(
        message.job_id, stages[-1], task_id, message.attempt, 'failed', {}, '',
        {'failure_notification': True, 'execution_path_grade': 'fused_root_failure',
         'root_task_id': root, 'lambda_request_id': request_id},
        datetime.now(timezone.utc).isoformat(), error=error, counter_stripes=1))
    return {'job_id': message.job_id, 'task_id': root,
            'outcome': 'fused_root_failed' if committed else 'already_settled', 'failure': error}


def handle_failure_record(record,store,jobs,*,invocation_id=None,handler_memory_mb=None,queue=None):
    from .failure_records import parse_failure_record
    from .prewarm import failure_request
    prewarm=failure_request(record)
    if prewarm is not None:
        # A pre-warm is no task; its failure leaves every job as it is.
        return {'job_id':str(prewarm.get('job_id') or ''),'task_id':None,'outcome':'prewarm_failure_ignored'}
    payload,failure=parse_failure_record(record)
    message=QueueMessage(**payload)
    job=jobs.get_job(job_id=message.job_id)
    if job.get('status') in ('complete','failed'):
        return {'job_id':message.job_id,'task_id':message.task_id,'outcome':'terminal_job_ignored'}
    graph,document,_=read_worker_graph(store,message.graph_ref)
    if graph['job_id']!=message.job_id or message.stage_id not in graph['stages']:
        raise NotAdmitted('JOB_IDENTITY','Failure receipt differs from its immutable graph')
    if message.task_id not in {encoded_node_id(n) for n in graph['stages'][message.stage_id]}:
        raise NotAdmitted('TASK_IDENTITY','Failure receipt names an unknown graph task')
    if jobs.has_task_commit(job_id=message.job_id,stage_id=message.stage_id,task_id=message.task_id):
        tail=message
        if graph.get('dispatch_pacing'):
            # The invocation may have continued with claimed successors in place.
            from .paced_dispatch import failed_chain
            settled,tail=failed_chain(graph,message,failure,jobs)
            if settled is not None:
                return settled
        from .root_continuation import predecessor
        if predecessor(graph,tail.stage_id):
            if counter_stripes_for(graph,tail.stage_id)==1:
                closer=jobs.root_predecessor_commit(job_id=tail.job_id,stage_id=tail.stage_id)
            else:
                # The lease of a striped stage names the invocation that closed it and went on with the root.
                row=jobs.get_stage(job_id=tail.job_id,stage_id=tail.stage_id)
                held=(failure.get('request_id') and row.get('schedule_owner')==failure['request_id']
                      and row.get('schedule_state')=='leased' and not row.get('scheduled_next_stage'))
                closer=dict(task_id=tail.task_id,completed_task_count=int(row['completed_task_count']),
                            invocation_id=failure['request_id']) if held else {}
            if (closer.get('task_id')==tail.task_id
                    and closer.get('completed_task_count')==len(graph['stages'][tail.stage_id])
                    and task_memory_mb(graph,graph['root'])<=task_memory_mb(graph,tail.task_id)
                    and (not failure.get('request_id') or failure['request_id']==closer.get('invocation_id'))):
                root_message=task_message(graph,graph['node_stage'][graph['root']],graph['root'],message.graph_ref)
                error=NotAdmitted('ROOT_CONTINUATION_FAILED',failure.get('message','External root failure'))
                committed=fail_root(graph,root_message,jobs,error,invocation_id=closer.get('invocation_id'))
                return {'job_id':message.job_id,'task_id':graph['root'],
                    'outcome':'root_in_place_failed' if committed else 'already_settled','failure':failure}
        fused_failure = failed_fused_root(graph, tail, failure, jobs)
        if fused_failure is not None:
            return fused_failure
        if graph.get('dispatch_pacing'):
            from .paced_dispatch import recover_orphan
            recovered=recover_orphan(graph,tail,jobs,queue,document)
            if recovered is not None:
                return {'job_id':message.job_id,'task_id':recovered,'outcome':'paced_successor_dispatched',
                        'continuation_from':tail.task_id,'failure':failure}
        if counter_stripes_for(graph, tail.stage_id) > 1:
            return recover_committed_stripe(graph, tail, failure, store, jobs, queue,
                                            invocation_id=invocation_id, document=document)
        return {'job_id':message.job_id,'task_id':message.task_id,'outcome':'committed_task_ignored'}
    failure.update(requested_memory_mb=task_memory_mb(graph,message.task_id),
        handler_request_id=invocation_id,handler_memory_mb=handler_memory_mb)
    if failure['memory_mb'] is None:failure['memory_mb']=failure['requested_memory_mb']
    committed=jobs.commit_task_once(AsyncTaskCommit(
        message.job_id,message.stage_id,message.task_id,message.attempt,'failed',{},'',
        {'failure_notification':True},datetime.now(timezone.utc).isoformat(),error=failure))
    return {'job_id':message.job_id,'task_id':message.task_id,'outcome':'failed' if committed else 'already_settled',
            'failure':failure}


def recover_committed_stripe(graph, message, failure, store, jobs, queue, *, invocation_id=None, document=None):
    """Resume a committed task's transition after its async retries were exhausted.

    Only the failure destination calls this. Reuse the stripe check and the
    scheduling lease; duplicate destinations cannot dispatch a stage twice.
    The failure consumer queues successors at their planned tiers, without
    running a fused root or claiming a paced worker's slot in this invocation.
    """
    owner = invocation_id or uuid.uuid4().hex
    try:
        advance({**graph, 'fused_root': False}, message.graph_ref, message.stage_id, store, jobs, queue,
                lease_owner=owner, invocation_id=invocation_id, graph_document=document,
                current_task_id=message.task_id, current_memory_mb=0)
        stage = jobs.get_stage(job_id=message.job_id, stage_id=message.stage_id)
        # A paced advance returns after dispatch (workers will claim pending
        # tasks). Finish the lease owned by this recovery, as for an unpaced stage.
        if stage.get('schedule_state') == 'leased' and stage.get('schedule_owner') == owner:
            if not jobs.complete_next_stage_schedule(job_id=message.job_id, stage_id=message.stage_id,
                                                    owner=owner, epoch=int(stage['schedule_epoch'])):
                raise RuntimeError('Recovery lost its scheduling lease')
            stage = jobs.get_stage(job_id=message.job_id, stage_id=message.stage_id)
    except Exception as error:
        # Preserve the successful task's immutable output. A separate failure
        # record settles the job using the existing conditional terminal write.
        detail = {**failure, 'code': 'COMMITTED_TRANSITION_FAILED', 'original_task_id': message.task_id,
                  'recovery_error_type': type(error).__name__, 'recovery_error': str(error)}
        stored = jobs.commit_task_once(AsyncTaskCommit(
            message.job_id, message.stage_id, message.task_id + '~transition_failure', message.attempt,
            'failed', {}, '', {'failure_notification': True}, datetime.now(timezone.utc).isoformat(),
            error=detail, counter_stripes=counter_stripes_for(graph, message.stage_id)))
        return {'job_id': message.job_id, 'task_id': message.task_id,
                'outcome': 'committed_transition_failed' if stored else 'already_settled', 'failure': detail}
    if stage.get('schedule_state') == 'leased':
        # Another scheduler still owns the lease. Retry this failure delivery
        # after it completes or expires; never steal an active lease or fail its job.
        raise RuntimeError('Stage scheduling lease is active; retry failure delivery')
    return {'job_id': message.job_id, 'task_id': message.task_id,
            'outcome': ('committed_transition_recovered' if stage.get('scheduled_next_stage')
                        else 'stripe_completion_recovered')}


# Reuse service clients within the Lambda process. The request meter attributes individual calls to the
# active invocation.
_SHARED_CLIENTS = {"key": None, "clients": None, "ca_once": None}


class _DispatchClient:
    """Initialize a transport's SDK client on its first actual use in this process."""

    def __init__(self, factory):
        from threading import Lock
        self._factory = factory
        self._lock = Lock()
        self._client = None

    def __getattr__(self, name):
        if self._client is None:
            with self._lock:
                if self._client is None:
                    self._client = self._factory()
        return getattr(self._client, name)


def shared_clients():
    import boto3
    from botocore.config import Config
    from .aws_meter import AwsMeter
    key = id(boto3)
    if _SHARED_CLIENTS["key"] != key:
        from .aws_connections import load_ca_once
        ca_once = {}

        def prepare(name, client):
            AwsMeter.forward(client)
            ca_once[name] = load_ca_once(client)
            return client

        def invoke_client():
            config = Config(max_pool_connections=128, read_timeout=60, retries={"total_max_attempts": 3})
            return prepare("lambda_", boto3.client("lambda", config=config))

        resource = boto3.resource("dynamodb")
        clients = dict(
            s3=prepare("s3", boto3.client("s3", config=Config(max_pool_connections=32))),
            dynamodb_resource=resource,
            dynamodb=prepare("dynamodb", boto3.client("dynamodb")),
            sqs=_DispatchClient(lambda: prepare("sqs", boto3.client("sqs"))),
            lambda_=_DispatchClient(invoke_client),
        )
        meta = getattr(resource, "meta", None)
        if getattr(meta, "client", None) is not None:
            prepare("dynamodb_resource", meta.client)
        _SHARED_CLIENTS.update(key=key, clients=clients, ca_once=ca_once)
    return _SHARED_CLIENTS["clients"]


def lambda_handler(event, context):
    from .aws_meter import AwsMeter
    from .s3_store import S3ObjectStore
    from vivace.lambda_exec.dag_async import (
        DynamoDbAsyncJobStore,
        TierRoutedSqsAsyncTaskQueue,
    )

    request_started = time()
    handler_started = perf_counter()
    meter = AwsMeter().bind(invocation_id=context.aws_request_id)
    # Intermediate results can use a separate S3 Express One Zone bucket.
    bucket = os.environ.get("OBSERVATION_EXCHANGE_BUCKET") or os.environ["OBSERVATION_BUCKET"]
    prefix = os.environ["OBSERVATION_PREFIX"]
    from .dispatch import DispatchRouter, InvokeTaskQueue, direct_task_message

    clients_started = perf_counter()
    clients = shared_clients()
    clients_seconds = perf_counter() - clients_started
    store = S3ObjectStore(bucket, prefix, client=clients["s3"])
    jobs = DynamoDbAsyncJobStore(
        os.environ["OBSERVATION_TABLE"],
        resource=clients["dynamodb_resource"],
        client=clients["dynamodb"],
    )
    sqs_queue = TierRoutedSqsAsyncTaskQueue(
        {int(k): v for k, v in json.loads(os.environ["OBSERVATION_QUEUES"]).items()},
        client=clients["sqs"],
    )
    queue = DispatchRouter(
        sqs_queue,
        InvokeTaskQueue(
            {int(k): v for k, v in json.loads(os.environ.get("OBSERVATION_FUNCTIONS", "{}")).items()},
            client=clients["lambda_"],
            qualifier=InvokeTaskQueue.qualifier_from_arn(getattr(context, "invoked_function_arn", "")),
            # In Lambda a wave is sent as signed POSTs on the client's pool (dispatch.SignedInvoke).
            signed_post=bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME")),
        ),
    )
    if event.get("action") == "prewarm":
        # A pre-warm invocation prepares this process and returns (prewarm.py).
        from .prewarm import handle as prewarm_handle
        return prewarm_handle(event, context, s3_client=clients["s3"], clients_seconds=clients_seconds)
    from .runtime_common import note_work
    note_work()  # Register a task invocation separately from warmup.
    if event.get("action") in (
        "submit",
        "native_serial",
        "native_manual",
        "native_manual_functional",
        "native_profile",
    ):
        from .graph_transport import decode_submission
        setup_seconds=perf_counter()-handler_started
        kept = {}
        graph, received = decode_submission(event, store, keep=kept)
        submit_profile = ({'schema':1,'control_client_init_seconds':setup_seconds,
                           'control_shared_clients_seconds':clients_seconds,
                           'control_request_started_epoch_s':request_started,
                           'control_aws_ca_once':dict(_SHARED_CLIENTS.get('ca_once') or {}),**received}
                          if event.get('profile_submit') else None)
        certify_started = perf_counter()
        # The remote submit endpoint certifies supplied plans before enqueueing.
        if graph.get('kind') in ('runtime_key_exchange_v1','runtime_broadcast_exchange_v1'):
            if event['action'] != 'submit':
                raise NotAdmitted('KEY_EXCHANGE', 'Key exchange requires async stage execution')
            from .key_exchange_async import certify_graph
            from .key_exchange_graph import certify_submission
            from .runtime_options import collector_paused
            with collector_paused():
                certify_mode = certify_submission(graph, certify_graph)
            if submit_profile is not None:submit_profile.update(control_certify_seconds=perf_counter()-certify_started,
                                                                control_certify_mode=certify_mode)
            graph['submitted_at_epoch_s'] = request_started
            result = {'graph_ref': submit(graph, store, jobs, queue,graph_transport=received['wire_format'],profile=submit_profile,_graph_certified=True,
                                          graph_compression=received.get('control_graph_compression')),
                      'job_id': graph['job_id'], 'lambda_request_id': context.aws_request_id}
            if submit_profile is not None:
                submit_profile['control_total_seconds']=perf_counter()-handler_started
                if hasattr(store,'request_summary'):
                    submit_profile['control_s3_requests']=store.request_summary()
                result['submit_profile']=submit_profile
            # Outside the control's timers (recorded above).
            prewarm_after_submit(graph, queue, event.get('prewarm'), submit_profile)
            print(json.dumps({'observation_aws': meter.final_report(job_id=graph['job_id']), 'job_id': graph['job_id'],
                              'lambda_request_id': context.aws_request_id}))
            return result
        if graph.get('exchange_time') and event['action']!='submit':
            raise NotAdmitted('TIME_EXCHANGE','Exchange graphs require their async stage execution')
        if graph.get('exchange_key') and event['action']!='submit':
            raise NotAdmitted('KEY_EXCHANGE','Exchange graphs require their async stage execution')
        # Validate the binding when the graph carries a planner identity.
        bound = event['action'] == 'submit' and 'planner_identity' in graph
        if bound:
            from .plain_binding import certify as certify_plain
            certify_plain(graph)
        else:
            query, spec = decode(graph["query"]), decode(graph["layout"])
            comp = compile_query(
                query,
                spec,
                observation_aware=graph["observation_aware"],
                observer_mode=graph.get("observer_mode", "finite"),
                witness_rounds=graph.get("witness_rounds", bool(graph.get("scopes"))),
                read_bundle_sizes=tuple(graph.get('read_bundle_sizes', ())),
            )
            plan = next((p for p in comp.plans if p.fingerprint == graph["plan_id"]), None)
            if plan is None:
                raise NotAdmitted("PLAN", "Unproved remote plan")
            expected_sources=graph['sources']
            exchange_contract=None
            key_contract=None
            from .dispatch_pacing import rederive as pacing_rederive
            if graph.get('exchange_key'):
                from .bucket_exchange import refine_native_buckets
                original=decode(graph['exchange_key']['source_layout'])
                refined,expected_sources,_=refine_native_buckets(original,graph['sources'],
                    decode(graph['exchange_key']['buckets']))
                if refined!=spec:raise NotAdmitted('KEY_EXCHANGE','Submitted refinement differs from its input ownership')
                key_contract={**graph['exchange_key'],'sources':graph['sources']}
            if graph.get('exchange_time'):
                from .time_tiling import refine_native_time,window_cuts
                original=decode(graph['exchange_time']['source_layout'])
                refined,expected_sources,_=refine_native_time(original,graph['sources'],
                    window_cuts(original,graph['exchange_time']['parts'],microseconds=True))
                if refined!=spec:raise NotAdmitted('TIME_EXCHANGE','Submitted refinement differs from its input ownership')
                exchange_contract={**graph['exchange_time'],'sources':graph['sources']}
            expected = graph_for(
                comp,
                plan,
                {"layout": graph["layout"], "sources": expected_sources},
                memory_mb=graph["memory_mb"],
                node_memory_mb=graph.get('node_memory_mb'),
                deployment_versions=graph.get('deployment_versions'),
                job_id=graph["job_id"],
                terminal_delivery=graph.get("terminal_delivery", "materialized"),
                node_encoding=graph.get('node_encoding','full'),
                dispatch=graph.get("dispatch", "sqs"),
                merge_options=graph.get("merge_options"),
                exchange_time=exchange_contract,
                exchange_key=key_contract,
                leaf_execution=graph.get('leaf_execution'),
                time_exchange_objects=graph.get('time_exchange_objects','partition_objects'),
                root_continuation=graph.get('root_continuation',False),
                dispatch_workers=graph.get('dispatch_workers',16),
                observer_decode=graph.get('observer_decode','legacy'),
                profile_runtime=graph.get('profile_runtime',False),
                **pacing_rederive(graph),
            )
            if any(
                graph.get(k) != expected.get(k)
                for k in (
                    "stages",
                    "node_stage",
                    "root",
                    "query_id",
                    "terminal_union",
                    "terminal_delivery",
                    "node_encoding",
                    "summary_definitions",
                    "dispatch",
                    "scopes",
                    "node_scope",
                    "side_roots",
                    "merge_options",
                    'leaf_execution',
                    "node_memory_mb",
                    "deployment_versions",
                    "read_bundle_sizes",
                    "exchange_time",
                    "exchange_key",
                    "exchange_routes",
                    "exchange_producers",
                    "time_exchange_objects",
                    "root_continuation",
                    "dispatch_workers",
                    "observer_decode",
                    "profile_runtime",
                    "dispatch_pacing",
                )
            ):
                raise NotAdmitted("PLAN", "Remote graph differs from the certified plan")
        if submit_profile is not None:
            submit_profile.update(control_certify_seconds=perf_counter()-certify_started,
                                  control_certify_mode='binding' if bound else 'rederive')
        # Reuse the submitted compressed bytes when the graph is stored intact.
        from .graph_transport import PLAIN, DICTIONARY, DICTIONARY_V2
        reuse = (event['action'] == 'submit' and kept.get('compressed') is not None
                 and received.get('wire_format') in (PLAIN, DICTIONARY, DICTIONARY_V2))
        if reuse:
            if submit_profile is not None:
                submit_profile['control_request_started_epoch_s'] = request_started
        else:
            graph["submitted_at_epoch_s"] = request_started
        if event["action"] == "native_profile":
            from .dag import leaf_nodes, process_peak_rss
            from .native_objects import execute_native_leaf
            from .functional import unpack

            leaf = next((n for n in leaf_nodes(plan) if n.node == event["node"]), None)
            if (
                leaf is None
                or not leaf.interface.summary
                or not leaf.interface.summary.functional
            ):
                raise NotAdmitted("PROFILE", "Profile a derived functional source node")
            message, metrics = execute_native_leaf(
                comp,
                leaf,
                {s: graph["sources"][s] for s in leaf.sources},
                s3_client=store.client,
            )
            program = leaf.interface.summary.functional
            counts = [
                len(unpack(r.data["__state__"][1]))
                if program.support == "windows"
                else int(r.data["__state__"][1])
                for r in message.records
            ]
            result = {
                "runtime_mode": "lambda_source_profile",
                "job_id": graph["job_id"],
                "node": leaf.node,
                "query_id": graph["query_id"],
                "snapshot": spec.snapshot,
                "groups": len(counts),
                "support_segments_per_group": max(counts, default=0),
                "seconds": time() - request_started,
                "metrics": metrics,
                "peak_rss_kib": process_peak_rss(),
                "lambda_request_id": context.aws_request_id,
            }
            print(
                json.dumps(
                    {"observation_profile": result, "observation_aws": meter.final_report(job_id=graph["job_id"])}
                )
            )
            return result
        if event["action"] in (
            "native_serial",
            "native_manual",
            "native_manual_functional",
        ):
            from .native_objects import execute_serial
            from .dag import process_peak_rss
            import polars as pl

            if event["action"] in ("native_manual", "native_manual_functional"):
                from .manual_native import execute
                from .algebra import Query, Op, field, lit, expr
                from .kernels import Message
                from .planner import Interface
                from fractions import Fraction as F

                expected_query = Query(
                    (
                        Op("at", "mean", "group"),
                        Op("map", expression=expr("add", field(), lit(1))),
                        Op("map", expression=expr("le", field(), lit(F(11, 5)))),
                        Op("fold", "mean", "group"),
                    )
                )
                if event["action"] == "native_manual_functional":
                    from .manual_functional import execute

                    expected_query = Query(
                        (
                            Op("map", expression=expr("lt", field(), lit(F(1, 20)))),
                            Op("at", "sum", "group"),
                            Op("fold", "mean", "group"),
                        )
                    )
                if query != expected_query:
                    raise NotAdmitted(
                        "MANUAL_QUERY",
                        "The hand-written baseline implements the declared scale query",
                    )
                records, parts = execute(graph["sources"], s3_client=store.client)
                result = Message(
                    plan.node,
                    plan.cells,
                    graph["query_id"],
                    spec.snapshot,
                    Interface(len(query.ops)),
                    records,
                )
            else:
                result, parts = execute_serial(
                    comp, plan, graph["sources"], s3_client=store.client
                )
            output = store.write_message(
                f"jobs/{graph['job_id']}/serial/result", result
            )
            report = {
                "job_id": graph["job_id"],
                "output": output,
                "runtime_mode": "single_lambda_native_stream",
                "kernel": event["action"],
                "lambda_request_id": context.aws_request_id,
                "seconds": time() - request_started,
                "peak_rss_kib": process_peak_rss(),
                "threads": pl.thread_pool_size(),
                "native_sources": parts,
                "object_store": store.metrics(),
                "intermediate_remote_bytes": 0,
            }
            print(
                json.dumps(
                    {"observation_serial": report, "observation_aws": meter.final_report(job_id=graph["job_id"])}
                )
            )
            return report
        result = {
            "graph_ref": submit(graph, store, jobs, queue,graph_transport=received['wire_format'],profile=submit_profile,
                                graph_compression=received.get('control_graph_compression'),
                                stored_document=(kept['compressed'], received) if reuse else None),
            "job_id": graph["job_id"],
            "lambda_request_id": context.aws_request_id,
        }
        if submit_profile is not None:
            submit_profile['control_total_seconds']=perf_counter()-handler_started
            if hasattr(store,'request_summary'):
                submit_profile['control_s3_requests']=store.request_summary()
            result['submit_profile']=submit_profile
        # Outside the control's timers (recorded above).
        prewarm_after_submit(graph, queue, event.get('prewarm'), submit_profile)
        print(
            json.dumps(
                {
                    "observation_aws": meter.final_report(job_id=graph["job_id"]),
                    "job_id": graph["job_id"],
                    "lambda_request_id": context.aws_request_id,
                }
            )
        )
        return result
    if event.get("action") == "status":
        from .failure_records import status_view
        return json.loads(json.dumps(status_view(jobs.get_job(job_id=event["job_id"])), default=str))
    if event.get("action") == "status_wait":
        # Server-side completion wait: the same durable job row is polled
        # near the store instead of across the client's network round trip.
        from time import sleep
        from .failure_records import status_view

        deadline = request_started + min(float(event.get("max_wait_s", 30)), 600.0)
        interval = max(0.05, float(event.get("interval_s", 0.2)))
        polls = 0
        while True:
            status = status_view(jobs.get_job(job_id=event["job_id"]))
            polls += 1
            if status.get("status") in ("complete", "failed") or time() >= deadline:
                break
            sleep(interval)
        print(json.dumps({"observation_aws": meter.final_report(job_id=event["job_id"]),
                          "job_id": event["job_id"], "lambda_request_id": context.aws_request_id},
                         separators=(",", ":")))
        return {
            "job": json.loads(json.dumps(status, default=str)),
            "server_polls": polls,
            "waited_s": time() - request_started,
            "lambda_request_id": context.aws_request_id,
        }
    direct = direct_task_message(event, QueueMessage)
    if direct is not None:
        # Direct asynchronous invocation: the same verified graph/task message,
        # delivered without the queue poller. Failures propagate so the Lambda
        # asynchronous retry policy re-delivers; task commits stay idempotent.
        import base64

        document = base64.b64decode(event["graph"]) if event.get("graph") else None
        report = handle_task(direct, store, jobs, queue, invocation_id=context.aws_request_id, graph_document=document,
                             remaining_ms=getattr(context, 'get_remaining_time_in_millis', None))
        print(
            json.dumps(
                {
                    "observation_task": report,
                    "observation_aws": meter.final_report(job_id=direct.job_id),
                    "job_id": direct.job_id,
                    "lambda_request_id": context.aws_request_id,
                    "dispatch": "invoke",
                },
                separators=(",", ":"),
            )
        )
        remaining = getattr(context, 'get_remaining_time_in_millis', None)
        awaited = queue.await_calls(max(0., (remaining() if remaining else 60_000) / 1000 - 5.))
        if awaited is not None:
            print(json.dumps({"awaited_calls": awaited, "job_id": direct.job_id,
                              "lambda_request_id": context.aws_request_id}, separators=(",", ":")))
        return {"task_id": report["task_id"], "dispatch": "invoke"}
    failed = []
    for record in event.get("Records", []):
        try:
            if record.get('eventSourceARN',record.get('eventSourceArn','')).endswith('-dlq'):
                report=handle_failure_record(record,store,jobs,invocation_id=context.aws_request_id,
                    handler_memory_mb=int(getattr(context,'memory_limit_in_mb',0)) or None,queue=queue)
                print(json.dumps({'observation_failure':report,'job_id':report['job_id'],
                    'lambda_request_id':context.aws_request_id,
                    'observation_aws':meter.final_report(job_id=report['job_id'])},separators=(',',':')))
                continue
            message = QueueMessage(**json.loads(record["body"]))
            message = replace(
                message,
                attempt=max(
                    message.attempt,
                    int(
                        record.get("attributes", {}).get("ApproximateReceiveCount", "1")
                    )
                    - 1,
                ),
            )
            report = handle_task(
                message, store, jobs, queue, invocation_id=context.aws_request_id,
                remaining_ms=getattr(context, 'get_remaining_time_in_millis', None)
            )
            print(
                json.dumps(
                    {
                        "observation_task": report,
                        "observation_aws": meter.final_report(job_id=message.job_id),
                        "job_id": message.job_id,
                        "lambda_request_id": context.aws_request_id,
                    },
                    separators=(",", ":"),
                )
            )
        except Exception as error:
            print(
                json.dumps(
                    {"observation_error": type(error).__name__, "message": str(error)}
                )
            )
            failed.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failed}
