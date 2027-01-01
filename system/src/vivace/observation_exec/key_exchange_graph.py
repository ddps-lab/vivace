"""Pure graph construction and certification for footer-bound original-file range exchange."""
from hashlib import sha256
from time import time
import uuid

from .algebra import NotAdmitted
from .key_exchange import derive
from .kernels import query_id
from .runtime_common import json_bytes
from .serde import encode, encode_replacing, decode

# This graph declares its own counter map. Match the small-ledger policy of
# async_backend.SMALL_STAGE_TASKS; the reference-byte budget below handles wide fan-out.
SMALL_STAGE_TASKS = 16


def stage_stripes(stages, *, union=False, stored=(), references=0):
    """Choose the completion counters for each stage. Small stages can share one ledger item when the
    commit payloads fit."""
    last = max(stages)
    made = {stage: 1 if len(nodes) <= SMALL_STAGE_TASKS and (len(nodes) == 1 or stage in stored or union and stage == last)
            else 64 for stage, nodes in stages.items()}
    if references * 512 > 250_000:
        # The commits of the first stage name `references` parts, 512 bytes each: too much for one ledger item.
        made[min(stages)] = 64
    return made

KIND = 'runtime_key_exchange_v1'


def graph_for(*, query, left_source, left_footer, left_manifest,
              right_source, right_footer, right_manifest, affinity, time_parts=1,
              memory_mb=5120, node_memory_mb=None, job_id=None, deployment_versions=None,
              runtime_mode='local_dag', dispatch='sqs', exchange_options=None,
              time_exchange_objects='partition_objects',root_continuation=False,
              graph_validation='identity',profile_runtime=False,dispatch_workers=16,observer_decode='bounded_scan',
              dispatch_pacing='on',dispatch_capacity=None,payload_validation='identity',control_validation='binding',
              reader=None, known=None):
    from .reader_knobs import checked_reader
    reader = checked_reader(reader)
    proof = derive(query, left_source, left_footer, left_manifest,
                   right_source, right_footer, right_manifest, affinity, time_parts=time_parts,
                   exchange_options=exchange_options,time_exchange_objects=time_exchange_objects,known=known)
    comp, root, prefix = proof['compilation'], proof['root'], proof['producer_compilation']
    # One wire form per plan node. The root's record holds the whole subtrees of its children, and those
    # children are stage entries themselves (the time nodes, or the key nodes of a graph without a time
    # subdivision); a time node's children are the leaves the derivation encoded as the key nodes'
    # targets. Encoding each node where it appears took the leaves three times (0.6 s of a 2.1 s graph
    # build for 128 key ranges and 32 time slices).
    wire = dict(proof.get('node_wire') or {})

    def node_wire(node):
        found = wire.get(id(node))
        if found is None:
            found = wire[id(node)] = (
                encode_replacing(node, {'children': {'$tuple': [node_wire(c) for c in node.children]}})
                if node.children else encode(node))
        return found

    stages = {'observation-000': [node_wire(n) for n in proof['producers'].values()],
              'observation-001': [node_wire(n) for n in proof['key_nodes'].values()]}
    if proof['time_nodes']:
        stages['observation-002'] = [node_wire(n) for n in proof['time_nodes'].values()]
    stages[f'observation-{len(stages):03d}'] = [node_wire(root)]
    node_stage = {n['node']: stage for stage, nodes in stages.items() for n in nodes}
    # Producers write key ranges, and key tasks before a time subdivision write its slices; both are always objects.
    stripes = stage_stripes(stages, stored=('observation-000', 'observation-001') if proof['time_nodes']
                            else ('observation-000',))
    # The existing ledger threshold budgets 512 bytes per committed reference.
    # Range fan-out can exceed it even with relatively few producer tasks.
    refs_per_producer = (2 if proof['raw'].get('exchange_options', {}).get('storage') == 'producer_row_groups'
                         else len(comp.layout.keys))
    if len(proof['producers'])*refs_per_producer*512 > 250_000:
        stripes['observation-000'] = 64
    if len(proof['key_nodes'])*max(1,time_parts)*512 > 250_000:
        stripes['observation-001'] = 64
    assigned = dict(node_memory_mb) if node_memory_mb is not None else {name: memory_mb for name in node_stage}
    if (set(assigned) != set(node_stage) or any(type(t) is not int or t <= 0 for t in assigned.values())
            or type(memory_mb) is not int or memory_mb <= 0):
        raise NotAdmitted('MEMORY_TIERS', 'Cover every physical range-exchange task with a positive tier')
    job_id = job_id or 'obs-' + uuid.uuid4().hex
    if (not job_id.startswith('obs-') or runtime_mode not in ('local_dag', 'async_dag_remote')
            or dispatch not in ('sqs','invoke')):
        raise NotAdmitted('KEY_EXCHANGE', 'Invalid job namespace or runtime mode')
    if deployment_versions is not None:
        deployment_versions = {str(k): str(v) for k, v in deployment_versions.items()}
        if (any(str(t) not in deployment_versions for t in assigned.values())
                or any(not v.isdecimal() or int(v) < 1 for v in deployment_versions.values())):
            raise NotAdmitted('DEPLOYMENT_VERSIONS', 'Every tier requires a published numeric version')
    certificate = proof['certificate']
    binding = dict(query_id=query_id(query), source_snapshot=certificate['source_snapshot'],
                   contract_sha256=sha256(json_bytes(certificate)).hexdigest())
    graph = dict(**({'time_exchange_objects':'single'} if time_exchange_objects=='single' else {}),
        kind=KIND, job_id=job_id, query=encode(query), query_id=binding['query_id'],
        layout=encode(comp.layout), producer_query=encode(prefix.query), producer_layout=encode(prefix.layout),
        key_layout=encode(proof['key_compilation'].layout),
        sources=proof['left_sources'], right_sources=proof['right_sources'],
        stages=stages, node_stage=node_stage, root=root.node, plan_id=root.fingerprint,
        roles={**{n:'producer' for n in proof['producers']}, **{n:'key' for n in proof['key_nodes']},
               **{n:'time' for n in proof['time_nodes']}, root.node:'root'},
        routes=proof['routes'], time_outputs=proof['time_outputs'],
        certificate=certificate, binding=binding, derivation=proof['raw'],
        memory_mb=memory_mb, node_memory_mb=assigned,
        deployment_versions=deployment_versions, terminal_delivery='materialized',
        counter_stripes=stripes, dispatch=dispatch, fused_root=False,
        observation_aware=bool(root.compression), observer_mode=comp.analysis.observer_mode,
        runtime_mode=runtime_mode, submitted_at_epoch_s=time())
    # Execution-only reader knobs, as an ordinary graph carries them (async_backend.bind_reader applies
    # them when a task binds a source). Absent when empty, so a graph without knobs keeps its earlier
    # form.
    if reader:
        graph['reader'] = reader
    from .root_continuation import configure
    from .runtime_options import configure as runtime_options
    return runtime_options(configure(graph,root_continuation),
        graph_validation=graph_validation,profile_runtime=profile_runtime,dispatch_workers=dispatch_workers,
        observer_decode=observer_decode,dispatch_pacing=dispatch_pacing,dispatch_capacity=dispatch_capacity,
        payload_validation=payload_validation,control_validation=control_validation)


def certify_submission(graph, rederive=None):
    """Check planner identity and exchange assignments before storing and dispatching a submitted
    graph."""
    if 'planner_identity' in graph:
        certify_binding(graph)
        return 'binding'
    (rederive or certify_graph)(graph)
    return 'rederive'


DERIVATION_INPUTS = ('query', 'left_source', 'left_footer', 'left_manifest', 'right_source',
                     'right_footer', 'right_manifest', 'affinity', 'time_parts')


def certify_binding(graph):
    """Bind a graph to the deployed planner and to its derivation inputs without re-deriving it.

    1. Its planner identity equals this deployment's (runtime_options.planner_identity),
       so the client ran the same graph builder as the control would.
    2. The certificate and task binding hash the same derivation inputs and
       query that the graph carries (derive: source_snapshot = SHA-256 of the
       inputs; binding: SHA-256 of the certificate).
    3. Every task has exactly one stage, role and positive memory tier, the root
       closes the last stage, the certificate's producer coverage names the
       graph's producer tasks, and every time route targets a task that
       publishes time slices.
    Stage, source and route contents are trusted as the identified planner's
    output; a full comparison remains available as certify_graph.
    """
    from .kernels import query_id
    from .runtime_options import planner_identity
    kind = graph.get('kind')
    if kind not in (KIND, 'runtime_broadcast_exchange_v1'):
        raise NotAdmitted('KEY_EXCHANGE', 'Unexpected graph kind')
    if graph.get('planner_identity') != planner_identity():
        raise NotAdmitted('PLANNER_IDENTITY', 'Graph was built by a different planner version')
    if 'reader' in graph:
        from .reader_knobs import checked_reader
        checked_reader(graph['reader'])
    raw = graph.get('derivation') or {}
    certificate, binding = graph.get('certificate') or {}, graph.get('binding') or {}
    try:
        snapshot = sha256(json_bytes({k: raw[k] for k in DERIVATION_INPUTS})).hexdigest()
        identity = query_id(decode(graph['query']))
    except (KeyError, TypeError, ValueError) as error:
        raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Graph lacks its derivation inputs') from error
    if (certificate.get('source_snapshot') != snapshot or binding.get('source_snapshot') != snapshot
            or binding.get('contract_sha256') != sha256(json_bytes(certificate)).hexdigest()
            or graph.get('query') != raw['query'] or binding.get('query_id') != identity
            or graph.get('query_id') != identity
            or kind == KIND and certificate.get('physical_options') != raw.get('exchange_options')):
        raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Certificate differs from its derivation inputs')
    if 'compact_join' in certificate:
        from .compact_join import derive as compact_rule
        if (kind != KIND or raw.get('exchange_options') or certificate['compact_join'] != compact_rule(
                decode(raw['query']), None, raw['left_source'], raw['right_source'], raw['affinity'])):
            raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Projected intervals differ from the query derivation')
    stages, roles = graph.get('stages') or {}, graph.get('roles') or {}
    names = [n.get('node') if isinstance(n, dict) else None for nodes in stages.values() for n in nodes]
    order = sorted(stages)
    tiers = graph.get('node_memory_mb') or {}
    producers = sorted(n for n, r in roles.items() if r == 'producer')
    if (not order or len(names) != len(set(names)) or None in names
            or graph.get('node_stage') != {n['node']: s for s, nodes in stages.items() for n in nodes}
            or set(roles) != set(names) or set(tiers) != set(names)
            or any(type(t) is not int or t <= 0 for t in tiers.values())
            or [n['node'] for n in stages[order[-1]]] != [graph.get('root')] or roles.get(graph.get('root')) != 'root'
            or certificate.get('coverage', {}).get('producers') != producers
            or any(roles.get(t) != ('key' if kind == KIND else 'producer') for t in (graph.get('routes') or {}).values())
            or not str(graph.get('job_id', '')).startswith('obs-')
            or graph.get('runtime_mode') not in ('local_dag', 'async_dag_remote')
            or graph.get('dispatch') not in ('sqs', 'invoke')):
        raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Graph schedule differs from its certified coverage')
    versions = graph.get('deployment_versions')
    if versions is not None and any(str(t) not in versions for t in tiers.values()):
        raise NotAdmitted('DEPLOYMENT_VERSIONS', 'Every tier requires a published numeric version')
    return True


def certify_graph(graph):
    """Rebuild the complete immutable schedule and all ownership bindings."""
    if graph.get('kind') == 'runtime_broadcast_exchange_v1':
        from .broadcast_graph import certify_graph as certify_broadcast
        return certify_broadcast(graph)
    if graph.get('kind') != KIND:
        raise NotAdmitted('KEY_EXCHANGE', 'Unexpected graph kind')
    raw = dict(graph['derivation'])
    raw['query'] = decode(raw['query'])
    from .runtime_options import rederive
    expected = graph_for(**raw, memory_mb=graph['memory_mb'], node_memory_mb=graph['node_memory_mb'],
        deployment_versions=graph.get('deployment_versions'), job_id=graph['job_id'],
        runtime_mode=graph['runtime_mode'],dispatch=graph['dispatch'],
        root_continuation=graph.get('root_continuation',False),reader=graph.get('reader'),**rederive(graph))
    ignored = {'submitted_at_epoch_s'}
    if set(graph)-ignored != set(expected)-ignored or any(graph[k] != expected[k] for k in expected if k not in ignored):
        raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Graph differs from its certified physical derivation')
    return True
