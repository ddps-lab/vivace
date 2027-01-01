"""Bind the submitted graph to its query, source snapshot and planner identity. For a graph without
an exchange, validate the binding and stage counters before dispatch."""
from copy import deepcopy
from hashlib import sha256

from .algebra import NotAdmitted

# Builder inputs of async_backend.graph_for (and time_exchange_async.graph_for):
# the logical query and layout, the bound sources, the plan, and every option
# field the builder writes. job_id, runtime_mode and submitted_at_epoch_s are
# per submission; stages, node_stage, root and terminal_union are derived.
INPUTS = ('query', 'layout', 'sources', 'plan_id', 'observation_aware', 'observer_mode', 'witness_rounds',
          'read_bundle_sizes', 'layout_inputs', 'reader', 'fused_root', 'memory_mb', 'node_memory_mb',
          'deployment_versions', 'terminal_delivery', 'node_encoding', 'dispatch', 'merge_options',
          'exchange_time', 'leaf_execution', 'time_exchange_objects', 'root_continuation', 'dispatch_workers',
          'observer_decode', 'profile_runtime', 'dispatch_pacing', 'scopes', 'node_scope', 'side_roots',
          'exchange_key', 'width_contracts')
KINDS = ('runtime_key_exchange_v1', 'runtime_broadcast_exchange_v1')


def source_field_hashes(sources):
    """The source contribution to a binding, reusable by task-document cores."""
    from .runtime_common import json_bytes
    memo = {}
    def digest(value):
        key = id(value)
        if key not in memo:
            memo[key] = (value, sha256(json_bytes(value)).hexdigest())
        return memo[key][1]
    if isinstance(sources, dict) and all(isinstance(s, dict) for s in sources.values()):
        return {name: {key: digest(value) for key, value in source.items()} for name, source in sources.items()}
    return sources


def snapshot(graph):
    """SHA-256 of the derivation inputs; every source field enters as the SHA-256 of its JSON.

    The digest of one source field value is computed once per distinct object
    (graph_transport decodes a shared source value, such as one range
    certificate read by 128 leaves, into one object), so binding and checking
    a graph cost its distinct source content, not 128 copies of it.
    """
    from .runtime_common import json_bytes
    sources = source_field_hashes(graph.get('sources'))
    if 'source_field_hashes' in graph:
        claimed = graph['source_field_hashes']
        if (graph.get('sources') != {} or not isinstance(claimed, dict)
                or any(not isinstance(name, str) or not isinstance(fields, dict)
                       or any(not isinstance(key, str) or type(digest) is not str or len(digest) != 64
                              or any(c not in '0123456789abcdef' for c in digest)
                              for key, digest in fields.items()) for name, fields in claimed.items())):
            raise NotAdmitted('PLAN', 'Invalid task-document source binding')
        sources = claimed
    inputs = {k: graph.get(k) for k in INPUTS if k != 'sources'}
    return sha256(json_bytes({**inputs, 'sources': sources})).hexdigest()


def bind(graph):
    """Bind an ordinary graph to this planner (call after every field is final)."""
    from .kernels import query_id
    from .runtime_options import planner_identity
    from .serde import decode
    if graph.get('kind') in KINDS:
        raise NotAdmitted('RUNTIME_OPTIONS', 'Exchange graphs carry their own binding')
    try:
        binding = dict(source_snapshot=snapshot(graph), query_id=query_id(decode(graph['query'])))
    except (KeyError, TypeError, ValueError) as error:
        raise NotAdmitted('RUNTIME_OPTIONS', 'Ordinary graph binding needs its derivation inputs') from error
    graph['planner_identity'] = planner_identity()
    graph['binding'] = binding
    return graph


def unbind(graph):
    graph.pop('planner_identity', None)
    graph.pop('binding', None)
    return graph


def expected_stripes(graph, stages):
    """Derive the number of completion counters expected for each stage."""
    from .key_exchange_graph import SMALL_STAGE_TASKS, stage_stripes
    if graph.get('exchange_key'):
        from .bucket_exchange import counter_stripes
        return counter_stripes(stages, graph.get('exchange_routes') or {}, small_stage_tasks=SMALL_STAGE_TASKS)
    routes = graph.get('exchange_routes') or {}
    made = stage_stripes(stages, union=graph.get('terminal_union') is not None,
                         stored=(min(stages),) if routes else (), references=len(routes))
    return made


def certify(graph):
    """The control's check of a bound ordinary graph; raises NotAdmitted, returns 'binding'."""
    # The striped-counter threshold of the builders (async_backend and key_exchange_graph
    # both use 100); imported from the core module so the core keeps off the adapters.
    from .key_exchange_graph import SMALL_STAGE_TASKS
    from .kernels import query_id
    from .runtime_options import planner_identity
    from .serde import decode
    if graph.get('kind') in KINDS:
        raise NotAdmitted('PLAN', 'Exchange graphs certify through their own binding')
    if graph.get('planner_identity') != planner_identity():
        raise NotAdmitted('PLANNER_IDENTITY', 'Graph was built by a different planner version')
    binding = graph.get('binding') or {}
    try:
        identity = query_id(decode(graph['query']))
        digest = snapshot(graph)
    except (KeyError, TypeError, ValueError) as error:
        raise NotAdmitted('PLAN', 'Graph lacks its derivation inputs') from error
    if (binding.get('source_snapshot') != digest or binding.get('query_id') != identity
            or graph.get('query_id') != identity or set(binding) != {'source_snapshot', 'query_id'}):
        raise NotAdmitted('PLAN', 'Graph differs from its bound derivation inputs')
    stages = graph.get('stages') or {}
    names = [n.get('node') if isinstance(n, dict) else None for nodes in stages.values() for n in nodes]
    order = sorted(stages)
    node_stage = graph.get('node_stage')
    root = graph.get('root')
    union = graph.get('terminal_union') is not None
    proof = decode(graph['terminal_union']) if union else None
    removed_root = union and bool(proof.children)
    tiers = graph.get('node_memory_mb')
    versions = graph.get('deployment_versions')
    used = set(tiers.values()) if isinstance(tiers, dict) else {graph.get('memory_mb')}
    if (not order or not names or None in names or len(names) != len(set(names))
            or node_stage != {n['node']: s for s, nodes in stages.items() for n in nodes}
            or (root in node_stage if removed_root else [n['node'] for n in stages[order[-1]]] != [root])
            or not isinstance(graph.get('plan_id'), str) or not graph['plan_id']
            or (tiers is not None and (set(tiers) != set(node_stage)
                                       or any(type(t) is not int or t <= 0 for t in tiers.values())))
            or any(type(t) is not int or t <= 0 for t in used)
            or (versions is not None and any(str(t) not in versions for t in used))
            or graph.get('counter_stripes', {}) and graph['counter_stripes'] != expected_stripes(graph, stages)
            or not str(graph.get('job_id', '')).startswith('obs-')
            or graph.get('runtime_mode') not in ('local_dag', 'async_dag_remote')
            or graph.get('dispatch') not in ('sqs', 'invoke')):
        raise NotAdmitted('PLAN', 'Graph schedule differs from its bound plan')
    delivery = graph.get('terminal_delivery', 'materialized')
    if union != (delivery == 'ready_union'):
        raise NotAdmitted('TERMINAL_DELIVERY', 'Graph return contract differs from its terminal proof')
    if union:
        from .terminal_delivery import delivery_kind, producers
        if (proof.node != root or proof.fingerprint != graph['plan_id']
                or delivery_kind(decode(graph['query']), decode(graph['layout']), proof) is None
                or {c.node for c in producers(proof)} != {n['node'] for n in stages[order[-1]]}
                or graph.get('fused_root') or graph.get('root_continuation')):
            raise NotAdmitted('TERMINAL_DELIVERY', 'Graph return contract needs complete disjoint final parts')
    from .dispatch_pacing import configure, rederive
    pacing = rederive(graph)
    probe = configure({k: graph[k] for k in ('stages', 'memory_mb', 'node_memory_mb', 'dispatch') if k in graph},
                      pacing['dispatch_pacing'], deepcopy(pacing['dispatch_capacity']))
    if probe.get('dispatch_pacing') != graph.get('dispatch_pacing'):
        raise NotAdmitted('PLAN', 'Dispatch pacing differs from the bound schedule')
    return 'binding'
