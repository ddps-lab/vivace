"""Construct the runtime graph of a selected plan without accessing AWS."""
import json
from pathlib import Path


def pin_document(pin):
    return json.loads(Path(pin).read_text())


def assert_pinned_identity(pin):
    """This checkout's planner identity equals the deployment pin's (the control's)."""
    from vivace.observation_exec.runtime_options import planner_identity
    pinned = pin_document(pin).get('planner_identity')
    local = planner_identity()
    if not pinned or pinned != local:
        raise ValueError(f'Planner identity {local} differs from the pin {pinned}: build graphs from the pinned runtime code')
    return local


def graph_options(profile, candidate):
    """Validation options of the pin and the v5 dispatch capacity of this candidate's tiers."""
    from vivace.observation_exec.runtime_options import validation_options
    from vivace.planner_v5.model import dispatch_capacity, slots_from_profile
    used = {int(t) for t in (candidate.estimate or {}).get('node_memory_mb', {}).values()}
    capacity = dispatch_capacity(used, slots_from_profile(profile))
    return dict(validation_options(profile), dispatch_capacity={t: capacity[t] for t in sorted(capacity)})


def ordinary_graph(candidate, *, versions, job_id):
    """Construct the graph for an ordinary plan from its execution recipe."""
    from vivace.observation_exec.async_backend import graph_for
    from vivace.observation_exec.serde import encode
    from vivace.observation_exec.width_contracts import attach
    from vivace.observation_exec.row_group_binding import DIGESTED
    execution = candidate.execution or {}
    digested = getattr(candidate, DIGESTED, None)
    known = {} if digested is None or digested[0] is not candidate.sources else dict(snapshot_digest=digested[1])
    return attach(graph_for(candidate.compilation, candidate.plan,
                     dict(layout=encode(candidate.compilation.layout), sources=candidate.sources, **known),
                     job_id=job_id, memory_mb=max(candidate.estimate['node_memory_mb'].values()),
                     node_memory_mb=candidate.estimate['node_memory_mb'], dispatch='invoke', fused_root=True,
                     node_encoding='full' if (execution.get('exchange_time') or execution.get('exchange_key'))
                     else 'shared_summaries_v1',
                     terminal_delivery=execution.get('terminal_delivery', 'materialized'),
                     exchange_time=execution.get('exchange_time'), leaf_execution=execution.get('leaf_execution'),
                     exchange_key=execution.get('exchange_key'), reader=execution.get('reader'),
                     merge_options=execution.get('merge'), deployment_versions=versions), candidate)


def runtime_graph(candidate, profile, *, versions, job_id, runtime_mode='async_dag_remote',
                  defer_row_groups=True, submission=None):
    """The submitted graph of a v5 selection: pin validation options and v5 dispatch capacity."""
    from vivace.observation_exec.key_exchange_planning import runtime_graph_for_candidate
    if defer_row_groups:
        from vivace.observation_exec.row_group_binding import compact_candidate
        candidate, binding = compact_candidate(candidate)
        if submission is not None:
            submission['row_group_binding'] = binding
    options = graph_options(profile, candidate)
    execution = candidate.execution or {}
    if execution.get('reader') and execution.get('key_exchange'):
        # Forward the candidate's reader configuration to the graph builder.
        from dataclasses import replace
        candidate = replace(candidate, execution={**execution, 'key_exchange': {**execution['key_exchange'], 'reader': dict(execution['reader'])}})
    baseline = None if (candidate.execution or {}).get('key_exchange') else ordinary_graph(
        candidate, versions=versions, job_id=job_id)
    graph = runtime_graph_for_candidate(candidate, graph=baseline, job_id=job_id, runtime_mode=runtime_mode,
                                        deployment_versions=versions, copy_graph=False, **options)
    return graph, options


def control_check(graph):
    """The deployed control's admission of a submitted graph, run locally.

    Exchange graphs: key_exchange_graph.certify_submission (binding mode, as
    the control runs it) and certify_graph (the full re-derivation). Ordinary
    graphs: plain_binding.certify. Returns the modes; raises NotAdmitted.
    """
    from copy import deepcopy
    if graph.get('kind') in ('runtime_key_exchange_v1', 'runtime_broadcast_exchange_v1'):
        from vivace.observation_exec.key_exchange_graph import certify_graph, certify_submission
        mode = certify_submission(deepcopy(graph))
        full = bool(certify_graph(deepcopy(graph)))
        return dict(kind=graph['kind'], control=mode, full_rederive=full)
    from vivace.observation_exec.plain_binding import certify
    return dict(kind='ordinary', control=certify(deepcopy(graph)), full_rederive=None)
