"""Account for work at task boundaries and reducer transitions. The coefficients are medians measured
at 5,120 MiB over 6,592 task boundaries and 534 reducer transitions."""
from math import ceil

ALPHA=0.0325624554992748
BETA=0.0075


def enabled(sources):
    from .storage_pricing import has_read_descriptor
    return any(has_read_descriptor(s) for s in sources.values())


def add_fixed_cost(result,compilation,plan,model,*,routes=None,reset=False):
    if result.get('axis_fixed_cost') and not reset:
        return result
    from .latency import stages
    from .cost import add_control_cost
    groups=stages(compilation,plan,routes=routes)
    nodes={n.get('node_id',n['node']):n for n in result['invocations']}
    if not groups or set(nodes)!={n for group in groups for n in group}:
        raise ValueError('Fixed boundary pricing requires every physical task')
    from .wave_pricing import stage_wave_counts
    waves=stage_wave_counts(groups,nodes,model,dispatch=result.get('forecast_dispatch','invoke'))
    tiers={n:node.get('memory_mb',5120) for n,node in nodes.items()}
    wall=ALPHA*sum(waves)+BETA*(len(groups)-1)
    task_compute=ALPHA*sum(t/1024 for t in tiers.values())
    stage_compute=BETA*sum(max(tiers[n] for n in group)/1024 for group in groups[1:])
    extra=task_compute+stage_compute
    fixed=dict(task_seconds=ALPHA,transition_seconds=BETA,reference_tier_mb=5120,
        task_count=len(nodes),stage_task_counts=list(map(len,groups)),stage_waves=waves,
        wall_seconds=wall,task_compute_gb_seconds=task_compute,
        transition_compute_gb_seconds=stage_compute,extra_task_usd=extra*model.compute_gb_second_usd,
        other_tier_transfer='unvalidated' if set(tiers.values())!={5120} else 'reference tier',
        scope='additive boundary/commit scenario; overlaps setup, I/O and readiness terms',
        components='task boundary includes snapshot/load/commit; reducer transition measured separately',
        s3_roundtrips='included in measured boundary total; independent request latency not identified',
        requests='existing task/control request charges retained once; storage request prices unchanged')
    cost={**result,'axis_fixed_cost':fixed,
        'axis_base_seconds':result['predicted_seconds'],
        'axis_base_total_usd':result['predicted_total_usd'],
        'predicted_seconds':result['predicted_seconds']+wall,
        'predicted_compute_gb_seconds':result['predicted_compute_gb_seconds']+extra,
        'predicted_total_usd':result.get('predicted_task_usd',result['predicted_total_usd'])
                              +extra*model.compute_gb_second_usd}
    return add_control_cost(cost,model)
