"""Price remote stage barriers separately from billed task work."""
from collections import defaultdict
from heapq import heapify,heappop,heappush
from math import ceil

# AWS documents initial concurrency and scaling limits for SQS event source mappings.
SQS_INITIAL_CONCURRENCY=5
SQS_MAX_SCALE_UP_PER_SECOND=300/60


def stages(compilation, plan, *, routes=None):
    """Physical task levels, including sequential witness rounds and exchanges.

    A serial source bundle is one leaf invocation. Its local refinement does
    not create remote stages. Routed time slices share one physical producer.
    """
    from .side_witness import round_plans
    result = []
    routes = routes or {}
    for scope, _, root, _ in reversed(list(round_plans(compilation, plan))):
        levels = {}
        def visit(node):
            name = scope + node.node
            routed = routes.get(name)
            level = 0 if routed else 1 + max((visit(c) for c in node.children), default=-1)
            levels.setdefault(level, set()).add(routed or name)
            return level
        visit(root)
        result.extend(sorted(levels[level]) for level in sorted(levels))
    return result


def queue_schedule(groups,nodes,capacity,*,initial=None,rate=SQS_MAX_SCALE_UP_PER_SECOND,releases=None):
    """Non-preemptive tasks on independent memory-tier queue slots.

    Longest tasks go first for a deterministic forecast; standard SQS does
    not guarantee delivery order. Optional cold slots become available at
    the documented maximum rate, retained across barriers in this query.
    """
    if type(capacity) is not int or capacity<1 or rate<=0 or (initial is not None and initial<1):
        raise ValueError('Positive queue capacity, initial slots and ramp rate required')
    now=0.;queues={};elapsed=[]
    for index,group in enumerate(groups):
        by_tier=defaultdict(list)
        for name in group:by_tier[nodes[name]['memory_mb']].append(name)
        ends=[]
        for tier,names in by_tier.items():
            if tier not in queues:
                seed=capacity if initial is None else min(initial,capacity)
                queues[tier]=[(now+max(0,i-seed+1)/rate,i) for i in range(capacity)]
                heapify(queues[tier])
            for name in sorted(names,key=lambda n:(-nodes[n]['predicted_seconds'],n)):
                release=(releases[index].get(name,0) if releases is not None else 0)
                free,slot=heappop(queues[tier]);end=max(now+release,free)+nodes[name]['predicted_seconds']
                heappush(queues[tier],(end,slot));ends.append(end)
        end=max(ends);elapsed.append(end-now);now=end
    return now,elapsed


def dispatch_work(groups,nodes,model,dispatch):
    """Tier-scaled control work; network calls can overlap in the invoke pool.

    The submit function launches the first stage. A completing worker launches
    later stages. Uniform-tier singleton successors fuse under the current
    runtime. Mixed predecessors use the smallest possible sender tier and
    retain the possible launch, covering any final committer.
    """
    sender=min(model.control_memory_tiers_mb or (5120,));previous=set();rows=[]
    for index,group in enumerate(groups):
        tiers=[nodes[n]['memory_mb'] for n in group]
        fused=bool(index and model.fused_root and len(group)==1 and previous=={tiers[0]})
        if fused:calls=0
        elif dispatch=='invoke':calls=len(group)
        else:
            counts=defaultdict(int)
            for tier in tiers:counts[tier]+=1
            calls=sum(ceil(n/10) for n in counts.values())
        units=calls*(5120/sender)**model.cpu_scaling_alpha
        rows.append(dict(tasks=len(group),calls=calls,sender_memory_mb=sender,fused=fused,reference_units=units))
        previous=set(tiers);sender=min(previous)
    return sum(row['reference_units'] for row in rows),rows


def dispatch_releases(group,nodes,detail,dispatch):
    """Reference control-work units before each task can start.

    Longest-duration-first is the same deterministic forecast used for queue
    slots. This prices serialized control CPU, not serialized network RPCs.
    SQS releases batches of ten to each tier; fused successors need no launch.
    """
    if not detail['calls']:return {n:0. for n in group}
    unit=detail['reference_units']/detail['calls']
    ordered=sorted(group,key=lambda n:(-nodes[n]['predicted_seconds'],n))
    if dispatch=='invoke':return {n:(i+1)*unit for i,n in enumerate(ordered)}
    by_tier=defaultdict(list)
    for n in ordered:by_tier[nodes[n]['memory_mb']].append(n)
    result={};calls=0
    for names in by_tier.values():
        result.update({n:(calls+1+i//10)*unit for i,n in enumerate(names)})
        calls+=ceil(len(names)/10)
    return result


def price_stages(result,groups,model,*,aliases=0):
    """Add graph readiness and stage waves without changing billed task work."""
    if model.mechanism_json is not None:
        from .mechanism_model import price_stages as compose_mechanisms
        return compose_mechanisms(result, groups, model, aliases=aliases)
    durations = {n['node_id']: n['predicted_seconds'] for n in result['invocations']}
    assert set(durations) == {name for group in groups for name in group}
    fluid=[max(max(durations[n] for n in group),sum(durations[n] for n in group)/model.concurrency)
           for group in groups]
    work=sum(fluid);graph_seconds=0.;dispatch_units=0.;dispatch_wall=0.
    _, per_stage, fixed = model.latency_coefficients
    if model.dispatch_pacing is not None and model.stage_wave_coefficients is None:
        raise ValueError('Per-pin wave pricing requires the stage-wave latency model')
    wave_rows=None
    from .wave_pricing import PINNED_FIELDS
    for key in PINNED_FIELDS:result.pop(key,None)  # a reprice never keeps another pin's waves
    if model.stage_wave_coefficients is not None:
        dispatch=model.task_dispatch
        if dispatch=='auto':dispatch='invoke' if max(map(len,groups))<=model.auto_invoke_limit else 'sqs'
        wave=list(fluid);fresh=list(fluid)
        pinned=model.dispatch_pacing is not None and dispatch=='invoke'
        if pinned:
            # Per-tier task slots from the runtime pin replace the scalar model
            # concurrency; a later wave starts per the pin's pacing rule.
            from .wave_pricing import model_capacities,wave_schedule,dispatcher_slots
            nodes={n['node_id']:n for n in result['invocations']}
            slots,reserved=model_capacities(model,{nodes[n]['memory_mb'] for g in groups for n in g})
            held=(dispatcher_slots(groups,nodes,control_memory_mb=model.dispatch_control_memory_mb or 5120)
                  if model.dispatch_held_slots and model.dispatch_pacing=='on' else None)
            capacity=slots if model.dispatch_pacing=='on' else reserved
            def tier_fluid(group):
                tiers={nodes[n]['memory_mb'] for n in group}
                return max(max(durations[n] for n in group),
                           max(sum(durations[n] for n in group if nodes[n]['memory_mb']==t)/capacity[t] for t in tiers))
            fluid=[tier_fluid(group) for group in groups]
            _,scheduled,wave_rows=wave_schedule(groups,nodes,slots,reserved,pacing=model.dispatch_pacing=='on',
                gap_s=model.wave_gap_seconds,retry_s=model.throttle_retry_seconds,held=held)
            wave=[max(a,b) for a,b in zip(fluid,scheduled)];fresh=list(wave)
        if dispatch=='sqs':
            nodes={n['node_id']:n for n in result['invocations']}
            _,scheduled=queue_schedule(groups,nodes,model.concurrency)
            _,cold=queue_schedule(groups,nodes,model.concurrency,initial=SQS_INITIAL_CONCURRENCY)
            wave=[max(a,b) for a,b in zip(fluid,scheduled)]
            fresh=[max(a,b) for a,b in zip(wave,cold)]
        # Exchange certification expands the logical source aliases before
        # replacing them with shared physical producers. Transport does not
        # remove that work; invoke and SQS routes use this identical feature.
        control=min(model.control_memory_tiers_mb or (5120,))
        units=aliases*(5120/control)**model.cpu_scaling_alpha
        graph_seconds=units*model.stage_wave_coefficients[0]
        nodes={n['node_id']:n for n in result['invocations']}
        dispatch_units,dispatch_stages=dispatch_work(groups,nodes,model,dispatch)
        work=sum(wave)
        if model.dispatch_overlap:
            releases=[{n:u*per_stage for n,u in dispatch_releases(g,nodes,d,dispatch).items()}
                      for g,d in zip(groups,dispatch_stages)]
            if pinned:
                _,scheduled,wave_rows=wave_schedule(groups,nodes,slots,reserved,pacing=model.dispatch_pacing=='on',
                    gap_s=model.wave_gap_seconds,retry_s=model.throttle_retry_seconds,releases=releases,held=held)
            else:
                _,scheduled=queue_schedule(groups,nodes,model.concurrency,releases=releases)
            scheduled=[max(a,b) for a,b in zip(fluid,scheduled)]
            dispatch_wall=sum(scheduled)-work;work=sum(scheduled)
            result['stage_dispatch_seconds']=scheduled
            if dispatch=='sqs':
                _,cold=queue_schedule(groups,nodes,model.concurrency,initial=SQS_INITIAL_CONCURRENCY,releases=releases)
                fresh=[max(a,b) for a,b in zip(scheduled,cold)]
        result.update(forecast_dispatch=dispatch,stage_fluid_seconds=fluid,stage_wave_seconds=wave,
            stage_wave_extra_seconds=sum(wave)-sum(fluid),exchange_graph_aliases=aliases,
            exchange_graph_reference_units=units,exchange_graph_preparation_seconds=graph_seconds,
            dispatch_reference_units=dispatch_units,dispatch_stages=dispatch_stages,
            sqs_fresh_queue_work_seconds=sum(fresh) if dispatch=='sqs' else None,
            stage_schedule_assumption='warm per-tier capacity; longest-duration-first forecast; fresh queue is a separate scenario')
        if pinned:
            from .wave_pricing import overflow_summary
            result.update(**overflow_summary(wave_rows),dispatch_pacing=model.dispatch_pacing,
                wave_gap_seconds=model.wave_gap_seconds,throttle_retry_seconds=model.throttle_retry_seconds,
                stage_schedule_assumption='pinned per-tier slots (reservation minus control slots); '+(
                    'paced later waves start one claim gap after a slot frees' if model.dispatch_pacing=='on' else
                    'tasks beyond the reservation wait for the asynchronous throttle retry'))
    # Legacy models share the dispatch coefficient with stage readiness.
    # The calibrated transition coefficient separates the two work sources.
    stage_ready=(len(groups)*per_stage if model.stage_readiness_seconds is None
                 else max(0,len(groups)-1)*model.stage_readiness_seconds)
    overhead = stage_ready+(0 if model.dispatch_overlap else dispatch_units*per_stage)+fixed+graph_seconds
    if model.stage_readiness_seconds is not None:result['stage_transition_readiness_seconds']=stage_ready
    result.update(predicted_seconds=work+overhead, predicted_worker_schedule_seconds=work,
        predicted_readiness_overhead_seconds=overhead, stage_count=len(groups),
        stage_task_counts=list(map(len, groups)),
        latency_formula='sum(stage max(critical task, work/concurrency)) + stages*readiness + fixed client residual; source-object overhead billed per task')
    if model.stage_readiness_seconds is not None:
        result['latency_formula']='worker capacity schedule + stage transitions*readiness + client residual; source preparation CPU billed per task'
    if model.stage_wave_coefficients is not None:
        result['sqs_fresh_queue_seconds']=(result['sqs_fresh_queue_work_seconds']+overhead
                                        if result['forecast_dispatch']=='sqs' else None)
        result['dispatch_readiness_seconds']=dispatch_wall if model.dispatch_overlap else dispatch_units*per_stage
        result['dispatch_service_seconds']=dispatch_units*per_stage
        result['latency_formula']+='; SQS indivisible per-tier waves + stage coefficient * dispatch work + logical exchange-alias graph preparation'
        if model.dispatch_overlap:result['latency_formula']+='; dispatch releases overlap running tasks (longest-first forecast)'
    return result


def add_latency_cost(result, compilation, plan, model, *, routes=None):
    """Object overhead is in task durations; graph and barriers add wall time."""
    if model.latency_coefficients is None:return result
    return price_stages(result,stages(compilation,plan,routes=routes),model,aliases=len(routes or {}))


def model_terms_schedule(groups,nodes,parameters,*,dispatch,control_memory_mb,
                         capacities=None,fused_root=True,cpu_scaling_alpha=1.,dispatch_spread=None,
                         correction=None,root_continuation=False,wave=None):
    """Opt-in non-preemptive per-tier waves with release and handoff times.

    Worker completion releases a successor before the REPORT tail finishes.
    Slots remain occupied through that tail. A fused successor continues in
    its closing predecessor's slot and carries that one physical tail forward.
    `wave` (wave_pricing.model_term_wave) prices a pinned runtime's later
    waves: a paced task starts one claim gap after its slot frees; without
    pacing a task beyond the reservation waits for the throttle retry.
    """
    from .model_terms import nonnegative
    from .dispatch_pacing import MAXIMUM_DISPATCH_WIDTH
    if dispatch not in ('invoke','sqs'):raise ValueError('Explicit invoke/sqs transport required')
    if dispatch_spread is not None:
        if (dispatch!='invoke' or set(dispatch_spread)!={'workers','seconds_per_invoke','calibration_source'}
                or type(dispatch_spread['workers']) is not int or not 1<=dispatch_spread['workers']<=MAXIMUM_DISPATCH_WIDTH
                or not isinstance(dispatch_spread['calibration_source'],str) or not dispatch_spread['calibration_source']):
            raise ValueError(f'Invoke spread needs a width in [1, {MAXIMUM_DISPATCH_WIDTH}] and calibration provenance')
        nonnegative(dispatch_spread['seconds_per_invoke'],'invocation service seconds')
    if not groups or any(not group for group in groups):raise ValueError('Nonempty physical stages required')
    names=[n for group in groups for n in group]
    if len(names)!=len(set(names)) or set(names)!=set(nodes):raise ValueError('Every physical node must occur exactly once')
    cap={int(k):v for k,v in (capacities or {}).items()}
    if any(type(v) is not int or v<1 for v in cap.values()):raise ValueError('Positive per-tier concurrency required')
    for n in nodes.values():
        nonnegative(n['worker_seconds'],'worker duration');nonnegative(n['slot_seconds'],'slot duration')
        if n['slot_seconds']<n['worker_seconds']:raise ValueError('Slot cannot finish before the worker')
    now=0.;queues={};previous=set();closer=None;rows=[];sender=control_memory_mb
    for index,group in enumerate(groups):
        tiers={nodes[n]['memory_mb'] for n in group}
        fused=bool(index and fused_root and len(group)==1 and previous==tiers)
        if root_continuation and index==len(groups)-1 and index and len(group)==1:fused=True
        transition=(parameters.startup_s if index==0 else parameters.fused_transition_s if fused else parameters.transition_s[dispatch])
        start=now+transition+(parameters.throttle_backlog_s if index==0 else 0.)
        release_unit=(parameters.invoke_release_s if dispatch=='invoke' else parameters.sqs_release_s)*(5120/sender)**cpu_scaling_alpha
        if dispatch_spread is not None:
            release_unit=dispatch_spread['seconds_per_invoke']/min(len(group),dispatch_spread['workers'])*(5120/sender)**cpu_scaling_alpha
        ordered=sorted(group,key=lambda n:(-nodes[n]['worker_seconds'],n))
        releases={}
        if dispatch=='invoke':releases={n:i*release_unit for i,n in enumerate(ordered)}
        else:
            batches=0
            for tier in sorted(tiers):
                bucket=[n for n in ordered if nodes[n]['memory_mb']==tier]
                releases.update({n:(batches+i//10)*release_unit for i,n in enumerate(bucket)})
                batches+=ceil(len(bucket)/10)
        counts={t:sum(nodes[n]['memory_mb']==t for n in group) for t in tiers}
        effective={}
        for tier in tiers:
            reserved=cap[tier] if capacities is not None else parameters.concurrency
            available=reserved-(parameters.control_reserved_slots if tier==control_memory_mb else 0)
            if wave is not None and wave['pacing'] and tier in wave.get('pacing_capacity', {}):
                available=wave['pacing_capacity'][tier]
                if type(available) is not int or not 1<=available<=reserved:
                    raise ValueError('Positive pacing capacity within the tier reservation required')
            if available<1:raise ValueError('Control reservation leaves no worker slot')
            effective[tier]=available
        completions=[]
        if fused:
            name=group[0];node=nodes[name];tier,slot,tail=closer
            end=start+node['worker_seconds']
            queues[tier]=[(end+tail if sid==slot else free,sid) for free,sid in queues[tier]]
            heapify(queues[tier]);completions=[(end,tier,slot,tail)]
            releases={name:0.}
        else:
            position=defaultdict(int);control={}
            for name in ordered:
                node=nodes[name];tier=node['memory_mb']
                if tier not in queues:
                    queues[tier]=[(0.,i) for i in range(effective[tier])];heapify(queues[tier])
                k=position[tier];position[tier]+=1
                tail=node['slot_seconds']-node['worker_seconds']
                if wave is not None and not wave['pacing'] and k>=wave['reserved'][tier]:
                    # Throttled beyond the reservation: the retry may also take
                    # a cycling control slot (reservation minus task slots).
                    spare=control.setdefault(tier,[start+wave['retry_s']]*(wave['reserved'][tier]-effective[tier]))
                    if spare and spare[0]<queues[tier][0][0]:
                        began=max(start+releases[name],heappop(spare));end=began+node['worker_seconds']
                        heappush(spare,end+tail);completions.append((end,tier,-1,tail))
                        continue
                free,slot=heappop(queues[tier])
                if wave is None or k<effective[tier]:began=max(start+releases[name],free)
                elif wave['pacing']:began=max(start,free)+wave['gap_s']
                elif k<wave['reserved'][tier]:began=max(start+releases[name],free)
                else:began=max(start+releases[name],free,start+wave['retry_s'])
                end=began+node['worker_seconds']
                heappush(queues[tier],(end+tail,slot));completions.append((end,tier,slot,tail))
        end,tier,slot,tail=max(completions);closer=(tier,slot,tail)
        extra={}
        if correction is not None:
            from .model_terms_correction import stage_tail_features
            # Workload skew already enters worker_max. This term describes
            # observed within-stage duration variation beyond deterministic
            # row work. Charge the tail to the closing physical invocation.
            bases=stage_tail_features(group,nodes,effective)
            coefficients=(correction.stage_tail_s_per_log2_tasks,correction.stage_tail_per_graph_certify,
                correction.stage_tail_key_s_per_log2_tasks)
            slack=0. if fused else sum(a*b for a,b in zip(bases,coefficients))
            end+=slack
            queues[tier]=[(free+slack if sid==slot else free,sid) for free,sid in queues[tier]]
            heapify(queues[tier])
            extra=dict(straggler_seconds=slack,straggler_gb_seconds=slack*tier/1024,
                envelope_basis='max task completion with explicit releases/capacity plus fitted duration-tail proxy')
        rows.append(dict(tasks=len(group),fused=fused,transition_seconds=transition,
            **extra,
            start_seconds=start,end_seconds=end,seconds=end-now,release_spread_seconds=max(releases.values()),
            reserved_by_tier={str(t):(cap[t] if capacities is not None else parameters.concurrency) for t in tiers},
            effective_by_tier={str(t):effective[t] for t in tiers},
            waves_by_tier={str(t):ceil(counts[t]/effective[t]) for t in tiers},
            **(dict(wave_overflow_by_tier={str(t):max(0,counts[t]-effective[t]) for t in tiers},
                    wave_beyond_reservation_by_tier={str(t):max(0,counts[t]-wave['reserved'][t]) for t in tiers},
                    wave_rule='paced' if wave['pacing'] else 'throttle_retry') if wave is not None and not fused else {}),
            worker_max_seconds=max(nodes[n]['worker_seconds'] for n in group),sender_memory_mb=sender,
            **(dict(dispatch_batch_seconds=0. if fused else len(group)*release_unit,
                    dispatch_workers=dispatch_spread['workers'],
                    effective_dispatch_workers=min(len(group),dispatch_spread['workers']),
                    dispatch_spread_source=dispatch_spread['calibration_source']) if dispatch_spread is not None else {})))
        now=end;previous=tiers;sender=min(tiers)
    return dict(predicted_job_seconds=now,stages=rows,
        transition_seconds=sum(row['transition_seconds'] for row in rows[1:]),
        transition_count=max(0,len(groups)-1),fused_transitions=sum(row['fused'] for row in rows),
        throttle_backlog_seconds=parameters.throttle_backlog_s,
        **(dict(dispatch_pacing='on' if wave['pacing'] else 'off',wave_gap_seconds=wave['gap_s'],
                throttle_retry_seconds=wave['retry_s'],
                stage_overflow_tasks=sum(sum(r.get('wave_overflow_by_tier',{}).values()) for r in rows),
                stage_throttled_tasks=0 if wave['pacing'] else sum(sum(r.get('wave_beyond_reservation_by_tier',{}).values()) for r in rows))
           if wave is not None else {}),
        schedule_assumption='longest-first, per-tier indivisible tasks, warm slots; explicit backlog only; REPORT tails occupy slots')
