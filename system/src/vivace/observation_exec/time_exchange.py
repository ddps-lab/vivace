"""Restrict a producer's partial state to each destination time slice. The row-transfer control sends
interval rows over the same partitions."""
from dataclasses import replace

from .algebra import NotAdmitted,infer
from .planner import Action,Interface,Tree,_compile_trees,trees
from .runtime_common import leaf_nodes
from .serde import encode
from .time_tiling import refine_native_time,window_cuts

PAYLOADS=('state','rows')
COMPLETIONS=('reducer','root')
POINTWISE=('select','project','map','extend')


def _state_root(comp,leaves,state,schemas,needs):
    """The existing step-state producer contract of a time_first root."""
    summary=state.summary
    if (summary is None or summary.functional or state.deferred
            or comp.query.ops[summary.at].kind!='at' or 'K' not in needs[summary.at]
            or schemas[state.prefix].kind!='timeline'
            or any(a.rule=='WITNESS' for leaf in leaves for a in leaf.actions)):
        return False
    # A step state is local in time. Prefix gates/folds/joins would need
    # a separate proof that their completed decision survives restriction.
    return not any(op.kind not in POINTWISE for op in comp.query.ops[:summary.at])


def rows_variant(root):
    """The ready-row variant of a certified step-state root, or None.

    Leaves stop after their pointwise prefix (READ/POINTWISE only) at
    Interface(a), a = the summarized `at`; every reducer above them unions the
    ready rows and lifts the same summary before its unchanged suffix. Interval
    rows clipped to a reducer's time cells are exactly that reducer's input of
    a time-local leaf, so the reducer completes the same step state.
    """
    leaves=list(leaf_nodes(root))
    states={leaf.interface for leaf in leaves}
    if len(states)!=1:return None
    state=states.pop();summary=state.summary
    if summary is None:return None
    a=summary.at
    ready=Interface(a,deferred=state.deferred)
    def leaf(node):
        lifts=[x for x in node.actions if x.rule=='LIFT']
        if len(lifts)!=1 or lifts[0].at!=a or node.actions[-1]!=lifts[0]:return None
        return replace(node,interface=ready,actions=node.actions[:-1])
    def visit(node):
        if not node.children:return leaf(node)
        if all(not c.children for c in node.children):
            if (len(node.actions)<2 or node.actions[0].rule!='MERGE' or node.actions[1].rule!='FINALIZE'
                    or node.actions[1].at!=a or node.actions[1].summary!=summary):
                return None
            children=tuple(leaf(c) for c in node.children)
            if any(c is None for c in children):return None
            return replace(node,children=children,
                actions=(node.actions[0],Action('LIFT',a,summary),*node.actions[1:]))
        children=tuple(visit(c) for c in node.children)
        if any(c is None for c in children):return None
        return replace(node,children=children)
    return visit(root)


def root_completion_variant(root):
    """Construct the variant that completes a step state at the root, when permitted."""
    reducers=root.children
    if not reducers or any(not c.children or any(g.children for g in c.children) for c in reducers):return None
    lifted=set()
    for node in reducers:
        if [x.rule for x in node.actions]!=['MERGE','FINALIZE','LIFT']:return None
        final,lift=node.actions[1],node.actions[2]
        if final.summary is None or lift.summary is None or lift.at!=final.summary.end:return None
        lifted.add((final.summary.end,lift.summary))
    if len(lifted)!=1:return None
    b,summary=lifted.pop()
    if (len(root.actions)<2 or root.actions[0].rule!='MERGE' or root.actions[1].rule!='FINALIZE'
            or root.actions[1].at!=b or root.actions[1].summary!=summary):
        return None
    children=tuple(replace(node,actions=node.actions[:2],interface=Interface(b)) for node in reducers)
    return replace(root,children=children,actions=(root.actions[0],Action('LIFT',b,summary),*root.actions[1:]))


def _rows_root(comp,root,leaves,state,schemas,needs):
    """The ready-row producer contract: pointwise prefix, then a K-complete `at`."""
    a=state.prefix
    if (state.summary is not None or state.deferred or a>=len(comp.query.ops)
            or comp.query.ops[a].kind!='at' or 'K' not in needs[a] or schemas[a].kind!='timeline'
            or any(x.rule=='WITNESS' for leaf in leaves for x in leaf.actions)
            or any(op.kind not in POINTWISE for op in comp.query.ops[:a])):
        return False
    reducers=[n for n in walk(root) if n.children and all(not c.children for c in n.children)]
    return bool(reducers) and all(len(n.actions)>2 and n.actions[0].rule=='MERGE' and n.actions[1].rule=='LIFT'
        and n.actions[1].at==a and n.actions[2].rule=='FINALIZE' and n.actions[2].at==a for n in reducers)


def derive(compilation,sources,parts,plan=None,payload='state',completion='reducer'):
    """Derive producer prefixes from the same interfaces as time-local leaves."""
    if payload not in PAYLOADS:
        raise NotAdmitted('TIME_EXCHANGE_PAYLOAD','Unknown time exchange payload')
    if completion not in COMPLETIONS:
        raise NotAdmitted('TIME_EXCHANGE_COMPLETION','Unknown time exchange completion')
    if completion=='root' and payload!='state':
        raise NotAdmitted('TIME_EXCHANGE_COMPLETION','Root completion keeps the step-state payload')
    original=compilation.layout
    if original.contribution_partition or len(original.keys)<2 or compilation.query.inputs:
        return []
    cuts=window_cuts(original,parts,microseconds=True)
    if cuts==original.cuts:return []
    spec,refined,parents=refine_native_time(original,sources,cuts)
    comp=_compile_trees(compilation.query,spec,compilation.analysis,
        (next(t for t in trees(spec) if t.name=='time_first'),),Interface(len(compilation.query.ops)),
        witness_rounds=False)
    comp.read_bundle_sizes=compilation.read_bundle_sizes
    schemas,needs=infer(comp.query)
    result=[];producer_cache={}
    certified={p.fingerprint for p in comp.plans}
    if payload=='rows':
        # Rows plans are variants of certified step-state roots (rows_variant).
        variants={}
        for p in comp.plans:
            p_leaves=list(leaf_nodes(p));p_states={leaf.interface for leaf in p_leaves}
            if len(p_states)==1 and _state_root(comp,p_leaves,next(iter(p_states)),schemas,needs):
                variant=rows_variant(p)
                if variant is not None:variants.setdefault(variant.fingerprint,variant)
        roots=[variants[plan.fingerprint]] if plan is not None and plan.fingerprint in variants else (
            [] if plan is not None else [variants[k] for k in sorted(variants)])
    elif completion=='root':
        # Root-completion plans are variants of certified step-state roots (root_completion_variant).
        variants={}
        for p in comp.plans:
            p_leaves=list(leaf_nodes(p));p_states={leaf.interface for leaf in p_leaves}
            if len(p_states)==1 and _state_root(comp,p_leaves,next(iter(p_states)),schemas,needs):
                variant=root_completion_variant(p)
                if variant is not None:variants.setdefault(variant.fingerprint,variant)
        roots=[variants[plan.fingerprint]] if plan is not None and plan.fingerprint in variants else (
            [] if plan is not None else [variants[k] for k in sorted(variants)])
    else:
        roots=[plan] if plan is not None else comp.plans
    for root in roots:
        if payload=='state' and completion=='reducer' and root.fingerprint not in certified:continue
        leaves=list(leaf_nodes(root))
        states={leaf.interface for leaf in leaves}
        if len(states)!=1:continue
        state=states.pop()
        if payload=='rows':
            if not _rows_root(comp,root,leaves,state,schemas,needs):continue
        elif not _state_root(comp,leaves,state,schemas,needs):continue
        producers={};routes={};valid=True
        for leaf in leaves:
            parent=parents[leaf.sources[0]]
            key=parent,state
            if key not in producer_cache:
                tile=next(t for t in original.tiles if t.name==parent)
                prefix=_compile_trees(comp.query,original,compilation.analysis,
                    (Tree('exchange/'+parent,tile.cells,sources=(parent,)),),state,witness_rounds=False)
                producer_cache[key]=max(prefix.plans,key=lambda p:(p.schedule_score,p.fingerprint)) if prefix.plans else None
            producer=producer_cache[key]
            if producer is None:valid=False;break
            producers[producer.node]=producer;routes[leaf.node]=producer.node
        if valid:
            # A rows or root-completion variant is admitted in its own derived compilation only.
            owner=comp if root.fingerprint in certified else replace(comp,plans=[*comp.plans,root])
            result.append((owner,root,refined,producers,routes,parents))
    return result


def candidates(compilation,sources,profile,model,parts,label,payload='state',completion='reducer'):
    if payload not in PAYLOADS:
        raise NotAdmitted('TIME_EXCHANGE_PAYLOAD','Unknown time exchange payload')
    if completion not in COMPLETIONS:
        raise NotAdmitted('TIME_EXCHANGE_COMPLETION','Unknown time exchange completion')
    if model.exchange_coefficients is None or not model.memory_tiers_mb:return []
    from .cost import estimate,price_tier,add_control_cost
    from .native_planning import NativeCandidate,metadata_profile
    source_profile=metadata_profile(sources,profile)
    source_bounds = None
    if model.carrier_bounds == 'metadata':
        from .carrier_bounds import Bounds, group_count
        source_bounds = Bounds(compilation, source_profile)
    results=[]
    for comp,plan,refined,producers,routes,parents in derive(compilation,sources,parts,payload=payload,completion=completion):
        if payload=='rows':
            results.append(_rows_candidate(compilation,comp,plan,refined,producers,routes,sources,profile,
                model,parts,label,source_profile,source_bounds))
            continue
        produced={}
        counts={p:sum(v==p for v in routes.values()) for p in producers}
        for name,node in producers.items():
            price=estimate(compilation,node,source_profile,model,rounds=False,output_exchange=True)['invocations'][-1]
            n=counts[name];groups=profile['groups']
            if source_bounds is not None:
                shape=source_bounds.prefixes(node)[node.interface.summary.at]
                groups=group_count(shape,compilation.query.ops[node.interface.summary.at].by) if shape is not None else max(1,groups)
            extra_rows=2*groups*max(0,n-1)
            extra_bytes=512*max(0,n-1)+extra_rows*price['carrier_row_bytes']
            extra_requests=2*max(0,n-1)+1
            cpu=price['reference_cpu_seconds']+price['predicted_rows']*model.kernel_seconds[0]
            cpu+=extra_rows*model.exchange_coefficients[1]
            io=price['predicted_io_seconds']+extra_bytes*model.exchange_coefficients[0]+extra_requests*model.object_request_seconds
            price=price_tier({**price,'predicted_memory_bytes':price['predicted_memory_bytes']+2*price['predicted_bytes'],
                'predicted_cpu_seconds':cpu,'predicted_seconds':cpu+io,
                'kernel_rows':[price['kernel_rows'][0]+price['predicted_rows'],*price['kernel_rows'][1:]],
                'exchange_write_bytes':price['exchange_write_bytes']+extra_bytes,
                'exchange_serialized_rows':price['exchange_serialized_rows']+extra_rows,
                'exchange_extra_requests':extra_requests,
                'memory_components':{**price['memory_components'],'exchange_split_buffers':2*price['predicted_bytes']}},model)
            if source_bounds is not None:
                price['carrier_groups_upper']=groups
            produced[name]=price
        tiled_profile=metadata_profile(refined,profile)
        slice_bounds=Bounds(comp,tiled_profile) if source_bounds is not None else None
        overrides={}
        for leaf in leaf_nodes(plan):
            producer=produced[routes[leaf.node]];source=tiled_profile['source_nodes'][leaf.sources[0]]
            source_node=producers[routes[leaf.node]]
            old_t=next(iter(source_node.cells))[1]
            old_a,old_b=compilation.layout.cuts[old_t:old_t+2]
            t=next(iter(leaf.cells))[1];a,b=comp.layout.cuts[t:t+2]
            rows=producer['predicted_rows']*float((b-a)/(old_b-old_a))+2*profile['groups']
            assumption='uniform time density plus boundary carries'
            if 'endpoint_upper' in source:
                rows=min(producer['predicted_rows']+2*profile['groups'],source['endpoint_upper'])
                assumption='immutable endpoint histogram upper count'
            if slice_bounds is not None:
                # Uniform density is not a bound when changes cluster in one
                # slice. A restriction can add two boundary changes per group.
                rows=producer['predicted_rows']+2*producer['carrier_groups_upper']
                assumption='whole producer upper count plus clip boundaries; interval metadata unavailable'
                shapes=slice_bounds.prefixes(leaf)
                cap=slice_bounds.interface(shapes[leaf.interface.prefix],leaf.interface.summary,comp.query,shapes)
                if cap is not None:
                    rows=min(rows,cap)
                    assumption='immutable interval endpoint/group upper count for this slice'
            size=512+rows*producer['carrier_row_bytes']
            overrides[leaf.node]=dict(node=leaf.node,node_id=leaf.node,predicted_rows=rows,predicted_bytes=size,
                predicted_seconds=0.,predicted_memory_bytes=0.,predicted_cpu_seconds=0.,reference_cpu_seconds=0.,
                predicted_io_seconds=0.,memory_mb=min(model.memory_tiers_mb),required_memory_bytes=0.,fits_tier=True,
                source_read_bytes=0.,source_gets=0.,io_bytes=0.,io_gets=0.,kernel_rows=[0.]*5,
                exchange_read_bytes=0.,exchange_write_bytes=0.,exchange_witness_read_bytes=0.,
                exchange_serialized_rows=0.,exchange_decoded_rows=[0.]*3,
                exchange_materialized_input=True,slice_cardinality_assumption=assumption)
        priced=estimate(comp,plan,tiled_profile,model,leaf_overrides=overrides,rounds=False)
        consumers=[n for n in priced['invocations'] if n['node'] not in overrides]
        nodes=[*produced.values(),*consumers]
        durations={n['node_id']:n['predicted_seconds'] for n in nodes}
        def visit(node):
            if node.node in routes:return durations[routes[node.node]]
            return max((visit(c) for c in node.children),default=0)+durations[node.node]
        seconds=max(visit(plan),sum(durations.values())/model.concurrency)
        compute=sum(n['predicted_seconds']*n['memory_mb']/1024 for n in nodes)
        peak=max(n['predicted_memory_bytes'] for n in nodes)
        cost={**priced,'invocations':nodes,'predicted_seconds':seconds,'predicted_compute_gb_seconds':compute,
            'predicted_total_usd':compute*model.compute_gb_second_usd+len(nodes)*model.invocation_usd,
            'node_memory_mb':{n['node_id']:n['memory_mb'] for n in nodes},'task_count':len(nodes),
            'peak_node_memory_bytes':peak,'peak_node':max(nodes,key=lambda n:n['predicted_memory_bytes'])['node'],
            'fits_memory':all(n['fits_tier'] for n in nodes),
            'source_read_bytes':sum(n['source_read_bytes'] for n in nodes),
            'source_gets':sum(n['source_gets'] for n in nodes),
            'exchange_rows':sum(sum(n['exchange_decoded_rows']) for n in nodes),
            'exchange_bytes':sum(n['exchange_read_bytes'] for n in nodes),
            'exchange_write_bytes':sum(n['exchange_write_bytes'] for n in nodes),
            'ownership':label+('/exchange_time/' if completion=='reducer' else '/exchange_time_root/')+str(parts),
            'root':plan.node,'layout_snapshot':comp.layout.snapshot,
            'exchange_axis':'T','input_source_tasks':len(producers),'time_reducers':len(plan.children),
            'slice_cardinality_assumptions':sorted({n['slice_cardinality_assumption'] for n in overrides.values()}),
            'native_bundles':{}}
        cost['resource_vector']=[cost[k] for k in ('source_read_bytes','task_count','exchange_rows','exchange_bytes','witness_rounds','peak_node_memory_bytes')]
        if completion=='root':cost['exchange_completion']='root'
        contract=dict(source_layout=encode(compilation.layout),sources=sources,parts=parts)
        if completion=='root':contract['completion']='root'
        execution={'exchange_time':contract,'exchange_routes':routes,'worker_chain':True}
        from .latency import add_latency_cost
        cost=add_latency_cost(cost,comp,plan,model,routes=routes)
        cost=add_control_cost(cost,model)
        from .axis_cost import enabled,add_fixed_cost
        if enabled(sources):
            cost=add_fixed_cost(cost,comp,plan,model,routes=routes)
        results.append(NativeCandidate(cost['ownership'],comp,refined,plan,cost,
            profile=tiled_profile,model=model,execution=execution))
    return results



def _rows_candidate(compilation,comp,plan,refined,producers,routes,sources,profile,model,parts,label,
                    source_profile,source_bounds):
    """Price the ready-row variant: every producer writes its ready rows once per overlapping slice.

    A slice carries the producer's interval rows that overlap its time cells
    (immutable interval overlap upper count when the interval statistics are
    available, else the whole producer row count); no clip-boundary carries
    are added. Every reducer lifts the union of its slices, which the general
    estimate prices from the leaf overrides.
    """
    from .cost import estimate,price_tier,add_control_cost
    from .native_planning import NativeCandidate,metadata_profile
    tiled_profile=metadata_profile(refined,profile)
    slice_bounds=None
    if source_bounds is not None:
        from .carrier_bounds import Bounds
        slice_bounds=Bounds(comp,tiled_profile)
    priced={name:estimate(compilation,node,source_profile,model,rounds=False,output_exchange=True)['invocations'][-1]
            for name,node in producers.items()}
    slice_rows={}
    for leaf in leaf_nodes(plan):
        producer=priced[routes[leaf.node]]
        rows=producer['predicted_rows']
        assumption='whole producer ready rows per slice; interval metadata unavailable'
        if slice_bounds is not None:
            shapes=slice_bounds.prefixes(leaf)
            cap=slice_bounds.interface(shapes[leaf.interface.prefix],None,comp.query,shapes)
            if cap is not None:
                rows=min(rows,cap)
                assumption='immutable interval overlap upper count for this slice (ready rows)'
        slice_rows[leaf.node]=(rows,assumption)
    produced={}
    for name,price in priced.items():
        mine=[rows for leaf,(rows,_) in slice_rows.items() if routes[leaf]==name]
        n=len(mine);sent=sum(mine)
        extra_rows=max(0.,sent-price['predicted_rows'])
        extra_bytes=512*max(0,n-1)+extra_rows*price['carrier_row_bytes']
        extra_requests=2*max(0,n-1)+1
        cpu=price['reference_cpu_seconds']+price['predicted_rows']*model.kernel_seconds[0]
        cpu+=sent*model.exchange_coefficients[1]
        io=price['predicted_io_seconds']+extra_bytes*model.exchange_coefficients[0]+extra_requests*model.object_request_seconds
        # publish() keeps the ready table and every clipped slice resident until the pack is written.
        split=price['predicted_bytes']+sent*price['carrier_row_bytes']
        produced[name]=price_tier({**price,'predicted_memory_bytes':price['predicted_memory_bytes']+split,
            'predicted_cpu_seconds':cpu,'predicted_seconds':cpu+io,
            'kernel_rows':[price['kernel_rows'][0]+sent,*price['kernel_rows'][1:]],
            'exchange_write_bytes':price['exchange_write_bytes']+extra_bytes,
            'exchange_serialized_rows':price['exchange_serialized_rows']+extra_rows,
            'exchange_extra_requests':extra_requests,
            'memory_components':{**price['memory_components'],'exchange_split_buffers':split}},model)
    overrides={}
    for leaf in leaf_nodes(plan):
        producer=produced[routes[leaf.node]];rows,assumption=slice_rows[leaf.node]
        size=512+rows*producer['carrier_row_bytes']
        overrides[leaf.node]=dict(node=leaf.node,node_id=leaf.node,predicted_rows=rows,predicted_bytes=size,
            predicted_seconds=0.,predicted_memory_bytes=0.,predicted_cpu_seconds=0.,reference_cpu_seconds=0.,
            predicted_io_seconds=0.,memory_mb=min(model.memory_tiers_mb),required_memory_bytes=0.,fits_tier=True,
            source_read_bytes=0.,source_gets=0.,io_bytes=0.,io_gets=0.,kernel_rows=[0.]*5,
            exchange_read_bytes=0.,exchange_write_bytes=0.,exchange_witness_read_bytes=0.,
            exchange_serialized_rows=0.,exchange_decoded_rows=[0.]*3,
            exchange_materialized_input=True,slice_cardinality_assumption=assumption)
    priced_plan=estimate(comp,plan,tiled_profile,model,leaf_overrides=overrides,rounds=False)
    consumers=[n for n in priced_plan['invocations'] if n['node'] not in overrides]
    nodes=[*produced.values(),*consumers]
    durations={n['node_id']:n['predicted_seconds'] for n in nodes}
    def visit(node):
        if node.node in routes:return durations[routes[node.node]]
        return max((visit(c) for c in node.children),default=0)+durations[node.node]
    seconds=max(visit(plan),sum(durations.values())/model.concurrency)
    compute=sum(n['predicted_seconds']*n['memory_mb']/1024 for n in nodes)
    peak=max(n['predicted_memory_bytes'] for n in nodes)
    cost={**priced_plan,'invocations':nodes,'predicted_seconds':seconds,'predicted_compute_gb_seconds':compute,
        'predicted_total_usd':compute*model.compute_gb_second_usd+len(nodes)*model.invocation_usd,
        'node_memory_mb':{n['node_id']:n['memory_mb'] for n in nodes},'task_count':len(nodes),
        'peak_node_memory_bytes':peak,'peak_node':max(nodes,key=lambda n:n['predicted_memory_bytes'])['node'],
        'fits_memory':all(n['fits_tier'] for n in nodes),
        'source_read_bytes':sum(n['source_read_bytes'] for n in nodes),
        'source_gets':sum(n['source_gets'] for n in nodes),
        'exchange_rows':sum(sum(n['exchange_decoded_rows']) for n in nodes),
        'exchange_bytes':sum(n['exchange_read_bytes'] for n in nodes),
        'exchange_write_bytes':sum(n['exchange_write_bytes'] for n in nodes),
        'ownership':label+'/exchange_time_rows/'+str(parts),'root':plan.node,'layout_snapshot':comp.layout.snapshot,
        'exchange_axis':'T','exchange_payload':'rows','input_source_tasks':len(producers),'time_reducers':len(plan.children),
        'slice_cardinality_assumptions':sorted({n['slice_cardinality_assumption'] for n in overrides.values()}),
        'native_bundles':{}}
    cost['resource_vector']=[cost[k] for k in ('source_read_bytes','task_count','exchange_rows','exchange_bytes','witness_rounds','peak_node_memory_bytes')]
    execution={'exchange_time':dict(source_layout=encode(compilation.layout),sources=sources,parts=parts,payload='rows'),
               'exchange_routes':routes,'worker_chain':True}
    from .latency import add_latency_cost
    cost=add_latency_cost(cost,comp,plan,model,routes=routes)
    cost=add_control_cost(cost,model)
    from .axis_cost import enabled,add_fixed_cost
    if enabled(sources):
        cost=add_fixed_cost(cost,comp,plan,model,routes=routes)
    return NativeCandidate(cost['ownership'],comp,refined,plan,cost,
        profile=tiled_profile,model=model,execution=execution)


def walk(node):
    yield node
    for child in node.children:yield from walk(child)
