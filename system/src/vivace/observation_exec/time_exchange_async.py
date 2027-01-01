"""Async transport adapter for certified output-time exchange."""
from dataclasses import replace
from .algebra import NotAdmitted
from .serde import encode,decode,encode_replacing
from .time_exchange import derive,walk

def _encode_stages(stages):
    """Encode stage nodes in dependency order, with children preceding their parents."""
    done,result={},{}
    for stage,nodes in stages.items():
        bodies=[]
        for node in nodes:
            if node.children and all(id(child) in done for child in node.children):
                bodies.append(encode_replacing(node,{'children':{'$tuple':[done[id(child)] for child in node.children]}}))
            else:bodies.append(encode(node))
        done.update((id(node),body) for node,body in zip(nodes,bodies))
        result[stage]=bodies
    return result


def graph_for(compilation,plan,source_manifest,contract,**options):
    """Re-derive every producer/route before changing the physical graph."""
    from .async_backend import graph_for as ordinary_graph,stage_stripes
    objects=options.pop('time_exchange_objects','partition_objects')
    continuation=options.pop('root_continuation',False)
    if objects not in ('partition_objects','single'):
        raise NotAdmitted('TIME_EXCHANGE_OPTIONS','Unknown time exchange object layout')
    if options.get('terminal_delivery','materialized')!='materialized':
        raise NotAdmitted('TIME_EXCHANGE','Time exchange materializes its certified final merge')
    original=decode(contract['source_layout']);sources=contract['sources']
    source_comp=replace(compilation,layout=original)
    proved=derive(source_comp,sources,contract['parts'],plan,payload=contract.get('payload','state'),
        completion=contract.get('completion','reducer'))
    if len(proved)!=1:
        raise NotAdmitted('TIME_EXCHANGE','No unique certified producer/reducer derivation')
    comp,root,refined,producers,routes,parents=proved[0]
    if comp.layout!=compilation.layout or refined!=source_manifest['sources']:
        raise NotAdmitted('TIME_EXCHANGE','Exchange changed its refined logical sources')
    assigned=options.get('node_memory_mb')
    if assigned is not None:
        actual=set(producers)|{n.node for n in walk(plan) if n.node not in routes}
        if set(assigned)!=actual:raise NotAdmitted('MEMORY_TIERS','Exchange tiers must cover physical producers and consumers')
        virtual={n.node:assigned[routes.get(n.node,n.node)] for n in walk(plan)}
        options={**options,'node_memory_mb':virtual}
    # The alias graph gives the stages; its first stage is replaced by the producers below, so the aliases are
    # never encoded, and `refined` (validated by the derivation, equal to the manifest's sources above) is not
    # validated again. Pacing is set at the end, on the physical stages.
    graph=ordinary_graph(comp,root,source_manifest,**{**options,'dispatch_pacing':'off','dispatch_capacity':None},
        from_time_exchange=True)
    decoded={name:list(nodes) for name,nodes in graph['stages'].items()}
    first=min(decoded)
    if {n.node for n in decoded[first]}!=set(routes):
        raise NotAdmitted('TIME_EXCHANGE','All source aliases must occupy the first stage')
    decoded[first]=list(producers.values())
    graph['stages']=_encode_stages(decoded)
    graph['node_stage']={n.node:stage for stage,nodes in decoded.items() for n in nodes}
    from .planned_reads import attach
    graph['sources']=attach(sources,(options.get('reader') or {}).get('reads'))
    graph['exchange_time']={k:v for k,v in contract.items() if k!='sources'}
    graph['exchange_routes']=routes
    graph['exchange_producers']=sorted(producers)
    if objects=='single':graph['time_exchange_objects']='single'
    graph.pop('summary_definitions',None);graph.pop('node_encoding',None)
    if assigned is not None:graph['node_memory_mb']=assigned
    graph['counter_stripes']=stage_stripes(decoded,stored=(first,),references=len(routes))
    from .root_continuation import configure
    from .dispatch_pacing import configure as pacing
    # The physical stages exist only after the producer rewrite above.
    return pacing(configure(graph,continuation),options.get('dispatch_pacing','on'),options.get('dispatch_capacity'))


def execute_local(compilation,plan,sources,contract,*,node_memory_mb):
    """Exercise the same immutable messages and durable barrier without AWS."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .codec import ObjectStore
    from .async_backend import graph_for as physical_graph,submit,handle_task,object_reference
    from vivace.lambda_exec.dag_async import LocalAsyncJobStore,LocalAsyncTaskQueue
    with TemporaryDirectory(prefix='vivace-time-exchange-') as directory:
        root=Path(directory);store=ObjectStore(root);jobs=LocalAsyncJobStore();queue=LocalAsyncTaskQueue()
        graph=physical_graph(compilation,plan,{'layout':encode(compilation.layout),'sources':sources},
            node_memory_mb=node_memory_mb,memory_mb=max(node_memory_mb.values()),exchange_time=contract,
            fused_root=False)
        graph['runtime_mode']='local_dag'
        submit(graph,store,jobs,queue)
        while len(queue):
            for message in queue.drain():handle_task(message,ObjectStore(root),jobs,queue)
        state=jobs.get_job(job_id=graph['job_id'])
        if state['status']!='complete':raise NotAdmitted('TIME_EXCHANGE','Local exchange did not complete: '+str(state))
        result=store.read_message(object_reference(store,state['final_results']['message']))
        return result,[row['metrics'] for row in jobs.commits.values()]
