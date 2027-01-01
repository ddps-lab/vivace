"""Prepare once, join at each left owner, then use the existing reducers."""
from dataclasses import replace
from hashlib import sha256
from time import time
import uuid

from .algebra import NotAdmitted, Op, Query
from .broadcast_join import BroadcastCoPartition, filtering_contract
from .runtime_common import json_bytes, leaf_nodes
from .serde import encode, decode

KIND = 'runtime_broadcast_exchange_v1'


def graph_for(*,query,left_source,left_footer,left_manifest,right_source,right_footer,
              right_manifest,affinity,time_parts=1,memory_mb=5120,node_memory_mb=None,job_id=None,
              deployment_versions=None,runtime_mode='local_dag',dispatch='sqs',
              graph_validation='identity',profile_runtime=False,dispatch_workers=16,observer_decode='bounded_scan',
              dispatch_pacing='on',dispatch_capacity=None,payload_validation=None,control_validation='binding',
              reader=None):
    from .reader_knobs import checked_reader
    reader=checked_reader(reader)
    from .co_partition import validate_identity_affinity
    from .key_exchange import validate_manifest
    from .key_ranges import key_source_identity
    from .native_objects import key_range_manifest
    from .planner import compile_query,layout,trees,_compile_trees,Interface,Tree
    from .kernels import query_id
    from .time_tiling import window_cuts
    filtering = filtering_contract(query)
    for source,proof,manifest in ((left_source,left_footer,left_manifest),
                                  (right_source,right_footer,right_manifest)):
        if source.get('carry_sources'):
            raise NotAdmitted('BROADCAST_SOURCE','One complete immutable original per relation required')
        validate_manifest(source,proof,manifest)
    validate_identity_affinity(affinity,left_source,left_footer,query.ops[0].columns[1])
    if (type(time_parts) is not int or time_parts<1 or
            filtering['completion']=='existence' and time_parts!=1):
        raise NotAdmitted('BROADCAST_QUERY','Time subdivision belongs to snapshot completion')
    raw = dict(query=encode(query),left_source=left_source,left_footer=left_footer,
        left_manifest=left_manifest,right_source=right_source,right_footer=right_footer,
        right_manifest=right_manifest,affinity=affinity,time_parts=time_parts)
    snapshot=sha256(json_bytes(raw)).hexdigest()
    reader_layout,sources=key_range_manifest([left_source],
        {key_source_identity(left_source):left_footer},left_manifest['cuts'])
    prepare_layout,prepare_sources=key_range_manifest([right_source],
        {key_source_identity(right_source):right_footer},[])
    if (reader_layout.cuts!=prepare_layout.cuts or left_source['epoch']!=right_source['epoch']
            or left_source.get('time_unit','seconds')!=right_source.get('time_unit','seconds')):
        raise NotAdmitted('BROADCAST_SOURCE','Both originals require the same exact time coordinates')
    ownership=BroadcastCoPartition((('history',query.ops[0].columns[1]),(query.inputs[0].name,'key')),
        reader_layout.key_range_ownership,right_source['footer_sha256'],sha256(json_bytes(affinity)).hexdigest())
    spec=replace(reader_layout,key_range_ownership=None,co_partition=ownership,
                 inputs=(query.inputs[0].name,),snapshot=snapshot)
    spec.validate()
    whole=compile_query(query,spec,witness_rounds=False)
    comp=whole
    at=[i for i,op in enumerate(query.ops) if op.kind=='at']
    if time_parts>1:
        refined=replace(layout(spec.keys,window_cuts(spec,time_parts,microseconds=True),'TK',len(spec.keys)),
            inputs=spec.inputs,co_partition=ownership,
            snapshot=sha256(json_bytes(dict(parent=snapshot,cuts=time_parts))).hexdigest())
        comp=_compile_trees(query,refined,whole.analysis,
            (next(t for t in trees(refined) if t.name=='time_first'),),Interface(len(query.ops)),witness_rounds=False)
    def eligible(root):
        leaves=list(leaf_nodes(root))
        if not root.children or len({n.interface for n in leaves})!=1:return False
        summary=leaves[0].interface.summary
        if summary is None or summary.representation!='observation' or summary.functional:return False
        return (summary.at==at[0] and summary.end==summary.at+1 if at else
                summary.end==len(query.ops) and query.ops[summary.at].kind=='reduce')
    plans=[p for p in comp.plans if p.node==('time_first' if time_parts>1 else 'direct') and eligible(p)]
    if not plans:raise NotAdmitted('BROADCAST_QUERY','No certified left-complete partial state')
    root=max(plans,key=lambda p:(p.schedule_score,p.fingerprint))
    routes,time_outputs,time_nodes={}, {}, {}
    if time_parts==1:
        producers={c.node:replace(c,node='join/'+c.node) for c in root.children}
        root=replace(root,children=tuple(producers[c.node] for c in root.children))
        producers={n.node:n for n in producers.values()}
    else:
        aliases=list(leaf_nodes(root));state=aliases[0].interface
        producers={}
        for tile in spec.tiles:
            prefix=_compile_trees(query,spec,whole.analysis,
                (Tree('join/'+tile.name,tile.cells,sources=(tile.name,)),),state,witness_rounds=False)
            if not prefix.plans:raise NotAdmitted('BROADCAST_QUERY','Missing whole-window producer state')
            producer=max(prefix.plans,key=lambda p:(p.schedule_score,p.fingerprint))
            producers[producer.node]=producer
            units={k for k,_ in tile.cells}
            targets=[n for n in aliases if {k for k,_ in n.cells}==units]
            routes.update({n.node:producer.node for n in targets})
            time_outputs[producer.node]=dict(layout=encode(comp.layout),source_snapshot=spec.snapshot,
                                             targets=[encode(n) for n in targets])
        time_nodes={n.node:n for n in root.children}
    read_query=Query((Op('select',expression=filtering['left_predicate']),),input_types=query.input_types)
    read_comp=compile_query(read_query,reader_layout,witness_rounds=False)
    read_nodes={}
    for name,node in producers.items():
        completed=_compile_trees(read_query,reader_layout,read_comp.analysis,
            (Tree(name,node.cells,sources=node.sources),),Interface(1),witness_rounds=False)
        read_nodes[name]=encode(max(completed.plans,key=lambda p:(p.schedule_score,p.fingerprint)))
    prep_query=Query((Op('select',expression=filtering['right_predicate']),))
    prep_comp=compile_query(prep_query,prepare_layout,witness_rounds=False)
    prep=replace(next(p for p in prep_comp.plans if not p.children and p.interface.prefix==1),node='prepare')
    stages={'observation-000':[encode(prep)],'observation-001':[encode(n) for n in producers.values()]}
    if time_nodes:stages['observation-002']=[encode(n) for n in time_nodes.values()]
    stages[f'observation-{len(stages):03d}']=[encode(root)]
    roles={'prepare':'prepare',**{n:'producer' for n in producers},**{n:'time' for n in time_nodes},root.node:'root'}
    assigned=dict(node_memory_mb) if node_memory_mb is not None else {n:memory_mb for n in roles}
    if (type(memory_mb) is not int or memory_mb<1 or set(assigned)!=set(roles)
            or any(type(t) is not int or t<1 for t in assigned.values())):
        raise NotAdmitted('MEMORY_TIERS','Cover every broadcast task with a positive tier')
    if deployment_versions is not None:
        deployment_versions={str(k):str(v) for k,v in deployment_versions.items()}
        if any(str(t) not in deployment_versions or not deployment_versions[str(t)].isdecimal()
               or int(deployment_versions[str(t)])<1 for t in assigned.values()):
            raise NotAdmitted('DEPLOYMENT_VERSIONS','Every tier requires a published numeric version')
    job_id=job_id or 'obs-'+uuid.uuid4().hex
    if (not job_id.startswith('obs-') or runtime_mode not in ('local_dag','async_dag_remote')
            or dispatch not in ('sqs','invoke')):
        raise NotAdmitted('BROADCAST_CONTRACT','Invalid namespace or execution mode')
    certificate=dict(kind='filtered_interval_broadcast_v1',source_snapshot=snapshot,
        left_identity_ownership=encode(reader_layout.key_range_ownership),
        affinity_sha256=ownership.affinity_sha256,right_footer_sha256=right_source['footer_sha256'],
        filtering=encode(filtering),coverage=dict(prepare_task='prepare',producers=sorted(producers),
            complete_rhs_per_producer=True,left_identities_disjoint_complete=True),
        matching='equal_native_int64_key_and_nonempty_half_open_intersection',
        multiplicity='nonoverlapping_right_timeline; each left identity owned once',
        observation='snapshot_pointwise_or_count_of_key_existence',
        completion='left_identity_then_time_then_global' if at else 'left_identity_then_global',
        boundary_state='half_open_step_state_carry_v1' if at else None)
    binding=dict(query_id=query_id(query),source_snapshot=snapshot,contract_sha256=sha256(json_bytes(certificate)).hexdigest())
    from .key_exchange_graph import SMALL_STAGE_TASKS
    stripes={s:1 if len(nodes)<=SMALL_STAGE_TASKS else 64 for s,nodes in stages.items()}
    if len(producers)*max(1,time_parts)*512>250000:stripes['observation-001']=64
    graph = dict(kind=KIND,job_id=job_id,query=encode(query),query_id=query_id(query),layout=encode(comp.layout),
        producer_layout=encode(spec),reader_layout=encode(reader_layout),reader_query=encode(read_query),reader_nodes=read_nodes,
        sources=sources,prepare_source=next(iter(prepare_sources.values())),prepare_query=encode(prep_query),
        prepare_layout=encode(prepare_layout),filtering=encode(filtering),stages=stages,
        node_stage={n['node']:s for s,nodes in stages.items() for n in nodes},root=root.node,plan_id=root.fingerprint,
        roles=roles,routes=routes,time_outputs=time_outputs,certificate=certificate,binding=binding,derivation=raw,
        memory_mb=memory_mb,node_memory_mb=assigned,deployment_versions=deployment_versions,
        terminal_delivery='materialized',counter_stripes=stripes,dispatch=dispatch,fused_root=False,
        observation_aware=bool(root.compression),observer_mode=comp.analysis.observer_mode,
        runtime_mode=runtime_mode,submitted_at_epoch_s=time())
    if reader:graph['reader']=reader  # Forward the same reader options to each join worker.
    from .runtime_options import configure
    # A broadcast reducer receives no range-routed payload, so payload_validation
    # only round-trips the legacy (absent) field for certify_graph.
    return configure(graph,graph_validation=graph_validation,profile_runtime=profile_runtime,
                     dispatch_workers=dispatch_workers,observer_decode=observer_decode,
                     dispatch_pacing=dispatch_pacing,dispatch_capacity=dispatch_capacity,
                     payload_validation=payload_validation,control_validation=control_validation)


def certify_graph(graph):
    if graph.get('kind')!=KIND:raise NotAdmitted('BROADCAST_CONTRACT','Unexpected graph kind')
    raw={**graph['derivation'],'query':decode(graph['derivation']['query'])}
    from .runtime_options import rederive
    expected=graph_for(**raw,memory_mb=graph['memory_mb'],node_memory_mb=graph['node_memory_mb'],
        job_id=graph['job_id'],runtime_mode=graph['runtime_mode'],deployment_versions=graph.get('deployment_versions'),
        dispatch=graph['dispatch'],reader=graph.get('reader'),**rederive(graph))
    ignored={'submitted_at_epoch_s'}
    if set(graph)-ignored!=set(expected)-ignored or any(graph[k]!=v for k,v in expected.items() if k not in ignored):
        raise NotAdmitted('BROADCAST_CERTIFICATE','Graph differs from the immutable broadcast derivation')
    return True
