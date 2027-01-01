"""Price filtered interval broadcast in the same range-exchange candidate pool."""
from dataclasses import replace
from hashlib import sha256
from math import ceil,isfinite

from .algebra import NotAdmitted
from .broadcast_graph import graph_for
from .broadcast_join import filtering_contract, PREP_BATCH_ROWS, PAYLOAD_ROW_BYTES
from .cost import price_tier
from .exchange_io import request_waves
from .runtime_common import json_bytes
from .serde import decode,encode


def _profile(source,query):
    filtering=filtering_contract(query)
    profile=source.get('broadcast_profile')
    if profile is None:
        return dict(rows=source['right_footer']['rows'],basis='whole RHS row bound; filter selectivity unknown')
    if (profile.get('kind')!='filtered_rhs_profile_v1'
            or (profile.get('source_footer_sha256')!=source['right_source'].get('footer_sha256')
                if 'source_footer_sha256' in profile else profile.get('source_sha256')!=source['right_source'].get('sha256'))
            or profile.get('window')!=[source['right_source']['start'],source['right_source']['end']]
            or profile.get('predicate_sha256')!=sha256(json_bytes(encode(filtering['right_predicate']))).hexdigest()
            or type(profile.get('rows')) is not int or not 0<=profile['rows']<=source['right_footer']['rows']
            or 'object_bytes' in profile and (type(profile['object_bytes']) is not int or profile['object_bytes']<1)):
        raise NotAdmitted('BROADCAST_PROFILE','Filtered rows must bind the immutable RHS, predicate and window')
    return profile


def _ratios(source,empirical,l):
    observed=source.get('broadcast_profile',{}).get('left_empirical')
    if observed:
        k=observed['partitions']
        if (type(k) is not int or k<1 or l%k and k%l or not observed.get('evidence')
                or any(len(observed.get(f,()))!=k or any(not isinstance(v,(int,float)) or not isfinite(v) or v<0 for v in observed[f])
                       for f in ('filtered_per_owned','joined_per_owned','state_per_owned'))):
            raise NotAdmitted('BROADCAST_PROFILE','Complete nested producer-shape evidence required')
        return [[max(observed[f][j] for j in range(i*k//l,max(i*k//l+1,(i+1)*k//l)))
                 for i in range(l)] for f in ('filtered_per_owned','joined_per_owned','state_per_owned')]
    if empirical:
        records=empirical['ranges'].values()
        joined=max(v for r in records for v in r['join_rows_per_input'])
        state=max(v for r in records for v in r['state_rows_per_input'])
        return [[empirical['retained_fraction']]*l,[joined]*l,[state]*l]
    # No selectivity/distribution proof: use the complete RHS for a pair bound.
    return [[1.]*l,[float(source['right_footer']['rows'])]*l,
            [2.*source['right_footer']['rows']]*l]


def _price(graph,source,model,profile):
    from .key_exchange_planning import _empirical,_widths,_read,_quantity,_time_shapes,_finish,REQUEST_RATES
    from .structural_memory import physical_envelope
    raw=graph['derivation'];query=decode(graph['query'])
    empirical=_empirical(query,raw,source.get('empirical'))
    widths=_widths(raw,source['width_contracts'])
    l=len(raw['left_manifest']['ranges']);t=raw['time_parts'];timed=decode(graph['filtering'])['completion']=='time'
    filtered,joined,state=_ratios(source,empirical,l)
    rhs=profile['rows'];payload=rhs*PAYLOAD_ROW_BYTES
    wire=profile.get('object_bytes',payload)
    quantities,nodes={},[]
    units=dict.fromkeys(REQUEST_RATES,0)
    def add(name,role,quantity,*,source_bytes=0,source_rows=0,received=0,sent=0,incoming=0,outgoing=0,
            read_groups=(),write_groups=(),kernels=None):
        quantities[name]=quantity
        envelope=physical_envelope(dict(nodes=quantities),(name,))
        index_bytes=quantity.get('broadcast_index_workspace_bytes',0)
        if index_bytes:
            envelope={**envelope,'diagnostic_bytes':envelope['diagnostic_bytes']+index_bytes,
                'broadcast_index_workspace_bytes':index_bytes,'broadcast_index_row_bytes':model.broadcast_index_row_bytes,
                'byte_basis':envelope['byte_basis']+' + assumed numeric hash-index workspace'}
        kernels=kernels or [0]*5
        byte,enc,*dec=model.exchange_coefficients
        cpu=sum(n*c for n,c in zip(kernels,model.kernel_seconds))+sent*enc+received*dec[2]
        waves=request_waves(model,read_groups,write_groups)
        gets,puts=sum(n for n,_ in read_groups),sum(n for n,_ in write_groups)
        request=waves['read_request_seconds']+waves['write_request_seconds']
        opened=(model.latency_coefficients[0] if source_rows and model.latency_coefficients else 0)
        io=source_bytes/model.object_bytes_per_second+(incoming+outgoing)*byte+request
        node=price_tier(dict(node=name,role=role,predicted_rows=sent,predicted_bytes=outgoing,
            predicted_cpu_seconds=cpu,predicted_seconds=cpu+io+opened,predicted_memory_bytes=envelope['diagnostic_bytes'],
            kernel_rows=kernels,source_object_seconds=opened,source_read_bytes=source_bytes,
            source_gets=int(bool(source_rows)),source_input_rows=source_rows,io_bytes=source_bytes,io_gets=gets,
            exchange_read_bytes=incoming,exchange_write_bytes=outgoing,exchange_serialized_rows=sent,
            exchange_decoded_rows=[0,0,received],exchange_witness_read_bytes=0,s3_gets=gets,s3_puts=puts,
            structural_admission=envelope,admission_basis='broadcast_index_and_three_quantities',
            object_io=dict(waves,read_groups=read_groups,write_groups=write_groups,
                enabled=model.parallel_exchange_io,reader_parallelism=model.exchange_read_parallelism,
                key_reader_parallelism=model.key_exchange_read_parallelism,writer_parallelism=model.exchange_write_parallelism)),model)
        nodes.append(node);units['s3_get']+=gets;units['s3_put']+=puts
    whole_rhs=raw['right_footer']['rows']
    working=min(PREP_BATCH_ROWS,whole_rhs)
    q=_quantity('prepare','prepare',whole_rhs,0,rhs,rhs,
        dict(read_decode=working*widths['decoded']['right'],merge=0,
             encode=2*wire,timeline_cleanup=3*payload))
    q['internal_kernel_rows']=dict(read_decode=working,merge=0,encode=min(working,rhs),timeline_cleanup=min(working,rhs))
    q['streaming_prepare_batch_rows']=PREP_BATCH_ROWS
    add('prepare','prepare',q,source_bytes=raw['right_source']['bytes'],source_rows=whole_rhs,
        sent=rhs,outgoing=wire,read_groups=[(1,1)],write_groups=[(1,1)],kernels=[whole_rhs,whole_rhs+rhs,0,0,0])
    reader,writer=model.exchange_read_parallelism,model.exchange_write_parallelism
    states=[]
    for name,role in graph['roles'].items():
        if role!='producer':continue
        node=next(decode(n) for n in graph['stages'][graph['node_stage'][name]] if n['node']==name)
        index=int(graph['sources'][node.sources[0]]['key_range_owner'].removeprefix('kr'))
        read=_read(raw,'left',index,source.get('read_metadata',{}));owned=read['owned_rows']
        retained=min(owned,ceil(owned*filtered[index]));done=ceil(owned*joined[index])
        state_rows=max(1,ceil(owned*state[index])) if timed else 1
        states.append(state_rows)
        sent=state_rows+2*(t-1) if t>1 else state_rows
        live=2*state_rows+sent if t>1 else state_rows
        width=widths['state'] if timed else widths['scalar']
        q=_quantity(name,role,read['decoded_rows'],rhs,live,max(done,state_rows),
            dict(read_decode=read['decoded_rows']*widths['decoded']['left'],
                 merge=payload+wire,
                 encode=live*width,timeline_cleanup=max(done,state_rows)*widths['left']),
            empirical=True,transmitted=sent)
        # The RHS is a compact hash index, not a temporal-state merge buffer.
        q['internal_kernel_rows']=dict(merge=0)
        q.update(broadcast_index_rows=rhs,broadcast_index_workspace_bytes=rhs*model.broadcast_index_row_bytes,
                 broadcast_payload_bytes=payload,index_workspace_basis='assumed bytes per compact numeric hash-index row')
        writes=[(t,writer),(t,writer),(1,1)] if t>1 else [(1,1),(1,1)]
        add(name,role,q,source_bytes=read['read_bytes'],source_rows=read['decoded_rows'],received=rhs,
            sent=sent,incoming=wire,outgoing=sent*width,read_groups=[(1,1),(1,1)],write_groups=writes,
            kernels=[read['decoded_rows']+retained,done,0 if timed else done,retained+rhs,0 if timed else owned])
    total=sum(states)
    guards,points,basis=_time_shapes(empirical,t,total,l)
    times=[n for n,r in graph['roles'].items() if r=='time']
    for i,name in enumerate(times):
        upper,point=guards[i],points[i]
        q=_quantity(name,'time',0,upper,1,upper,
            dict(read_decode=0,merge=upper*widths['state'],encode=widths['scalar'],timeline_cleanup=upper*widths['state']),
            empirical=True,transmitted=1)
        q['time_shape_basis']=basis
        add(name,'time',q,received=point,sent=1,incoming=point*widths['state'],outgoing=widths['scalar'],
            read_groups=[(l,reader),(l,reader)],write_groups=[(1,1),(1,1)],kernels=[0,point,point,0,1])
    received=len(times) if times else total
    width=widths['scalar'] if times or not timed else widths['state']
    q=_quantity(graph['root'],'root',0,received,1,received if timed and not times else 1,
        dict(read_decode=0,merge=received*width,encode=widths['scalar'],
             timeline_cleanup=(received if timed and not times else 1)*width),empirical=timed and not times,transmitted=1,final_rows=1)
    children=len(times) or l
    add(graph['root'],'root',q,received=received,sent=1,incoming=received*width,outgoing=widths['scalar'],
        read_groups=[(children,reader),(children,reader)],write_groups=[(1,1),(1,1)],
        kernels=[0,received if timed else 0,received if timed else 0,0,received])
    groups=[[n['node'] for n in graph['stages'][s]] for s in sorted(graph['stages'])]
    units['s3_get']+=len(nodes)+2;units['s3_put']+=2
    units['dynamodb_rru']=2*len(nodes)+l+len(times)+1
    units['dynamodb_wru']=2*len(nodes)+4*len(groups)+2
    units['sqs_request']=3*len(nodes) if graph['dispatch']=='sqs' else 0
    base=dict(ownership=source.get('label','raw')+f'/key_ranges/{l}/broadcast/time/{t}',root=graph['root'],
        layout_snapshot=graph['layout']['snapshot'],structural_quantities=dict(nodes=quantities),request_floor_units=units,
        key_exchange_objects=1,key_exchange_write_bytes=wire,key_exchange_read_bytes=wire*l,
        exchange_axis='broadcast',exchange_kind='broadcast',exchange_aliases=len(graph['routes']),
        input_source_tasks=l,key_reducers=0,time_reducers=len(times),native_bundles={},
        task_dispatch=graph['dispatch'],
        broadcast_profile=dict(rows=rhs,payload_bytes=payload,object_bytes=wire,index_row_bytes=model.broadcast_index_row_bytes,
            transfer_basis='measured compact Parquet bytes' if 'object_bytes' in profile else 'uncompressed compact row estimate'),
        assumptions=['Complete filtered RHS is replicated; left primary-key histories remain disjoint.',
            'Join/state and index workspace are empirical; preparation has an enforced input batch bound.',
            'Index build plus left probes use the existing join-row CPU coefficient.'])
    return _finish(nodes,groups,model,base=base)


def candidates(query,inputs,model):
    from .analysis import analyze
    from .planner import Compilation
    from .native_planning import NativeCandidate
    result=[]
    for source in inputs:
        dispatch=source.get('dispatch',model.task_dispatch if model.task_dispatch in ('sqs','invoke') else 'sqs')
        concrete=replace(model,task_dispatch=dispatch)
        try: profile=_profile(source,query)
        except NotAdmitted as error:
            if error.code=='BROADCAST_QUERY':continue
            raise
        for left in source['left_manifests']:
            parts=source.get('time_parts',(1,2,4,8,16,32,64)) if any(op.kind=='at' for op in query.ops) else (1,)
            for t in parts:
                raw={k:source[k] for k in ('left_source','left_footer','right_source','right_footer','affinity')}
                graph=graph_for(query=query,**raw,left_manifest=left,right_manifest=source['right_manifests'][0],
                    time_parts=t,memory_mb=max(model.memory_tiers_mb),job_id='obs-broadcast-candidate',runtime_mode='async_dag_remote',
                    dispatch=dispatch)
                root=decode(graph['stages'][graph['node_stage'][graph['root']]][0])
                comp=Compilation(query,decode(graph['layout']),[root],[],analyze(query))
                price=_price(graph,source,concrete,profile)
                execution=dict(key_exchange=graph['derivation'],broadcast_exchange=True,
                    key_exchange_groups=[[n['node'] for n in graph['stages'][s]] for s in sorted(graph['stages'])],
                    key_exchange_roles=graph['roles'],key_exchange_routes=graph['routes'],worker_chain=True)
                result.append(NativeCandidate(price['ownership'],comp,graph['sources'],root,price,
                    profile={'key_exchange':True},model=concrete,execution=execution))
                if not all(n['fits_tier'] for n in price['invocations'] if n['role'] in ('prepare','producer')):break
    return result
