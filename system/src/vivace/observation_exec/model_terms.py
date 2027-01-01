"""Opt-in model inputs and provisional bundle1 coefficients; no online fitting."""
from dataclasses import asdict,dataclass,field
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

CALIBRATION_SOURCE='bundle1_v81_fit'

@dataclass(frozen=True)
class ModelTerms:
    """Time coefficients in seconds per decimal MB or million rows. The planner profile supplies the
    study coefficients."""
    calibration_source:str=CALIBRATION_SOURCE
    submit:dict=field(default_factory=lambda:{
        'inline_gz':dict(fixed_s=.837710,per_byte_s=4.073924/1e6,per_alias_s=.013337,
                         byte_basis='gzip_graph_bytes',status='bundle1_inline_gz_size_proxy'),
        'inline_json':dict(fixed_s=.6349340045586332,per_byte_s=.7791693483932622/1e6,
            per_alias_s=.010516981955108274,byte_basis='graph_json_bytes',status='transport_unidentified_json_proxy_prior'),
        'graph_ref':dict(fixed_s=.837710,per_byte_s=4.073924/1e6,per_alias_s=.013337,
            byte_basis='gzip_graph_bytes',status='transport_unidentified_inherited_inline_gz_prior')})
    pre_create_fixed_s:float=.2758160790725951
    pre_create_per_byte_s:float=.5921185868871875/1e6
    pre_create_per_alias_s:float=.01123885803447866
    completion_residual_s:float=.217532
    startup_s:float=.284885
    transition_s:dict=field(default_factory=lambda:{'invoke':.18716049194335938,'sqs':.28870415503821045})
    fused_transition_s:float=.0075
    invoke_release_s:float=.01574951977956863
    sqs_release_s:float=.012921078
    task_boundary_s:float=.0641186010000625
    handoff_s:float=.0020714789998237393
    graph_load_per_byte_s:float=.03763229705298089/1e6
    endpoint:dict=field(default_factory=lambda:{
        'count_all':dict(input_s_per_row=.09869653193924288/1e6,endpoint_s_per_row=1.0549709281863024/1e6),
        'count':dict(input_s_per_row=.011279217721460313/1e6,endpoint_s_per_row=1.299470053081668/1e6),
        'sum':dict(input_s_per_row=.019171306945591764/1e6,endpoint_s_per_row=1.3163166739134518/1e6)})
    control_job_s:float=.9404530881439304
    control_pre_create_s:float=.824190607737632
    concurrency:int=64
    control_reserved_slots:int=1
    status_wait_s:float=5.
    throttle_backlog_s:float=0.

    def __post_init__(self):
        if not isinstance(self.calibration_source,str) or not self.calibration_source:
            raise ValueError('Calibration source is required')
        for k,v in asdict(self).items():
            if isinstance(v,(str,dict)):continue
            if type(v) not in (int,float) or not isfinite(v) or v<0:
                raise ValueError('Finite nonnegative model coefficient required: '+k)
        if type(self.concurrency) is not int or self.concurrency<1 or type(self.control_reserved_slots) is not int:
            raise ValueError('Integer concurrency and reserved control slots required')
        if self.status_wait_s<=0:raise ValueError('Positive status wait interval required')
        if set(self.submit)!={'inline_json','inline_gz','graph_ref'} or set(self.transition_s)!={'invoke','sqs'}:
            raise ValueError('Explicit transport coefficients required')
        if set(self.endpoint)!={'count_all','count','sum'}:raise ValueError('Fixed aggregate coefficient families required')
        for transport,row in self.submit.items():
            if set(row)!={'fixed_s','per_byte_s','per_alias_s','byte_basis','status'}:
                raise ValueError('Unknown submit coefficient')
            if row['byte_basis'] not in ('graph_json_bytes','gzip_graph_bytes') or not row['status']:
                raise ValueError('Explicit graph byte basis and calibration status required')
            for k in ('fixed_s','per_byte_s','per_alias_s'):nonnegative(row[k],k)
        for value in self.transition_s.values():nonnegative(value,'transition')
        for row in self.endpoint.values():
            if set(row)!={'input_s_per_row','endpoint_s_per_row'}:raise ValueError('Two endpoint coefficients required')
            for value in row.values():nonnegative(value,'endpoint')

    def document(self):return asdict(self)

def nonnegative(value,name):
    if type(value) not in (float,int) or not isfinite(value) or value<0:
        raise ValueError('Finite nonnegative '+name+' required')
    return value


def dispatch_spread_for_graph(graph,*,seconds_per_invoke,calibration_source,enabled=False):
    """Opt-in release model; width follows the submitted physical graph."""
    if type(enabled) is not bool:raise ValueError('Boolean invocation spread opt-in required')
    if not enabled:return None
    width=graph.get('dispatch_workers',16)
    from .dispatch_pacing import MAXIMUM_DISPATCH_WIDTH
    if (graph.get('dispatch','sqs')!='invoke' or type(width) is not int or not 1<=width<=MAXIMUM_DISPATCH_WIDTH
            or not isinstance(calibration_source,str) or not calibration_source):
        raise ValueError('Invocation spread requires an invoke graph, width and provenance')
    return dict(workers=width,seconds_per_invoke=nonnegative(seconds_per_invoke,'seconds per invoke'),
                calibration_source=calibration_source)

def load_runtime_concurrency(path,*,versions=None):
    """Read a recorded runtime sidecar, without AWS or guessing another pin."""
    path=Path(path);raw=path.read_bytes();doc=json.loads(raw)
    if versions is not None and {str(k):str(v) for k,v in doc['versions'].items()}!={str(k):str(v) for k,v in versions.items()}:
        raise ValueError('Concurrency sidecar belongs to another runtime version')
    capacities={}
    for tier,row in doc['functions'].items():
        value=row['reserved']
        if type(value) is not int or value<1 or not str(tier).isdigit():raise ValueError('Positive reserved per-tier capacity required')
        capacities[int(tier)]=value
    if not capacities:raise ValueError('Empty runtime capacity sidecar')
    caps={int(r['tier']):r['maximum_concurrency'] for r in doc.get('mappings',()) if r.get('kind')=='worker'}
    if any(type(v) is not int or v<1 for v in caps.values()):raise ValueError('Positive worker mapping capacity required')
    return dict(reserved_by_tier=capacities,sqs_by_tier={t:min(n,caps.get(t,n)) for t,n in capacities.items()},
        source=str(path),sha256=sha256(raw).hexdigest(),versions=doc.get('versions'),
        basis='recorded reservation; SQS also respects worker event-source mapping cap',aws_calls=0)

def submission_terms(inputs,parameters):
    mode=inputs['submit_transport']
    if mode not in parameters.submit:raise ValueError('Unknown submission transport')
    p=parameters.submit[mode]
    size=nonnegative(inputs[p['byte_basis']],p['byte_basis'])
    aliases=nonnegative(inputs.get('aliases',0),'aliases')
    submit=p['fixed_s']+size*p['per_byte_s']+aliases*p['per_alias_s']
    pre=parameters.pre_create_fixed_s+nonnegative(inputs['graph_json_bytes'],'graph JSON bytes')*parameters.pre_create_per_byte_s+aliases*parameters.pre_create_per_alias_s
    return dict(submit_seconds=submit,pre_create_seconds=pre,completion_residual_seconds=parameters.completion_residual_s,
        transport=mode,transport_bytes=size,byte_basis=p['byte_basis'],transport_fit_status=p['status'],
        aliases=aliases,calibration_source=parameters.calibration_source)

def overlap_ready(submission,job_seconds):
    """A result requires both submit acceptance and job completion.

    Pre-create is an independently calibrated boundary. Submit extends into
    job execution; its whole wall duration is never added to the whole job.
    """
    nonnegative(job_seconds,'job seconds')
    ready=max(submission['submit_seconds'],submission['pre_create_seconds']+job_seconds)+submission['completion_residual_seconds']
    return dict(predicted_seconds=ready,predicted_job_seconds=job_seconds,
        predicted_submission_overlap_seconds=max(0,min(job_seconds,submission['submit_seconds']-submission['pre_create_seconds'])),
        readiness_formula='max(submit, pre_create + job) + completion_residual',
        overlap_scope='Timing proxy: submit wall and pre-create have different observed origins; the max uses zero-aligned forecasts. The residual also includes graph preparation; no pure physical overlap is identified.',
        **submission)


def inputs_from_graph(graph,estimate,*,submit_transport='inline_gz',concurrency=None,
                      graph_json_bytes=None,gzip_graph_bytes=None,pricing_correction=False):
    """Derive forecast quantities from the plan/immutable metadata, never timings.

    Optional byte counts bind archived graph metadata to a replay. They do not
    contain measured latency, REPORT duration, answer cardinality or residuals.
    """
    import gzip
    from .runtime_common import json_bytes
    from .serde import decode
    from .graph_codec import decode_node
    from .storage_pricing import has_read_descriptor,range_request_profile
    if graph['plan_id']!=estimate['plan_id']:raise ValueError('Graph and forecast plan identity differ')
    groups=[[n['node'] for n in graph['stages'][stage]] for stage in sorted(graph['stages'])]
    nodes={n.get('node_id',n['node']):n for n in estimate['invocations']}
    if set(nodes)!={n for group in groups for n in group}:raise ValueError('Graph and forecast task identity differ')
    body=json_bytes(graph);work={};missing=[];query=decode(graph['query'])
    for stage in sorted(graph['stages']):
        for encoded in graph['stages'][stage]:
            name=encoded['node'];node=nodes[name]
            plan=decode_node(encoded,graph.get('summary_definitions',{}))
            sources=[graph['sources'][s] for s in plan.sources if s in graph.get('sources',{})]
            role=graph.get('roles',{}).get(name)
            if role in ('key','prepare') and graph.get('derivation'):
                if role=='key':
                    key=next(iter(plan.cells))[0];source=graph['right_sources'][key]
                else:
                    source=graph['prepare_source']
                sources=[source]
            # Co-located joins read their secondary objects too. The native
            # source metric may report only the primary input; the model
            # prices every source object in the physical work ledger.
            sources=[part for s in sources for part in (s,*(s.get('join_inputs') or {}).values())]
            span=node.get('source_span_profile')
            if span is not None:
                # Physical exchange prices already include footer/data spans
                # and their waves. source_gets counts HTTP requests here.
                legacy=len(sources)
                if not legacy:raise ValueError('Prepriced source spans require graph source objects')
                upper='upper' in span['basis'] or 'unavailable' in span['basis']
                profile=dict(span,requests=span['gets'],physical_basis=span['basis'],
                    basis='block_fallback_upper_bound' if upper else 'prepriced_physical_source_spans')
                row=dict(source_http_gets=span['gets'],source_request_waves=span['waves'],
                    source_baseline_request_waves=span['waves'],source_objects=legacy,
                    geometry_complete=True,range_profiles=[profile])
            else:
                profiles=[];unresolved=0
                for source in sources:
                    if source.get('read_mode')!='certified_ranges':
                        profiles.append(dict(requests=1,waves=1,basis='whole_object_path',
                            object_sha256=source.get('sha256'),request_bytes=source.get('bytes'),
                            excluded='retries and cache reuse'))
                        continue
                    if not (has_read_descriptor(source) or isinstance(((source.get('key_range') or {}).get('footer') or {}).get('row_groups'),list)):
                        unresolved+=1;continue
                    columns=['custkey','acctbal_cents','sys_start','sys_end'] if role=='prepare' else node.get('source_loaded_columns')
                    leaf=graph.get('leaf_execution',{}).get(name,{})
                    profiles.append(range_request_profile(source,columns=columns,prefetch=role!='prepare',
                        chunk_rows=leaf.get('max_chunk_rows') if leaf.get('mode')=='chunked' else None,
                        buffer_bytes=leaf.get('io_buffer_bytes')))
                legacy=nonnegative(node.get('source_gets',0),'source objects')
                unresolved=max(unresolved,legacy-len(profiles))
                if legacy and not profiles:missing.append(name)
                row=dict(source_http_gets=sum(p['requests'] for p in profiles)+unresolved,
                    source_request_waves=sum(p['waves'] for p in profiles)+unresolved,
                    geometry_complete=not unresolved,range_profiles=profiles,source_objects=legacy)
            scope=graph.get('node_scope',{}).get(name)
            logical=decode(graph['scopes'][scope]['query']) if scope else query
            applicable=[op for i,op in enumerate(logical.ops) if op.kind=='at' and i<plan.interface.prefix
                        and op.aggregate in ('count_all','count','sum')]
            # These fits describe the source's at kernel. Raw join and final
            # observers retain their existing unmeasured coefficients.
            if legacy and len(applicable)==1 and not any(op.kind=='aligned_join' for op in logical.ops):
                row.update(aggregate=applicable[0].aggregate,
                    input_rows=node.get('native_kernel_input_rows',node.get('source_input_rows',node.get('operator_input_rows',0))),
                    endpoint_rows=node.get('predicted_rows',0),endpoint_basis='planned_source_state_row_upper')
            if pricing_correction:
                aggregates=[op.aggregate for op in logical.ops if op.kind=='at']
                if len(aggregates)==1:row['observer_aggregate']=aggregates[0]
                # Ordinary time producers carry partition aliases rather
                # than the raw exchange ledger's explicit s3_puts column.
                # Each alias writes a header/payload plus one producer index.
                aliases=sum(owner==name for owner in graph.get('exchange_routes',{}).values())
                if aliases and 's3_puts' not in node:row['exchange_put_objects']=2*aliases+1
            work[name]=row
    if type(pricing_correction) is not bool:raise ValueError('Boolean pricing correction opt-in required')
    extra={}
    if pricing_correction:
        import base64
        from .graph_transport import encode_graph,DICTIONARY,DEFAULT_INLINE_MAX_BYTES
        wire,_=encode_graph(graph,DICTIONARY)
        compressed=gzip.compress(wire,compresslevel=1,mtime=0)
        if gzip_graph_bytes is None:gzip_graph_bytes=len(compressed)
        if submit_transport=='auto':
            inline=json_bytes(dict(action='submit',graph_gz=base64.b64encode(compressed).decode(),profile_submit=True))
            submit_transport='inline_gz' if len(inline)<=DEFAULT_INLINE_MAX_BYTES else 'graph_ref'
        extra['pricing_features']=dict(dispatch_workers=graph.get('dispatch_workers',16),
            graph_validation=graph.get('graph_validation','rederive'),
            observer_decode=graph.get('observer_decode','legacy'),
            root_continuation=root_continuation_inputs(graph,estimate))
    return dict(schema=1,plan_id=graph['plan_id'],groups=groups,node_work=work,**extra,
        graph_json_bytes=len(body) if graph_json_bytes is None else graph_json_bytes,
        gzip_graph_bytes=len(gzip.compress(body,mtime=0)) if gzip_graph_bytes is None else gzip_graph_bytes,
        submit_transport=submit_transport,aliases=estimate.get('exchange_graph_aliases',estimate.get('exchange_aliases',0)),
        dispatch=graph.get('dispatch',estimate.get('forecast_dispatch','invoke')),
        fused_root=False if graph.get('root_continuation') else graph.get('fused_root',True),
        control_memory_mb=estimate.get('control_memory_mb'),concurrency=concurrency,
        graph_sha256=sha256(body).hexdigest(),source_geometry_missing=missing,
        raw_join_transfer=graph.get('kind') in ('runtime_key_exchange_v1','runtime_broadcast_exchange_v1'),
        byte_basis='archived_graph_metadata' if graph_json_bytes is not None else 'serialized_candidate_graph',
        input_scope='plan and immutable footer quantities only; no measured task/runtime outcome')


def root_continuation_inputs(graph,estimate):
    """Possible barrier closers and nominal/physical tiers, independent of times."""
    from .root_continuation import predecessor
    stages=sorted(graph['stages'])
    if not graph.get('root_continuation'):return dict(enabled=False)
    prior=next(s for s in stages if predecessor(graph,s))
    root=graph['root'];tiers=estimate['node_memory_mb']
    names=[n['node'] for n in graph['stages'][prior]]
    eligible=[n for n in names if tiers[n]>=tiers[root]]
    return dict(enabled=True,root=root,predecessors=names,eligible_closers=eligible,
        requested_root_memory_mb=tiers[root],possible_physical_tiers=sorted({tiers[n] for n in eligible}),
        guaranteed_in_place=len(eligible)==len(names),
        basis='last successful atomic predecessor commit; root requested tier <= actual closer tier')
