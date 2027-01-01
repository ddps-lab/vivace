"""Price original-file range exchange in the common calibrated candidate pool.

The semantic proof never consumes cardinality predictions. Q1 comes from the
immutable row groups; join/skew observations are labelled empirical when they
are transferred to another source snapshot. Existing cost constants are reused.
"""
from dataclasses import replace
from math import ceil, floor, isfinite

from .algebra import NotAdmitted
from .cost import price_tier, add_control_cost
from .key_exchange_graph import graph_for
from .kernels import query_id
from .serde import encode, decode
from .structural_memory import physical_envelope

# Same archived service-request convention as evidence_ledger/audit_evidence.py.
REQUEST_RATES = dict(s3_get=0.0000004, s3_put=0.000005,
    dynamodb_rru=0.000000125, dynamodb_wru=0.000000625, sqs_request=0.0000004)


def _allocate(total, weights):
    if not weights or any(not isfinite(w) or w < 0 for w in weights) or not sum(weights):
        raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Nonnegative nonempty range weights are required')
    scaled = [total*w/sum(weights) for w in weights]
    counts = [floor(n) for n in scaled]
    for i in sorted(range(len(counts)), key=lambda i: (-(scaled[i]-counts[i]), i))[:total-sum(counts)]:
        counts[i] += 1
    return counts


def _allocate_capped(total, weights, capacities):
    """Round empirical row shares inside immutable ownership capacities."""
    if total>sum(capacities) or len(weights)!=len(capacities):
        raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Retained population exceeds complete ownership')
    wanted = _allocate(total,weights)
    counts = [min(n,capacity) for n,capacity in zip(wanted,capacities)]
    remaining = total-sum(counts)
    while remaining:
        free = [capacity-n for capacity,n in zip(capacities,counts)]
        active = [w if capacity else 0 for w,capacity in zip(weights,free)]
        extra = _allocate(remaining,active if sum(active) else free)
        added = [min(n,capacity) for n,capacity in zip(extra,free)]
        if not sum(added):
            raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Cannot allocate retained rows inside ownership')
        counts = [n+a for n,a in zip(counts,added)]
        remaining -= sum(added)
    return counts


def _empirical(query, raw, supplied):
    if supplied is None:
        return None
    if (supplied.get('kind') != 'runtime_key_exchange_shape_v1'
            or supplied.get('query_id') != query_id(query)
            or supplied.get('window') != [raw['left_source']['start'], raw['left_source']['end']]
            or not supplied.get('evidence')
            or not isinstance(supplied.get('retained_fraction'), (int, float))
            or not 0 <= supplied['retained_fraction'] <= 1):
        raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Empirical shapes must bind the query, window and evidence')
    for count, entry in supplied.get('ranges', {}).items():
        if not count.isdecimal() or int(count) < 1:
            raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Invalid empirical range count')
        for field in ('customer_shares', 'row_shares', 'join_rows_per_input', 'state_rows_per_input'):
            values = entry.get(field, ())
            if (len(values) != int(count) or any(not isinstance(v, (int, float)) or not isfinite(v) or v < 0 for v in values)):
                raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Incomplete or nonfinite empirical range shapes')
        if any(v <= 0 for v in entry['customer_shares']):
            raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Empirical customer ranges require positive population')
    if not supplied.get('ranges'):
        raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Empirical range observations are required')
    for count, values in supplied.get('time_slices',{}).items():
        if (not str(count).isdecimal() or int(count)<1 or len(values)!=int(count)
                or any(not isinstance(v,(int,float)) or not isfinite(v) or v<0 for v in values)
                or not sum(values)):
            raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Invalid empirical time-bin populations')
    return supplied


def _range_shapes(raw, empirical):
    left, right = raw['left_manifest'], raw['right_manifest']
    shares = [r['rows']/max(1,right['rows']) for r in right['ranges']]
    total = ceil(left['rows']*(empirical['retained_fraction'] if empirical else 1))
    if empirical:
        k = len(shares)
        known = max((int(n) for n in empirical['ranges'] if int(n) <= k), default=min(map(int,empirical['ranges'])))
        observed = empirical['ranges'][str(known)]
        if k % known and known % k:
            raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Refinement needs nested equi-depth range counts')
        if k >= known:
            indices = [i*known//k for i in range(k)]
            ratios = [observed['row_shares'][i]/observed['customer_shares'][i] for i in indices]
            joins = [observed['join_rows_per_input'][i] for i in indices]
            states = [observed['state_rows_per_input'][i] for i in indices]
        else:
            ratio_groups = [range(i*known//k,(i+1)*known//k) for i in range(k)]
            ratios = [sum(observed['row_shares'][j] for j in group)/sum(observed['customer_shares'][j] for j in group)
                      for group in ratio_groups]
            joins = [max(observed['join_rows_per_input'][j] for j in group) for group in ratio_groups]
            states = [max(observed['state_rows_per_input'][j] for j in group) for group in ratio_groups]
        weighted = [s*r for s,r in zip(shares,ratios)]
        if total and not sum(weighted):
            raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Positive retained rows require positive range populations')
        counts = _allocate(total,weighted) if total else [0]*k
        # Keep the unnormalised empirical upper as well as the conservative
        # integer allocation used for byte conservation in the work ledger.
        guards = [max(n,ceil(total*s*r)) for n,s,r in zip(counts,shares,ratios)]
        joined = [ceil(n*r) for n,r in zip(guards,joins)]
        state = [max(1,ceil(n*r)) for n,r in zip(guards,states)]
        origin = dict(kind='empirical_range_transfer', reference_partitions=known,
            reference_object_sha256=empirical['source_object_sha256'],
            target_object_sha256=raw['left_source'].get('sha256'),
            customer_share_ratios=ratios, evidence=empirical['evidence'],
            interpretation='observed maxima within each quantile range; finer ranges inherit their containing quantile estimate')
    else:
        counts = _allocate(total,shares) if total else [0]*len(shares)
        guards = [total]*len(shares)  # No distribution proof places at most N rows anywhere.
        joined = [n*r['rows'] for n,r in zip(guards,right['ranges'])]
        state = [2*n+1 for n in joined]
        origin = dict(kind='metadata_only', customer_share_ratios=[1.]*len(shares),
            interpretation='customer-share point estimate; complete left population and pair product guard memory')
    producer_weights = [r['rows'] for r in left['ranges']]
    if empirical and empirical.get('producers'):
        l = len(producer_weights)
        known = max((int(n) for n in empirical['producers'] if int(n) <= l), default=0)
        if known and l % known == 0:
            old = empirical['producers'][str(known)]
            producer_weights = [old[i*known//l]/(l/known) for i in range(l)]
    produced = (_allocate_capped(total,producer_weights,[r['rows'] for r in left['ranges']])
                if total else [0]*len(producer_weights))
    return dict(total=total, produced=produced, received=counts, received_guard=guards,
                joined_guard=joined, state_guard=state, customer_shares=shares, origin=origin)


def _time_shapes(empirical, parts, total, keys):
    measured = (empirical or {}).get('time_slices',{})
    if not measured:
        return ([total+2*keys]*parts, _allocate(total+2*keys*(parts-1),[1]*parts),
                'whole-state upper; uniform density used only for latency')
    known = max((int(n) for n in measured if int(n)<=parts),default=min(map(int,measured)))
    values = measured[str(known)]
    if parts % known and known % parts:
        raise NotAdmitted('KEY_EXCHANGE_PROFILE', 'Empirical time grids must refine each other')
    if parts>=known:
        weights = [values[i*known//parts]/(parts/known) for i in range(parts)]
    else:
        weights = [sum(values[i*known//parts:(i+1)*known//parts]) for i in range(parts)]
    weights = [w/sum(weights) for w in weights]
    point = _allocate(total+2*keys*(parts-1),weights)
    guard = [max(n,ceil(total*w)+2*keys) for n,w in zip(point,weights)]
    basis = ('empirical finer-bin density interpolation' if parts>known
             else 'measured time-bin fractions transferred to the target snapshot')
    return guard, point, basis


def _widths(raw, contracts):
    from .storage_descriptors import validate_width_contract
    if set(contracts) != {'left','right'}:
        raise NotAdmitted('KEY_EXCHANGE_WIDTH', 'Both original inputs need full-scan width contracts')
    for side in contracts:
        validate_width_contract(contracts[side], {**raw[side+'_source'], 'rows':raw[side+'_manifest']['rows'],
            'footer_sha256':raw[side+'_footer']['footer_sha256']})
    columns = {side:c['columns'] for side,c in contracts.items()}
    decoded = {side:sum(c['decoded_row_bytes_upper'] for c in fields.values()) for side,fields in columns.items()}
    key = lambda c: 16.125+len('{"key":""}')+c['exact']['numerator_digits']
    left = (key(columns['left']['orderkey'])+key(columns['left']['custkey'])
            +columns['left']['status']['decoded_row_bytes_upper']+3*16.125+19.125)
    return dict(decoded=decoded, left=left, joined=left+16.125,
                state=4*16.125, scalar=16.125,
                basis='certified native maximum text widths; exact Int128 temporal/value/state columns')


def _read(raw, side, index, metadata):
    manifest, proof, source = (raw[side+'_'+field] for field in ('manifest','footer','source'))
    entry = manifest['ranges'][index]
    overhead = max(0,source['bytes']-sum(g['compressed_bytes'] for g in proof['row_groups']))
    result = dict(owned_rows=entry['rows'], decoded_rows=entry['decoded_row_upper'],
                  read_bytes=entry['compressed_bytes_estimate']+overhead, source_gets=1,
                  row_groups=entry['row_groups'])
    descriptor = metadata.get(side,{}).get('storage_descriptor')
    ranges = metadata.get(side,{}).get('key_range_manifest')
    ranges = metadata.get(side,{}).get('key_range_manifests',{}).get(str(len(manifest['ranges'])),ranges)
    if descriptor and ranges:
        from .storage_pricing import read_footprint
        checked = read_footprint({**source, 'key_range':{**entry['key_range'],'footer':proof},
                                  'storage_descriptor':descriptor, 'key_range_manifest':ranges})
        if any(checked[k] != result[k] for k in result):
            raise NotAdmitted('KEY_EXCHANGE_READ', 'Physical pricing disagrees with the original footer ranges')
        result.update(descriptor_sha256=checked['descriptor_sha256'])
    return result


def _quantity(name, role, q1, received, sent, completion, payloads, *, empirical=False,
              transmitted=0, final_rows=0):
    reasons = ['empirical_join_or_distribution_transfer'] if empirical else []
    return dict(node=name, role=role, input_rows=q1, received_rows=received, sent_rows=sent,
        completion_input_rows=completion, completion_timeline_rows=completion,
        final_output_rows=final_rows, final_resident_timeline_rows=0,
        transmitted_rows=transmitted, reasons=reasons, wire_reasons=[],
        status='empirical' if empirical else 'bounded', certified_kernel_payload_bytes=payloads,
        width_source='certified_width', cardinality_basis='empirical_guard' if empirical else 'metadata_or_algebra')


def _price_graph(graph, source, model):
    raw = graph['derivation']
    empirical = _empirical(decode(graph['query']), raw, source.get('empirical'))
    shape, widths = _range_shapes(raw,empirical), _widths(raw,source['width_contracts'])
    metadata = source.get('read_metadata',{})
    l, k, t = len(raw['left_manifest']['ranges']), len(raw['right_manifest']['ranges']), raw['time_parts']
    timed = graph['certificate']['completion'] == 'key_then_time_then_global'
    quantities, nodes, request_units = {}, [], dict.fromkeys(REQUEST_RATES,0)

    def add(name, role, quantity, *, read_bytes=0, source_gets=0, source_rows=0,
            received=0, wire_sent=0, incoming=0, outgoing=0, gets=0, puts=0, kernels=None):
        quantities[name] = quantity
        envelope = physical_envelope(dict(nodes=quantities),(name,))
        memory = envelope['diagnostic_bytes']
        if memory is None:
            raise NotAdmitted('KEY_EXCHANGE_MEMORY', 'A physical quantity is unknown')
        kernels = kernels or [0.]*5
        cpu = sum(n*c for n,c in zip(kernels,model.kernel_seconds))
        byte_s, encode_s, *decode_s = model.exchange_coefficients
        cpu += wire_sent*encode_s + received*decode_s[2]
        from .exchange_io import request_waves
        reader, writer = model.exchange_read_parallelism, model.exchange_write_parallelism
        if role == 'producer':
            read_groups, write_groups = [(gets,1)], [(puts,writer)]
        elif role == 'key':
            read_groups = [(gets-1,model.key_exchange_read_parallelism),(1,1)]
            write_groups = [(t,writer),(t,writer),(1,1)] if t>1 else [(1,1),(1,1)]
        else:
            read_groups, write_groups = [(gets//2,reader)]*2, [(1,1),(1,1)]
        waves = request_waves(model,read_groups,write_groups)
        # Preserve the old arithmetic exactly when the new model is disabled.
        request_seconds = (waves['read_request_seconds']+waves['write_request_seconds'] if model.parallel_exchange_io
                           else (gets+puts)*model.object_request_seconds)
        io = read_bytes/model.object_bytes_per_second+(incoming+outgoing)*byte_s+request_seconds
        opened = source_gets*(model.latency_coefficients[0] if model.latency_coefficients else 0)
        priced = price_tier(dict(node=name, predicted_rows=wire_sent, predicted_bytes=outgoing,
            predicted_cpu_seconds=cpu, predicted_seconds=cpu+io+opened,
            predicted_memory_bytes=memory, kernel_rows=kernels, source_object_seconds=opened,
            source_read_bytes=read_bytes, source_gets=source_gets, source_input_rows=source_rows,
            io_bytes=read_bytes, io_gets=gets, exchange_read_bytes=incoming, exchange_write_bytes=outgoing,
            exchange_serialized_rows=wire_sent, exchange_decoded_rows=[0,0,received],
            exchange_witness_read_bytes=0, s3_gets=gets, s3_puts=puts,
            structural_admission=envelope, admission_basis='three_quantities_empirical_bytes',
            role=role), model)
        if model.parallel_exchange_io:
            priced['object_io'] = dict(waves,reader_parallelism=reader,
                key_reader_parallelism=model.key_exchange_read_parallelism,writer_parallelism=writer,
                read_groups=read_groups,write_groups=write_groups)
        nodes.append(priced)
        request_units['s3_get'] += gets
        request_units['s3_put'] += puts

    plans = {n['node']:decode(n) for stage in graph['stages'].values() for n in stage}
    for name, role in graph['roles'].items():
        if role != 'producer':continue
        source_node = graph['sources'][plans[name].sources[0]]
        index = int(source_node['key_range_owner'].removeprefix('kr'))
        read = _read(raw,'left',index,metadata)
        count, guard = shape['produced'][index], read['owned_rows']
        # Original table and all partition views can coexist during publication.
        quantity = _quantity(name,role,read['decoded_rows'],0,2*guard,guard,
            dict(read_decode=read['decoded_rows']*widths['decoded']['left'],merge=0,
                 encode=2*guard*widths['left'],timeline_cleanup=guard*widths['left']),transmitted=guard)
        add(name,role,quantity,read_bytes=read['read_bytes'],source_gets=1,source_rows=read['decoded_rows'],
            wire_sent=count,outgoing=count*widths['left']+512*k,gets=1,puts=k,
            kernels=[read['decoded_rows']+count,count,0,0,0])
    state_rows = {}
    for name, role in graph['roles'].items():
        if role != 'key':continue
        unit = next(iter(plans[name].cells))[0]
        index = int(unit.removeprefix('kr'))
        read = _read(raw,'right',index,metadata)
        received, guard = shape['received'][index], shape['received_guard'][index]
        joined = shape['joined_guard'][index]
        whole = shape['state_guard'][index] if timed else 1
        wire_sent = whole+2*(t-1) if t>1 else whole
        retained = 2*whole+wire_sent if t>1 else whole
        state_rows[name] = whole
        width = widths['state'] if timed else widths['scalar']
        quantity = _quantity(name,role,read['decoded_rows'],guard,retained,max(joined,whole),
            dict(read_decode=read['decoded_rows']*widths['decoded']['right'],merge=guard*widths['left'],
                 encode=retained*width,timeline_cleanup=max(joined,whole)*widths['joined']),
            empirical=empirical is not None, transmitted=wire_sent)
        add(name,role,quantity,read_bytes=read['read_bytes'],source_gets=1,source_rows=read['decoded_rows'],
            received=received,wire_sent=wire_sent,incoming=received*widths['left']+512*l,outgoing=wire_sent*width,
            gets=l+1,puts=2*t+1 if t>1 else 2,
            kernels=[read['decoded_rows']+received,joined,0 if timed else joined,received,1 if not timed else 0])
    state_total = sum(state_rows.values())
    time_names = [n for n,r in graph['roles'].items() if r=='time']
    time_guard,time_point,time_basis = _time_shapes(empirical,t,state_total,k)
    for index,name in enumerate(time_names):
        upper, point = time_guard[index], time_point[index]
        quantity = _quantity(name,'time',0,upper,1,upper,
            dict(read_decode=0,merge=upper*widths['state'],encode=widths['scalar'],
                 timeline_cleanup=upper*widths['state']), empirical=empirical is not None,transmitted=1)
        quantity['time_shape_basis'] = time_basis
        add(name,'time',quantity,received=point,wire_sent=1,incoming=point*widths['state'],
            outgoing=widths['scalar'],gets=2*k,puts=2,kernels=[0,point,point,0,1])
    received = len(time_names) if time_names else state_total
    width = widths['scalar'] if time_names or not timed else widths['state']
    quantity = _quantity(graph['root'],'root',0,received,1,received if timed and not time_names else 1,
        dict(read_decode=0,merge=received*width,encode=widths['scalar'],
             timeline_cleanup=(received if timed and not time_names else 1)*width),
        empirical=empirical is not None and timed and not time_names,transmitted=1,final_rows=1)
    add(graph['root'],'root',quantity,received=received,wire_sent=1,incoming=received*width,
        outgoing=widths['scalar'],gets=2*(len(time_names) or k),puts=2,
        kernels=[0,received if timed else 0,received if timed else 0,0,received])
    request_units['s3_get'] += len(nodes)+2
    request_units['s3_put'] += 2
    request_units['dynamodb_rru'] = 2*len(nodes)+k+len(time_names)+1
    request_units['dynamodb_wru'] = 2*len(nodes)+4*len(graph['stages'])+2
    request_units['sqs_request'] = 3*len(nodes) if graph['dispatch']=='sqs' else 0
    return dict(nodes=nodes, quantities=quantities, request_units=request_units, shape=shape, widths=widths,
        key_exchange_objects=l*k, key_exchange_write_bytes=shape['total']*widths['left']+512*l*k,
        key_exchange_read_bytes=shape['total']*widths['left']+512*l*k)


def _finish(nodes, groups, model, *, base):
    from .axis_cost import ALPHA, BETA
    from .latency import price_stages
    model = replace(model, fused_root=False, task_dispatch=base.get('task_dispatch','sqs'))
    compute = sum(n['predicted_seconds']*n['memory_mb']/1024 for n in nodes)
    cost = dict(base, invocations=nodes, task_count=len(nodes),
        node_memory_mb={n['node_id']:n['memory_mb'] for n in nodes},
        memory_tiers_mb=list(model.memory_tiers_mb),
        predicted_compute_gb_seconds=compute,
        predicted_total_usd=compute*model.compute_gb_second_usd+len(nodes)*model.invocation_usd,
        predicted_seconds=sum(max(n['predicted_seconds'] for n in nodes if n['node_id'] in group) for group in groups),
        fits_memory=all(n['fits_tier'] and n['predicted_memory_bytes'] <= model.memory_limit_bytes for n in nodes),
        source_read_bytes=sum(n['source_read_bytes'] for n in nodes), source_gets=sum(n['source_gets'] for n in nodes),
        exchange_rows=sum(sum(n['exchange_decoded_rows']) for n in nodes),
        exchange_bytes=sum(n['exchange_read_bytes'] for n in nodes),
        exchange_write_bytes=sum(n['exchange_write_bytes'] for n in nodes), witness_rounds=0,
        peak_node_memory_bytes=max(n['predicted_memory_bytes'] for n in nodes),
        peak_node=max(nodes,key=lambda n:n['predicted_memory_bytes'])['node_id'],
        physical_stages=groups, structural_fits_memory=False,
        admission_mode='empirical_quantities', cardinality_status='metadata_inputs_with_empirical_join_guards')
    if model.latency_coefficients is not None:
        cost = price_stages(cost,groups,model,aliases=base.get('exchange_aliases',0))
    fixed_compute = ALPHA*sum(n['memory_mb']/1024 for n in nodes)
    by_name = {n['node_id']:n for n in nodes}
    fixed_compute += BETA*sum(max(by_name[n]['memory_mb'] for n in g)/1024 for g in groups[1:])
    from .wave_pricing import stage_wave_counts
    wall = ALPHA*sum(stage_wave_counts(groups,by_name,model,dispatch=cost.get('forecast_dispatch',model.task_dispatch)))+BETA*(len(groups)-1)
    cost.update(axis_base_seconds=cost['predicted_seconds'], axis_base_total_usd=cost['predicted_total_usd'],
        axis_fixed_cost=dict(task_seconds=ALPHA,transition_seconds=BETA,wall_seconds=wall,
            extra_compute_gb_seconds=fixed_compute,scope='same additive boundary scenario; overlapping scopes retained'),
        predicted_seconds=cost['predicted_seconds']+wall,
        predicted_compute_gb_seconds=compute+fixed_compute,
        predicted_total_usd=(compute+fixed_compute)*model.compute_gb_second_usd+len(nodes)*model.invocation_usd)
    cost = add_control_cost(cost,model)
    cost['resource_vector'] = [cost[k] for k in ('source_read_bytes','task_count','exchange_rows',
                                                'exchange_bytes','witness_rounds','peak_node_memory_bytes')]
    return cost


def candidates(query, inputs, model, *, model_terms=False, model_term_parameters=None, runtime_concurrency=None):
    if type(model_terms) is not bool:raise ValueError('Boolean model-terms opt-in required')
    from .analysis import analyze
    from .planner import Compilation
    from .native_planning import NativeCandidate
    if not model.kernel_seconds or not model.exchange_coefficients or not model.memory_tiers_mb or model.mechanism_json:
        raise NotAdmitted('KEY_EXCHANGE_COST', 'The frozen global kernel, exchange and tier model is required')
    result = []
    for source in inputs:
        if not source.get('include_legacy', True):continue
        if 'range' not in source.get('exchange_kinds',('range',)):continue
        dispatch=source.get('dispatch',model.task_dispatch if model.task_dispatch in ('sqs','invoke') else 'sqs')
        concrete=replace(model,task_dispatch=dispatch)
        for left in source['left_manifests']:
            for right in source['right_manifests']:
                parts = source.get('time_parts',(1,2,4,8,16,32,64)) if any(op.kind=='at' for op in query.ops) else (1,)
                for count in parts:
                    raw = {name:source[name] for name in ('left_source','left_footer','right_source','right_footer','affinity')}
                    graph = graph_for(query=query,**raw,left_manifest=left,right_manifest=right,time_parts=count,
                        memory_mb=max(model.memory_tiers_mb),job_id='obs-key-exchange-candidate',runtime_mode='async_dag_remote',
                        dispatch=dispatch)
                    root = decode(graph['stages'][graph['node_stage'][graph['root']]][0])
                    comp = Compilation(query,decode(graph['layout']),[root],[],analyze(query))
                    ledger = _price_graph(graph,source,concrete)
                    groups = [[n['node'] for n in graph['stages'][s]] for s in sorted(graph['stages'])]
                    label = f"{source.get('label','raw')}/key_ranges/{len(left['ranges'])}/exchange_range/{len(right['ranges'])}/time/{count}"
                    base = dict(ownership=label, root=root.node, layout_snapshot=comp.layout.snapshot,
                        structural_quantities=dict(nodes=ledger['quantities']),
                        request_floor_units=ledger['request_units'],
                        key_exchange_objects=ledger['key_exchange_objects'],
                        key_exchange_write_bytes=ledger['key_exchange_write_bytes'],
                        key_exchange_read_bytes=ledger['key_exchange_read_bytes'],
                        key_exchange_shape=ledger['shape'], width_basis=ledger['widths']['basis'],
                        exchange_axis='K', exchange_kind='range', exchange_aliases=len(graph['routes']),
                        input_source_tasks=len(left['ranges']), key_reducers=len(right['ranges']),
                        time_reducers=count if count>1 else 0, native_bundles={},
                        task_dispatch=dispatch,
                        assumptions=['Join and range-skew guards are measured estimates when empirical evidence is supplied.',
                                     'Time-slice guards use explicit measured bin fractions when supplied; otherwise the whole carrier.',
                                     'Kernel byte constants and fixed task/stage constants are unchanged.'])
                    cost = _finish(ledger['nodes'],groups,concrete,base=base)
                    execution = dict(key_exchange=graph['derivation'],key_exchange_groups=groups,
                        key_exchange_roles=graph['roles'],key_exchange_routes=graph['routes'],worker_chain=True)
                    candidate = NativeCandidate(label,comp,graph['sources'],root,cost,
                        profile={'key_exchange':True},model=concrete,execution=execution)
                    result.append(candidate)
                    input_fit = all(n['fits_tier'] for n in cost['invocations'] if n['role'] in ('producer','key'))
                    # Feasible time splits still compete on latency and cost.
                    # More time pieces cannot repair producer/key admission.
                    if not source.get('search_all_time_parts') and not input_fit:
                        break
    from .broadcast_planning import candidates as broadcast_candidates
    result.extend(broadcast_candidates(query,[s for s in inputs if 'broadcast' in s.get('exchange_kinds',())],model))
    result.extend(_physical_candidates(query, inputs, model))
    if model_terms:
        result=[with_model_terms(c,enabled=True,parameters=model_term_parameters,concurrency=runtime_concurrency) for c in result]
    return result


def reprice(candidate, assignment, *, model=None):
    model = model or candidate.model
    if set(assignment) != set(candidate.estimate['node_memory_mb']) or any(t not in model.memory_tiers_mb for t in assignment.values()):
        raise ValueError('Tier assignment must cover every physical range-exchange task')
    if (candidate.profile or {}).get('key_exchange_physical'):
        return _retain_model_terms(candidate,_reprice_physical(candidate,assignment,model))
    nodes = []
    for old in candidate.estimate['invocations']:
        cpu, io = old['reference_cpu_seconds'], old['predicted_io_seconds']
        nodes.append(price_tier({**old,'predicted_cpu_seconds':cpu,'predicted_seconds':cpu+io},
                                replace(model,memory_tiers_mb=(assignment[old['node_id']],))))
    base = {k:v for k,v in candidate.estimate.items() if k in (
        'ownership','root','layout_snapshot','structural_quantities','request_floor_units',
        'key_exchange_objects','key_exchange_write_bytes','key_exchange_read_bytes','key_exchange_shape',
        'width_basis','exchange_axis','exchange_kind','exchange_aliases','input_source_tasks','key_reducers',
        'time_reducers','native_bundles','assumptions','broadcast_profile','task_dispatch')}
    base['task_dispatch']=model.task_dispatch if model.task_dispatch in ('sqs','invoke') else base.get('task_dispatch','sqs')
    if candidate.estimate.get('model_terms',{}).get('enabled'):
        # Restore logical source-object units before the HTTP replacement.
        # The experimental output's unit vector is already range-expanded.
        base['request_floor_units']=dict(candidate.estimate['model_terms']['baseline_request_floor_units'])
    base['request_floor_units']={**base['request_floor_units'],
        'sqs_request':3*len(nodes) if base['task_dispatch']=='sqs' else 0}
    changed=replace(candidate,model=model,estimate=_finish(nodes,candidate.execution['key_exchange_groups'],model,base=base))
    return _retain_model_terms(candidate,changed)


def _retain_model_terms(candidate,changed):
    old=candidate.estimate.get('model_terms',{})
    if old.get('enabled'):
        from .model_terms import ModelTerms
        changed=with_model_terms(changed,enabled=True,parameters=ModelTerms(**old['parameters']),
            concurrency=old['inputs'].get('concurrency'),submit_transport=old['inputs']['submit_transport'])
    return changed


def admit(candidate, *, memory_limit_bytes, **options):
    # The shared row/width envelope was already computed for every physical
    # task. Its empirical join guards do not become a structural proof here.
    fit = all(n['fits_tier'] and n['predicted_memory_bytes'] <= memory_limit_bytes
              for n in candidate.estimate['invocations'])
    return replace(candidate,estimate={**candidate.estimate,'fits_memory':fit,'structural_fits_memory':False})


def with_request_floor(candidate):
    """Compare the new mixed pool at one cost boundary; legacy-only pools skip it."""
    if candidate.estimate is None or candidate.model is None:
        return candidate
    if candidate.estimate.get('model_terms',{}).get('enabled'):
        return candidate  # The opt-in result already includes its HTTP floor.
    estimate, model = candidate.estimate, candidate.model
    nodes = estimate['invocations']
    units = estimate.get('request_floor_units')
    if units is None:
        from .latency import stages
        groups = stages(candidate.compilation,candidate.plan,routes=candidate.execution.get('exchange_routes'))
        edges = max(0,len(nodes)-1)
        units = dict(s3_get=sum(n.get('source_gets',0) for n in nodes)+2*edges+len(nodes)+2,
            s3_put=2*len(nodes)+2, dynamodb_rru=3*len(nodes),
            dynamodb_wru=2*len(nodes)+4*len(groups)+2,sqs_request=0 if model.task_dispatch=='invoke' else 3*len(nodes))
    floor = sum(units[k]*REQUEST_RATES[k] for k in REQUEST_RATES)
    task = estimate['predicted_compute_gb_seconds']*model.compute_gb_second_usd+len(nodes)*model.invocation_usd
    lam = task+estimate.get('predicted_control_usd',0)
    result = replace(candidate,estimate={**estimate,'predicted_lambda_usd':lam,'predicted_task_usd':task,
        'request_floor_units':units,'predicted_request_floor_usd':floor,'predicted_total_usd':lam+floor,
        'request_floor_rates':REQUEST_RATES,'cost_scope':'Lambda task/control plus service request floor',
        'request_floor_scope':'logical source objects, exchange objects, one-unit DDB/SQS floor; range HTTP multiplicity, large items, polling, retries, storage and logs excluded'})
    return _physical_floor_scope(result) if (candidate.profile or {}).get('key_exchange_physical') else result


VALIDATION_ARGUMENTS = ('graph_validation', 'payload_validation', 'control_validation')


def builder_arguments(raw, structural, validation):
    """Combine the candidate's physical settings with the caller's graph-building options."""
    merged = {name: value for name, value in raw.items()
              if name not in structural and name not in VALIDATION_ARGUMENTS}
    merged.update(structural)
    for name in VALIDATION_ARGUMENTS:
        value = raw.get(name)
        if value is None:
            value = validation.get(name)
        if value is not None:
            merged[name] = value
    return merged


def graph_for_candidate(candidate, *, job_id=None, runtime_mode='async_dag_remote', deployment_versions=None,
                        graph_validation=None, payload_validation=None, control_validation=None,
                        dispatch_capacity=None):
    """The candidate's exchange graph; validation modes as in runtime_graph_for_candidate.

    A broadcast reducer receives no range-routed rows, so a broadcast graph
    ignores `payload_validation`. `dispatch_capacity` (a runtime pin's
    `dispatch_pacing_capacity`) paces the graph to the pinned reservations;
    None keeps the deployed default (dispatch_pacing.default_capacity).
    """
    raw = dict(candidate.execution['key_exchange'])
    raw['query'] = decode(raw['query'])
    factory = graph_for
    if candidate.execution.get('broadcast_exchange'):
        from .broadcast_graph import graph_for as factory
        payload_validation = None
        raw.pop('payload_validation', None)
    graph = factory(**builder_arguments(raw, dict(
        memory_mb=max(candidate.estimate['node_memory_mb'].values()),
        node_memory_mb=candidate.estimate['node_memory_mb'], job_id=job_id, runtime_mode=runtime_mode,
        deployment_versions=deployment_versions, dispatch=candidate.estimate.get('task_dispatch', 'sqs'),
        **({} if dispatch_capacity is None else dict(dispatch_capacity=dict(dispatch_capacity)))),
        dict(graph_validation=graph_validation, payload_validation=payload_validation,
             control_validation=control_validation)))
    if (graph['plan_id'] != candidate.plan.fingerprint
            or graph['layout'] != encode(candidate.compilation.layout)
            or graph['query'] != encode(candidate.compilation.query)):
        raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Selected plan differs from its executable derivation')
    return graph


def with_model_terms(candidate,*,enabled=False,parameters=None,concurrency=None,graph=None,
                     submit_transport='inline_gz'):
    """Opt-in repricing for both ordinary and range/broadcast candidates.

    Construct graph metadata only after the physical plan and tier assignment
    are concrete. The default path performs no graph/descriptor work.
    """
    if type(enabled) is not bool:raise ValueError('Boolean model-terms opt-in required')
    if not enabled:return candidate
    if candidate.model is None or candidate.estimate is None:
        raise ValueError('Opt-in repricing requires a complete physical candidate')
    from .model_terms import inputs_from_graph
    from .mechanism_model import apply_model_terms
    if graph is None:
        if candidate.execution.get('key_exchange'):
            graph=graph_for_candidate(candidate,job_id='obs-model-terms-candidate')
        else:
            raise ValueError('Supply the ordinary execution graph from its caller; model core does not import runtime adapters')
    estimate={**candidate.estimate,'plan_id':candidate.plan.fingerprint}
    inputs=inputs_from_graph(graph,estimate,submit_transport=submit_transport,concurrency=concurrency)
    return replace(candidate,estimate=apply_model_terms(estimate,candidate.model,enabled=True,inputs=inputs,parameters=parameters))

# Estimate physical plans after constructing the logical alternatives.
def _source_spans(raw, side, index, *, chunked=False):
    from .original_scd2 import physical_columns
    from .streaming_io import metadata_ranges
    source, proof, manifest = (raw[side+'_'+k] for k in ('source','footer','manifest'))
    groups = manifest['ranges'][index]['row_groups']
    ranges = metadata_ranges(source, physical_columns(source, []))
    block = 262144 if chunked else 4*1024**2
    if ranges is None:
        count = sum(ceil(proof['row_groups'][i]['compressed_bytes']/block) for i in groups)
        basis = 'compressed row-group metadata; byte-offset layout unavailable'
    else:
        from .storage_pricing import reader_request_profile
        spans = [span for i in groups for span in ranges[i]]
        result = reader_request_profile(spans,source['bytes'],prefetch=not chunked,
            workers=source.get('prefetch_workers',16),tail_bytes=source.get('footer_tail_bytes'))
        return dict(gets=result['requests'],waves=result['waves'],footer_gets=result['footer_requests'],
                    data_gets=result['requests']-result['footer_requests'],basis=result['basis'],
                    request_bytes=result['request_bytes'],critical_bytes=result['critical_bytes'])
    return dict(gets=1+count, waves=1+(count if chunked else ceil(count/16)),
                footer_gets=1, data_gets=count, basis=basis)


def _span_layout(shape, widths, options, source):
    """Forecast every producer/range row group and compressed byte span.

    A supplied bytes/row observation is a cost estimate, never an ownership or
    memory certificate. Without one, charge the certified encoded width upper.
    """
    observed = source.get('span_model', {})
    row_bytes = observed.get('encoded_row_bytes', widths['left'])
    footer_fixed = observed.get('footer_fixed_bytes',4096)
    footer_group = observed.get('footer_row_group_bytes',4096)
    partition_row = observed.get('partition_encoded_row_bytes',widths['left'])
    partition_header = observed.get('partition_header_bytes',512)
    if any(not isinstance(v,(int,float)) or not isfinite(v) or v <= 0
           for v in (row_bytes,footer_fixed,footer_group,partition_row,partition_header)):
        raise NotAdmitted('KEY_EXCHANGE_PROFILE','Finite positive span byte estimates required')
    if observed and not observed.get('evidence'):
        raise NotAdmitted('KEY_EXCHANGE_PROFILE','Measured span bytes require immutable evidence')
    k=len(shape['received']);weights=shape['received'] if shape['total'] else [1]*k
    matrix=[_allocate(n,weights) if n else [0]*k for n in shape['produced']]
    producers=[]
    for shares in matrix:
        groups,spans,payloads=[],[],[]
        for count in shares:
            blocks=[min(options['row_group_rows'],count-a) for a in range(0,count,options['row_group_rows'])]
            groups.append(len(blocks))
            sizes=[ceil(n*row_bytes)+512 for n in blocks]
            spans.append(sum(ceil(b/(4*1024**2)) for b in sizes))
            payloads.append(sum(sizes))
        footer=ceil(footer_fixed+footer_group*sum(groups))
        producers.append(dict(rows=shares,row_groups=groups,spans=spans,data_bytes=payloads,footer_bytes=footer))
    return dict(producers=producers,encoded_row_bytes=row_bytes,
        partition_encoded_row_bytes=partition_row,partition_header_bytes=partition_header,
        bytes_basis='empirical encoded-row bytes' if observed else 'certified width upper; compression uncalibrated',
        evidence=observed.get('evidence',[]),distribution_basis='product of producer and key-range shares; empirical')


def _price_physical_graph(graph, source, model, assignment=None):
    from math import log
    from .exchange_io import request_waves
    from .key_exchange_chunked import memory_contract
    from .structural_memory import RUNTIME_BYTES
    ledger=_price_graph(graph,source,model)
    raw=graph['derivation']
    options=dict(storage='partition_objects',join='hash',row_group_rows=131072,chunk_rows=65536,merge_fan_in=8)
    options.update(raw.get('exchange_options',{}))
    one=options['storage']=='producer_row_groups';chunked=options['join']=='chunked_sort_merge'
    shape,widths=ledger['shape'],ledger['widths']
    l,k,t=len(raw['left_manifest']['ranges']),len(raw['right_manifest']['ranges']),raw['time_parts']
    spans=_span_layout(shape,widths,options,source)
    plans={n['node']:decode(n) for stage in graph['stages'].values() for n in stage}
    timed=graph['certificate']['completion']=='key_then_time_then_global'
    priced=[]
    for old in ledger['nodes']:
        name,role=old['node_id'],old['role']
        quantity=ledger['quantities'][name]
        if role not in ('producer','key'):
            cpu,io=old['reference_cpu_seconds'],old['predicted_io_seconds']
            priced.append(price_tier({**old,'predicted_cpu_seconds':cpu,'predicted_seconds':cpu+io},
                replace(model,memory_tiers_mb=(assignment[name],)) if assignment else model))
            continue
        if role=='producer':
            index=int(graph['sources'][plans[name].sources[0]]['key_range_owner'].removeprefix('kr'))
        else:index=int(next(iter(plans[name].cells))[0].removeprefix('kr'))
        src=_source_spans(raw,'left' if role=='producer' else 'right',index,chunked=chunked and role=='key')
        source_gets=src['gets']
        gets=source_gets+(sum(1+p['spans'][index] for p in spans['producers']) if one and role=='key'
                           else l if role=='key' else 0)
        puts=1 if one and role=='producer' else old['s3_puts']
        incoming,outgoing=old['exchange_read_bytes'],old['exchange_write_bytes']
        # C's iterator authenticates/decodes producers serially, with up to
        # 16 simultaneous spans for the current producer. Price that actual
        # dependency chain instead of treating all L*K GETs as one wave.
        read_groups=[(src['waves'],1)]
        if role=='key':
            read_groups += ([(1,1) if n%2==0 else (value,16)
                for p in spans['producers'] for n,value in enumerate((1,p['spans'][index]))]
                if one else [(l,1 if chunked else model.key_exchange_read_parallelism)])
        write_groups=([(puts,model.exchange_write_parallelism)] if role=='producer' else
                      ([(t,model.exchange_write_parallelism)]*2+[(1,1)] if t>1 else [(1,1)]*2))
        waves=request_waves(replace(model,parallel_exchange_io=True),read_groups,write_groups)
        if one:
            if role=='producer':
                p=spans['producers'][index]
                outgoing=sum(p['data_bytes'])+p['footer_bytes']
                quantity={**quantity,'received_rows':quantity['input_rows'],
                    'certified_kernel_payload_bytes':{**quantity['certified_kernel_payload_bytes'],
                        'merge':quantity['input_rows']*widths['left']}}
            else:
                incoming=sum(p['data_bytes'][index]+p['footer_bytes'] for p in spans['producers'])
        elif source.get('span_model'):
            if role=='producer':
                outgoing=ceil(shape['produced'][index]*spans['partition_encoded_row_bytes']+
                    k*spans['partition_header_bytes'])
            else:
                incoming=ceil(shape['received'][index]*spans['partition_encoded_row_bytes']+
                    l*spans['partition_header_bytes'])
        old_request=(old.get('object_io',{}).get('read_request_seconds',0)+
                     old.get('object_io',{}).get('write_request_seconds',0) if model.parallel_exchange_io
                     else (old['s3_gets']+old['s3_puts'])*model.object_request_seconds)
        io=old['predicted_io_seconds']-old_request+waves['read_request_seconds']+waves['write_request_seconds']
        io+=(incoming+outgoing-old['exchange_read_bytes']-old['exchange_write_bytes'])*model.exchange_coefficients[0]
        cpu=old['reference_cpu_seconds']
        if one and role=='producer':cpu+=shape['produced'][index]*model.kernel_seconds[3]
        candidates=[]
        for tier in ((assignment[name],) if assignment else model.memory_tiers_mb):
            q=quantity;extra={};work_cpu=cpu;work_io=io
            if chunked and role=='key':
                try:
                    memory=memory_contract(tier,options,[decode(graph['query']).ops[a.at].kind
                        for a in plans[name].actions if a.rule not in ('READ','FINALIZE')])
                except NotAdmitted:
                    continue
                c=memory['max_chunk_rows'];fanin=options['merge_fan_in']
                state=shape['state_guard'][index] if timed else 1
                complete=max(2*c,state)
                q={**quantity,'input_rows':2*c,'received_rows':(3*fanin+6)*c,
                    'completion_input_rows':complete,'completion_timeline_rows':complete,
                    'total_input_rows':quantity['input_rows'],'total_received_rows':shape['received_guard'][index],
                    'chunk_rows':c,'Q1_scope':'bounded decode buffers','Q2_scope':'sort/merge/pair chunks',
                    'Q3_scope':'complete reduced state and output',
                    'certified_kernel_payload_bytes':dict(read_decode=2*c*128,merge=(3*fanin+6)*c*128,
                        encode=quantity['sent_rows']*(widths['state'] if timed else widths['scalar']),
                        timeline_cleanup=complete*widths['state'])}
                work=shape['received'][index]+old['source_input_rows']
                passes=max(0,ceil(log(max(1,ceil(work/c)),fanin)))
                if not timed:passes+=max(0,ceil(log(max(1,ceil(shape['joined_guard'][index]/c)),fanin)))
                sort_cpu=work*(1+passes)*model.kernel_seconds[3]
                spill=2*work*128*(1+passes)
                work_cpu+=sort_cpu
                # Existing bandwidth is a conservative proxy for task-local
                # spill. This term awaits dedicated disk/sort calibration.
                work_io+=spill/model.object_bytes_per_second
                extra=dict(chunk_memory_contract=memory,chunk_sort_passes=passes,
                    chunk_sort_reference_cpu_seconds=sort_cpu,chunk_spill_bytes=spill,
                    chunk_cost_basis='frozen join-row CPU and object-bandwidth proxies; no sort/disk calibration',
                    chunk_state_bytes=state*widths['state'])
                # Compact run rows: 64 bytes left (including Int128 sort and
                # amount), 40 right. Charge the old and merged runs together,
                # plus R5's second identity sort and conservative file headers.
                left_disk=shape['received_guard'][index]*64
                right_disk=old['source_input_rows']*40
                peak_disk=2*(left_disk+right_disk)
                if not timed:
                    peak_disk=max(peak_disk,left_disk+right_disk+2*shape['joined_guard'][index]*64)
                headers=8192*ceil((shape['received_guard'][index]+old['source_input_rows']+
                    (shape['joined_guard'][index] if not timed else 0))/c)
                extra.update(chunk_peak_spill_bytes_upper=peak_disk+headers,
                    chunk_spill_limit_bytes=400*1024**2,
                    chunk_spill_bound_basis='compact scalar width plus file headers; transferred row guards remain empirical')
            envelope=physical_envelope(dict(nodes={name:q}),(name,))
            peak=envelope['diagnostic_bytes']
            if chunked and role=='key':
                peak=max(peak,RUNTIME_BYTES+memory['io_reserve_bytes']+
                    c*memory['input_bytes_per_row']+3*extra['chunk_state_bytes']+
                    q['certified_kernel_payload_bytes']['encode'])
            node=price_tier({**old,**extra,'source_gets':source_gets,'s3_gets':gets,'io_gets':gets,'s3_puts':puts,
                'source_span_profile':src,'exchange_read_bytes':incoming,'exchange_write_bytes':outgoing,
                'predicted_bytes':outgoing,'predicted_cpu_seconds':work_cpu,'predicted_seconds':work_cpu+work_io,
                'predicted_memory_bytes':peak,'structural_admission':envelope,
                'object_io':dict(waves,read_groups=read_groups,write_groups=write_groups),
                'physical_quantity':q},replace(model,memory_tiers_mb=(tier,)))
            if chunked and role=='key' and extra['chunk_state_bytes']>memory['max_state_bytes']:
                node['fits_tier']=False
                node['physical_rejection']='reduced_state_budget'
            if chunked and role=='key' and extra['chunk_peak_spill_bytes_upper']>extra['chunk_spill_limit_bytes']:
                node['fits_tier']=False
                node['physical_rejection']='local_sorted_run_budget'
            candidates.append(node)
        if not candidates:
            raise NotAdmitted('KEY_JOIN_MEMORY','No tier can hold a single chunk')
        selected=next((n for n in candidates if n['fits_tier']),candidates[-1])
        ledger['quantities'][name]=selected.pop('physical_quantity')
        priced.append(selected)
        ledger['request_units']['s3_get']+=gets-old['s3_gets']
        ledger['request_units']['s3_put']+=puts-old['s3_puts']
    ledger.update(nodes=priced,key_exchange_objects=l if one else l*k,
        key_exchange_write_bytes=sum(n['exchange_write_bytes'] for n in priced if n['role']=='producer'),
        key_exchange_read_bytes=sum(n['exchange_read_bytes'] for n in priced if n['role']=='key'),
        physical_options=options,span_model=spans,
        key_exchange_get_spans=sum(n['s3_gets']-n['source_gets'] for n in priced if n['role']=='key'))
    return ledger


def _physical_estimate(graph, source, model, label, assignment=None):
    ledger=_price_physical_graph(graph,source,model,assignment)
    groups=[[n['node'] for n in graph['stages'][s]] for s in sorted(graph['stages'])]
    raw=graph['derivation'];l=len(raw['left_manifest']['ranges']);k=len(raw['right_manifest']['ranges']);t=raw['time_parts']
    base=dict(ownership=label,root=graph['root'],layout_snapshot=decode(graph['layout']).snapshot,
        structural_quantities=dict(nodes=ledger['quantities']),request_floor_units=ledger['request_units'],
        **{key:ledger[key] for key in ('key_exchange_objects','key_exchange_write_bytes',
            'key_exchange_read_bytes','key_exchange_get_spans','physical_options','span_model')},
        key_exchange_shape=ledger['shape'],width_basis=ledger['widths']['basis'],exchange_axis='K',
        exchange_kind='range',exchange_aliases=len(graph['routes']),input_source_tasks=l,key_reducers=k,
        time_reducers=t if t>1 else 0,native_bundles={},task_dispatch=graph['dispatch'],
        assumptions=['Source GETs use footer spans or an explicit block upper.',
            'Exchange spans use RG counts and explicit encoded-byte estimates.',
            'Chunk rows bound Q1/Q2; complete reduced state remains charged as Q3.',
            'Sort/spill cost uses unchanged CPU/bandwidth coefficients as uncalibrated proxies.'])
    return _finish(ledger['nodes'],groups,model,base=base),groups


def _physical_candidates(query, inputs, model):
    from .analysis import analyze
    from .planner import Compilation
    from .native_planning import NativeCandidate
    from .key_exchange import physical_options
    result=[]
    for source in inputs:
        for request in source.get('physical_options',()):
            options=physical_options(request)
            dispatch=source.get('dispatch',model.task_dispatch if model.task_dispatch in ('sqs','invoke') else 'sqs')
            concrete=replace(model,task_dispatch=dispatch)
            for left in source['left_manifests']:
                for right in source['right_manifests']:
                    parts=source.get('time_parts',(1,2,4,8,16,32,64)) if any(o.kind=='at' for o in query.ops) else (1,)
                    for t in parts:
                        raw={n:source[n] for n in ('left_source','left_footer','right_source','right_footer','affinity')}
                        graph=graph_for(query=query,**raw,left_manifest=left,right_manifest=right,time_parts=t,
                            exchange_options=options or None,memory_mb=max(model.memory_tiers_mb),
                            job_id='obs-physical-exchange-candidate',runtime_mode='async_dag_remote',dispatch=dispatch)
                        root=decode(graph['stages'][graph['node_stage'][graph['root']]][0])
                        comp=Compilation(query,decode(graph['layout']),[root],[],analyze(query))
                        label=(f"{source.get('label','raw')}/key_ranges/{len(left['ranges'])}/exchange_range/{len(right['ranges'])}/time/{t}"
                            f"/physical/{options.get('storage','partition_objects')}/{options.get('join','hash')}")
                        cost,groups=_physical_estimate(graph,source,concrete,label)
                        execution=dict(key_exchange=graph['derivation'],key_exchange_groups=groups,
                            key_exchange_roles=graph['roles'],key_exchange_routes=graph['routes'],worker_chain=True)
                        result.append(NativeCandidate(label,comp,graph['sources'],root,cost,
                            profile=dict(key_exchange=True,key_exchange_physical=dict(graph=graph,source=source)),
                            model=concrete,execution=execution))
                        if not source.get('search_all_time_parts') and not all(n['fits_tier'] for n in cost['invocations']
                                if n['role'] in ('producer','key')):break
    return result


def _reprice_physical(candidate, assignment, model):
    context=candidate.profile['key_exchange_physical']
    graph={**context['graph'],'dispatch':model.task_dispatch if model.task_dispatch in ('sqs','invoke')
           else context['graph']['dispatch']}
    cost,_=_physical_estimate(graph,context['source'],model,candidate.ownership,assignment)
    return replace(candidate,model=model,estimate=cost)


def _physical_floor_scope(candidate):
    return replace(candidate,estimate={**candidate.estimate,
        'request_floor_scope':'source/footer/data GET spans and exchange spans; DDB/SQS one-unit floor; retries, polling, large items, storage and logs excluded'})


def runtime_graph_for_candidate(candidate,*,graph=None,job_id=None,runtime_mode='async_dag_remote',
                                deployment_versions=None,graph_validation=None,payload_validation=None,
                                control_validation=None,dispatch_capacity=None,copy_graph=True,
                                ordinary_payload_validation=None):
    """Construct the execution graph for one candidate and the selected runtime settings."""
    from copy import deepcopy
    options=candidate.execution.get('runtime_options',{})
    if candidate.execution.get('key_exchange'):
        # A caller that asks for no copy encodes the graph next and changes nothing in it (planner_v5.runtime).
        raw=deepcopy(candidate.execution['key_exchange']) if copy_graph else dict(candidate.execution['key_exchange'])
        raw['query']=decode(raw['query'])
        from .key_exchange import DERIVED
        known=None if copy_graph else candidate.plan.__dict__.get(DERIVED)
        if options.get('producer_sort'):
            raw['exchange_options']={**raw.get('exchange_options',{}),'producer_sort':True}
        result=graph_for(**builder_arguments(raw,dict(
            memory_mb=max(candidate.estimate['node_memory_mb'].values()),
            node_memory_mb=candidate.estimate['node_memory_mb'],job_id=job_id,runtime_mode=runtime_mode,
            deployment_versions=deployment_versions,dispatch=candidate.estimate.get('task_dispatch','sqs'),
            root_continuation=options.get('root_continuation',False),
            time_exchange_objects=options.get('time_exchange_objects','partition_objects'),
            **({} if dispatch_capacity is None else dict(dispatch_capacity=dict(dispatch_capacity)))),
            dict(graph_validation=graph_validation,payload_validation=payload_validation,
                 control_validation=control_validation)),**({} if known is None else dict(known=known)))
    else:
        if not copy_graph and graph is None:
            raise ValueError('An owned fresh graph is required to avoid copying')
        original=graph or (candidate.profile or {}).get('runtime_items',{}).get('baseline_graph')
        result=deepcopy(original) if copy_graph else original
        if result is None:raise ValueError('Supply the ordinary physical graph')
        result['node_memory_mb']=dict(candidate.estimate['node_memory_mb'])
        if job_id is not None:result['job_id']=job_id
        result['runtime_mode']=runtime_mode
        if options.get('time_exchange_objects')=='single':
            if not result.get('exchange_time'):raise ValueError('Single time objects require a time exchange')
            result['time_exchange_objects']='single'
        if options.get('producer_sort'):raise ValueError('Producer presort requires key exchange')
        from .root_continuation import configure
        result=configure(result,options.get('root_continuation',False))
        if dispatch_capacity is not None:
            from .dispatch_pacing import configure as pacing
            result=pacing(result,'on',dict(dispatch_capacity))
        if ordinary_payload_validation not in (None,'identity','rederive'):
            raise NotAdmitted('RUNTIME_OPTIONS','Invalid validation or profiling option')
        if ordinary_payload_validation=='identity':result['payload_validation']='identity'
        elif ordinary_payload_validation=='rederive':result.pop('payload_validation',None)
        # An ordinary graph's planner binding digests its final fields.
        from .plain_binding import bind,unbind
        if control_validation=='binding' or control_validation is None and 'planner_identity' in result:
            result=bind(result)
        elif control_validation=='rederive':
            result=unbind(result)
    if result['plan_id']!=candidate.plan.fingerprint:
        raise NotAdmitted('RUNTIME_OPTIONS','Runtime refinements changed logical plan identity')
    return result


def _runtime_node_requests(graph,node):
    """Object units for ordinary nodes whose old ledger omits header/PUT units."""
    if 's3_gets' in node:return node['s3_gets'],node['s3_puts']
    name=node['node_id'];stage=graph['node_stage'][name]
    from .graph_codec import decode_node
    plan=decode_node(next(n for n in graph['stages'][stage] if n['node']==name),graph.get('summary_definitions',{}))
    count=sum(p==name for p in graph.get('exchange_routes',{}).values())
    return node.get('source_gets',0)+2*len(plan.children),2*count+1 if count else 2


def _runtime_time_layout(graph,nodes):
    """Physical span forecast from the existing row/width estimates only."""
    from .graph_codec import decode_node
    routes=graph.get('exchange_routes',graph.get('routes',{}))
    consumers={};producers={}
    for stage in graph['stages'].values():
        for encoded in stage:
            plan=decode_node(encoded,graph.get('summary_definitions',{}))
            for child in plan.children:
                if child.node in routes:
                    producers.setdefault(routes[child.node],[]).append((child.node,plan.node))
    if not producers:raise NotAdmitted('TIME_EXCHANGE_OPTIONS','No physical time producer routes')
    for name,targets in producers.items():
        node=nodes[name]
        count=ceil(node.get('exchange_serialized_rows',node['predicted_rows']))
        row_bytes=max(1,node['exchange_write_bytes']/max(1,count))
        shares=_allocate(count,[1]*len(targets)) if count else [0]*len(targets)
        parts=[]
        for (alias,consumer),rows in zip(targets,shares):
            blocks=[min(131072,rows-a) for a in range(0,rows,131072)]
            sizes=[ceil(n*row_bytes)+512 for n in blocks]
            parts.append(dict(alias=alias,consumer=consumer,rows=rows,row_groups=len(blocks),
                data_bytes=sum(sizes),spans=sum(ceil(b/(4*1024**2)) for b in sizes)))
        footer=4096+4096*sum(p['row_groups'] for p in parts)+512*len(parts)
        producers[name]=dict(parts=parts,footer_bytes=footer,rows=count,
            object_bytes=footer+sum(p['data_bytes'] for p in parts))
        for part in parts:
            consumers.setdefault(part['consumer'],[]).append(dict(producer=name,footer_bytes=footer,**part))
    return dict(producers=producers,consumers=consumers,
        row_group_rows=131072,span_bytes=4*1024**2,
        basis='existing serialized row/byte forecasts, equal time shares; compression/footer sizes are uncalibrated proxies')


def _runtime_time_prices(graph,nodes,model):
    from .exchange_io import request_waves,READER_PARALLELISM,KEY_READER_PARALLELISM
    layout=_runtime_time_layout(graph,nodes)
    changed={};delta_gets=delta_puts=0
    for name,node in nodes.items():
        if name not in layout['producers'] and name not in layout['consumers']:continue
        old_gets,old_puts=_runtime_node_requests(graph,node)
        gets,puts=old_gets,old_puts
        incoming,outgoing=node['exchange_read_bytes'],node['exchange_write_bytes']
        old_io=node.get('object_io',{})
        old_requests=(old_io['read_request_seconds']+old_io['write_request_seconds'] if old_io else
            ((old_gets+old_puts) if 's3_gets' in node else
             node.get('io_gets',0)+node.get('exchange_extra_requests',0))*model.object_request_seconds)
        reads=old_io.get('read_groups',[(old_gets,1)])
        writes=old_io.get('write_groups',[(old_puts,1)])
        profile={}
        if name in layout['producers']:
            part=layout['producers'][name];puts=1;outgoing=part['object_bytes'];writes=[(1,1)]
            profile.update(producer=part)
        if name in layout['consumers']:
            parts=layout['consumers'][name]
            gets=sum(1+p['spans'] for p in parts)
            incoming=sum(p['footer_bytes']+p['data_bytes'] for p in parts)
            # read_tables runs eight parent readers; each independently reads
            # its footer before up to sixteen data spans. Batch maxima give
            # an upper wave count without treating all GETs as simultaneous.
            batches=[parts[i:i+READER_PARALLELISM] for i in range(0,len(parts),READER_PARALLELISM)]
            reads=[group for batch in batches for group in (
                (len(batch),READER_PARALLELISM),(max(p['spans'] for p in batch),KEY_READER_PARALLELISM))]
            profile.update(gets=gets,footer_gets=len(parts),data_gets=gets-len(parts),parts=parts,
                parent_parallelism=READER_PARALLELISM,span_parallelism=KEY_READER_PARALLELISM,
                wave_basis='bounded batches of concurrent parent readers, then maximum per-parent span waves')
        waves=request_waves(replace(model,parallel_exchange_io=True),reads,writes)
        cpu=node['reference_cpu_seconds']
        io=node['predicted_io_seconds']-old_requests+waves['read_request_seconds']+waves['write_request_seconds']
        io+=(incoming+outgoing-node['exchange_read_bytes']-node['exchange_write_bytes'])*model.exchange_coefficients[0]
        changed[name]=price_tier({**node,'predicted_cpu_seconds':cpu,'predicted_seconds':cpu+max(0,io),
            's3_gets':gets,'s3_puts':puts,'io_gets':gets,'exchange_read_bytes':incoming,
            'exchange_write_bytes':outgoing,'predicted_bytes':outgoing,'time_exchange_span_profile':profile,
            'object_io':dict(waves,read_groups=reads,write_groups=writes)},
            replace(model,memory_tiers_mb=(node['memory_mb'],)))
        # This refinement changes I/O, with the same row/state admission.
        # Reapplying price_tier's generic headroom would overwrite M3's
        # already admitted workspace with a different safety policy.
        changed[name].update(required_memory_bytes=node['required_memory_bytes'],fits_tier=node['fits_tier'])
        delta_gets+=gets-old_gets;delta_puts+=puts-old_puts
    return {**nodes,**changed},layout,dict(s3_get=delta_gets,s3_put=delta_puts)


def with_runtime_options(candidate,*,time_exchange_objects='partition_objects',root_continuation=False,
                         producer_sort=False,graph=None):
    """Opt-in A/B/C prices. Existing candidate/coefficient functions stay frozen."""
    from copy import deepcopy
    if time_exchange_objects not in ('partition_objects','single') or any(type(v) is not bool for v in (root_continuation,producer_sort)):
        raise ValueError('Explicit runtime refinement options required')
    if time_exchange_objects=='partition_objects' and not root_continuation and not producer_sort:return candidate
    if (candidate.profile or {}).get('runtime_items'):raise ValueError('Refine the baseline candidate once')
    options=dict(time_exchange_objects=time_exchange_objects,root_continuation=root_continuation,producer_sort=producer_sort)
    original=candidate
    candidate=replace(candidate,execution={**candidate.execution,'runtime_options':options})
    physical=runtime_graph_for_candidate(candidate,graph=graph,job_id='obs-runtime-price')
    price=deepcopy(candidate.estimate);model=candidate.model
    previous=price.pop('model_terms',{})
    graph_gets_per_task=1
    if previous.get('baseline_request_floor_units') is not None:
        price['request_floor_units']=deepcopy(previous['baseline_request_floor_units'])
    elif previous.get('enabled'):
        # Ordinary plans can enter model_terms without an explicit old floor.
        # Undo its source-geometry/transport adjustments before applying the
        # same unchanged inputs to the refined physical work a second time.
        units=dict(price['request_floor_units'])
        units['s3_get']-=price['source_http_gets']-sum(n.get('source_gets',0) for n in price['invocations'])
        if previous['inputs']['submit_transport']=='graph_ref':
            units['s3_get']-=1;units['s3_put']-=1
        price['request_floor_units']=units
        graph_gets_per_task=int(previous['inputs']['gzip_graph_bytes']>192*1024)
    nodes={n['node_id']:n for n in price['invocations']}
    units=price.get('request_floor_units')
    if units is None:
        units=dict(s3_get=sum(_runtime_node_requests(physical,n)[0] for n in nodes.values())+len(nodes)+2,
            s3_put=sum(_runtime_node_requests(physical,n)[1] for n in nodes.values())+2,
            dynamodb_rru=3*len(nodes),dynamodb_wru=2*len(nodes)+4*len(physical['stages'])+2,
            sqs_request=3*len(nodes) if physical['dispatch']=='sqs' else 0)
    units=dict(units)
    if time_exchange_objects=='single':
        nodes,profile,delta=_runtime_time_prices(physical,nodes,model)
        price['time_exchange_span_model']=profile
        for name,value in delta.items():units[name]+=value
    if producer_sort:
        nodes,quantities=_runtime_presorted_prices(physical,nodes,price,model)
        price['structural_quantities']=quantities
    if root_continuation:
        nodes,contract,quantities=_runtime_root_memory(candidate,physical,nodes,price)
        price.update(root_continuation_contract=contract,structural_quantities=quantities)
    groups=[[n['node'] for n in physical['stages'][s]] for s in sorted(physical['stages'])]
    # _finish's old key-exchange spelling must retain ordinary time aliases.
    price.setdefault('exchange_aliases',price.get('exchange_graph_aliases',0))
    price.update(request_floor_units=units,runtime_options=options,task_dispatch=physical['dispatch'],
        runtime_graph_gets_per_task=graph_gets_per_task)
    estimate=_finish(list(nodes.values()),groups,model,base=price)
    result=replace(candidate,estimate=estimate,profile={**(candidate.profile or {}),
        'runtime_items':dict(baseline_estimate=deepcopy(original.estimate),baseline_graph=deepcopy(graph),options=options)})
    if previous.get('enabled'):
        from .model_terms import ModelTerms
        result=with_model_terms(result,enabled=True,graph=physical,
            parameters=ModelTerms(**previous['parameters']),concurrency=previous['inputs'].get('concurrency'),
            submit_transport=previous['inputs']['submit_transport'])
    else:result=with_request_floor(result)
    if root_continuation:result=_runtime_root_price(result,physical)
    return result


def _runtime_root_memory(candidate,graph,nodes,price):
    from .model_terms import root_continuation_inputs
    from .structural_memory import derive_quantities
    contract=root_continuation_inputs(graph,price)
    quantities=price.get('structural_quantities') or derive_quantities(candidate)
    root=contract['root'];changed=dict(nodes);envelopes={}
    for name in contract['eligible_closers']:
        envelope=physical_envelope(quantities,(name,root))
        envelopes[name]=envelope
        own=nodes[name];peak=envelope['diagnostic_bytes']
        if peak is None:
            changed[name]={**own,'fits_tier':False,'physical_rejection':'unbounded_root_continuation'}
            continue
        peak=max(peak,own['predicted_memory_bytes'])
        required=_runtime_required_memory(own,peak,candidate.model)
        changed[name]={**own,'predicted_memory_bytes':peak,'required_memory_bytes':required,
            'fits_tier':bool(own['fits_tier'] and required<=own['memory_mb']*1024**2
                            and peak<=candidate.model.memory_limit_bytes),
            'root_continuation_memory':envelope}
    return changed,{**contract,'memory_envelopes':envelopes,
        'memory_basis':'sum closer and root Q1/Q2/Q3 with retained workspace; runtime charged once; preserve baseline admission headroom; byte coefficients remain empirical'},quantities


def _runtime_required_memory(node,peak,model):
    """Extend an existing admission policy to the added continuation workspace."""
    old=node['predicted_memory_bytes'];required=node['required_memory_bytes']
    fixed=min(model.base_memory_bytes,old) if model.memory_coefficients else 0
    headroom=(required-fixed)/(old-fixed) if old>fixed else 1.
    return required+max(0,peak-old)*headroom


def _runtime_root_price(candidate,graph):
    """Charge a final in-place root; logical commits and nominal tiers persist."""
    from copy import deepcopy
    price=deepcopy(candidate.estimate);model=candidate.model
    contract=price['root_continuation_contract']
    if not contract['guaranteed_in_place']:
        price['root_continuation_price_basis']='queued-root upper scenario; not every possible closer tier is eligible'
        return replace(candidate,estimate=price)
    # Uniform predecessor stages cover the common search pool. For mixed
    # tiers use the slowest eligible root and retain the largest memory rate.
    tier=min(contract['possible_physical_tiers'])
    billed_tier=max(contract['possible_physical_tiers'])
    root=contract['root'];old=next(n for n in price['invocations'] if n['node_id']==root)
    actual=price_tier({**old,'predicted_cpu_seconds':old['reference_cpu_seconds'],
        'predicted_seconds':old['reference_cpu_seconds']+old['predicted_io_seconds']},
        replace(model,memory_tiers_mb=(tier,)))
    units=dict(price['request_floor_units'])
    units['sqs_request']=max(0,units['sqs_request']-(3 if graph['dispatch']=='sqs' else 0))
    graph_get_removed=min(units['s3_get'],price['runtime_graph_gets_per_task'])
    units['s3_get']-=graph_get_removed  # Inline graph handoff already has zero GETs.
    request=sum(units[k]*REQUEST_RATES[k] for k in REQUEST_RATES)
    terms=price.get('model_terms')
    if terms:
        from .model_terms import ModelTerms,overlap_ready
        from .latency import model_terms_schedule
        p=ModelTerms(**terms['parameters']);inputs=terms['inputs']
        timing={n['node_id']:n for n in terms['nodes']}
        node=timing[root]
        # Root has no source kernel or endpoint substitution. Reprice its
        # reference CPU at the actual closer tier before removing graph/tail.
        worker=actual['predicted_seconds']+p.handoff_s
        timing[root]={**node,'memory_mb':tier,'base_worker_seconds':actual['predicted_seconds'],
            'kernel_worker_seconds':actual['predicted_seconds'],'worker_seconds':worker,
            'slot_seconds':worker,'graph_load_seconds':0.,'post_handler_seconds':0.,
            'fused':True,'execution_path_grade':'root_in_place','requested_memory_mb':old['memory_mb']}
        groups=inputs['groups'];prefix={n:timing[n] for g in groups[:-1] for n in g}
        capacity=inputs.get('concurrency');by_tier=None
        if capacity:
            kind='reserved_by_tier' if graph['dispatch']=='invoke' else 'sqs_by_tier'
            by_tier={int(k):v for k,v in capacity[kind].items()}
        control=price['control_memory_mb']
        from .wave_pricing import model_term_wave
        schedule=model_terms_schedule(groups[:-1],prefix,p,dispatch=graph['dispatch'],
            control_memory_mb=control,capacities=by_tier,fused_root=False,cpu_scaling_alpha=model.cpu_scaling_alpha,
            dispatch_spread=terms.get('dispatch_spread'),wave=model_term_wave(capacity,graph['dispatch']))
        start=schedule['predicted_job_seconds']+p.fused_transition_s;end=start+worker
        final={**terms['schedule']['stages'][-1],'fused':True,'execution_path_grade':'root_in_place',
            'transition_seconds':p.fused_transition_s,'start_seconds':start,'end_seconds':end,
            'seconds':worker+p.fused_transition_s,'worker_max_seconds':worker,'release_spread_seconds':0.,
            'sender_memory_mb':tier,'physical_memory_mb':tier}
        schedule['stages'].append(final)
        schedule.update(predicted_job_seconds=end,fused_transitions=1,
            transition_count=max(0,len(groups)-2),transition_seconds=sum(s['transition_seconds'] for s in schedule['stages'][1:]))
        readiness=overlap_ready(terms['submission'],end)
        dispatch_compute=sum(max(0,s['transition_seconds']+s['release_spread_seconds']-p.task_boundary_s)
            *s['sender_memory_mb']/1024 for s in schedule['stages'][1:-1])
        compute=sum(n['slot_seconds']*n['memory_mb']/1024 for n in prefix.values())+dispatch_compute
        compute+=(worker+p.fused_transition_s)*billed_tier/1024
        physical=len(timing)-1
        control_seconds=p.control_job_s*end+p.control_pre_create_s*terms['submission']['pre_create_seconds']
        control_compute=control_seconds*control/1024
        calls=1+max(1,ceil(max(0,end-readiness['predicted_submission_overlap_seconds'])/p.status_wait_s))
        control_usd=control_compute*model.compute_gb_second_usd+calls*model.invocation_usd
        task=compute*model.compute_gb_second_usd+physical*model.invocation_usd
        terms.update(nodes=list(timing.values()),schedule=schedule,physical_invocations=physical,
            control_invocations=calls,closing_dispatch_gb_seconds=dispatch_compute,control_billed_seconds=control_seconds,
            invariant_scope='Logical tasks and nominal tiers retained; final root timing uses its closer tier and one shared REPORT')
        worker_schedule=max(0,end-sum(s['transition_seconds'] for s in schedule['stages'])-p.throttle_backlog_s)
        price.update(predicted_seconds=readiness['predicted_seconds'],predicted_job_seconds=end,
            predicted_submission_overlap_seconds=readiness['predicted_submission_overlap_seconds'],
            predicted_compute_gb_seconds=compute,predicted_task_usd=task,predicted_control_usd=control_usd,
            predicted_control_gb_seconds=control_compute,predicted_total_compute_gb_seconds=compute+control_compute,
            predicted_worker_schedule_seconds=worker_schedule,
            predicted_readiness_overhead_seconds=readiness['predicted_seconds']-worker_schedule)
    else:
        from .axis_cost import ALPHA,BETA
        seconds=max(0,price['predicted_seconds']-old['predicted_seconds']+actual['predicted_seconds']-ALPHA-BETA)
        compute=max(0,price['predicted_compute_gb_seconds']-
            (old['predicted_seconds']+ALPHA)*old['memory_mb']/1024-BETA*billed_tier/1024+
            actual['predicted_seconds']*billed_tier/1024)
        task=compute*model.compute_gb_second_usd+(len(price['invocations'])-1)*model.invocation_usd
        control=price.get('control_memory_mb',512)
        control_compute=(model.control_submit_seconds+seconds)*control/1024
        control_usd=control_compute*model.compute_gb_second_usd+2*model.invocation_usd
        price.update(predicted_seconds=seconds,predicted_compute_gb_seconds=compute,predicted_task_usd=task,
            predicted_control_usd=control_usd,predicted_control_gb_seconds=control_compute,
            predicted_total_compute_gb_seconds=compute+control_compute)
    price.update(request_floor_units=units,predicted_request_floor_usd=request,
        root_graph_get_removed=graph_get_removed,
        predicted_lambda_usd=task+control_usd,predicted_total_usd=task+control_usd+request,
        root_continuation_price_basis='one final transition and invocation removed; minimum eligible tier CPU, maximum eligible tier billing',
        physical_task_count=len(price['invocations'])-1)
    return replace(candidate,estimate=price)


def _runtime_presorted_prices(graph,nodes,price,model):
    """Replace left sort runs with heap work; retain RHS and R5 identity sort."""
    from copy import deepcopy
    from math import log,log2
    from .key_exchange_chunked import memory_contract
    from .structural_memory import RUNTIME_BYTES
    options=graph['derivation'].get('exchange_options',{})
    if options.get('join')!='chunked_sort_merge' or 'physical_options' not in price:
        raise NotAdmitted('KEY_EXCHANGE_OPTIONS','Presort pricing requires an explicit physical D candidate')
    shape=price['key_exchange_shape'];quantities=deepcopy(price['structural_quantities'])
    count=len(graph['certificate']['coverage']['producers'])
    one=options.get('storage')=='producer_row_groups'
    footer=sum(p['footer_bytes'] for p in price['span_model']['producers']) if one else count*65536
    timed=graph['certificate']['completion']=='key_then_time_then_global'
    plans={n['node']:decode(n) for g in graph['stages'].values() for n in g}
    changed=dict(nodes)
    for name,old in nodes.items():
        role=old.get('role')
        if role not in ('producer','key'):continue
        q=quantities['nodes'][name]
        cpu=old['reference_cpu_seconds'];io=old['predicted_io_seconds'];extra={}
        if role=='producer':
            # C already pays one producer sort pass; D gains that same native
            # row-work proxy. No fitted coefficient changes with this option.
            added=0. if one else old['predicted_rows']*model.kernel_seconds[3]
            cpu+=added
            q={**q,'received_rows':max(q['received_rows'],q['input_rows']),
                'certified_kernel_payload_bytes':{**q['certified_kernel_payload_bytes'],
                    'merge':max(q['certified_kernel_payload_bytes']['merge'],
                                q['certified_kernel_payload_bytes']['read_decode'])}}
            extra=dict(producer_sorted_by=[dict(decode(graph['layout']).co_partition.fields)['history'],'$from'],
                producer_sort_reference_cpu_seconds=added)
            envelope=physical_envelope(dict(nodes={name:q}),(name,))
            peak=max(old['predicted_memory_bytes'],envelope['diagnostic_bytes'])
        else:
            index=int(next(iter(plans[name].cells))[0].removeprefix('kr'))
            memory=memory_contract(old['memory_mb'],options,[decode(graph['query']).ops[a.at].kind
                for a in plans[name].actions if a.rule not in ('READ','FINALIZE')],sorted_runs=count,footer_bytes=footer)
            c=memory['max_chunk_rows'];fanin=memory['merge_fan_in']
            left,right=shape['received'][index],old['source_input_rows']
            identity=0 if timed else shape['joined_guard'][index]
            def passes(rows):return max(0,ceil(log(max(1,ceil(rows/c)),options['merge_fan_in'])))
            rp,ip=passes(right),passes(identity)
            sort_cpu=(right*(1+rp)+identity*(1+ip))*model.kernel_seconds[3]
            heap_cpu=left*ceil(log2(max(1,count)))*model.kernel_seconds[3]
            spill=2*128*(right*(1+rp)+identity*(1+ip))
            cpu+=sort_cpu+heap_cpu-old['chunk_sort_reference_cpu_seconds']
            io+=(spill-old['chunk_spill_bytes'])/model.object_bytes_per_second
            complete=max(2*c,shape['state_guard'][index] if timed else 1)
            width=q['certified_kernel_payload_bytes']['encode']/max(1,q['sent_rows'])
            q={**q,'input_rows':(count+1)*c,'received_rows':(3*fanin+6)*c,
                'completion_input_rows':complete,'completion_timeline_rows':complete,'chunk_rows':c,
                'Q1_scope':'one decoded batch per sorted producer plus RHS','Q2_scope':'heap indices, gather and pair chunks',
                'Q3_scope':'complete reduced state and output',
                'certified_kernel_payload_bytes':{**q['certified_kernel_payload_bytes'],
                    'read_decode':(count+1)*c*128,'merge':(3*fanin+6)*c*128,'timeline_cleanup':complete*width}}
            envelope=physical_envelope(dict(nodes={name:q}),(name,))
            peak=max(envelope['diagnostic_bytes'],RUNTIME_BYTES+memory['io_reserve_bytes']+footer+
                c*memory['input_bytes_per_row']+3*old['chunk_state_bytes']+q['certified_kernel_payload_bytes']['encode'])
            spool=ceil(old['exchange_read_bytes']*max(1,shape['received_guard'][index]/max(1,left)))
            disk=spool+3*right*40+2*identity*64+8192*ceil((right+identity)/c)
            extra=dict(chunk_memory_contract=memory,chunk_sort_passes=max(rp,ip),
                chunk_sort_reference_cpu_seconds=sort_cpu,chunk_heap_reference_cpu_seconds=heap_cpu,
                chunk_spill_bytes=spill,chunk_peak_spill_bytes_upper=disk,
                chunk_spill_bound_basis='live compressed producer spools + RHS/hot-key runs + identity runs; empirical transferred guards',
                presorted_work=dict(left_sort_rows=0,right_sort_rows=right,identity_sort_rows=identity,
                    heap_rows=left,heap_fan_in=count,sorted_by=[dict(decode(graph['layout']).co_partition.fields)['history'],'$from'],
                    basis='producer globally sorted runs; frozen row CPU/bandwidth proxies, no new calibration'))
        if cpu<0 or io< -1e-9:raise ValueError('Sorted-run replacement underflowed its frozen work ledger')
        node=price_tier({**old,**extra,'predicted_cpu_seconds':cpu,'predicted_seconds':cpu+max(0,io),
            'predicted_memory_bytes':peak,'structural_admission':envelope},replace(model,memory_tiers_mb=(old['memory_mb'],)))
        if role=='key' and (old['chunk_state_bytes']>memory['max_state_bytes'] or disk>old['chunk_spill_limit_bytes']):
            node.update(fits_tier=False,physical_rejection='sorted_heap_state_or_disk_budget')
        elif role=='key':node.pop('physical_rejection',None)
        changed[name]=node;quantities['nodes'][name]=q
    return changed,quantities


def reprice_runtime(candidate,assignment,*,model=None):
    """Rebuild all opt-in quantities after a tier change; preserve selected knobs."""
    context=(candidate.profile or {}).get('runtime_items')
    if context is None:return reprice(candidate,assignment,model=model)
    base=replace(candidate,estimate=context['baseline_estimate'],
        profile={k:v for k,v in candidate.profile.items() if k!='runtime_items'},
        execution={k:v for k,v in candidate.execution.items() if k!='runtime_options'})
    if base.execution.get('key_exchange'):
        base=reprice(base,assignment,model=model)
    else:
        from .native_planning import _tier_assignment
        base=_tier_assignment(replace(base,model=model or base.model),assignment)
    return with_runtime_options(base,graph=context.get('baseline_graph'),**context['options'])
