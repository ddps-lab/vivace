"""Compose independently measured mechanisms over a physical work ledger.

No query outcome, query name, or fitted pooled coefficient is read here.
Memory admission belongs to the existing estimator and is preserved verbatim.
"""
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path

FAMILIES = ('scan_clip', 'gate_at', 'fold', 'join_probe', 'reduce_rank')
TIERS = ('512', '1024', '1769', '5120')
CONTROLS = ('512', '1769', '5120')
OBSERVER_ROWS = (8192, 32768, 131072)


def lookup_catalog(schema='vivace-mechanism-v1'):
    """Fixed predictive scalar slots; observation distributions are provenance."""
    sizes=dict(m1=4*5,m2=5*(2+4),m3=4*3*2,m4=2*3*3*2,m5=2*3*7,m6=4*(4+4))
    m7=schema=='vivace-mechanism-v2'
    if m7:sizes['m7']=2*3*(1+4)
    anchors=9+(6 if m7 else 0)
    return dict(predictive_lookup_slots=sum(sizes.values()),by_mechanism=sizes,
        normalization_anchors=anchors,measured_or_derived_slots=sum(sizes.values())-anchors,
        workload_fitted_free_coefficients=0,free_coefficient_limit=8,billing_rate_inputs=7,
        axes=dict(m1=['memory tier','transport','thermal state'],m2=['kernel family','memory tier'],
            m3=['memory tier','S3 operation'],m4=['transport','sender tier','stage width 1/16/64'],
            m5=['transport','control tier'],m6=['carrier/kernel class','memory tier'],
            **({'m7':['root phase: observer decode/native fold suffix','active row count 8192/32768/131072','memory tier']} if m7 else {})),
        forbidden_axes=['query','layout','cell'],workload_independent_table_size=True)


def lookup_paths(schema='vivace-mechanism-v1'):
    paths=[]
    for t in TIERS:
        paths += [f'm1.{t}.{k}' for k in ('task_s','frontend_s','sqs_task_s','sqs_frontend_s','cold_init_s')]
        paths += [f'm3.{t}.{op}.{k}' for op in ('get_whole','get_range','put') for k in ('latency_s','seconds_per_byte')]
    for f in FAMILIES:
        paths += [f'm2.{f}.{k}' for k in ('reference_row_s','reference_call_s')]
        paths += [f'm2.{f}.cpu_share.{t}' for t in TIERS]
    for mode in ('invoke','sqs'):
        for t in CONTROLS:
            paths += [f'm4.{mode}.{t}.{n}.{k}' for n in (1,16,64) for k in ('wave_s','enqueue_s')]
            paths += [f'm5.{mode}.{t}.{k}' for k in ('boundary_s','startup_s','client_s','submit_s','advance_s','status_floor_s','status_overlap_s')]
    for f in ('encode','ready','full_state','columnar'):
        paths += [f'm6.{f}.{k}' for k in ('reference_row_s','reference_byte_s','reference_call_s','wire_ratio')]
        paths += [f'm6.{f}.cpu_share.{t}' for t in TIERS]
    if schema=='vivace-mechanism-v2':
        for phase in ('decode','suffix'):
            for n in OBSERVER_ROWS:
                paths += [f'm7.{phase}.{n}.reference_row_s']
                paths += [f'm7.{phase}.{n}.cpu_share.{t}' for t in TIERS]
    return tuple(paths)


@lru_cache(maxsize=16)
def constants(document):
    data = json.loads(document)
    if data.get('schema') not in ('vivace-mechanism-v1','vivace-mechanism-v2'):
        raise ValueError('Unknown mechanism constants schema')
    if data.get('status') not in ('measured', 'temporary_in_sample'):
        raise ValueError('Incomplete calibration cannot price a plan')
    if not data.get('provenance'):
        raise ValueError('Calibration provenance is required')
    allowed={'schema','status','provenance','m1','m2','m3','m4','m5','m6','rates','parameters','fits',
        'limitations','runtime_mode','reference_memory_mb','lookup_catalog'}
    if data['schema']=='vivace-mechanism-v2':allowed.add('m7')
    if set(data)-allowed:raise ValueError('Unknown model field; query/layout/cell corrections are forbidden')
    def keys(value,required,optional=()):
        if set(value)-set(optional)!=set(required):raise ValueError('Fixed mechanism lookup axes/fields required')
    for section in ('m1','m3'):keys(data[section],TIERS)
    keys(data['m2'],FAMILIES);keys(data['m6'],('encode','ready','full_state','columnar'))
    keys(data['m4'],('invoke','sqs'));keys(data['m5'],('invoke','sqs'))
    for tier in TIERS:
        keys(data['m1'][tier],('task_s','frontend_s','sqs_task_s','sqs_frontend_s','cold_init_s'))
        keys(data['m3'][tier],('get_whole','get_range','put'))
        for op in data['m3'][tier]:keys(data['m3'][tier][op],('latency_s','seconds_per_byte'))
    for value in data['m2'].values():
        keys(value,('reference_row_s','reference_call_s','cpu_share'),('reference_rows_per_second','reference_bytes_per_second'))
        keys(value['cpu_share'],TIERS)
    for value in data['m6'].values():
        keys(value,('reference_row_s','reference_byte_s','reference_call_s','wire_ratio','cpu_share'))
        keys(value['cpu_share'],TIERS)
    for mode in ('invoke','sqs'):
        keys(data['m4'][mode],CONTROLS);keys(data['m5'][mode],CONTROLS)
        for tier in CONTROLS:
            for point in data['m4'][mode][tier]:keys(point,('tasks','wave_s','enqueue_s'))
            keys(data['m5'][mode][tier],('boundary_s','startup_s','client_s','submit_s','advance_s','status_floor_s','status_overlap_s'))
    def number(value, positive=False):
        if type(value) not in (float, int) or not isfinite(value) or value < 0 or positive and value == 0:
            raise ValueError('Finite nonnegative calibration value required')
    for tier in TIERS:
        for key in ('task_s', 'frontend_s', 'sqs_task_s', 'sqs_frontend_s', 'cold_init_s'):
            number(data['m1'][tier][key])
        for op in ('get_whole', 'get_range', 'put'):
            number(data['m3'][tier][op]['latency_s'])
            number(data['m3'][tier][op]['seconds_per_byte'])
    for family in FAMILIES:
        c = data['m2'][family]
        number(c['reference_row_s'], True); number(c['reference_call_s'])
        for tier in TIERS: number(c['cpu_share'][tier], True)
    for family in ('encode', 'ready', 'full_state', 'columnar'):
        c = data['m6'][family]
        for key in ('reference_row_s', 'reference_byte_s', 'reference_call_s'): number(c[key])
        number(c['wire_ratio'], True)
        for tier in TIERS: number(c['cpu_share'][tier], True)
    for mode in ('invoke', 'sqs'):
        for tier in CONTROLS:
            points = data['m4'][mode][tier]
            if [p['tasks'] for p in points] != [1, 16, 64]:
                raise ValueError('Measured dispatch points 1/16/64 required')
            for p in points:
                number(p['wave_s']); number(p['enqueue_s'])
            for key in ('boundary_s', 'startup_s', 'client_s', 'submit_s', 'advance_s', 'status_floor_s', 'status_overlap_s'):
                number(data['m5'][mode][tier][key])
    rate_keys=('gb_s','lambda_request','s3_get','s3_put','ddb_read','ddb_write','sqs_request')
    keys(data['rates'],rate_keys)
    for key in rate_keys:
        number(data['rates'][key])
    if data['schema']=='vivace-mechanism-v2':
        keys(data['m7'],('decode','suffix'))
        for phase in ('decode','suffix'):
            points=data['m7'][phase]
            if [p['rows'] for p in points]!=list(OBSERVER_ROWS):raise ValueError('Fixed observer row points required')
            for point in points:
                keys(point,('rows','reference_row_s','cpu_share'));keys(point['cpu_share'],TIERS)
                number(point['reference_row_s'],True)
                for tier in TIERS:number(point['cpu_share'][tier],True)
                if point['cpu_share']['5120']!=1:raise ValueError('Observer reference share must be one')
    return data


def validate_measured_provenance(data):
    if data.get('status')!='measured':raise ValueError('Measured calibration provenance required')
    for key in lookup_paths(data['schema']):
        source=data.get('parameters',{}).get(key,{})
        if (source.get('benchmark')!=key.split('.')[0] or not source.get('job_ids')
                or not source.get('report_ids') or any(not j.startswith('obs-calib-') for j in source['job_ids'])):
            raise ValueError('Every measured lookup requires named m-benchmark jobs and REPORT provenance: '+key)


def load_model(model, path, *, allow_temporary=False, temperature='warm'):
    data = json.loads(Path(path).read_text())
    constants(json.dumps(data))
    document = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
    constants(document)
    if data['status'] != 'measured' and not allow_temporary:
        raise ValueError('Temporary in-sample constants require --allow-temporary')
    if data['status']=='measured':
        validate_measured_provenance(data)
    if temperature not in ('cold', 'warm'):
        raise ValueError('Explicit cold/warm scenario required')
    # A physical estimate has one control placement. Enumerating alternative
    # control placements is the caller's existing policy responsibility.
    if len(model.control_memory_tiers_mb or ()) != 1:
        raise ValueError('Mechanism model requires one explicit control tier per estimate')
    return replace(model, mechanism_json=document, mechanism_temperature=temperature)


def interpolate(points, count, field):
    """Piecewise-linear measured wave curve; linear endpoint extrapolation."""
    pairs = list(zip(points, points[1:]))
    a, b = next(((a, b) for a, b in pairs if a['tasks'] <= count <= b['tasks']),
                pairs[0] if count < points[0]['tasks'] else pairs[-1])
    slope = max(0., (b[field]-a[field])/(b['tasks']-a['tasks']))
    return max(0., a[field]+(count-a['tasks'])*slope)


def control_value(data, mode, tier, section, field, tasks=1):
    """1024-MB senders interpolate measured 512/1769 control curves."""
    def at(t):
        entry = data[section][mode][str(t)]
        return interpolate(entry, tasks, field) if section == 'm4' else entry[field]
    if str(tier) in CONTROLS: return at(tier)
    if tier != 1024: raise ValueError('Uncalibrated sender tier')
    return at(512)+(at(1769)-at(512))*(1024-512)/(1769-512)


def observer_seconds(data,phase,tier,rows):
    """Measured size curve; monotone time envelope and linear end extrapolation."""
    points=[];last=0.
    for p in data['m7'][phase]:
        last=max(last,p['rows']*p['reference_row_s']/p['cpu_share'][tier])
        points.append((p['rows'],last))
    if rows<=points[0][0]:return rows/points[0][0]*points[0][1]
    if rows>=points[-1][0]:return rows/points[-1][0]*points[-1][1]
    for (a,x),(b,y) in zip(points,points[1:]):
        if a<=rows<=b:return x+(y-x)*(rows-a)/(b-a)
    raise ValueError('Invalid observer work')


def observer_work(node,is_root=False):
    """Prefer explicit physical metadata; old frozen ledgers expose a bound.

    A carrier interval contributes at most two endpoints. The compact legacy
    ledger does not identify the observer program or post-merge active rows.
    Its inferred root role and 2N endpoint bound are explicit assumptions.
    """
    explicit=node.get('observer_decode_work')
    if explicit is not None:
        if explicit.get('kind')=='not_applicable':return None
        if explicit.get('kind')!='partial_at_finalize':raise ValueError('Explicit observer phase identity required')
        rows=explicit['active_rows']
        if type(rows) not in (int,float) or not isfinite(rows) or rows<0:raise ValueError('Invalid observer active rows')
        if type(explicit.get('fold_suffix',True)) is not bool:raise ValueError('Explicit fold suffix flag required')
        return dict(active_rows=rows,basis='explicit_active_rows',role_inferred=False,
                    fold_suffix=bool(explicit.get('fold_suffix',True)))
    decoded=node.get('exchange_decoded_rows',[0,0,0]);kernel=node.get('kernel_rows',[0]*5)
    if (is_root and not node.get('source_gets',0) and decoded[2]>0 and not sum(decoded[:2])
            and kernel[2]>0 and kernel[4]>0 and not any(kernel[i] for i in (0,1,3))):
        active=2*decoded[2];basis='two_endpoints_per_carrier_upper_bound'
        if node.get('carrier_bounds_mode')=='metadata' and node.get('carrier_active_rows_upper') is not None:
            bound=node['carrier_active_rows_upper']
            if type(bound) not in (int,float) or not isfinite(bound) or bound<0:
                raise ValueError('Invalid metadata active-row bound')
            active=min(active,bound);basis='metadata_endpoint_group_union_upper_bound'
        return dict(active_rows=active,basis=basis,role_inferred=True,
            fold_suffix=True,carrier_rows=decoded[2])
    return None


def price_task(node, model, *, dispatch=None, is_root=False):
    data = constants(model.mechanism_json); tier = str(node['memory_mb'])
    if tier not in TIERS: raise ValueError('Uncalibrated task tier')
    rows = node.get('kernel_rows')
    if rows is None or len(rows) != len(FAMILIES): raise ValueError('Physical kernel work ledger required')
    def work(value):
        if not isfinite(value) or value < 0: raise ValueError('Invalid physical work')
        return value
    rows=[work(value) for value in rows]
    # The legacy family-4 ledger includes the initial union of child rows.
    # That normalization belongs to m6. Reassign only reducer inputs (no
    # source reads), preserving semantic reduce/rank/finalization work.
    decoded_work = node.get('exchange_decoded_rows', [0, 0, 0])
    if len(decoded_work)!=3:raise ValueError('Exchange carrier work ledger required')
    for value in decoded_work:work(value)
    merge_rows = (min(rows[4], node.get('operator_input_rows', 0))
                  if not node.get('source_gets', 0) and sum(decoded_work)>0 else 0.)
    rows = list(rows); rows[4] -= merge_rows
    observer=observer_work(node,is_root) if 'm7' in data else None
    reassigned={}
    if observer:
        # m7 times the exact finalization and native fold suffix separately;
        # those operations leave the generic fold/rank proxy ledger here.
        reassigned={'family_2':rows[2] if observer['fold_suffix'] else 0.,'family_4':rows[4]}
        if observer['fold_suffix']:rows[2]=0.
        rows[4]=0.
    kernel = 0.; reference = 0.
    for name, count in zip(FAMILIES, rows):
        c = data['m2'][name]; count = work(count)
        cost = count*c['reference_row_s'] + (c['reference_call_s'] if count else 0)
        reference += cost; kernel += cost/c['cpu_share'][tier]
    observer_parts={}
    if observer:
        for phase in ('decode','suffix') if observer['fold_suffix'] else ('decode',):
            observer_parts['observer_'+phase+'_s']=observer_seconds(data,phase,tier,observer['active_rows'])
            reference+=observer_seconds(data,phase,'5120',observer['active_rows'])
    # The terminal root materializes a result too. Its bytes are omitted from
    # the exchange-edge ledger but present in the ordinary output metadata.
    encoded = work(node.get('exchange_serialized_rows', 0) or
                   node.get('predicted_rows', 0)+node.get('support_items', 0))
    decoded = node.get('exchange_decoded_rows', [0, 0, 0])
    if len(decoded) != 3: raise ValueError('Exchange carrier work ledger required')
    incoming = work(node.get('exchange_read_bytes', 0))
    outgoing = work(node.get('exchange_write_bytes', 0) or node.get('predicted_bytes', 0))
    exchange = 0.; total_rows = sum(map(work, decoded))
    for name, count, size in [('encode', encoded, outgoing),
            *[(name, count, incoming*count/total_rows if total_rows else 0)
              for name, count in zip(('ready', 'full_state', 'columnar'), decoded)]]:
        c = data['m6'][name]
        cost = count*c['reference_row_s'] + size*c['reference_byte_s'] + (c['reference_call_s'] if count else 0)
        reference += cost; exchange += cost/c['cpu_share'][tier]
    source_bytes = work(node.get('source_read_bytes', 0)); source_gets = work(node.get('source_gets', 0))
    mode = 'get_range' if node.get('source_read_mode') in ('certified_ranges', 'range') else 'get_whole'
    source_rate, get, put = (data['m3'][tier][k] for k in (mode, 'get_whole', 'put'))
    exchange_gets = max(0, work(node.get('io_gets', source_gets))-source_gets)
    payload_puts = int(outgoing > 0)
    io = source_gets*source_rate['latency_s'] + source_bytes*source_rate['seconds_per_byte']
    incoming_ratio = (sum(n*data['m6'][k]['wire_ratio'] for k,n in zip(('ready','full_state','columnar'),decoded))/total_rows
                      if total_rows else data['m6']['columnar']['wire_ratio'])
    io += exchange_gets*get['latency_s'] + incoming*incoming_ratio*get['seconds_per_byte']
    io += payload_puts*put['latency_s'] + outgoing*data['m6']['encode']['wire_ratio']*put['seconds_per_byte']
    fixed = data['m1'][tier]
    dispatch=dispatch or ('invoke' if model.task_dispatch=='auto' else model.task_dispatch)
    init = fixed['cold_init_s'] if model.mechanism_temperature == 'cold' else 0.
    parts = dict(task_fixed_s=fixed['sqs_task_s' if dispatch=='sqs' else 'task_s'],
        invocation_frontend_s=fixed['sqs_frontend_s' if dispatch=='sqs' else 'frontend_s'],
        cold_init_s=init, kernel_s=kernel, exchange_cpu_s=exchange, s3_s=io,**observer_parts)
    seconds = sum(parts.values())
    return {**node, 'predicted_seconds': seconds, 'predicted_cpu_seconds': kernel+exchange+sum(observer_parts.values()),
        'reference_cpu_seconds': reference, 'predicted_io_seconds': io,
        'kernel_merge_rows_reassigned_to_m6': merge_rows,
        'mechanism_parts': parts, 'mechanism_request_counts': dict(s3_get=source_gets+2*exchange_gets,
            s3_put=payload_puts+1), 'stage_control_billed_seconds': 0.,
        'source_read_mode_assumption': mode if source_gets else None,
        **(dict(observer_decode_work_used=observer,kernel_observer_rows_reassigned_to_m7=reassigned,
            observer_size_extrapolated=observer['active_rows']>OBSERVER_ROWS[-1] or observer['active_rows']<OBSERVER_ROWS[0]) if observer else {})}


def price_stages(result, groups, model, *, aliases=0):
    from .latency import queue_schedule
    data = constants(model.mechanism_json)
    control = model.control_memory_tiers_mb[0]
    mode = model.task_dispatch
    if mode == 'auto': mode = 'invoke' if max(map(len, groups)) <= model.auto_invoke_limit else 'sqs'
    root=result.get('root') or (groups[-1][0] if groups and len(groups[-1])==1 else None)
    nodes = {n['node_id']: price_task(n, model, dispatch=mode,is_root=n['node_id']==root) for n in result['invocations']}
    if set(nodes) != {n for g in groups for n in g}: raise ValueError('Exact stage work ledger required')
    sender = control; previous = set(); details = []; fused_count = 0
    for index, group in enumerate(groups):
        tiers = {nodes[n]['memory_mb'] for n in group}
        fused = bool(index and model.fused_root and len(group) == 1 and previous == tiers)
        if fused:
            fixed = nodes[group[0]]['mechanism_parts']
            nodes[group[0]]['predicted_seconds'] -= fixed['invocation_frontend_s'] + fixed['cold_init_s']
            fixed['invocation_frontend_s'] = fixed['cold_init_s'] = 0.; fused_count += 1
        wave = 0. if fused else control_value(data, mode, sender, 'm4', 'wave_s', len(group))
        enqueue = 0. if fused else control_value(data, mode, sender, 'm4', 'enqueue_s', len(group))
        boundary = control_value(data, mode, sender, 'm5', 'startup_s' if index == 0 else 'boundary_s')
        advance = control_value(data, mode, sender, 'm5', 'advance_s')
        details.append(dict(tasks=len(group), sender_memory_mb=sender, fused=fused, wave_s=wave,
            enqueue_s=enqueue, boundary_s=boundary, advance_s=advance,
            extrapolated=len(group)>64 or sender==1024))
        # Last committer is unknown from metadata: use the smallest worker tier
        # as the conservative sender scenario, consistently with the old model.
        closer = min(group, key=lambda n: (nodes[n]['memory_mb'], n))
        nodes[closer]['stage_control_billed_seconds'] += advance
        if index:
            predecessor = min(groups[index-1], key=lambda n: (nodes[n]['memory_mb'], n))
            nodes[predecessor]['stage_control_billed_seconds'] += enqueue
        previous, sender = tiers, min(tiers)
    from .wave_pricing import PINNED_FIELDS
    pinned = {}
    if model.dispatch_pacing is not None and mode == 'invoke':
        from .wave_pricing import model_capacities, wave_schedule, overflow_summary, dispatcher_slots
        slots, reserved = model_capacities(model, {nodes[n]['memory_mb'] for g in groups for n in g})
        held = (dispatcher_slots(groups, nodes, control_memory_mb=model.dispatch_control_memory_mb or 5120)
                if model.dispatch_held_slots and model.dispatch_pacing == 'on' else None)
        _, task_waves, wave_rows = wave_schedule(groups, nodes, slots, reserved, pacing=model.dispatch_pacing == 'on',
                                                 gap_s=model.wave_gap_seconds, retry_s=model.throttle_retry_seconds,
                                                 held=held)
        pinned = dict(**overflow_summary(wave_rows), dispatch_pacing=model.dispatch_pacing,
                      wave_gap_seconds=model.wave_gap_seconds, throttle_retry_seconds=model.throttle_retry_seconds)
    else:
        _, task_waves = queue_schedule(groups, nodes, model.concurrency)
    result = {**{k: v for k, v in result.items() if k not in PINNED_FIELDS}, **pinned}
    stage_seconds = [max(service, d['wave_s']) + d['boundary_s'] for service, d in zip(task_waves, details)]
    client = data['m5'][mode][str(control)]['client_s']
    seconds = sum(stage_seconds) + client
    compute = sum((n['predicted_seconds']+n['stage_control_billed_seconds'])*n['memory_mb']/1024 for n in nodes.values())
    calls = len(nodes)-fused_count
    request_counts = dict(s3_get=sum(n['mechanism_request_counts']['s3_get'] for n in nodes.values()),
        s3_put=sum(n['mechanism_request_counts']['s3_put'] for n in nodes.values())+2,
        ddb_read=1+(2*len(nodes) if mode=='sqs' else 0), ddb_write=2*len(nodes)+3*len(groups)+2,
        sqs_request=(2*calls+sum(ceil(len(g)/10) for g, d in zip(groups, details) if not d['fused'])) if mode=='sqs' else 0)
    requests = sum(count*data['rates'][key] for key, count in request_counts.items())
    # Task GBP seconds exclude control functions; service requests are an
    # explicit floor (payload-dependent DDB/SQS unit sizes need larger bounds).
    task_usd = compute*data['rates']['gb_s']+calls*data['rates']['lambda_request']
    return {**result, 'invocations': list(nodes.values()), 'predicted_seconds': seconds,
        'predicted_compute_gb_seconds': compute, 'predicted_total_usd': task_usd,
        'predicted_task_usd': task_usd, 'predicted_request_floor_usd': requests,
        'predicted_request_counts': request_counts, 'predicted_worker_schedule_seconds': sum(task_waves),
        'predicted_readiness_overhead_seconds': seconds-sum(task_waves), 'forecast_dispatch': mode,
        'stage_count': len(groups), 'stage_task_counts': list(map(len, groups)), 'mechanism_stages': details,
        'mechanism_groups': groups, 'stage_wave_seconds': stage_seconds,
        'model_kind': 'mechanism', 'calibration_status': data['status'],
        'calibration_sha256': sha256(model.mechanism_json.encode()).hexdigest(),
        'cpu_scaling_evidence': 'Independent per-family, per-tier throughput ratios; no power exponent',
        'cpu_scaling_alpha': None, 'calibration_extrapolated': any(d['extrapolated'] for d in details)
            or any(n.get('observer_size_extrapolated',False) for n in nodes.values()),
        'observer_row_bound_used':any(n.get('observer_decode_work_used',{}).get('role_inferred',False) for n in nodes.values()),
        'exchange_graph_aliases': aliases, 'unpriced_graph_alias_preparation': aliases,
        'latency_formula': 'sum(max(task capacity schedule, measured dispatch wave) + stage boundary) + client',
        'request_scope': 'Estimated one-unit S3/DDB/SQS floor; excludes storage, logs, retries and payload unit amplification'}


def add_control(result, model):
    if result.get('model_terms',{}).get('enabled'):
        from .model_terms import ModelTerms
        old=result['model_terms']
        return apply_model_terms(result,model,enabled=True,inputs=old['inputs'],parameters=ModelTerms(**old['parameters']),
                                 dispatch_spread=old.get('dispatch_spread'))
    data = constants(model.mechanism_json); tier = model.control_memory_tiers_mb[0]
    stage = data['m5'][result['forecast_dispatch']][str(tier)]
    remote_ready = max(0., result['predicted_seconds']-stage['client_s'])
    wait = max(stage['status_floor_s'], remote_ready-stage['status_overlap_s'])
    compute = (stage['submit_s']+wait)*tier/1024
    control = compute*data['rates']['gb_s']+2*data['rates']['lambda_request']
    task = result['predicted_task_usd']
    return {**result, 'predicted_control_usd': control, 'predicted_control_gb_seconds': compute,
        'control_memory_mb': tier, 'control_submit_seconds': stage['submit_s'],
        'predicted_lambda_usd': task+control,
        'predicted_total_usd': task+control+result['predicted_request_floor_usd'],
        'predicted_total_compute_gb_seconds': result['predicted_compute_gb_seconds']+compute,
        'cost_scope': 'Mechanism task + submit/status Lambda compute/request + S3/DDB/SQS request floor'}


def apply_model_terms(result,model,*,enabled=False,inputs=None,parameters=None,dispatch_spread=None,correction=None):
    """Apply task and transport costs to a complete physical plan."""
    if type(enabled) is not bool:raise ValueError('Boolean model-terms opt-in required')
    if not enabled:return result
    from copy import deepcopy
    from math import ceil
    from .model_terms import ModelTerms,submission_terms,overlap_ready,nonnegative
    from .cost import price_model_term_nodes
    from .latency import model_terms_schedule
    p=parameters or ModelTerms()
    if not isinstance(p,ModelTerms):raise ValueError('Explicit ModelTerms parameters required')
    if not isinstance(inputs,dict) or inputs.get('schema')!=1:raise ValueError('Model terms require versioned physical inputs')
    inputs=deepcopy(inputs)
    allowed={'schema','plan_id','groups','node_work','graph_json_bytes','gzip_graph_bytes','submit_transport',
        'aliases','dispatch','fused_root','control_memory_mb','concurrency','graph_sha256','source_geometry_missing','byte_basis','input_scope','raw_join_transfer'}
    if correction is not None:allowed.add('pricing_features')
    if set(inputs)-allowed:raise ValueError('Unknown model input; outcomes and query-specific corrections are forbidden')
    if inputs['plan_id']!=result.get('plan_id'):raise ValueError('Model inputs belong to another plan')
    names={n.get('node_id',n['node']) for n in result['invocations']}
    if set(inputs['node_work'])!=names:raise ValueError('Every node needs an explicit work contract')
    grouped=[n for group in inputs['groups'] for n in group]
    if set(grouped)!=names or len(grouped)!=len(names):raise ValueError('Every node needs exactly one physical stage')
    if inputs['dispatch'] not in ('invoke','sqs'):raise ValueError('Explicit model dispatch required')
    for key in ('graph_json_bytes','gzip_graph_bytes'):nonnegative(inputs[key],key)
    control=inputs.get('control_memory_mb') or result.get('control_memory_mb') or min(model.control_memory_tiers_mb or (5120,))
    if type(control) is not int or control<=0:raise ValueError('Positive control memory required')
    nodes=price_model_term_nodes(result,model,inputs,p,correction=correction)
    capacity=inputs.get('concurrency');by_tier=None
    if capacity is not None:
        key='reserved_by_tier' if inputs['dispatch']=='invoke' else 'sqs_by_tier'
        by_tier={int(k):v for k,v in capacity[key].items()}
    continuation=inputs.get('pricing_features',{}).get('root_continuation',{})
    from .wave_pricing import model_term_wave,PINNED_FIELDS
    wave=model_term_wave(capacity,inputs['dispatch'])
    schedule=model_terms_schedule(inputs['groups'],nodes,p,dispatch=inputs['dispatch'],
        control_memory_mb=control,capacities=by_tier,fused_root=inputs.get('fused_root',True),
        cpu_scaling_alpha=model.cpu_scaling_alpha,dispatch_spread=dispatch_spread,correction=correction,
        root_continuation=continuation.get('guaranteed_in_place',False),wave=wave)
    # The model-term schedule replaces the pooled timing, including its waves.
    result={k:v for k,v in result.items() if k not in PINNED_FIELDS}
    if wave is not None:
        result.update({k:schedule[k] for k in ('dispatch_pacing','wave_gap_seconds','throttle_retry_seconds',
                                               'stage_overflow_tasks','stage_throttled_tasks')})
    submission=submission_terms(inputs,p)
    if correction is not None:
        extra=correction.graph_ref_prepare_s if inputs['submit_transport']=='graph_ref' else 0.
        submission={**submission,'pre_create_seconds':submission['pre_create_seconds']+extra,
            'graph_ref_prepare_seconds':extra}
    readiness=overlap_ready(submission,schedule['predicted_job_seconds'])
    dispatch_compute=sum(max(0,s['transition_seconds']+s['release_spread_seconds']-p.task_boundary_s)
        *s['sender_memory_mb']/1024 for s in schedule['stages'][1:] if not s['fused'])
    task_compute=sum(n['slot_seconds']*n['memory_mb']/1024 for n in nodes.values())+dispatch_compute
    if correction is not None:
        task_compute+=sum(s['straggler_gb_seconds'] for s in schedule['stages'])
        task_compute+=sum(n['slot_seconds']*(n.get('billing_memory_mb',n['memory_mb'])-n['memory_mb'])/1024
                          for n in nodes.values())
    physical=len(nodes)-schedule['fused_transitions']
    task_usd=task_compute*model.compute_gb_second_usd+physical*model.invocation_usd
    control_seconds=p.control_job_s*schedule['predicted_job_seconds']+p.control_pre_create_s*submission['pre_create_seconds']
    control_compute=control_seconds*control/1024
    remaining=max(0,schedule['predicted_job_seconds']-readiness['predicted_submission_overlap_seconds'])
    control_calls=1+max(1,ceil(remaining/p.status_wait_s))
    control_usd=control_compute*model.compute_gb_second_usd+control_calls*model.invocation_usd
    source_requests=sum(n['source_http_gets'] for n in nodes.values())
    legacy_source=sum(n.get('source_gets',0) for n in result['invocations'])
    previous=result.get('model_terms',{})
    base_units=previous.get('baseline_request_floor_units') if previous else result.get('request_floor_units')
    units=base_units
    if units is not None:
        units=dict(units);units['s3_get']=units['s3_get']-legacy_source+source_requests
    else:
        exchange_gets=sum(max(0,n.get('io_gets',0)-n.get('source_gets',0)) for n in result['invocations'])
        graph_gets=physical if inputs['gzip_graph_bytes']>192*1024 else 0
        units=dict(s3_get=source_requests+2*exchange_gets+graph_gets+2,
            s3_put=sum(n.get('s3_puts',2+n.get('exchange_extra_requests',0)) for n in result['invocations'])+2,
            dynamodb_rru=3*len(nodes),dynamodb_wru=2*len(nodes)+4*len(inputs['groups'])+2,
            sqs_request=3*physical if inputs['dispatch']=='sqs' else 0)
    ordinary_time_floor=bool(correction is not None and not inputs.get('raw_join_transfer') and
        (result.get('time_exchange_span_model') or
         any('exchange_put_objects' in w for w in inputs['node_work'].values())))
    if ordinary_time_floor:
        # Legacy ordinary floors count two writes per task. Applying the
        # single-object delta to that floor can subtract aliases that were
        # never counted. Rebuild these two units from the physical ledger.
        # Keep logical terminal outputs and graph/control objects explicit.
        units['s3_put']=sum(n.get('s3_puts',inputs['node_work'].get(n['node_id'],{}).get('exchange_put_objects',2))
                            for n in result['invocations'])+2
        exchange_gets=sum(max(0,n.get('io_gets',0)-n.get('source_gets',0))*(1 if n.get('object_io') else 2)
                          for n in result['invocations'])
        graph_gets=physical if inputs['gzip_graph_bytes']>192*1024 else 0
        units['s3_get']=source_requests+exchange_gets+graph_gets+2
    if inputs['submit_transport']=='graph_ref':units['s3_get']+=1;units['s3_put']+=1
    rates=dict(s3_get=4e-7,s3_put=5e-6,dynamodb_rru=1.25e-7,dynamodb_wru=6.25e-7,sqs_request=4e-7)
    for key in rates:nonnegative(units[key],key+' units')
    request_usd=sum(units[k]*rates[k] for k in rates)
    baseline=result.get('model_terms',{}).get('baseline_totals') or {k:result.get(k) for k in
        ('predicted_seconds','predicted_total_usd','predicted_compute_gb_seconds','predicted_control_usd','cost_scope')}
    params=p.document();worker_schedule=max(0,schedule['predicted_job_seconds']-
        sum(s['transition_seconds'] for s in schedule['stages'])-p.throttle_backlog_s)
    upper=[name for name,w in inputs['node_work'].items()
        if any(r.get('basis')=='block_fallback_upper_bound' for r in w.get('range_profiles',()))]
    return {**result,'predicted_seconds':readiness['predicted_seconds'],
        'model_kind':'bundle1_opt_in_terms','calibration_status':'temporary_in_sample',
        'predicted_submit_seconds':submission['submit_seconds'],'predicted_pre_create_seconds':submission['pre_create_seconds'],
        'predicted_job_seconds':schedule['predicted_job_seconds'],
        'predicted_submission_overlap_seconds':readiness['predicted_submission_overlap_seconds'],
        'predicted_compute_gb_seconds':task_compute,'predicted_task_usd':task_usd,
        'predicted_control_gb_seconds':control_compute,'predicted_control_usd':control_usd,
        'predicted_total_compute_gb_seconds':task_compute+control_compute,'predicted_lambda_usd':task_usd+control_usd,
        'predicted_request_floor_usd':request_usd,'predicted_total_usd':task_usd+control_usd+request_usd,
        'control_memory_mb':control,'control_submit_seconds':submission['submit_seconds'],
        'request_floor_units':units,'request_floor_rates':rates,'source_http_gets':source_requests,
        'predicted_worker_schedule_seconds':worker_schedule,
        'predicted_readiness_overhead_seconds':readiness['predicted_seconds']-worker_schedule,
        'stage_count':len(inputs['groups']),'stage_task_counts':list(map(len,inputs['groups'])),
        'forecast_dispatch':inputs['dispatch'],'calibration_source':p.calibration_source,
        'latency_formula':readiness['readiness_formula'],
        'cost_scope':'Opt-in Lambda task/control and S3 geometry estimates (block fallback is an upper count), plus one-unit DDB/SQS floors; excludes retries, idle polling, log/storage and unit-size amplification. This is not a guaranteed billing lower bound.',
        'model_terms':dict(enabled=True,schema=1,calibration_source=p.calibration_source,
            **({'pricing_correction':correction.document()} if correction is not None else {}),
            **({'request_floor_correction':'ordinary_time_physical_objects'} if ordinary_time_floor else {}),
            **({'dispatch_spread':deepcopy(dispatch_spread)} if dispatch_spread is not None else {}),
            parameters=params,parameters_sha256=sha256(json.dumps(params,sort_keys=True).encode()).hexdigest(),
            inputs=inputs,nodes=list(nodes.values()),schedule=schedule,submission=submission,
            base_model_kind=previous.get('base_model_kind',result.get('model_kind','pooled')),
            baseline_totals=baseline,baseline_request_floor_units=deepcopy(base_units),
            physical_invocations=physical,control_invocations=control_calls,
            closing_dispatch_gb_seconds=dispatch_compute,control_billed_seconds=control_seconds,
            overlap_scope=readiness['overlap_scope'],source_request_upper_bound_nodes=upper,
            graph_size_extrapolated=inputs['graph_json_bytes']>2_350_000,
            sqs_coefficients_unidentified=inputs['dispatch']=='sqs',raw_join_transfer=inputs.get('raw_join_transfer',False),
            legacy_axis_fixed_replaced=bool(result.get('axis_fixed_cost')),
            control_fit_extrapolated=control!=5120,source_geometry_complete=all(n['geometry_complete'] for n in nodes.values()),
            invariant_scope='Legacy invocation ledger, memory admission, ownership and plan identity are retained; new timing ledger is model_terms.nodes',
            fit_status='fixed coefficients from calibration runs')}
