"""Prepare Lambda execution environments before their assigned tasks arrive. The client can prepare
the first wave. A stage dispatcher can prepare the following wave. A worker imports the task
modules and opens its service clients once per process."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
import sys
from time import perf_counter, time

ACTION = 'prewarm'
# CPU settle (settle_cpu): a pre-warm that names `allowed_cpu_parts` holds an
# allowed environment for at most MAX_HOLD_SECONDS, so that the concurrent
# pre-warms of one round occupy distinct environments, and keeps an
# environment on another CPU model busy (parked) for at most MAX_PARK_SECONDS.
MAX_HOLD_SECONDS = 5.0
MAX_PARK_SECONDS = 600.0
# Allow time to initialize the process and load the execution libraries.
SETTLE_SECONDS = 3.0
DEFAULT_LEAD_SECONDS = 3.0
# A pre-warm delivered later than this after it was sent (an asynchronous
# retry after a throttle) returns at once.
EXPIRES_SECONDS = 60.0
CLIENT_SEND_WORKERS = 64
CONTROL_SEND_WORKERS = 32
ROLES = ('task', 'control', 'status')
# Modules the task paths import lazily (the handler module imports the rest
# at init). Importing them in the pre-warm moves their compile and import time
# off the first task; a module missing here is imported by the task as before.
# The union of what the h1 R6 (key exchange) and R3a (ordinary graph with time
# exchange) tasks imported beyond the handler module in the local replay.
TASK_MODULES = tuple('vivace.observation_exec.' + name for name in (
    'chunked_leaf', 'coalesce', 'empty_leaf', 'exchange_io', 'execution_path', 'fast', 'fold_merge',
    'graph_parts', 'graph_transport', 'input_forms', 'key_exchange_async', 'key_exchange_graph',
    'layout_events', 'native', 'native_dependencies', 'native_identity', 'native_join', 'native_objects',
    'native_predicate', 'native_range', 'object_packs', 'ordering_statistics', 'partial_columnar',
    'projected_events', 'read_bundle', 'ready_merge', 'root_continuation', 'runtime_options', 'scalar_kernels',
    'stream_partials', 'stream_windows', 'task_exec', 'task_inputs', 'time_exchange_transport',
    'timer_classes', 'transitions',
))


def _tier(graph, task_id):
    from .dispatch_pacing import _tier as tier
    return tier(graph, task_id)


def stage_waves(graph, stage):
    """Tasks of `stage` per tier in its first wave (a paced tier: the paced first-wave size)."""
    from .dispatch_pacing import _name, plan as paced
    counts = Counter(_tier(graph, _name(n)) for n in graph['stages'][stage])
    for tier, (_, wave) in paced(graph, stage).items():
        counts[int(tier)] = wave
    return {int(t): int(n) for t, n in sorted(counts.items())}


def capacities(graph, tiers, capacity=None):
    """Reservation per tier: the graph's pacing record, else the pin's capacity, else the runtime default."""
    from .dispatch_pacing import default_capacity
    recorded = (graph.get('dispatch_pacing') or {}).get('capacity') or {}
    given = {int(t): int(c) for t, c in (capacity or {}).items()}
    return {int(t): int(recorded.get(str(t), given.get(int(t), default_capacity(t)))) for t in tiers}


# The occupancy of a tier while pre-warms run, each term recorded per tier in the
# plan inputs (the receipt's prewarm.client.inputs and prewarm.control.inputs).
SLOT_RULE = ('count = max(0, min(need, free_slots)); free_slots = capacity - held - status_wait - first_wave'
             ' - client_prewarm_in_flight, the slots of the tier the job and earlier pre-warms hold while these run')


def _status_used(graph, status):
    """True when a task of the graph runs on the status_wait tier (then the control's tier; review F5)."""
    if status is None:
        return False
    from .dispatch_pacing import _name
    return any(_tier(graph, _name(n)) == int(status) for nodes in graph['stages'].values() for n in nodes)


def client_plan(graph, *, control_memory_mb, status_memory_mb=None, lead_seconds=DEFAULT_LEAD_SECONDS, capacity=None):
    """(pre-warm invocations per tier, inputs) for the client's sends before submit.

    need: the environments the job uses when it starts, one per first-wave task, one
    for the submit control (held) and one for the client's status_wait. free slots
    (SLOT_RULE): with a lead of SETTLE_SECONDS or more the pre-warms finish before
    submit, while the job holds nothing, so the whole reservation; with a shorter
    lead they run beside the control, the status_wait and the first wave, whose
    slots come first. inputs['tiers'] records every term per tier.
    """
    first = min(graph['stages'])
    wave = stage_waves(graph, first)
    control, status = int(control_memory_mb), (None if status_memory_mb is None else int(status_memory_mb))
    tiers = set(wave) | {control} | ({status} if status is not None else set())
    caps = capacities(graph, tiers, capacity)
    in_flight = float(lead_seconds) < SETTLE_SECONDS
    plan, rows = {}, {}
    for tier in sorted(tiers):
        held, status_wait, first_wave = int(tier == control), int(tier == status), int(wave.get(tier, 0))
        need = first_wave + held + status_wait
        running = (held, status_wait, first_wave) if in_flight else (0, 0, 0)
        free = caps[tier] - sum(running)
        count = max(0, min(need, free))
        rows[str(tier)] = dict(capacity=caps[tier], need=need, need_first_wave=first_wave, need_held=held,
                               need_status_wait=status_wait, held=running[0], status_wait=running[1],
                               first_wave=running[2], client_prewarm_in_flight=0, free_slots=free, count=count)
        if count:
            plan[tier] = count
    inputs = dict(first_stage=first, first_wave=wave, control_memory_mb=control, status_memory_mb=status,
                  status_tier_used_by_tasks=_status_used(graph, status), capacity=caps, lead_seconds=float(lead_seconds),
                  settle_seconds=SETTLE_SECONDS, in_flight=in_flight, rule=SLOT_RULE, tiers=rows)
    return plan, inputs


def next_stage_plan(graph, first_wave, *, capacity=None, client=None, client_in_flight=False,
                    control_memory_mb=None, status_memory_mb=None):
    """(pre-warm invocations per tier, inputs) for the control's sends after the first wave.

    `first_wave`: tasks per tier the control dispatched in the first wave. need: the
    second stage's first wave, the slot of the closer that dispatches it
    (dispatch_pacing.held_slots) and the client's status_wait, less the environments
    that exist by then: the first wave's and the control's, and the client's
    pre-warms (the first wave reuses them when they have finished; they add to them
    when they still run). free slots (SLOT_RULE): the reservation less the control's
    slot (held), the status_wait, the first wave and the client's pre-warms still
    running, so the first wave never waits for a slot. The status_wait slot counts on
    its tier also when that is the control's tier because tasks use every tier, a
    slot dispatch_pacing.held_slots leaves out (fixed-cost runtime review F5).
    inputs['tiers'] records every term per tier.
    """
    from .dispatch_pacing import CONTROL_MEMORY_MB, held_slots
    stages = sorted(graph['stages'])
    control = int(CONTROL_MEMORY_MB if control_memory_mb is None else control_memory_mb)
    status = None if status_memory_mb is None else int(status_memory_mb)
    if len(stages) < 2:
        return {}, dict(first_stage=stages[0] if stages else None, second_stage=None, rule=SLOT_RULE, tiers={})
    first, second = stages[0], stages[1]
    wave1 = {int(t): int(n) for t, n in dict(first_wave).items()}
    wave2 = stage_waves(graph, second)
    client = {int(t): int(n) for t, n in (client or {}).items()}
    caps = capacities(graph, set(wave2) | set(wave1), capacity)
    plan, rows = {}, {}
    for tier in sorted(wave2):
        held, status_wait, running = int(tier == control), int(tier == status), wave1.get(tier, 0)
        prewarmed = client.get(tier, 0)
        in_flight = prewarmed if client_in_flight else 0
        environments = running + held + prewarmed if client_in_flight else max(running + held, prewarmed)
        closer = held_slots(graph, second, tier)
        need = wave2[tier] + closer + status_wait - environments
        free = caps[tier] - held - status_wait - running - in_flight
        count = max(0, min(need, free))
        rows[str(tier)] = dict(capacity=caps[tier], need=need, need_second_wave=wave2[tier], need_closer=closer,
                               need_status_wait=status_wait, environments=environments, client_prewarm=prewarmed,
                               held=held, status_wait=status_wait, first_wave=running,
                               client_prewarm_in_flight=in_flight, free_slots=free, count=count)
        if count:
            plan[tier] = count
    inputs = dict(first_stage=first, second_stage=second, client_in_flight=bool(client_in_flight),
                  control_memory_mb=control, status_memory_mb=status,
                  status_tier_used_by_tasks=_status_used(graph, status), rule=SLOT_RULE, tiers=rows)
    return plan, inputs


def payload(request, *, tier, index, origin, role='task'):
    sent = time()
    body = dict(job_id=request.get('job_id'), origin=origin, role=role, tier=int(tier), index=int(index),
                sent_at_epoch_s=sent, expires_at_epoch_s=sent + float(request.get('expires_seconds', EXPIRES_SECONDS)))
    return json.dumps(dict(action=ACTION, prewarm=body), separators=(',', ':')).encode(), sent


def _summary(rows, plan, began, transport):
    accepted = [r for r in rows if r['status'] == 202]
    by_tier = {}
    for row in rows:
        entry = by_tier.setdefault(str(row['tier']), dict(planned=int(plan.get(row['tier'], 0)), sent=0, accepted=0,
                                                           request_ids=[], errors=[]))
        entry['sent'] += 1
        if row['status'] == 202:
            entry['accepted'] += 1
            if row.get('request_id'):
                entry['request_ids'].append(row['request_id'])
        else:
            entry['errors'].append(row.get('error') or f"http_{row['status']}")
    first = min(rows, key=lambda r: r['sent_monotonic_s'], default=None)
    last = max(accepted, key=lambda r: r['accepted_monotonic_s'], default=None)
    return dict(transport=transport, planned={str(t): int(n) for t, n in sorted(plan.items())},
                sent=len(rows), accepted=len(accepted), tiers=by_tier,
                first_sent_epoch_s=first and first['sent_epoch_s'], first_sent_monotonic_s=first and first['sent_monotonic_s'],
                last_sent_epoch_s=max((r['sent_epoch_s'] for r in rows), default=None),
                last_accepted_epoch_s=last and last['accepted_epoch_s'],
                last_accepted_monotonic_s=last and last['accepted_monotonic_s'],
                wall_seconds=perf_counter() - began)


def _signed_event(signed, function, qualifier, body):
    """dispatch.SignedInvoke's Event POST; returns (status, request ID)."""
    from urllib.parse import quote
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    url = f"{signed.endpoint}/2015-03-31/functions/{quote(function, safe='')}/invocations"
    if qualifier:
        url += '?Qualifier=' + quote(str(qualifier), safe='')
    request = AWSRequest(method='POST', url=url, data=body, headers={'X-Amz-Invocation-Type': 'Event'})
    SigV4Auth(signed.credentials.get_frozen_credentials(), 'lambda', signed.region).add_auth(request)
    response = signed.session.send(request.prepare())
    return int(response.status_code), response.headers.get('x-amzn-RequestId')


def _event(client, function, qualifier, body, signed=None):
    if signed is not None:
        try:
            status, request_id = _signed_event(signed, function, qualifier, body)
            if status == 202:
                return status, request_id, None
        except Exception:  # noqa: BLE001 - the botocore path below decides
            pass
    kwargs = dict(FunctionName=function, InvocationType='Event', Payload=body)
    if qualifier:
        kwargs['Qualifier'] = str(qualifier)
    response = client.invoke(**kwargs)
    return int(response.get('StatusCode', 0)), response.get('ResponseMetadata', {}).get('RequestId'), None


def send(plan, request, *, client, functions, versions, origin, roles=None, signed=None, workers):
    """Send the planned Event invokes in parallel; never raises for a failed invoke."""
    began = perf_counter()
    calls = [(tier, index) for tier, count in sorted(plan.items()) for index in range(int(count))]
    roles = roles or {}

    def one(call):
        tier, index = call
        monotonic = perf_counter()
        body, sent = payload(request, tier=tier, index=index, origin=origin, role=roles.get(tier, 'task'))
        row = dict(tier=tier, index=index, sent_epoch_s=sent, sent_monotonic_s=monotonic, accepted_epoch_s=None,
                   accepted_monotonic_s=None, request_id=None, status=0)
        try:
            status, request_id, _ = _event(client, functions[int(tier)], versions.get(int(tier)), body, signed)
            row.update(status=status, request_id=request_id)
            if status == 202:
                row.update(accepted_epoch_s=time(), accepted_monotonic_s=perf_counter())
        except Exception as error:  # noqa: BLE001 - a pre-warm is best effort
            row['error'] = type(error).__name__
        return row
    rows = []
    if calls:
        with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(calls)))) as pool:
            rows = list(pool.map(one, calls))
    record = _summary(rows, plan, began, 'signed_post' if signed is not None else 'botocore')
    record['invocations'] = [{k: r[k] for k in ('tier', 'index', 'sent_epoch_s', 'accepted_epoch_s', 'request_id', 'status')}
                             for r in rows]
    return record


def after_first_wave(graph, queue, request, *, dispatch_epoch_s=None):
    """The control's pre-warm of the second stage (after the submit's first dispatch); returns its record.

    The first wave per tier is the one submit dispatched: every first-stage task,
    or a paced tier's first wave (stage_waves).
    """
    began = perf_counter()
    request = dict(request or {})
    request.setdefault('job_id', graph.get('job_id'))
    invoke = getattr(queue, 'queue', queue)
    wave = stage_waves(graph, min(graph['stages']))
    plan, inputs = next_stage_plan(graph, wave, capacity=request.get('capacity'), client=request.get('client'),
                                   client_in_flight=bool(request.get('client_in_flight')),
                                   control_memory_mb=request.get('control_memory_mb'),
                                   status_memory_mb=request.get('status_memory_mb'))
    functions = getattr(invoke, 'functions_by_memory_mb', None)
    client = getattr(invoke, 'client', None)
    base = dict(rule='second_stage_environments_within_free_slots', inputs=inputs,
                first_dispatch_started_epoch_s=dispatch_epoch_s)
    if graph.get('dispatch', 'sqs') != 'invoke' or functions is None or client is None:
        return dict(base, transport='local_noop' if functions is None else 'skipped_sqs_dispatch',
                    planned={str(t): n for t, n in plan.items()}, sent=0, accepted=0, tiers={},
                    wall_seconds=perf_counter() - began)
    missing = sorted(t for t in plan if t not in functions)
    plan = {t: n for t, n in plan.items() if t in functions}
    versions = dict(getattr(invoke, 'versions_by_memory_mb', None) or {})
    qualifier = getattr(invoke, 'qualifier', None)
    versions = {t: versions.get(t, qualifier) for t in plan}
    record = send(plan, request, client=client, functions=functions, versions=versions, origin='control',
                  signed=getattr(invoke, 'signed', None), workers=CONTROL_SEND_WORKERS)
    return dict(base, **record, **({'tiers_without_function': missing} if missing else {}))


def prepare_process(role='task', s3_client=None):
    """Make this process ready for a task: Arrow importable and imported, task modules imported."""
    if role == 'status':
        return dict(arrow='not_needed')
    began = perf_counter()
    from .native_dependencies import ensure_arrow
    out = dict(arrow=ensure_arrow(s3_client))
    started = perf_counter()
    import pyarrow.compute  # noqa: F401
    import pyarrow.parquet  # noqa: F401
    out['arrow_modules_seconds'] = perf_counter() - started
    started = perf_counter()
    imported, failed = 0, []
    for name in TASK_MODULES:
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
            imported += 1
        except Exception as error:  # noqa: BLE001 - the task imports it again and fails there
            failed.append(dict(module=name, error=type(error).__name__))
    out.update(task_modules_imported=imported, task_modules_seconds=perf_counter() - started,
               **({'task_modules_failed': failed} if failed else {}), prepare_seconds=perf_counter() - began)
    return out


LIBRARY_READERS = 8             # files of load_libraries read at once
LIBRARY_READ_BYTES = 4 << 20


def load_libraries():
    """Read mapped library pages once so the first query can reuse them.

    The result records file count, bytes read and elapsed time."""
    from .runtime_common import note_prepared, prepared
    if prepared('libraries_loaded') is not None:
        return dict(libraries_loaded=prepared('libraries_loaded'), library_bytes=0)
    began, paths = perf_counter(), set()
    try:
        with open('/proc/self/maps') as maps:
            for line in maps:
                fields = line.split(None, 5)
                if len(fields) == 6 and fields[5].startswith('/') and not fields[5].startswith('/dev/'):
                    paths.add(fields[5].rstrip('\n'))
    except OSError:
        return {}

    def read(path):
        # Read each file sequentially, with different files read concurrently.
        total, buffer = 0, bytearray(LIBRARY_READ_BYTES)
        try:
            if not os.path.isfile(path):
                return None
            with open(path, 'rb', buffering=0) as stream:
                while True:
                    count = stream.readinto(buffer)
                    if not count:
                        return total
                    total += count
        except OSError:
            return total
    with ThreadPoolExecutor(max_workers=LIBRARY_READERS) as pool:
        sizes = [size for size in pool.map(read, sorted(paths)) if size is not None]
    note_prepared(libraries_loaded=len(sizes))
    return dict(libraries_loaded=len(sizes), library_bytes=sum(sizes), library_seconds=perf_counter() - began)


MEMORY_RESERVE_MIB = 256       # what a pre-warm leaves of the function's memory unwritten (the process itself)


def back_memory(mebibytes, limit_mib=None):
    """Touch the requested number of MiB and release the allocation.

    This is part of the explicit warmup, outside query execution."""
    import mmap
    from .runtime_common import note_prepared, prepared
    asked = int(mebibytes)
    if limit_mib:
        asked = min(asked, int(limit_mib) - MEMORY_RESERVE_MIB)
    done = prepared('backed_memory_mib') or 0
    if asked <= done:
        return dict(backed_memory_mib=done, backed_memory_new_mib=0)
    began = perf_counter()
    populate = getattr(mmap, 'MAP_POPULATE', 0)
    region = mmap.mmap(-1, asked * 1048576, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | populate)
    try:
        if not populate:
            for offset in range(0, asked * 1048576, mmap.PAGESIZE):
                region[offset] = 1
    finally:
        region.close()
    note_prepared(backed_memory_mib=asked)
    return dict(backed_memory_mib=asked, backed_memory_new_mib=asked - done, backed_memory_seconds=perf_counter() - began)


def handle(event, context, *, s3_client=None, clients_seconds=None):
    """The pre-warm invocation; prints one `observation_prewarm` line and returns its record."""
    began, now = perf_counter(), time()
    request = event.get('prewarm') if isinstance(event.get('prewarm'), dict) else {}

    def number(key):
        value = request.get(key)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    role = request.get('role') if request.get('role') in ROLES else 'task'
    sent, expires = number('sent_at_epoch_s'), number('expires_at_epoch_s')
    record = dict(job_id=str(request.get('job_id') or '')[:96], origin=str(request.get('origin') or '')[:16], role=role,
                  requested_memory_mb=request.get('tier'), index=request.get('index'),
                  memory_mb=int(os.environ.get('AWS_LAMBDA_FUNCTION_MEMORY_SIZE') or 0) or None,
                  lambda_request_id=getattr(context, 'aws_request_id', None), started_epoch_s=now,
                  delivery_lag_seconds=None if sent is None else now - sent, clients_seconds=clients_seconds)
    if expires is not None and now > expires:
        record['expired'] = True
    else:
        try:
            record.update(prepare_process(role, s3_client))
        except Exception as error:  # noqa: BLE001 - a pre-warm never fails its invocation
            record['error'] = type(error).__name__
            record['message'] = str(error)[:512]
    # The CPU identity of the environment this pre-warm prepared (runtime_common.cpu_identity).
    from .runtime_common import cpu_identity, work_done
    record.update(cpu_identity())
    # The invocations other than pre-warms this process has handled.
    record['work_done'] = work_done()
    allowed = request.get('allowed_cpu_parts')
    settles = isinstance(allowed, list) and bool(allowed)
    other_cpu = unused = False
    if settles:
        allowed = [str(part) for part in allowed][:8]
        record['allowed_cpu_parts'] = allowed
        # An environment whose CPU part cannot be read is treated as allowed: it cannot be told apart from one.
        other_cpu = isinstance(record.get('cpu_part'), str) and record['cpu_part'] not in allowed
        # An environment can be warm without having executed a query task.
        unused = bool(request.get('require_used')) and not record['work_done']
    if role == 'task' and not record.get('expired') and not (other_cpu or unused):
        # A preparation call can read library pages and touch memory before a task runs.
        try:
            if request.get('libraries'):
                record.update(load_libraries())
            if number('memory_mib'):
                record.update(back_memory(number('memory_mib'), record['memory_mb']))
        except Exception as error:  # noqa: BLE001 - a pre-warm never fails its invocation
            record['ready_error'] = type(error).__name__
            record['ready_message'] = str(error)[:512]
    if settles:
        from time import sleep
        if other_cpu or unused:
            park = min(MAX_PARK_SECONDS, max(0.0, number('park_seconds') or 0.0))
            record.update(parked=True, parked_seconds=park, handler_seconds=perf_counter() - began,
                          **({'parked_unused': True} if unused and not other_cpu else {}))
            # The line is printed before the park, so the log shows it while the environment is busy.
            print(json.dumps(dict(observation_prewarm=record, job_id=record['job_id'],
                                  lambda_request_id=record['lambda_request_id']), separators=(',', ':'), default=str),
                  flush=True)
            sleep(park)
            return record
        hold = min(MAX_HOLD_SECONDS, max(0.0, number('hold_seconds') or 0.0))
        if hold:
            sleep(hold)
            record['held_seconds'] = hold
    record['handler_seconds'] = perf_counter() - began
    print(json.dumps(dict(observation_prewarm=record, job_id=record['job_id'],
                          lambda_request_id=record['lambda_request_id']), separators=(',', ':'), default=str),
          flush=True)
    return record


def settle_cpu(client, functions, versions, plan, allowed, *, hold_seconds=1.0, park_seconds=60.0, extra=0.25,
               answer_seconds=6.0, max_rounds=4, job_id='cpu-settle', require_used=False, libraries=False,
               memory_mib=None, ready_seconds=20.0):
    """Send concurrent preparation requests by memory size. Optional readiness checks touch mapped
    libraries and memory before a timed run. The returned report records each round and whether
    enough environments were ready."""
    from concurrent.futures import as_completed, TimeoutError as Late
    from math import ceil
    began, started = perf_counter(), time()
    allowed = [str(part) for part in allowed]
    need = {int(tier): int(count) for tier, count in sorted(plan.items()) if int(count) > 0}
    memory = ({int(tier): int(amount) for tier, amount in memory_mib.items()} if isinstance(memory_mib, dict)
              else {tier: int(memory_mib) for tier in need} if memory_mib else {})
    ready = bool(libraries) or bool(memory)
    rounds, first_park = [], None

    def one(tier, index, number, steps):
        sent, began_call = time(), perf_counter()
        body = json.dumps(dict(action=ACTION, prewarm=dict(
            job_id=job_id, origin='cpu_settle', role='task', tier=tier, index=index, round=number, sent_at_epoch_s=sent,
            expires_at_epoch_s=sent + EXPIRES_SECONDS, allowed_cpu_parts=allowed, hold_seconds=float(hold_seconds),
            park_seconds=float(park_seconds), **({'require_used': True} if require_used else {}),
            **({'libraries': True} if steps and libraries else {}),
            **({'memory_mib': int(memory[tier])} if steps and memory.get(tier) else {}))), separators=(',', ':')).encode()
        kwargs = dict(FunctionName=functions[tier], InvocationType='RequestResponse', Payload=body)
        if versions.get(tier):
            kwargs['Qualifier'] = str(versions[tier])
        try:
            response = client.invoke(**kwargs)
            raw = response['Payload'].read()
            if response.get('FunctionError'):
                return 'failed', str(json.loads(raw or b'{}').get('errorType')), 0.0
            answer = json.loads(raw or b'{}')
            if answer.get('parked'):
                return 'late', 'park_returned', 0.0
            return 'allowed', str(answer.get('cpu_part')), perf_counter() - began_call
        except Exception as error:  # noqa: BLE001 - a settle round is best effort
            name = type(error).__name__
            return ('late' if 'ReadTimeout' in name else 'failed'), name, 0.0

    def one_round(number, steps):
        """One round: per tier the planned count and the surplus (a ready round: the planned count), sent at once."""
        nonlocal first_park
        round_began, round_epoch = perf_counter(), time()
        calls = [(tier, index) for tier, count in need.items()
                 for index in range(count if steps else count + max(1, ceil(count * float(extra))))]
        pool = ThreadPoolExecutor(max_workers=max(1, len(calls)))
        futures = {pool.submit(one, tier, index, number, steps): tier for tier, index in calls}
        tiers = {str(tier): dict(needed=count, sent=sum(1 for t, _ in calls if t == tier), allowed=0, unanswered=0,
                                 failed=0, cpu_parts={}, errors={}, answer_seconds_sum=0.0) for tier, count in need.items()}
        wait = float(hold_seconds) + float(answer_seconds) + (float(ready_seconds) if steps else 0.0)
        try:
            for future in as_completed(futures, timeout=wait):
                kind, detail, seconds = future.result()
                entry = tiers[str(futures[future])]
                if kind == 'allowed':
                    entry['allowed'] += 1
                    entry['answer_seconds_sum'] += seconds
                    entry['cpu_parts'][detail] = entry['cpu_parts'].get(detail, 0) + 1
                elif kind == 'failed':
                    entry['failed'] += 1
                    entry['errors'][detail] = entry['errors'].get(detail, 0) + 1
                if all(e['allowed'] >= e['needed'] for e in tiers.values()):
                    break
        except Late:
            pass
        # Whatever has not answered by now is parked (or a slow start, which the next round finds idle).
        pool.shutdown(wait=False)
        for entry in tiers.values():
            entry['unanswered'] = entry['sent'] - entry['allowed'] - entry['failed']
        short = {tier: e['needed'] - e['allowed'] for tier, e in tiers.items() if e['allowed'] < e['needed']}
        if first_park is None and any(e['unanswered'] for e in tiers.values()):
            first_park = round_epoch
        rounds.append(dict(round=number, short=short, tiers=tiers, wall_seconds=perf_counter() - round_began,
                           **({'ready': True} if steps else {})))
        return not short
    made = False
    while len(rounds) < int(max_rounds):
        if not one_round(len(rounds), False):
            continue
        # Every tier has its environments. Without the steps that is the settle; with them the ready round is.
        made = not ready or (len(rounds) < int(max_rounds) and one_round(len(rounds), True))
        if made or not ready:
            break
    return dict(rule='rounds_of_concurrent_synchronous_prewarms_until_each_tier_has_its_allowed_environments',
                allowed_cpu_parts=allowed, hold_seconds=float(hold_seconds), park_seconds=float(park_seconds),
                extra=float(extra), require_used=bool(require_used),
                memory_mib={str(tier): amount for tier, amount in memory.items()}, libraries=bool(libraries),
                planned={str(t): n for t, n in need.items()},
                ready_seconds=float(ready_seconds) if ready else None,
                rounds=rounds, settled=made,
                invocations=sum(e['sent'] for r in rounds for e in r['tiers'].values()), started_epoch_s=started,
                # The earliest possible park ends here (a pre-warm without an answer may be parked); a job
                # that is to see only allowed environments finishes before it.
                parked_until_epoch_s=None if first_park is None else first_park + float(park_seconds),
                wall_seconds=perf_counter() - began)


def failure_request(record):
    """The pre-warm request of a dead-letter record (a failed pre-warm), else None."""
    try:
        body = json.loads(record.get('body') or '{}')
    except (TypeError, ValueError):
        return None
    invocation = body.get('requestPayload') if isinstance(body, dict) else None
    if isinstance(invocation, dict) and invocation.get('action') == ACTION:
        request = invocation.get('prewarm')
        return request if isinstance(request, dict) else {}
    return None
