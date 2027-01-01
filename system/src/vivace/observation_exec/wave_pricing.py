"""Estimate the waves needed to dispatch a stage using the capacity at each memory size. Account for
slots held by the dispatcher and the cost of continuing work within an invocation."""
from collections import defaultdict
from heapq import heapify, heappop, heappush
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path

PACING_GAP_S = 0.18716049194335938
THROTTLE_RETRY_S = 24.6
THROTTLE_RETRY_UPPER_S = 26.5
RESERVED_PER_TIER = 64
CONTROL_MEMORY_MB = 5120
CONTROL_RESERVED_SLOTS = 1
PACING_MODES = ('on', 'off')
PINNED_FIELDS = ('stage_waves', 'stage_overflow_tasks', 'stage_throttled_tasks', 'max_stage_waves',
                 'dispatch_pacing', 'wave_gap_seconds', 'throttle_retry_seconds', 'stage_held_overflow_tasks',
                 'dispatch_held_slots')
SCENARIOS = {'median': THROTTLE_RETRY_S, 'upper': THROTTLE_RETRY_UPPER_S}


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError('Finite nonnegative ' + name + ' required')
    return value


def _build_number(label):
    digits = ''.join(ch for ch in str(label).split('.')[0] if ch.isdigit())
    return int(digits) if digits else None


def load_runtime_profile(path, *, versions=None):
    """Read the deployment's reservations, pacing settings and decoding options."""
    path = Path(path)
    raw = path.read_bytes()
    doc = json.loads(raw)
    reserved = {}
    if isinstance(doc.get('tiers'), dict):
        for tier, row in doc['tiers'].items():
            reserved[int(tier)] = row.get('reserved_concurrency', doc.get('reserved_concurrency'))
    elif isinstance(doc.get('functions'), dict):
        for tier, row in doc['functions'].items():
            reserved[int(tier)] = row['reserved'] if isinstance(row, dict) else None
    if not reserved or any(type(v) is not int or v < 1 for v in reserved.values()):
        raise ValueError('Positive recorded per-tier reserved concurrency required')
    recorded = doc.get('versions')
    if recorded is None and isinstance(doc.get('tiers'), dict):
        recorded = {t: row.get('version') for t, row in doc['tiers'].items()}
    if versions is not None:
        mine = {str(k): str(v) for k, v in (recorded or {}).items()}
        if mine != {str(k): str(v) for k, v in versions.items()}:
            raise ValueError('Runtime pin belongs to another runtime version')
    build = _build_number(doc.get('build')) if doc.get('build') is not None else None
    pacing = doc.get('dispatch_pacing')
    if isinstance(pacing, bool):
        pacing = 'on' if pacing else 'off'
    if isinstance(pacing, dict):
        pacing = pacing.get('mode')
    if pacing is None:
        pacing = 'on' if build is not None and build >= 86 else 'off'
        pacing_basis = 'build label' if build is not None else 'no pacing rule supplied'
    else:
        pacing_basis = 'explicit dispatch_pacing field'
    if pacing not in PACING_MODES:
        raise ValueError('dispatch_pacing must be on or off')
    decode = doc.get('observer_decode_default')
    if decode is None:
        decode = 'bounded_scan' if build is not None and build >= 86 else 'legacy'
    if decode not in ('legacy', 'bounded_scan'):
        raise ValueError('Unknown observer decode default')
    # Exchange graphs built for this runtime take their validation modes from
    # explicit pin fields; an absent field follows the runtime build, because
    # a control rejects option fields its build does not rebuild.
    validation = doc.get('graph_validation_default')
    if validation is None:
        validation = 'identity' if build is not None and build >= 87 else 'rederive'
    if validation not in ('rederive', 'identity'):
        raise ValueError('Unknown graph validation default')
    payload_validation = doc.get('payload_validation_default')
    if payload_validation is None:
        payload_validation = 'identity' if build is not None and build >= 88 else 'rederive'
    if payload_validation not in ('rederive', 'identity'):
        raise ValueError('Unknown payload validation default')
    control_validation = doc.get('control_validation_default')
    if control_validation is None:
        control_validation = 'binding' if build is not None and build >= 88 else 'rederive'
    if control_validation not in ('rederive', 'binding'):
        raise ValueError('Unknown control validation default')
    # Use the transport selected for the submitted graph and its task documents.
    transport = doc.get('graph_transport_default')
    if transport is None:
        transport = 'graph_parts_v1' if build is not None and build >= 89 else 'source_dictionary_v1'
    if transport not in ('plain_json', 'source_dictionary_v1', 'graph_parts_v1'):
        raise ValueError('Unknown graph transport default')
    inline = doc.get('submit_inline_max_bytes')
    if inline is None:
        inline = 4_000_000 if transport == 'graph_parts_v1' else 128 * 1024
    if type(inline) is not int or not 0 < inline <= 4_000_000:
        raise ValueError('Submit inline limit must be in (0, 4000000]')
    caps = {int(r['tier']): r['maximum_concurrency'] for r in doc.get('mappings', ())
            if r.get('kind') == 'worker' and r.get('maximum_concurrency') is not None}
    held_pricing = doc.get('dispatcher_slot_pricing', False)
    if type(held_pricing) is not bool:
        raise ValueError('dispatcher_slot_pricing must be a Boolean')
    pacing_capacity = doc.get('dispatch_pacing_capacity')
    if pacing_capacity is not None:
        if not isinstance(pacing_capacity, dict):
            raise ValueError('Recorded pacing capacity must be a per-tier mapping')
        pacing_capacity = {int(t): v for t, v in pacing_capacity.items()}
        if not set(pacing_capacity) <= set(reserved):
            raise ValueError('Recorded pacing capacity needs a tier reservation')
        task_slots(reserved, control_reserved_slots=0, dispatch_pacing_capacity=pacing_capacity)
    return dict(reserved_by_tier=reserved,
                sqs_by_tier={t: min(n, caps.get(t, n)) for t, n in reserved.items()},
                dispatch_pacing=pacing, pacing_basis=pacing_basis, observer_decode=decode,
                graph_validation=validation, payload_validation=payload_validation,
                control_validation=control_validation, graph_transport=transport, submit_inline_max_bytes=inline,
                control_memory_mb=CONTROL_MEMORY_MB, control_reserved_slots=CONTROL_RESERVED_SLOTS,
                dispatcher_slot_pricing=held_pricing,
                versions=recorded, build=doc.get('build'), source=str(path), sha256=sha256(raw).hexdigest(),
                basis='recorded runtime pin; explicit pacing capacity, otherwise one control slot on the control tier',
                aws_calls=0,
                **(dict(dispatch_pacing_capacity=pacing_capacity) if pacing_capacity is not None else {}))


def task_slots(reserved_by_tier, *, control_memory_mb=CONTROL_MEMORY_MB, control_reserved_slots=CONTROL_RESERVED_SLOTS,
               dispatch_pacing_capacity=None):
    """Use recorded pacing slots; missing tiers retain the control-slot fallback."""
    recorded = {int(t): v for t, v in dict(dispatch_pacing_capacity or ()).items()}
    slots = {}
    for tier, value in dict(reserved_by_tier).items():
        if type(value) is not int or value < 1:
            raise ValueError('Positive reserved concurrency required')
        if int(tier) in recorded:
            capacity = recorded[int(tier)]
            if type(capacity) is not int or not 1 <= capacity <= value:
                raise ValueError('Positive integer pacing capacity within the tier reservation required')
            slots[int(tier)] = capacity
        else:
            slots[int(tier)] = value - (control_reserved_slots if int(tier) == int(control_memory_mb) else 0)
        if slots[int(tier)] < 1:
            raise ValueError('Control reservation leaves no task slot')
    return slots


def with_runtime_profile(model, profile, *, scenario='median', dispatcher_slot=None):
    """Attach a pin to a CostModel; latency and memory then price that runtime.

    `dispatcher_slot` (default: the profile's `dispatcher_slot_pricing`, else
    off) prices the dispatcher's held slot (dispatch_held_slots).
    """
    from dataclasses import replace
    if scenario not in SCENARIOS:
        raise ValueError('Throttle scenario must be median or upper')
    if dispatcher_slot is None:
        dispatcher_slot = profile.get('dispatcher_slot_pricing', False)
    if type(dispatcher_slot) is not bool:
        raise ValueError('Boolean dispatcher slot option required')
    control = min(model.control_memory_tiers_mb or (profile.get('control_memory_mb', CONTROL_MEMORY_MB),))
    return replace(model, dispatch_pacing=profile['dispatch_pacing'],
                   dispatch_reserved=tuple(sorted((int(t), int(v)) for t, v in profile['reserved_by_tier'].items())),
                   dispatch_pacing_capacity=(tuple(sorted((int(t), v) for t, v in profile['dispatch_pacing_capacity'].items()))
                       if profile.get('dispatch_pacing_capacity') is not None else None),
                   dispatch_control_slots=int(profile.get('control_reserved_slots', CONTROL_RESERVED_SLOTS)),
                   dispatch_control_memory_mb=int(control),
                   throttle_retry_seconds=SCENARIOS[scenario],
                   observer_decode=profile.get('observer_decode'),
                   dispatch_held_slots=dispatcher_slot)


def model_capacities(model, tiers):
    """Recorded reservations and task slots for the tiers a schedule uses."""
    reserved = dict(model.dispatch_reserved or ())
    missing = set(tiers) - set(reserved)
    if missing:
        raise ValueError('Runtime pin has no reservation for tier(s) ' + ','.join(map(str, sorted(missing))))
    control = model.dispatch_control_memory_mb or min(model.control_memory_tiers_mb or (CONTROL_MEMORY_MB,))
    slots = task_slots({t: reserved[t] for t in tiers}, control_memory_mb=control,
                       control_reserved_slots=model.dispatch_control_slots,
                       dispatch_pacing_capacity=model.dispatch_pacing_capacity if model.dispatch_pacing == 'on' else None)
    return slots, {t: reserved[t] for t in tiers}


def dispatcher_slots(groups, nodes, *, control_memory_mb=CONTROL_MEMORY_MB):
    """Per stage, {tier: 1} for each of its tiers on which its dispatcher holds a slot.

    The runtime rule (dispatch_pacing.held_slots): the submit control on
    `control_memory_mb` dispatches the first stage; a task of the previous
    stage, on one of that stage's tiers, dispatches a later one.
    """
    held = []
    for index, group in enumerate(groups):
        tiers = {int(nodes[n]['memory_mb']) for n in group}
        dispatcher = ({int(control_memory_mb)} if index == 0 else
                      {int(nodes[n]['memory_mb']) for n in groups[index - 1]})
        held.append({t: 1 for t in sorted(tiers & dispatcher)})
    return held


def wave_schedule(groups, nodes, slots, reserved, *, pacing, gap_s=PACING_GAP_S, retry_s=THROTTLE_RETRY_S,
                  releases=None, duration='predicted_seconds', held=None):
    """Indivisible per-tier tasks, longest first, with the pin's later-wave rule.

    With pacing the runtime holds every task beyond the tier's `slots`; such a
    task starts `gap_s` after the slot it reuses frees and ignores dispatcher
    releases (a worker claims it). Without pacing all tasks are invoked: the
    reservation's slots start them (the control slot cycles between
    status_wait calls), and a task beyond the reservation starts when a slot
    frees but no earlier than `retry_s` after the stage start. Task slots
    persist across stages; returns (end, per-stage elapsed, per-stage tier rows).

    `held` (dispatcher_slots, opt-in) gives per stage the slots its dispatcher
    holds on a paced tier: the first wave is `slots - held`. A later stage's
    dispatcher is a closing task that runs the next task in its own slot, so
    that slot is free at the stage start (the task starts one gap later); the
    submit control returns instead, so for the first stage the next task waits
    for a first-wave slot to free (a finishing task claims it).
    """
    if not isinstance(pacing, bool):
        raise ValueError('Boolean pacing flag required')
    _nonnegative(gap_s, 'pacing gap'); _nonnegative(retry_s, 'throttle retry delay')
    if held is not None and len(held) != len(groups):
        raise ValueError('One dispatcher-slot record per stage required')
    now = 0.; queues = {}; elapsed = []; rows = []
    for index, group in enumerate(groups):
        by_tier = defaultdict(list)
        for name in group:
            by_tier[nodes[name]['memory_mb']].append(name)
        ends = []; detail = {}
        for tier in sorted(by_tier):
            names = by_tier[tier]
            if slots[tier] < 1 or reserved[tier] < slots[tier]:
                raise ValueError('Positive slots within the reservation required')
            cap = slots[tier] if pacing else reserved[tier]
            if tier not in queues:
                queues[tier] = [(0., i) for i in range(cap)]
                heapify(queues[tier])
            # Account for the dispatcher slot except on tiers with only one slot.
            kept = min(int((held[index] if held is not None else {}).get(int(tier), 0)), cap - 1) if pacing else 0
            dispatcher = [heappop(queues[tier]) for _ in range(kept)]
            first = cap - kept
            paced = throttled = 0
            for k, name in enumerate(sorted(names, key=lambda n: (-nodes[n][duration], n))):
                if k == first and dispatcher and index:
                    # A closing task: its slot frees as the stage starts.
                    for _, slot in dispatcher:
                        heappush(queues[tier], (now, slot))
                    dispatcher = []
                release = releases[index].get(name, 0.) if releases is not None else 0.
                free, slot = heappop(queues[tier])
                if k < first:
                    began = max(now + release, free)
                elif pacing:
                    began = max(now, free) + gap_s; paced += 1
                else:
                    began = max(now + release, free, now + retry_s); throttled += 1
                end = began + nodes[name][duration]
                heappush(queues[tier], (end, slot)); ends.append(end)
            for _, slot in dispatcher:
                # The submit control (or a closer with no task left) returns at the stage start.
                heappush(queues[tier], (now, slot))
            row = dict(tasks=len(names), slots=slots[tier], reserved=reserved[tier],
                       waves=ceil(len(names) / cap), overflow=max(0, len(names) - slots[tier]),
                       paced=paced, throttled_beyond_reservation=throttled)
            if held is not None:
                row.update(held=kept, first_wave=min(len(names), first),
                           held_overflow=max(0, len(names) - first),
                           waves=1 if len(names) <= first else 1 + ceil((len(names) - first) / cap))
            detail[str(tier)] = row
        end = max(ends)
        elapsed.append(end - now); rows.append(detail); now = end
    return now, elapsed, rows


def stage_wave_counts(groups, nodes, model, *, dispatch='invoke'):
    """Indivisible waves per stage: paced tiers use task slots, unpaced the reservation.

    With dispatch_held_slots a paced tier's first wave is its slots less the
    dispatcher's held slot, and every task beyond it adds waves of `slots`.
    """
    if model.dispatch_pacing is None or dispatch != 'invoke':
        return [ceil(len(group) / model.concurrency) for group in groups]
    tiers = {nodes[n].get('memory_mb', 5120) for g in groups for n in g}
    slots, reserved = model_capacities(model, tiers)
    paced = model.dispatch_pacing == 'on'
    cap = slots if paced else reserved
    held = None
    if paced and getattr(model, 'dispatch_held_slots', False):
        tiers_of = {n: {'memory_mb': nodes[n].get('memory_mb', 5120)} for g in groups for n in g}
        held = dispatcher_slots(groups, tiers_of, control_memory_mb=model.dispatch_control_memory_mb or CONTROL_MEMORY_MB)
    counts = []
    for index, group in enumerate(groups):
        by_tier = defaultdict(int)
        for name in group:
            by_tier[nodes[name].get('memory_mb', 5120)] += 1
        waves = []
        for t, n in by_tier.items():
            first = cap[t] - (min(held[index].get(int(t), 0), cap[t] - 1) if held is not None else 0)
            waves.append(1 if n <= first else 1 + ceil((n - first) / cap[t]))
        counts.append(max(waves))
    return counts


def overflow_summary(rows):
    """Estimate fields shared by selection and reports."""
    overflow = sum(r['overflow'] for stage in rows for r in stage.values())
    beyond = sum(r['throttled_beyond_reservation'] for stage in rows for r in stage.values())
    out = dict(stage_waves=rows, stage_overflow_tasks=overflow, stage_throttled_tasks=beyond,
               max_stage_waves=max((r['waves'] for stage in rows for r in stage.values()), default=0))
    if any('held_overflow' in r for stage in rows for r in stage.values()):
        out.update(dispatch_held_slots=True,
                   stage_held_overflow_tasks=sum(r.get('held_overflow', 0) for stage in rows for r in stage.values()))
    return out


def model_term_wave(capacity, dispatch):
    """Wave rules for model_terms_schedule from a runtime record, or None (legacy)."""
    if not capacity or capacity.get('dispatch_pacing') is None or dispatch != 'invoke':
        return None
    if capacity['dispatch_pacing'] not in PACING_MODES:
        raise ValueError('dispatch_pacing must be on or off')
    retry = capacity.get('throttle_retry_s', THROTTLE_RETRY_S)
    gap = capacity.get('wave_gap_s', PACING_GAP_S)
    recorded = capacity.get('dispatch_pacing_capacity') if capacity['dispatch_pacing'] == 'on' else None
    if recorded is not None:
        task_slots(capacity['reserved_by_tier'], control_reserved_slots=0, dispatch_pacing_capacity=recorded)
    return dict(pacing=capacity['dispatch_pacing'] == 'on', gap_s=_nonnegative(gap, 'pacing gap'),
                retry_s=_nonnegative(retry, 'throttle retry delay'),
                reserved={int(k): v for k, v in capacity['reserved_by_tier'].items()},
                **(dict(pacing_capacity={int(k): v for k, v in recorded.items()}) if recorded is not None else {}))
