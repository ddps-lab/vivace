"""Schedule work in waves when a stage exceeds the available concurrency at a memory size. A worker
that finishes can use its slot for a pending task. Account for the invocation that dispatches each
wave when reserving slots."""
from collections import Counter
from time import time

from .algebra import NotAdmitted

# Default reserved concurrency by function memory size. A deployment can supply its own capacities.
RESERVED_PER_TIER = 64
RESERVED_BY_TIER = {5120: 129}
# Bound the first wave by the available dispatch capacity.
MAXIMUM_DISPATCH_WIDTH = 128
# The tier of the submit control (the client's runtime['functions'][control]);
# it holds a slot while it dispatches the first stage.
CONTROL_MEMORY_MB = 5120
MODES = ('on', 'off')
# The criterion recorded with every paced receipt.
RULE = 'reserved_concurrency_dispatcher_slot'
RULE_TEXT = ('a stage tier dispatches at once up to its reserved concurrency minus the slot its dispatcher holds '
             'on that tier; a closing task runs the first pending task of its tier in that slot, later pending '
             'tasks run in finishing tasks\' invocations')
# Graphs without a held-slot field use the full capacity for their first wave.
RULE_V86 = 'reserved_concurrency_first_wave'
# Run a claimed successor in place only while the invocation keeps this much
# time (and three times the last task's duration); otherwise invoke it.
MINIMUM_REMAINING_MS = 60_000


def default_capacity(tier):
    return RESERVED_BY_TIER.get(int(tier), RESERVED_PER_TIER)


def capacity_for(reserved_by_tier):
    """First-wave capacity per tier from recorded reservations: the reservation itself."""
    caps = {}
    for tier, reserved in dict(reserved_by_tier).items():
        if not str(tier).isdigit() or type(reserved) is not int or reserved < 1:
            raise NotAdmitted('RUNTIME_OPTIONS', 'Reservations map memory tiers to positive integers')
        caps[int(tier)] = reserved
    return caps


def _tier(graph, task_id):
    tiers = graph.get('node_memory_mb')
    return int(graph['memory_mb'] if tiers is None else tiers[task_id])


def _name(node):
    if not isinstance(node, dict) or not isinstance(node.get('node'), str):
        raise NotAdmitted('TASK_IDENTITY', 'Graph entry is not an encoded plan')
    return node['node']


def held_slots(graph, stage, tier):
    """1 when the invocation that dispatches `stage` holds a slot of `tier`, else 0.

    The submit control (CONTROL_MEMORY_MB) dispatches the first stage; the task
    that closes the previous stage dispatches a later one, on one of that
    stage's tiers.
    """
    stages = sorted(graph['stages'])
    index = stages.index(stage)
    if index == 0:
        return int(int(tier) == CONTROL_MEMORY_MB)
    previous = {_tier(graph, _name(n)) for n in graph['stages'][stages[index - 1]]}
    return int(int(tier) in previous)


# Status checks can occupy a slot until the final result is available.
STATUS_TIER_PREFERENCE = (1769, 1024, 512, 5120)


def status_tier(graph, tiers, control):
    """The tier whose function serves the client's status_wait for this graph."""
    used = {_tier(graph, _name(n)) for nodes in graph['stages'].values() for n in nodes}
    available = {int(t) for t in tiers}
    for tier in STATUS_TIER_PREFERENCE:
        if tier in available and tier not in used:
            return tier
    return int(control)


def configure(graph, mode='on', capacity=None):
    """Record a pacing plan only when some invoke stage tier exceeds its dispatchable slots."""
    if mode not in MODES:
        raise NotAdmitted('RUNTIME_OPTIONS', 'dispatch_pacing must be on or off')
    graph.pop('dispatch_pacing', None)
    if capacity is not None:
        if mode == 'off':
            raise NotAdmitted('RUNTIME_OPTIONS', 'Pacing capacity requires dispatch_pacing=on')
        if (not isinstance(capacity, dict) or not capacity or
                any(not str(t).isdigit() or type(c) is not int or c < 1 for t, c in capacity.items())):
            raise NotAdmitted('RUNTIME_OPTIONS', 'Pacing capacity maps memory tiers to positive task slots')
        capacity = {int(t): c for t, c in capacity.items()}
    # Queue transports are already capped by their event-source mappings.
    if mode == 'off' or graph.get('dispatch', 'sqs') != 'invoke':
        return graph
    used = sorted({_tier(graph, _name(n)) for nodes in graph['stages'].values() for n in nodes})
    if capacity is not None and set(used) - set(capacity):
        raise NotAdmitted('RUNTIME_OPTIONS', 'Pacing capacity must cover every graph tier')
    caps = {t: capacity[t] if capacity is not None else default_capacity(t) for t in used}
    stages, held = {}, {}
    for stage, nodes in sorted(graph['stages'].items()):
        counts = Counter(_tier(graph, _name(n)) for n in nodes)
        # A single-slot tier cannot reserve a separate dispatcher slot.
        slots = {t: held_slots(graph, stage, t) if caps[t] > 1 else 0 for t in counts}
        wide = {str(t): n for t, n in sorted(counts.items()) if n > caps[t] - slots[t]}
        if wide:
            stages[stage] = wide
            kept = {t: 1 for t in wide if slots[int(t)]}
            if kept:
                held[stage] = kept
    if stages:
        graph['dispatch_pacing'] = {'capacity': {str(t): caps[t] for t in used}, 'stages': stages, 'rule': RULE,
                                    **({'held': held} if held else {})}
    return graph


def rederive(graph):
    """The explicit options that reproduce a stored graph's pacing field."""
    pacing = graph.get('dispatch_pacing')
    return dict(dispatch_pacing='on' if pacing else 'off',
                dispatch_capacity=dict(pacing['capacity']) if pacing else None)


def plan(graph, stage):
    """Paced tiers of one stage: tier -> (task ids of that tier in graph order, first-wave size).

    The first wave is the tier's capacity less the dispatcher's held slot.
    """
    pacing = graph.get('dispatch_pacing')
    if not pacing or stage not in pacing.get('stages', {}):
        return {}
    result = {}
    for tier, total in pacing['stages'][stage].items():
        order = [_name(n) for n in graph['stages'][stage] if _tier(graph, _name(n)) == int(tier)]
        wave = pacing['capacity'][tier] - held(graph, stage, int(tier))
        if len(order) != total or total <= wave or wave < 1:
            raise NotAdmitted('DISPATCH_PACING', 'Pacing record differs from its stage')
        result[int(tier)] = (order, wave)
    return result


def held(graph, stage, tier):
    """Return the number of slots held by the dispatcher for a stage and memory size."""
    pacing = graph.get('dispatch_pacing') or {}
    if pacing.get('rule') != RULE:
        return 0
    return int((pacing.get('held') or {}).get(stage, {}).get(str(tier), 0))


def rule(graph):
    """Return the pacing rule recorded in the graph."""
    return (graph.get('dispatch_pacing') or {}).get('rule', RULE_V86)


def first_wave(graph, stage, pairs):
    """Split (message, tier) pairs into the first wave and the pacers to create."""
    paced = plan(graph, stage)
    if not paced:
        return list(pairs), []
    pending = {name for order, wave in paced.values() for name in order[wave:]}
    first = [(m, t) for m, t in pairs if m.task_id not in pending]
    rows = [dict(stage_id=stage, memory_mb=tier, total=len(order), wave=wave)
            for tier, (order, wave) in sorted(paced.items())]
    return first, rows


def create(graph, rows, jobs, *, dispatched_at=None):
    """Durable pending cursors; must exist before the first wave is dispatched."""
    at = int(1000 * (time() if dispatched_at is None else dispatched_at))
    for row in rows:
        jobs.create_dispatch_pacer(job_id=graph['job_id'], dispatched_at_epoch_ms=at, **row)
    return at


def submit_profile(rows):
    return {row['stage_id'] + '/' + str(row['memory_mb']): dict(
        tasks=row['total'], first_wave=row['wave'], pending=row['total'] - row['wave']) for row in rows}


def position(graph, message, context):
    """1 for a first-wave task, k for the k-th task of an in-place chain, else None."""
    if context is not None:
        return context.get('position')
    paced = plan(graph, message.stage_id).get(_tier(graph, message.task_id))
    return 1 if paced and message.task_id in paced[0][:paced[1]] else None


def guard_ms(report):
    return max(MINIMUM_REMAINING_MS, int(3000 * float(report.get('handler_seconds') or 0.)))


def summary(graph, commits):
    """Receipt fields per paced stage tier, from the graph and its task commits."""
    pacing = graph.get('dispatch_pacing')
    if not pacing:
        return None
    by_task = {c['task_id']: c for c in commits}
    rows = {}
    for stage in sorted(pacing['stages']):
        for tier, (order, wave) in sorted(plan(graph, stage).items()):
            continued = {}
            for name in order:
                commit = by_task.get(name) or {}
                context = (commit.get('metrics') or {}).get('dispatch_pacing')
                if context:
                    continued[name] = context
            positions = [c.get('position') for c in continued.values()]
            waits = sorted(c['slot_wait_seconds'] for c in continued.values()
                           if c.get('slot_wait_seconds') is not None)
            pending = order[wave:]
            known = all(p is not None for p in positions) and set(continued) == set(pending)
            rows[stage + '/' + str(tier)] = dict(
                tasks=len(order), capacity=pacing['capacity'][str(tier)], first_wave=wave,
                held=held(graph, stage, tier), pending_tasks=len(pending),
                continuation_dispatches=len(continued),
                invoked_successors=sum(1 for name in pending if name in by_task and name not in continued),
                resumed_continuations=sum(1 for c in continued.values() if c.get('resumed')),
                waves=(max([1, *positions]) if known else None),
                slot_wait_seconds=dict(count=len(waits), total=sum(waits),
                                       median=waits[len(waits) // 2] if waits else None,
                                       maximum=waits[-1] if waits else None))
    return dict(capacity=pacing['capacity'], rule=rule(graph), rule_text=RULE_TEXT, stages=rows)
