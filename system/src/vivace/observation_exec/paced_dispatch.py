"""Runtime side of paced dispatch: in-place successors, recovery and receipts.

The graph-side plan (capacity, paced stage tiers, first wave) is in
dispatch_pacing, which core modules may import. This adapter binds that plan
to the async job store, task messages and the invoke transport.
"""
from time import time

from .algebra import NotAdmitted
from .dispatch_pacing import guard_ms, held, plan, position


def _next_stage(graph, stage):
    stages = sorted(graph['stages'])
    index = stages.index(stage)
    return stages[index + 1] if index + 1 < len(stages) else None


def successor(graph, message, jobs, *, context=None):
    """After `message` committed (or was found committed): its in-place successor.

    Returns None when the stage tier is not paced, nothing is pending, or the
    job is already terminal. Otherwise returns the successor message and its
    pacing context; the caller runs it in the same invocation.
    """
    from .async_backend import task_memory_mb, task_message
    tier = task_memory_mb(graph, message.task_id)
    paced = plan(graph, message.stage_id).get(tier)
    if not paced:
        return None
    order, wave = paced
    claim = jobs.claim_paced_task(job_id=graph['job_id'], stage_id=message.stage_id, memory_mb=tier,
                                  finisher=message.task_id, pending=len(order) - wave)
    if claim is None:
        return None
    claims = claim['claims']
    previous, current = message.task_id, order[wave + claims.index(message.task_id)]
    step = position(graph, message, context)
    if claim['resumed']:
        # A retried delivery: follow the claims to the first uncommitted task.
        seen = {previous}
        while jobs.has_task_commit(job_id=graph['job_id'], stage_id=message.stage_id, task_id=current):
            if current in seen:
                raise NotAdmitted('DISPATCH_PACING', 'Claim chain repeats a task')
            seen.add(current)
            if current not in claims:
                # The committed tail never claimed: continue on its behalf.
                tail = task_message(graph, message.stage_id, current, message.graph_ref)
                return successor(graph, tail, jobs, context=dict(position=None))
            previous, current = current, order[wave + claims.index(current)]
        step = None
    job = jobs.get_job(job_id=graph['job_id'])
    if job.get('status') in ('complete', 'failed'):
        return None
    claimed_at = time()
    dispatched = claim.get('dispatched_at_epoch_ms')
    following = task_message(graph, message.stage_id, current, message.graph_ref)
    return dict(message=following, memory_mb=tier, graph=graph, context=dict(
        execution='in_place', continuation_from=previous, claim_index=order.index(current),
        position=None if step is None else step + 1, resumed=bool(claim['resumed']),
        claimed_at_epoch_s=claimed_at,
        slot_wait_seconds=None if dispatched is None else max(0., claimed_at - dispatched / 1000)))


def closer_successor(graph, stage, closer, tier, graph_ref, jobs, *, resumed_only=False):
    """The pending task of `stage` that the task which dispatched it runs in its own slot.

    The task `closer` closed the previous stage and dispatched `stage`'s first
    wave while holding a slot of `tier`. Where the pacing plan records that
    held slot (dispatch_pacing `held`), the first wave left one slot for it:
    the closer claims the next pending task of its tier at once (claim
    position order, like a finishing task) and runs it in place. A retried
    delivery of the closer follows its earlier claim to the first uncommitted
    task; `resumed_only` skips a fresh claim (a redelivery must not claim for a
    stage it did not dispatch). Returns a successor dict as `successor` does.
    """
    from .async_backend import task_message
    if stage is None or tier is None or not held(graph, stage, tier):
        return None
    paced = plan(graph, stage).get(int(tier))
    if not paced:
        return None
    order, wave = paced
    if resumed_only:
        pacer = jobs.get_dispatch_pacer(job_id=graph['job_id'], stage_id=stage, memory_mb=int(tier)) or {}
        if closer not in pacer.get('claims', ()):
            return None
    claim = jobs.claim_paced_task(job_id=graph['job_id'], stage_id=stage, memory_mb=int(tier),
                                  finisher=closer, pending=len(order) - wave)
    if claim is None:
        return None
    claims = claim['claims']
    previous, current = closer, order[wave + claims.index(closer)]
    if claim['resumed']:
        seen = {previous}
        while jobs.has_task_commit(job_id=graph['job_id'], stage_id=stage, task_id=current):
            if current in seen:
                raise NotAdmitted('DISPATCH_PACING', 'Claim chain repeats a task')
            seen.add(current)
            if current not in claims:
                tail = task_message(graph, stage, current, graph_ref)
                return successor(graph, tail, jobs, context=dict(position=None))
            previous, current = current, order[wave + claims.index(current)]
        job = jobs.get_job(job_id=graph['job_id'])
        if job.get('status') in ('complete', 'failed'):
            return None
    claimed_at = time()
    dispatched = claim.get('dispatched_at_epoch_ms')
    return dict(message=task_message(graph, stage, current, graph_ref), memory_mb=int(tier), graph=graph, context=dict(
        execution='in_place', continuation_from=previous, claim_index=order.index(current),
        position=None if claim['resumed'] else 1, resumed=bool(claim['resumed']), dispatcher_slot=True,
        claimed_at_epoch_s=claimed_at,
        slot_wait_seconds=None if dispatched is None else max(0., claimed_at - dispatched / 1000)))


def closer_resume(graph, message, jobs):
    """A redelivered, already committed closer resumes the task it claimed for the next stage."""
    from .async_backend import task_memory_mb
    following = _next_stage(graph, message.stage_id)
    return closer_successor(graph, following, message.task_id, task_memory_mb(graph, message.task_id),
                            message.graph_ref, jobs, resumed_only=True)


def run_successors(report, following, step, queue, *, document=None, remaining_ms=None, log=print):
    """Execute claimed successors in this invocation; invoke one if time runs short."""
    import gc
    import json
    from time import perf_counter
    chain = []
    last = report
    while following is not None:
        if remaining_ms is not None and remaining_ms() < guard_ms(last):
            dispatch(following, queue, document)
            chain.append(dict(task_id=following['message'].task_id, execution='invoked_successor'))
            break
        collected_at = perf_counter()
        gc.collect()
        gc_seconds = perf_counter() - collected_at
        last = step(following['message'], pacing=following['context'])
        following = last.pop('paced_next', None)
        chain.append(dict(task_id=last['task_id'], execution='in_place',
                          handler_seconds=last.get('handler_seconds'), gc_seconds=gc_seconds))
        if log is not None:
            log(json.dumps({'observation_paced_task': {k: v for k, v in last.items() if k != 'object_operations'}},
                           separators=(',', ':'), default=str))
    report['paced_successors'] = chain
    return report


def dispatch(following, queue, document):
    """Send a claimed successor as its own invocation (time-short or orphan recovery)."""
    from .async_backend import _enqueue, task_queue_for
    _enqueue(task_queue_for(following['graph'], queue), [(following['message'], following['memory_mb'])], document)


def failed_chain(graph, message, failure, jobs):
    """Attribute a final failure of a committed delivery to its in-place chain.

    Returns (settlement, None) when the invocation was running an uncommitted
    successor, else (None, tail) with the chain's committed last task, which
    the root checks and the orphan recovery then use. A closer's chain starts
    at its claim on the next stage (closer_successor).
    """
    from .async_backend import task_memory_mb, task_message
    tier = task_memory_mb(graph, message.task_id)
    stage = message.stage_id
    paced = plan(graph, stage).get(tier)
    if not paced:
        following = _next_stage(graph, stage)
        if following is None or not held(graph, following, tier):
            return None, message
        stage, paced = following, plan(graph, following).get(tier)
        if not paced:
            return None, message
    order, wave = paced
    pacer = jobs.get_dispatch_pacer(job_id=graph['job_id'], stage_id=stage, memory_mb=tier) or {}
    claims = list(pacer.get('claims', ()))
    current, seen = message.task_id, set()
    tail = message
    while current in claims and current not in seen:
        seen.add(current)
        following = order[wave + claims.index(current)]
        if not jobs.has_task_commit(job_id=graph['job_id'], stage_id=stage, task_id=following):
            settled = _fail_continuation(graph, stage, following, current, tier, message, failure, jobs)
            return settled, None
        current = following
        tail = task_message(graph, stage, current, message.graph_ref)
    return None, tail


def _fail_continuation(graph, stage, task, previous, tier, message, failure, jobs):
    from datetime import datetime, timezone
    from vivace.lambda_exec.dag_async import AsyncTaskCommit
    from .async_backend import counter_stripes_for
    error = {**failure, 'code': 'PACED_CONTINUATION_FAILED', 'original_task_id': message.task_id,
             'continuation_from': previous, 'requested_memory_mb': tier}
    committed = jobs.commit_task_once(AsyncTaskCommit(
        graph['job_id'], stage, task, message.attempt, 'failed', {}, '',
        {'failure_notification': True, 'execution_path_grade': 'paced_continuation_failure',
         'continuation_from': previous, 'lambda_request_id': failure.get('request_id')},
        datetime.now(timezone.utc).isoformat(), error=error,
        counter_stripes=counter_stripes_for(graph, stage)))
    return {'job_id': graph['job_id'], 'task_id': task,
            'outcome': 'paced_continuation_failed' if committed else 'already_settled', 'failure': error}


def recover_orphan(graph, tail, jobs, queue, document):
    """A chain that stopped after a commit leaves its claim undone: dispatch it."""
    if queue is None:
        return None
    following = successor(graph, tail, jobs, context=dict(position=None))
    if following is None:
        return None
    # The task that stopped had committed, but it had not told the barrier of a striped stage yet: without its
    # stripe the last task would not find the stage closed.
    from .async_backend import record_stripe
    record_stripe(graph, tail.stage_id, jobs, tail.task_id)
    dispatch(following, queue, document)
    return following['message'].task_id
