"""Estimate latency and cost for a plan with a fixed worker allocation.

The default profile supplies the task time model in `planner_v5.time_form`.
For each memory size, tasks run in waves determined by the available slots.
A stage adds dispatch and start-time spread to the longest sequence of waves
across memory sizes. A final task that runs in the preceding stage's closing
invocation incurs only its work at that invocation's memory size.

`predict` sums stage times and accounts for the requests and billed compute
time. The factor on the slowest task affects stage latency only. The client
adds result delivery time when comparing plans. `Accounting` holds the
request counts and transport settings used to estimate cost.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from math import ceil, isfinite
from pathlib import Path

from vivace.observation_exec.model_physical import PHYSICAL

SPREAD_OFFSET = 16
SPREAD_THRESHOLD = 32
READER_PARALLELISM = 16
EXCHANGE_PARALLELISM = 32
REQUEST_WAVE_SECONDS = PHYSICAL.t_req
CONTINUATION_GAP_SECONDS = 0.18716049194335938  # wave_pricing.PACING_GAP_S
MULTIPART_THRESHOLD_BYTES = 16 * 1024**2
MULTIPART_PART_BYTES = 8 * 1024**2
CONTROL_MEMORY_MB = 5120
STATUS_TIER_PREFERENCE = (1769, 1024, 512, 5120)  # dispatch_pacing.STATUS_TIER_PREFERENCE
DEPLOYED_TIERS = (512, 1024, 1769, 5120)
REQUEST_RATES = dict(s3_get=4e-7, s3_put=5e-6, dynamodb_rru=1.25e-7, dynamodb_wru=6.25e-7)
GB_SECOND_USD = 0.0000133334
INVOCATION_USD = 0.0000002
DEFAULT_SLOTS = {512: 64, 1024: 64, 1769: 64, 5120: 129}
DEFAULT_TIER_SLOTS = 64
# Defaults for direct calls. The default profile specifies the available sizes and slots.
PLANNER_TIERS_MB = (512, 1024, 1769, 5120, 10240)
DEFAULT_MEMORY_LIMIT_BYTES = 5120 * 1024**2
# The paper uses the 'cost' objective with tolerances from evaluation.scope.GOALS.
BOUNDED_OBJECTIVE = 'latency_within_cost_factor'
OBJECTIVES = ('latency', 'cost', BOUNDED_OBJECTIVE)
DEFAULT_LATENCY_BOUND_FACTOR = 1.5
DEFAULT_COST_BOUND_FACTOR = 1.5
ARM_OBJECTIVES = {
    'planner_latency': dict(objective='latency'),
    'planner_cost': dict(objective='cost', latency_bound_factor=DEFAULT_LATENCY_BOUND_FACTOR),
    'planner_bounded': dict(objective=BOUNDED_OBJECTIVE, cost_bound_factor=DEFAULT_COST_BOUND_FACTOR),
}
# Reserve half the invocation timeout for variation in task duration.
TASK_TIMEOUT_S = 900
TASK_TIMEOUT_MARGIN = 0.5
TASK_DURATION_REASON = 'task_duration_exceeds_timeout'
FUSIONS = (None, 'always', 'same_tier', 'continuation')
ROLES = ('producer', 'key', 'time', 'leaf', 'reducer', 'root')


@dataclass(frozen=True)
class V5Constants:
    """Explicit coefficients for the linear model. The default profile supplies a TimeForm."""

    f: float
    d0: float
    d1: float
    s1: float
    c_row: float
    c_byte: float
    alpha: float
    control_job_s: float

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError('Finite nonnegative v5 constant required: ' + name)

    def dispatch(self, width):
        return self.d0 + self.d1 * width if width > 0 else 0.

    def spread(self, width):
        return self.s1 * (width - SPREAD_OFFSET) if width > SPREAD_THRESHOLD else 0.

    def scale(self, memory_mb):
        return (5120 / memory_mb) ** self.alpha


@dataclass(frozen=True)
class Accounting:
    """Request-billing format values measured from receipts (not latency constants).

    wru_task: DynamoDB write units of one task commit with one output reference
    (commit record, stage counter or ledger entry); wru_per_ref: units per
    additional committed reference; rru_task: read units per task including the
    client's result reads; inline_output_bytes: outputs up to this size travel
    inside the commit (no PUT); single_put_packs: producer packs are one PUT
    (otherwise multipart above 16 MiB with 8 MiB parts); control_puts / gets:
    submit and result objects per job.
    """
    wru_task: float = 12.0
    wru_per_ref: float = 0.9
    rru_task: float = 9.0
    inline_output_bytes: int = 0
    single_put_packs: bool = False
    control_puts: int = 3
    control_gets: int = 2

    def __post_init__(self):
        for name in ('wru_task', 'wru_per_ref', 'rru_task'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError('Finite nonnegative accounting value required: ' + name)


# ---------------------------------------------------------------- quantities

def task_record(name, *, role, stage, memory_mb, rows, source_bytes=0, source_gets=0, exchange_gets=0,
                output_refs=1, output_objects=1, output_bytes=0, fused=False, fusion=None, basis=None):
    """One task's v5 inputs. Rows and bytes are counts; requests are integers.

    `fusion` says when a single-task last stage runs inside the invocation that
    closed the previous stage: 'same_tier' (an ordinary graph's fused root: the
    closer has the root's tier), 'continuation' (root_continuation: the closer's
    tier is at least the root's), 'always' (a measured in-place root; `fused=True`).
    """
    fusion = 'always' if fused and fusion is None else fusion
    if fusion not in FUSIONS:
        raise ValueError(f'{name}: unknown fusion {fusion}')
    for label, value in (('rows', rows), ('source_bytes', source_bytes)):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f'{name}: finite nonnegative {label} required')
    if role not in ROLES:
        raise ValueError(f'{name}: unknown role {role}')
    source_waves = ceil(source_gets / READER_PARALLELISM) if source_gets else 0
    exchange_waves = ceil(exchange_gets / EXCHANGE_PARALLELISM) if exchange_gets else 0
    return dict(node=name, role=role, stage=int(stage), memory_mb=int(memory_mb), rows=float(rows),
                source_bytes=float(source_bytes), source_gets=int(source_gets), exchange_gets=int(exchange_gets),
                request_waves=source_waves + exchange_waves, output_refs=int(output_refs),
                output_objects=int(output_objects), output_bytes=float(output_bytes), fusion=fusion,
                basis=basis or {})


def plan_work(plan_id, tasks, stages, *, status_tier=None, control_memory_mb=CONTROL_MEMORY_MB, basis=None):
    names = {t['node'] for t in tasks}
    flat = [n for stage in stages for n in stage]
    if sorted(flat) != sorted(names) or len(flat) != len(set(flat)):
        raise ValueError('Every task belongs to exactly one stage')
    used = {t['memory_mb'] for t in tasks}
    if status_tier is None:
        status_tier = status_tier_for(used, control=control_memory_mb)
    return dict(plan_id=plan_id, tasks={t['node']: t for t in tasks}, stages=[list(s) for s in stages],
                status_tier=int(status_tier), control_memory_mb=int(control_memory_mb), basis=basis or {})


# ---------------------------------------------------------------- price

def slots_from_profile(profile):
    """Task slots per deployed tier from a runtime pin (wave_pricing.load_runtime_profile)."""
    if profile is None:
        return dict(DEFAULT_SLOTS)
    capacity = profile.get('dispatch_pacing_capacity') or profile.get('reserved_by_tier') or {}
    slots = dict(DEFAULT_SLOTS)
    slots.update({int(t): int(v) for t, v in capacity.items()})
    return slots


def _slot(slots, tier):
    return int(slots.get(int(tier), DEFAULT_TIER_SLOTS))


def status_tier_for(used, *, available=DEPLOYED_TIERS, control=CONTROL_MEMORY_MB):
    """dispatch_pacing.status_tier on tier sets: the first preferred deployed tier no task uses, else the control's."""
    for tier in STATUS_TIER_PREFERENCE:
        if tier in set(int(t) for t in available) and tier not in used:
            return tier
    return int(control)


def dispatch_capacity(used, slots, *, status_tier=None, control=CONTROL_MEMORY_MB):
    """The pacing capacity a v5 graph is built with (runtime dispatch_capacity).

    The pin's slots per deployed tier, one less on the status_wait tier when the
    graph has tasks on it (every deployed tier used: status_wait shares the
    control's tier). The runtime's held-slot rule then leaves room for the
    dispatcher, and this capacity for status_wait.
    """
    used = {int(t) for t in used}
    status = status_tier_for(used, available=slots, control=control) if status_tier is None else int(status_tier)
    capacity = {int(t): _slot(slots, t) for t in set(slots) | used}
    if status in used and capacity[status] > 1:
        capacity[status] -= 1
    return capacity


def first_wave(count, capacity, *, held, in_place):
    """(tasks invoked in the first wave, tasks started with it, waves) of one stage tier.

    `held` is the dispatcher's slot on this tier (runtime held_slots: the submit
    control's tier for the first stage, every tier of the previous stage later);
    `in_place` is 1 when the closer runs this tier's first pending task in its
    own slot. Pending tasks run in finishing tasks' invocations, `capacity` per wave.
    """
    held = held if capacity > 1 else 0
    invoked = min(count, capacity - held)
    started = min(count, invoked + (in_place if count > invoked else 0))
    extra = count - started
    return invoked, started, 1 + (ceil(extra / capacity) if extra else 0)


def task_seconds(task, constants, *, memory_mb=None, fused=False, fetched_inputs=None):
    """Seconds of one task.  `fetched_inputs` (time form only): the inputs it reads from the object
    store; None counts every exchange input (the caller did not look at the previous stage)."""
    memory = task['memory_mb'] if memory_mb is None else memory_mb
    if getattr(constants, 'form', None) is not None:
        return constants.task_seconds(
            memory_mb=memory, read_rounds=task.get('read_rounds', 0),
            source_bytes=task['source_bytes'] * task.get('read_share', 1.),
            written_bytes=task['output_bytes'] if task['role'] == 'producer' else 0.,
            row_units=task.get('row_units', task['rows']), event_rows=task.get('event_rows', 0.),
            fetched_inputs=task['exchange_gets'] if fetched_inputs is None else fetched_inputs, fused=fused)
    work = (constants.c_row * task['rows'] + constants.c_byte * task['source_bytes']) * constants.scale(memory)
    io = REQUEST_WAVE_SECONDS * task['request_waves']
    return (0. if fused else constants.f) + work + io + task.get('output_transfer_seconds', 0.)


def _fused(task, closer_tier):
    fusion = task.get('fusion')
    if fusion == 'always':
        return True
    if fusion == 'same_tier':
        return closer_tier == task['memory_mb']
    if fusion == 'continuation':
        return closer_tier >= task['memory_mb']
    return False


def predict(work, constants, *, accounting=None, slots=None, prices=None):
    """Latency and cost of one physical plan (see the module docstring)."""
    accounting = accounting or Accounting()
    slots = slots if slots is not None else slots_from_profile(None)
    prices = {**dict(gb_second=GB_SECOND_USD, invocation=INVOCATION_USD), **REQUEST_RATES, **(prices or {})}
    tasks = work['tasks']
    used = {t['memory_mb'] for t in tasks.values()}
    capacity = dispatch_capacity(used, slots, status_tier=work['status_tier'], control=work['control_memory_mb'])
    # Inputs a task fetches from the object store: none when every output of the previous stage
    # travels inside its commit (the inline rule of request_units).
    fetched = {}
    for index, names in enumerate(work['stages']):
        inline = bool(index) and all(_inline_output(tasks[p], accounting) for p in work['stages'][index - 1])
        for name in names:
            fetched[name] = 0 if inline else tasks[name]['exchange_gets']
    tau = {name: task_seconds(t, constants, fetched_inputs=fetched[name]) for name, t in tasks.items()}
    stage_terms, fused_names = [], set()
    previous, closer_tier = {work['control_memory_mb']}, work['control_memory_mb']
    job, gb_seconds, closer_gb_seconds = 0., 0., 0.
    for index, names in enumerate(work['stages']):
        if index and len(names) == 1 and _fused(tasks[names[0]], closer_tier):
            # The closer runs the single last task in its own invocation and memory.
            name = names[0]
            seconds = tau[name] = task_seconds(tasks[name], constants, memory_mb=closer_tier, fused=True,
                                               fetched_inputs=fetched[name])
            fused_names.add(name)
            stage_terms.append(dict(stage=index, tasks=1, first_wave=0, waves=1, dispatch_seconds=0.,
                                    spread_seconds=0., task_max_seconds=seconds, seconds=seconds, fused=True))
            job += seconds
            gb_seconds += seconds * closer_tier / 1024
            previous = {closer_tier}
            continue
        by_tier = defaultdict(list)
        for name in names:
            by_tier[tasks[name]['memory_mb']].append(name)
        first, envelopes, waves, tiers = 0, [], [], {}
        for tier, group in by_tier.items():
            held = int(tier in previous)
            in_place = int(bool(index) and held and tier == closer_tier)
            invoked, started, count = first_wave(len(group), capacity[tier], held=held, in_place=in_place)
            # a time form of the stage `refit_v4`: the slowest task of a stage over the forecast of a task (1 otherwise)
            longest = max(tau[n] for n in group) * getattr(constants, 'slowest', 1.)
            envelopes.append(count * longest + (count - 1) * CONTINUATION_GAP_SECONDS)
            first += invoked
            waves.append(count)
            tiers[str(tier)] = dict(tasks=len(group), capacity=capacity[tier], held=held, in_place=in_place,
                                    invoked=invoked, started=started, waves=count)
        dispatch, spread = constants.dispatch(first), constants.spread(first)
        seconds = dispatch + spread + max(envelopes)
        if index:
            # The closing task of the previous stage dispatches this stage.
            closer_gb_seconds += dispatch * closer_tier / 1024
        stage_terms.append(dict(stage=index, tasks=len(names), first_wave=first, waves=max(waves),
                                dispatch_seconds=dispatch, spread_seconds=spread,
                                task_max_seconds=max(envelopes), seconds=seconds, fused=False, tiers=tiers))
        job += seconds
        gb_seconds += sum(tau[n] * tasks[n]['memory_mb'] / 1024 for n in names)
        slowest = max(names, key=lambda n: tau[n])
        previous, closer_tier = set(by_tier), tasks[slowest]['memory_mb']
    # A final barrier may publish a result-part manifest in its closing Lambda.
    # Client reads/union are deliberately outside this physical work record.
    completion = work.get('terminal_completion_seconds', 0.)
    if not isfinite(completion) or completion < 0:
        raise ValueError('Finite nonnegative terminal completion time required')
    if completion:
        stage_terms[-1]['terminal_completion_seconds'] = completion
        stage_terms[-1]['seconds'] += completion
        job += completion
        gb_seconds += completion * closer_tier / 1024
    latency = constants.control_job_s + job
    # Time form: the client end of the latency (submit, status, the result the client reads).
    answer, objects = 0., None
    if getattr(constants, 'form', None) is not None:
        objects = result_objects(work, accounting)
        answer = constants.answer_seconds(objects)
        latency += answer
    # Longest predicted invocation: a task, plus in the
    # invocation that closes its stage (the slowest task, as above) the
    # dispatch of the next stage or the fused successor it runs in place.
    # Paced successors start in place only with time to spare
    # (dispatch_pacing.MINIMUM_REMAINING_MS), so each of them is one task.
    after, longest, longest_task = completion, 0., None
    for index in range(len(stage_terms) - 1, -1, -1):
        names = work['stages'][index]
        if stage_terms[index]['fused']:
            after = tau[names[0]] + after
            continue
        slowest = max(names, key=lambda n: tau[n])
        if tau[slowest] + after > longest or longest_task is None:
            longest, longest_task = tau[slowest] + after, slowest
        after = stage_terms[index]['dispatch_seconds']
    control_gb_seconds = (constants.control_job_s * work['control_memory_mb'] + job * work['status_tier']) / 1024
    calls = len(tasks) - len(fused_names) + 2
    lambda_usd = (gb_seconds + closer_gb_seconds + control_gb_seconds) * prices['gb_second'] + calls * prices['invocation']
    units = request_units(work, accounting, reader=getattr(constants, 'reader', None))
    floor = sum(units[k] * prices[k] for k in units)
    return dict(predicted_seconds=latency, predicted_job_seconds=job, predicted_answer_offset_seconds=answer,
                result_objects=objects, predicted_total_usd=lambda_usd + floor,
                predicted_lambda_usd=lambda_usd, predicted_request_usd=floor, request_units=units,
                task_gb_seconds=gb_seconds, closer_dispatch_gb_seconds=closer_gb_seconds,
                control_gb_seconds=control_gb_seconds, stage_terms=stage_terms, task_seconds=tau,
                stage_waves=[s['waves'] for s in stage_terms],
                max_stage_waves=max((s['waves'] for s in stage_terms), default=0),
                one_wave=all(s['waves'] == 1 for s in stage_terms), task_count=calls - 2,
                fused_tasks=sorted(fused_names), dispatch_capacity={str(t): c for t, c in sorted(capacity.items())},
                status_tier=work['status_tier'], max_task_seconds=max(tau.values(), default=0.),
                max_invocation_seconds=longest, max_invocation_task=longest_task)


def _inline_output(task, accounting):
    """Whether a task's output travels inside its commit. Unknown sizes keep their PUT."""
    return bool(accounting.inline_output_bytes and not task.get('force_output_put') and task['role'] != 'producer'
                and 0 < task['output_bytes'] <= accounting.inline_output_bytes)


def result_objects(work, accounting):
    """Result objects the client reads from the object store (time form: the answer's client end).

    The parts of a ready union (terminal_delivery.price records them), one object for the result
    of a single last task whose output exceeds the inline size, none for a result that arrives
    with the job status (an inline result, or an output of unknown size).
    """
    if work.get('terminal_result_objects') is not None:
        return int(work['terminal_result_objects'])
    last = work['stages'][-1]
    if len(last) != 1:
        return 0
    return 1 if work['tasks'][last[0]]['output_bytes'] > accounting.inline_output_bytes else 0


def request_units(work, accounting, *, reader=None):
    """Billed request units.  `reader` names the request-count rule of source reads: None keeps the
    pinned rule (`source_gets`); the executor's reader path uses `runtime_source_gets` where a task has it."""
    gets = accounting.control_gets
    puts = accounting.control_puts
    wru = rru = 0.
    for task in work['tasks'].values():
        # the executor's reader path, and of it the share of the read its reader keeps (cpu_terms.read_share)
        gets += (ceil(task.get('runtime_source_gets', task['source_gets']) * task.get('read_share', 1.)) if reader
                 else task['source_gets']) + task['exchange_gets']
        if task.get('output_object_bytes') is not None:
            puts += sum(2 + ceil(size / MULTIPART_PART_BYTES) if size > MULTIPART_THRESHOLD_BYTES else 1
                        for size in task['output_object_bytes'])
        elif task['role'] == 'producer' and not accounting.single_put_packs and task['output_bytes'] > MULTIPART_THRESHOLD_BYTES:
            puts += 2 + ceil(task['output_bytes'] / MULTIPART_PART_BYTES)
        elif _inline_output(task, accounting):
            pass  # Carried inside the commit.
        else:
            puts += task['output_objects']
        wru += accounting.wru_task + accounting.wru_per_ref * max(0, task['output_refs'] - 1)
        rru += accounting.rru_task
    terminal = work.get('terminal_request_units', {})
    gets += terminal.get('s3_get', 0)
    puts += terminal.get('s3_put', 0)
    return dict(s3_get=gets, s3_put=puts, dynamodb_wru=wru, dynamodb_rru=rru)


# ---------------------------------------------------------------- selection

def dominance_filter(rows, *, seconds='predicted_seconds', usd='predicted_total_usd'):
    """Keep the (latency, cost) Pareto set; equal vectors all survive."""
    ordered = sorted(range(len(rows)), key=lambda i: (rows[i][seconds], rows[i][usd]))
    kept, best_usd, best_seconds = set(), float('inf'), float('inf')
    for i in ordered:
        s, u = rows[i][seconds], rows[i][usd]
        # Every earlier row has s' <= s. A row is dominated by a cheaper earlier
        # row, or by an equally cheap one that is strictly faster.
        if u < best_usd or (u == best_usd and s <= best_seconds):
            kept.add(i)
        if u < best_usd:
            best_usd, best_seconds = u, s
    return kept


def choose(rows, objective, *, latency_bound_factor=None, cost_bound_factor=None, key='plan_id'):
    """Select on admitted priced rows (OBJECTIVES).

    `rows` are dicts with predicted_seconds, predicted_total_usd and a stable
    `key`. Returns (index, report). 'latency' and 'cost' choose on the Pareto
    set: minimum latency, or minimum cost within the latency bound, taken
    relative to the minimum admitted latency; ties break on the other metric,
    then on the row's `tie` tuple (select_v5: the stored estimate's seconds and
    cost, which still see plan differences the v5 terms do not, such as an
    observation-compressed state), then on the key.

    'latency_within_cost_factor' takes C*, the minimum cost of all rows, and
    chooses the minimum latency among rows with cost <= cost_bound_factor * C*
    (default DEFAULT_COST_BOUND_FACTOR); ties break on fewer tasks (the row's
    task_count), lower cost, the `tie` tuple, then the key. Its choice lies on
    the Pareto set unless an exact latency tie is broken by task count.
    """
    if objective not in OBJECTIVES:
        raise ValueError('v5 selects for latency, cost or latency_within_cost_factor')
    if not rows:
        return None, dict(feasible=0)
    frontier = dominance_filter(rows)
    fastest = min(r['predicted_seconds'] for r in rows)
    if objective == BOUNDED_OBJECTIVE:
        factor = DEFAULT_COST_BOUND_FACTOR if cost_bound_factor is None else cost_bound_factor
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not isfinite(factor) or factor < 1:
            raise ValueError('The cost bound factor must be finite and at least one')
        cheapest = min(r['predicted_total_usd'] for r in rows)
        cap = cheapest * factor
        pool = [i for i in range(len(rows)) if rows[i]['predicted_total_usd'] <= cap]
        index = min(pool, key=lambda i: (rows[i]['predicted_seconds'], rows[i].get('task_count', float('inf')),
                                         rows[i]['predicted_total_usd'], tuple(rows[i].get('tie', ())),
                                         str(rows[i].get(key))))
        return index, dict(feasible=len(rows), frontier=len(frontier), within_bound=len(pool), latency_cap=None,
                           cost_cap=cap, cost_bound_factor=factor, minimum_seconds=fastest, minimum_usd=cheapest,
                           rule='admitted -> cost <= factor x minimum admitted cost -> minimum latency; '
                                'ties: fewer tasks, lower cost')
    cap = fastest * latency_bound_factor if (objective == 'cost' and latency_bound_factor) else None
    pool = [i for i in frontier if cap is None or rows[i]['predicted_seconds'] <= cap]
    if objective == 'latency':
        index = min(pool, key=lambda i: (rows[i]['predicted_seconds'], rows[i]['predicted_total_usd'],
                                         tuple(rows[i].get('tie', ())), str(rows[i].get(key))))
    else:
        index = min(pool, key=lambda i: (rows[i]['predicted_total_usd'], rows[i]['predicted_seconds'],
                                         tuple(reversed(rows[i].get('tie', ()))), str(rows[i].get(key))))
    return index, dict(feasible=len(rows), frontier=len(frontier), within_bound=len(pool), latency_cap=cap,
                       minimum_seconds=fastest, minimum_usd=min(r['predicted_total_usd'] for r in rows),
                       rule='admitted -> (latency, cost) Pareto set -> objective; cost keeps the latency bound')


# ---------------------------------------------------------------- receipts

def _num(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) else 0.


def receipt_task_quantities(task, role, *, right_bytes=0.):
    """Measured (rows, source bytes, source GETs, exchange GETs) of one receipt task.

    Definitions match the planner side: rows decoded or received plus rows
    emitted; compressed source bytes; one request per source GET.
    """
    rows = 0.
    if role == 'producer':
        rows = _num(task.get('native_rows')) + _num(task.get('key_exchange_output_rows'))
    elif role == 'key':
        rows = (_num(task.get('key_exchange_input_rows')) + _num(task.get('key_exchange_right_rows'))
                + _num(task.get('time_exchange_rows')))
    elif role in ('time', 'reducer'):
        rows = _num(task.get('native_partial_input_rows')) + _num(task.get('rows'))
    elif role == 'leaf':
        rows = _num(task.get('native_rows')) + _num(task.get('rows'))
    elif role == 'root':
        rows = (_num(task.get('native_partial_input_rows')) or _num(task.get('native_fold_merged_rows'))) + _num(task.get('rows'))
    # A native join materializes its (key, time)-overlapping pairs; the kernel
    # trace records them. The planner side counts the same pairs from the
    # unconditional join-key statistics (or the ledger's join guard).
    rows += join_rows(task)
    source_bytes = _num(task.get('native_source_bytes')) + right_bytes
    source_gets = int(_num(task.get('native_source_gets')))
    exchange_gets = int(_num(task.get('key_exchange_objects_read')))
    return rows, source_bytes, source_gets, exchange_gets


def join_rows(task):
    trace = task.get('native_kernel_trace') or {}
    join = trace.get('native_join') if isinstance(trace, dict) else None
    return _num(join.get('rows')) if isinstance(join, dict) else 0.


def receipt_roles(graph):
    """Role per node for exchange graphs (recorded) and general graphs (tree level)."""
    if graph.get('roles'):
        return dict(graph['roles'])
    stages = sorted(graph['stages'])
    root = graph.get('root')
    roles = {}
    for index, stage in enumerate(stages):
        for node in graph['stages'][stage]:
            name = node['node'] if isinstance(node, dict) else node
            roles[name] = 'leaf' if index == 0 else ('root' if name == root else 'reducer')
    return roles


# ---------------------------------------------------------------- candidates

PIECE_BYTES = 4 * 1024**2
# Estimate the encoded message size when deciding whether it fits in a commit.
MESSAGE_BYTES = 1024
MESSAGE_ROW_BYTES = 24
BLOCK_READ_LIMIT_BYTES = 128 * 1024**2


_PROFILE_CACHE = {}


def _profile_key(source, columns):
    """Identify the source object, key or row-group restriction and projected columns of a read."""
    key_range = source.get('key_range') or {}
    identity = (source.get('sha256'), source.get('s3_uri') or source.get('local_path'), source.get('bytes'),
                source.get('etag'), source.get('footer_sha256'))
    return (identity, json.dumps([key_range.get('lo'), key_range.get('hi')]),
            json.dumps(source.get('row_group_range'), sort_keys=True), tuple(columns or ()))


def _request_profile(source, columns, read_bytes):
    """(requests, waves) of every object opened by a certified source read.

    Carry objects and the primary object each have their own footer/profile.
    Their wave sum is a conservative envelope when runtime opens overlap.
    Spans above 128 MB use the synchronous block reader (one wave per call),
    smaller reads prefetch 4 MiB pieces with 16 workers (storage_pricing).
    Without local footer metadata the byte rule remains uncached. For a
    bundle, divide its estimated projected bytes by immutable object size;
    each object still pays its own footer request.
    """
    if source and source.get('carry_sources'):
        inherited = {k: v for k, v in source.items() if k != 'carry_sources'}
        objects = [{**inherited, **obj} for obj in source['carry_sources']] + [inherited]
        size = sum(max(0, obj.get('bytes', 0)) for obj in objects)
        profiles = [_request_profile({k: v for k, v in obj.items() if k != 'carry_sources'}, columns,
                       read_bytes * max(0, obj.get('bytes', 0)) / size if size else read_bytes / len(objects))
                    for obj in objects]
        return (sum(p[0] for p in profiles), sum(p[1] for p in profiles),
                'source_object_bundle:' + ','.join(sorted({p[2] for p in profiles})))
    if source:
        key = _profile_key(source, columns)
        if key not in _PROFILE_CACHE:
            _PROFILE_CACHE[key] = _footer_request_profile(source, columns)
        if _PROFILE_CACHE[key] is not None:
            return _PROFILE_CACHE[key]
    return _byte_rule_profile(read_bytes)


def _footer_request_profile(source, columns):
    """The footer request geometry of one read, or None when the footer metadata is absent."""
    try:
        from vivace.observation_exec.storage_pricing import range_request_profile
        profile = range_request_profile(source, columns=columns or None, prefetch=True)
        return int(profile['requests']), int(profile['waves']), 'footer_request_profile'
    except Exception:  # noqa: BLE001 - metadata absent; the caller applies the byte rule
        return None


# The executor's reader path of a source read (stream_windows.whole_eligible, scan_whole).  The batch
# reader (a read that feeds a partial accumulation, or a read of a query of selects and projects
# only) copies the needed bytes first when the kept row groups are one contiguous run, the bytes
# fit a quarter of the function's temporary storage (at least 256 MiB) and the read either feeds
# an enforced partial accumulation or keeps at most 16 M rows: gap-merged spans in pieces of 8 MiB.
EPHEMERAL_STORAGE_BYTES = 4096 * 1024**2     # ephemeral_storage_mb of the research stacks (IaC)
WHOLE_COPY_MAX_BYTES = max(256 * 1024**2, EPHEMERAL_STORAGE_BYTES // 4)
WHOLE_COPY_MAX_ROWS = 16_000_000
WHOLE_COPY_PIECE_BYTES = 8 * 1024**2
WHOLE_COPY_GAP_BYTES = 512 * 1024
_RUNTIME_GETS_CACHE = {}


def batch_reader(n):
    """(the batch reader serves the read, it feeds an enforced partial accumulation) of a source-reading invocation.

    source_memory.footprint records both: the load mode is 'consumer_batches' for a streamed
    read (a window stream, or a partial read in enforced batches) and the batch contract
    names the partial; a partial read as one frame (whole_single_batch) is streamed too.
    """
    item = next((i for i in (n.get('internal_invocations') or [n]) if i.get('source_load_mode') is not None), None)
    if item is None:
        return False, False
    contract = item.get('source_batch_contract') or {}
    partial = contract.get('partial_position') is not None
    return item['source_load_mode'] == 'consumer_batches' or partial, bool(partial and contract.get('batch_enforced'))


def _whole_copy_gets(source, columns, partial):
    """Requests of the whole-object copy of one read, or None when the executor does not copy it."""
    try:
        from vivace.observation_exec import storage_pricing as sp
        from vivace.observation_exec.native_range import coalesced_spans
        profile = sp.range_request_profile(source, columns=columns or None, prefetch=True)
        if sp.has_read_descriptor(source):
            _, descriptor = sp._load_read_descriptor(source)
            obj, groups = descriptor['object'], descriptor['row_groups']
        else:
            obj, groups = source, source['key_range']['footer']['row_groups']
        path = Path(source.get('local_path') or obj.get('local_path') or '')
        stat = path.stat()
        _, ranges = sp._footer_request_ranges(str(path.resolve()), stat.st_size, stat.st_mtime_ns, obj.get('footer_sha256'))
    except Exception:  # noqa: BLE001 - no footer geometry: the pinned count stays
        return None
    selected = list(profile['row_groups'])
    if not selected:      # several runs of kept row groups are copied too (stream_windows.whole_eligible)
        return None
    spans = coalesced_spans([ranges[i][name] for i in selected for name in profile['columns']],
                            gap_bytes=WHOLE_COPY_GAP_BYTES, limit=2**63 - 1)
    volume = sum(b - a for a, b in spans)
    if not volume or volume > WHOLE_COPY_MAX_BYTES:
        return None
    if not partial:
        rows = {g['index']: g['rows'] for g in groups}
        if sum(rows[i] for i in selected) > WHOLE_COPY_MAX_ROWS:
            return None
    footer = sp.block_cache_request_profile([], obj['bytes'], tail_bytes=source.get('footer_tail_bytes'))['requests']
    return footer + sum(ceil((b - a) / WHOLE_COPY_PIECE_BYTES) for a, b in spans)


def _runtime_gets(source, columns, read_bytes, streaming, partial):
    """Requests of a certified source read under the executor's reader path.

    The count of _request_profile (the pinned rule) unless the batch reader copies the object;
    carry objects and the primary object are judged one by one, as in _request_profile.
    """
    if source and source.get('carry_sources'):
        inherited = {k: v for k, v in source.items() if k != 'carry_sources'}
        objects = [{**inherited, **obj} for obj in source['carry_sources']] + [inherited]
        size = sum(max(0, obj.get('bytes', 0)) for obj in objects)
        return sum(_runtime_gets({k: v for k, v in obj.items() if k != 'carry_sources'}, columns,
                                 read_bytes * max(0, obj.get('bytes', 0)) / size if size else read_bytes / len(objects),
                                 streaming, partial) for obj in objects)
    pinned = _request_profile(source, columns, read_bytes)[0]
    if not source or not streaming:
        return pinned
    key = (_profile_key(source, columns), partial)
    if key not in _RUNTIME_GETS_CACHE:
        _RUNTIME_GETS_CACHE[key] = _whole_copy_gets(source, columns, partial)
    found = _RUNTIME_GETS_CACHE[key]
    return pinned if found is None else found


def _byte_rule_profile(read_bytes):
    if read_bytes > BLOCK_READ_LIMIT_BYTES:
        calls = ceil(read_bytes / (2 * 1024**2))
        return calls + 1, calls + 1, 'block_reader_byte_rule'
    pieces = ceil(read_bytes / PIECE_BYTES) if read_bytes else 0
    return pieces + 1, 1 + ceil(pieces / READER_PARALLELISM), 'prefetch_byte_rule'


def _exchange_join(candidate):
    raw = (candidate.execution or {}).get('key_exchange') or {}
    options = raw.get('exchange_options') or {}
    if options.get('join'):
        return options['join']
    return 'chunked_sort_merge' if 'chunked_sort_merge' in str(candidate.ownership) else 'hash'


def kernel_input_rows(node):
    """Rows a leaf's kernel processes: the rows left after the key range and the
    window/tile clip (the receipt's native_rows). Decoding the dropped rows is
    priced through the source bytes."""
    for field in ('native_kernel_input_rows', 'source_input_rows', 'operator_input_rows'):
        value = node.get(field)
        if isinstance(value, (int, float)) and value > 0:
            return value
    return max(node.get('source_loaded_rows', 0) or 0, 0)


def read_rounds(n, source_bytes):
    """Request rounds of a task's source read that each wait for a first chunk (time form).

    A read has two, its footer and its body.  A read bundle reads its source objects one after
    another, so it has two per object.  A task without a source read has none.
    """
    if not source_bytes > 0:
        return 0
    return 2 * int(n.get('native_source_objects') or 1) if n.get('internal_invocations') else 2


def _plan_levels(plan):
    """Stage of every physical node of a general plan: height above its leaves."""
    level, nodes = {}, {}

    def visit(node):
        nodes[node.node] = node
        if not node.children:
            level[node.node] = 0
            return 0
        height = 1 + max(visit(child) for child in node.children)
        level[node.node] = max(level.get(node.node, 0), height)
        return level[node.node]
    visit(plan)
    return level, nodes


def work_from_candidate(candidate, *, request_profiles=True, population_policy='metadata'):
    """v5 task quantities of a candidate, with metadata-only exchange populations.

    Exchange candidates use their recorded roles and stages; general candidates
    take stages from the plan tree. Exchange rows come from the source sidecar
    and manifests; source bytes retain the metadata-derived ledger footprint.
    General plans retain their metadata ledger. ``ledger`` is an explicit
    historical-comparison mode. Request waves come from the bound footer.
    """
    if population_policy not in ('metadata', 'ledger'):
        raise ValueError('population_policy must be metadata or ledger (historical comparison only)')
    estimate = candidate.estimate
    invocations = {n.get('node_id', n['node']): n for n in estimate['invocations']}
    tiers = {k: int(v) for k, v in estimate['node_memory_mb'].items()}
    execution = candidate.execution or {}
    tasks = []
    exchange_roles = execution.get('key_exchange_roles') or (
        {n.get('node_id', n['node']): n['role'] for n in estimate['invocations']}
        if estimate.get('physical_stages') and all(n.get('role') for n in estimate['invocations']) else None)
    if exchange_roles:
        # Range/broadcast exchange: recorded roles and stages (stored pools keep
        # them in the execution record; option rows only in the estimate).
        roles = exchange_roles
        stages = [list(g) for g in (execution.get('key_exchange_groups') or estimate['physical_stages'])]
        producers = sum(1 for r in roles.values() if r == 'producer')
        keys = sum(1 for r in roles.values() if r == 'key')
        times = sum(1 for r in roles.values() if r == 'time')
        options = {**(estimate.get('runtime_options') or {}), **(execution.get('runtime_options') or {})}
        continued = bool(options.get('root_continuation'))
        broadcast = bool(execution.get('broadcast_exchange')) or 'prepare' in roles.values()
        populations, population_basis = {}, dict(policy='historical_ledger')
        if population_policy == 'metadata':
            from .populations import quantities
            populations, population_basis = quantities(candidate, roles)
        for index, names in enumerate(stages):
            for name in names:
                n, role = invocations[name], roles[name]
                decoded = 0 if populations else sum(n.get('exchange_decoded_rows', ()) or ())
                kernel = [0] * 5 if populations else list(n.get('kernel_rows', (0,) * 5))
                source_rows = populations[name]['source_rows'] if populations else n.get('source_input_rows', 0)
                sent = populations[name]['sent'] if populations else n.get('exchange_serialized_rows', 0)
                gets, waves, basis = _request_profile({}, None, n.get('source_read_bytes', 0))
                refs, out_bytes = 1, 0.
                width = n.get('source_read_bytes', 0) / max(1, source_rows)  # compressed bytes per source row
                if role == 'prepare':
                    rows, exchange_gets, out_bytes = source_rows + sent, 0, sent * width
                elif role == 'producer' and broadcast:
                    # Probe of the broadcast right index: the pairs it joins.
                    rows = source_rows + decoded + kernel[1] + sent
                    exchange_gets, refs = 1, max(1, times)
                elif role == 'producer':
                    rows, exchange_gets, refs = source_rows + sent, 0, keys
                    out_bytes = sent * width
                elif role == 'key':
                    rows = decoded + source_rows + kernel[1] + sent
                    exchange_gets, refs = producers, max(1, times)
                else:
                    rows = populations[name]['rows'] if populations else decoded + n.get('predicted_rows', 0)
                    gets, waves, basis = 0, 0, 'no_source'
                    exchange_gets = (keys or producers) if role == 'time' else (times or keys or producers)
                if populations:
                    population = populations[name]
                    rows = population['rows']
                    if role == 'prepare' or role == 'producer' and not broadcast:
                        out_bytes = population['sent'] * n.get('source_read_bytes', 0) / max(1, population['source_rows'])
                # Exchange graphs never fuse a root (fused_root=False); root_continuation
                # runs it in the closer when the closer's tier is at least the root's.
                fusion = 'continuation' if role == 'root' and continued and len(names) == 1 else None
                tasks.append(task_record(name, role='producer' if role == 'prepare' else role, stage=index,
                                         memory_mb=tiers[name], rows=rows, source_bytes=n.get('source_read_bytes', 0),
                                         source_gets=gets, exchange_gets=exchange_gets, output_refs=refs,
                                         output_bytes=out_bytes, fusion=fusion, basis=dict(requests=basis, ledger_role=role)))
                tasks[-1]['request_waves'] = waves + (ceil(exchange_gets / EXCHANGE_PARALLELISM) if exchange_gets else 0)
                tasks[-1]['read_rounds'] = read_rounds(n, tasks[-1]['source_bytes'])
        work = plan_work(candidate.plan.fingerprint, tasks, stages,
                         basis=dict(kind='key_exchange', join=_exchange_join(candidate),
                                    exchange='broadcast' if broadcast else 'range', population=population_basis))
        return work
    level, nodes = _plan_levels(candidate.plan)
    routed = {}
    if execution.get('exchange_time') or execution.get('exchange_key'):
        # Time exchange assigns the source key ranges to producers and time slices to reducers.
        for source_name, producer in (execution.get('exchange_routes') or {}).items():
            routed.setdefault(producer, []).append(source_name)
        for producer in routed:
            level[producer] = -1
        level = {k: v + 1 for k, v in level.items()}
    physical = [name for name in invocations if name in level]
    if not physical or len(physical) != len(invocations):
        raise ValueError('Candidate ledger and plan tree disagree on physical tasks')
    height = max(level[n] for n in physical)
    stages = [[n for n in physical if level[n] == h] for h in range(height + 1)]
    stages = [s for s in stages if s]
    # The single last task of an ordinary graph runs in the closing invocation:
    # with root_continuation when the closer's tier is at least the root's, else
    # (fused_root, the builder default) when the closer has the root's tier.
    options = {**(estimate.get('runtime_options') or {}), **(execution.get('runtime_options') or {})}
    last_fusion = None
    if len(stages) > 1 and len(stages[-1]) == 1 and execution.get('terminal_delivery') != 'ready_union':
        if options.get('root_continuation'):
            last_fusion = 'continuation'
        elif getattr(candidate.model, 'fused_root', True):
            last_fusion = 'same_tier'
    for index, names in enumerate(stages):
        for name in names:
            n = invocations[name]
            node = nodes.get(name)
            kernel = list(n.get('kernel_rows', (0,) * 5))
            if name in routed:
                role = 'leaf'
                rows = kernel_input_rows(n) + n.get('exchange_serialized_rows', 0)
                gets = waves = runtime = 0
                basis = 'no_source'
                streaming, partial = batch_reader(n)
                # The routed time tiles of one key range share one source read.
                objects = {}
                for source_name in routed[name]:
                    source = candidate.sources.get(source_name)
                    if source is not None:
                        objects.setdefault(_profile_key(source, ()), source)
                for source in objects.values():
                    share = n.get('source_read_bytes', 0) / max(1, len(objects))
                    g, w, basis = _request_profile(source if request_profiles else {}, n.get('source_loaded_columns'), share)
                    gets, waves = gets + g, waves + w
                    runtime += _runtime_gets(source if request_profiles else {}, n.get('source_loaded_columns'), share,
                                             streaming, partial)
                tasks.append(task_record(name, role=role, stage=index, memory_mb=tiers[name], rows=rows,
                                         source_bytes=n.get('source_read_bytes', 0), source_gets=gets,
                                         output_refs=len(stages[index + 1]) if index + 1 < len(stages) else 1,
                                         output_objects=int(n.get('exchange_pack_objects', 1)),
                                         basis=dict(requests=basis)))
                tasks[-1]['request_waves'] = waves
                tasks[-1]['read_rounds'] = read_rounds(n, tasks[-1]['source_bytes'])
                tasks[-1]['runtime_source_gets'] = int(runtime)
                continue
            if not node.children:
                role = 'leaf'
                rows = kernel_input_rows(n) + (kernel[3] if len(kernel) > 3 else 0) + n.get('predicted_rows', 0)
                gets = waves = runtime = 0
                basis = 'no_source'
                streaming, partial = batch_reader(n)
                for source_name in node.sources:
                    source = candidate.sources.get(source_name)
                    if source is None:
                        continue
                    share = n.get('source_read_bytes', 0) / max(1, len(node.sources))
                    if request_profiles:
                        g, w, basis = _request_profile(source, n.get('source_loaded_columns'), share)
                        runtime += _runtime_gets(source, n.get('source_loaded_columns'), share, streaming, partial)
                    else:
                        g, w, basis = _request_profile({}, None, share)
                        runtime += g
                    gets, waves = gets + g, waves + w
                exchange_gets = 0
            else:
                role = 'root' if name == candidate.plan.node else 'reducer'
                rows = sum(n.get('exchange_decoded_rows', ()) or ()) + n.get('predicted_rows', 0)
                gets = waves = runtime = 0
                basis = 'no_source'
                exchange_gets = len(routed) if (routed and role == 'reducer') else len(node.children)
            fusion = last_fusion if index == len(stages) - 1 else None
            tasks.append(task_record(name, role=role, stage=index, memory_mb=tiers[name], rows=rows,
                                     source_bytes=n.get('source_read_bytes', 0) if role == 'leaf' else 0,
                                     source_gets=gets, exchange_gets=exchange_gets, fusion=fusion,
                                     output_bytes=MESSAGE_BYTES + MESSAGE_ROW_BYTES * n.get('predicted_rows', 0),
                                     basis=dict(requests=basis)))
            tasks[-1]['request_waves'] = waves + (ceil(exchange_gets / 8) if exchange_gets else 0)
            tasks[-1]['read_rounds'] = read_rounds(n, tasks[-1]['source_bytes'])
            tasks[-1]['runtime_source_gets'] = int(runtime)
    return plan_work(candidate.plan.fingerprint, tasks, stages,
                     basis=dict(kind='general', **({'exchange': 'time_to_key'} if execution.get('exchange_key') else {})))


def price_candidate(candidate, constants, *, accounting=None, slots=None, prices=None, request_profiles=True,
                    continued=False, population_policy='metadata'):
    """v5 forecast of one candidate; the stored estimate and admission are untouched.

    `continued` prices the candidate's root_continuation variant without building
    it: the same work with the single root run in its closer (the built variant's
    ledger keeps every row and byte, so both prices agree).
    """
    work = work_from_candidate(candidate, request_profiles=request_profiles, population_policy=population_policy)
    if continued:
        root = candidate.execution['key_exchange_groups'][-1][0]
        work['tasks'][root] = {**work['tasks'][root], 'fusion': 'continuation'}
    model = getattr(candidate, 'model', None)
    base = dict(gb_second=getattr(model, 'compute_gb_second_usd', GB_SECOND_USD) or GB_SECOND_USD,
                invocation=getattr(model, 'invocation_usd', INVOCATION_USD) or INVOCATION_USD)
    if (candidate.execution or {}).get('terminal_delivery') == 'ready_union':
        from .terminal_delivery import price
        result = price(work, candidate, constants, accounting=accounting, slots=slots, prices={**base, **(prices or {})})
    else:
        result = predict(work, constants, accounting=accounting, slots=slots, prices={**base, **(prices or {})})
        if candidate.estimate.get('price_client_result'):
            from .terminal_delivery import price_materialized
            result = price_materialized(result, candidate, constants, prices)
    result.update(join=work['basis'].get('join'), kind=work['basis'].get('kind'),
                  stage_widths=[len(s) for s in work['stages']],
                  request_bases=sorted({t['basis'].get('requests') for t in work['tasks'].values()}),
                  population_basis=work['basis'].get('population', {'policy': 'general_metadata_ledger'}))
    return result


def tier_counts(candidate):
    counts = defaultdict(int)
    for tier in (candidate.estimate or {}).get('node_memory_mb', {}).values():
        counts[str(tier)] += 1
    return dict(sorted(counts.items()))


def memory_limit_of(candidate, default=DEFAULT_MEMORY_LIMIT_BYTES):
    """A candidate's own memory limit: its cost model's memory_limit_bytes, else `default`."""
    value = getattr(getattr(candidate, 'model', None), 'memory_limit_bytes', None)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else default


def admitted(candidate, *, memory_limit_bytes=DEFAULT_MEMORY_LIMIT_BYTES):
    """The unchanged memory admission of the stored estimate (fits_memory and peak).

    `memory_limit_bytes=None` uses the candidate's own limit (memory_limit_of),
    so a plan priced with a 10,240 MB tier list is admitted up to that tier.
    """
    from vivace.observation_exec.selection import peak_memory
    estimate = candidate.estimate or {}
    _, peak = peak_memory(estimate)
    limit = memory_limit_of(candidate) if memory_limit_bytes is None else memory_limit_bytes
    return (estimate.get('fits_memory') is not False and peak is not None and isfinite(peak)
            and peak <= limit)


def duration_admission(priced, *, timeout_seconds=TASK_TIMEOUT_S, margin=TASK_TIMEOUT_MARGIN):
    """(admitted, record): the longest predicted invocation fits `margin` x the function timeout.

    `priced` is a predict()/price_candidate() result. The invocation that
    closes a stage also runs its fused successor or dispatches the next stage
    (predict: max_invocation_seconds), so a fused root counts in the task that
    runs it. Applies to every candidate, single-task or not.
    """
    for label, value in (('timeout', timeout_seconds), ('margin', margin)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            raise ValueError('A positive finite task ' + label + ' is required')
    if margin > 1:
        raise ValueError('The task timeout margin is at most one')
    limit = timeout_seconds * margin
    seconds = priced.get('max_invocation_seconds')
    if seconds is None:
        seconds = max(priced.get('task_seconds', {}).values(), default=0.)
    record = dict(timeout_seconds=timeout_seconds, margin=margin, limit_seconds=limit,
                  max_invocation_seconds=seconds, max_task_seconds=priced.get('max_task_seconds'),
                  task=priced.get('max_invocation_task'))
    if seconds > limit:
        record['reason'] = TASK_DURATION_REASON
        return False, record
    return True, record


def arm_options(arm):
    """Return the selection objective and bound for a named configuration."""
    if arm not in ARM_OBJECTIVES:
        raise ValueError('Unknown planner arm: ' + str(arm))
    return dict(ARM_OBJECTIVES[arm])


def single_task_row(row):
    """A priced row of a single-task plan: one physical task (a fused root runs in it), no exchange."""
    return row.get('task_count') == 1 and row.get('kind') not in ('key_exchange',)


# Same small-ledger size as async_backend and key_exchange_graph.
# a stage of at most this many tasks commits to one ledger item, which
# root_continuation requires of the root's predecessor stage.
SMALL_LEDGER_TASKS = 16
# time_exchange_async stripes the producer stage when its routes would not fit
# one ledger item (routes x 512 B > 250,000 B).
ROUTE_LEDGER_BYTES = 512
LEDGER_ITEM_BUDGET_BYTES = 250_000
_VARIANTS = {}


def binding_admissible(candidate):
    """Whether the frozen control's plain binding accepts the candidate's ordinary graph.

    time_exchange_async gives the producer stage 64 counter stripes when its
    routes would overflow one ledger item, while plain_binding.certify expects
    one stripe for a stage of at most SMALL_LEDGER_TASKS tasks and refuses the
    graph. Exclude such time exchanges during selection. Key exchanges use a
    separate certificate.
    """
    execution = candidate.execution or {}
    if execution.get('key_exchange') or not execution.get('exchange_time'):
        return True
    routes = execution.get('exchange_routes') or {}
    producers = len(set(routes.values()))
    return not (len(routes) * ROUTE_LEDGER_BYTES > LEDGER_ITEM_BUDGET_BYTES and producers <= SMALL_LEDGER_TASKS)


def root_continuation_eligible(candidate):
    """(eligible, reason) for running the root of a key-exchange graph in its closer.

    The plan and tiers stay; the runtime option root_continuation runs the single
    root inside the invocation that closes the previous stage. v5 offers it when
    that stage has at most SMALL_LEDGER_TASKS tasks (it already commits to one
    ledger item, so the option changes no counter stripe) and every one of its
    tasks has at least the root's tier (any closer runs the root in place).
    The root program, and with it the final global combination (for R6 the sum
    over keys at every time before the maximum over time), is unchanged.
    """
    execution = candidate.execution or {}
    if not execution.get('key_exchange') or (candidate.profile or {}).get('runtime_items'):
        return False, 'not_a_baseline_key_exchange'
    if execution.get('broadcast_exchange') or 'broadcast' in str(candidate.ownership):
        # The runtime-option builder covers range exchanges only (MEMORY_TIERS refusal).
        return False, 'broadcast_exchange'
    options = {**((candidate.estimate or {}).get('runtime_options') or {}), **(execution.get('runtime_options') or {})}
    if options.get('root_continuation'):
        return False, 'already_continued'
    groups = [list(g) for g in execution.get('key_exchange_groups') or ()]
    if len(groups) < 2 or len(groups[-1]) != 1:
        return False, 'no_single_root'
    tiers = candidate.estimate['node_memory_mb']
    root, predecessor = groups[-1][0], groups[-2]
    if len(predecessor) > SMALL_LEDGER_TASKS:
        return False, 'wide_predecessor'
    if min(int(tiers[n]) for n in predecessor) < int(tiers[root]):
        return False, 'smaller_closer'
    return True, None


def root_continuation_variant(candidate):
    """(candidate with root_continuation, None) or (None, reason).

    key_exchange_planning.with_runtime_options builds the physical graph and
    extends the existing memory admission to the closer plus the root; the
    variant then passes the same `admitted` check as every candidate.
    """
    cached = _VARIANTS.get(id(candidate))
    if cached is not None and cached[0] is candidate:
        return cached[1], cached[2]
    ok, reason = root_continuation_eligible(candidate)
    variant = None
    if ok:
        from vivace.observation_exec.key_exchange_planning import with_runtime_options
        options = (candidate.execution or {}).get('runtime_options') or {}
        try:
            variant = with_runtime_options(candidate, root_continuation=True,
                                           time_exchange_objects=options.get('time_exchange_objects', 'partition_objects'),
                                           producer_sort=bool(options.get('producer_sort', False)))
        except Exception as error:  # noqa: BLE001 - the builder refuses the option: no variant
            reason = 'builder_' + type(error).__name__
    _VARIANTS[id(candidate)] = (candidate, variant, reason)
    return variant, reason


def select_v5(candidates, constants, *, objective, accounting=None, slots=None, memory_limit_bytes=None,
              latency_bound_factor=DEFAULT_LATENCY_BOUND_FACTOR, cost_bound_factor=None, request_profiles=True,
              prices=None, root_continuation=False, population_policy='metadata',
              task_timeout_seconds=TASK_TIMEOUT_S, task_timeout_margin=TASK_TIMEOUT_MARGIN,
              terminal_delivery='materialized', admission_transform=None, continuation_builder=None):
    """Memory admission -> binding admission -> v5 price -> duration admission -> hash-join preference -> objective.

    Returns (candidate, report, priced rows). The structural rule keeps sort-merge
    joins as the memory fallback: they compete only when no hash-join exchange
    candidate is admitted (the global constants do not price their external
    sort). Wider stages are priced in waves, never rejected. With
    `root_continuation`, every admitted eligible key-exchange candidate also
    competes as its root_continuation variant (same plan and tiers); a row's
    `index` names the candidate and `variant` the option.

    `objective` is one of OBJECTIVES (choose); `latency_bound_factor` applies to
    'cost' and `cost_bound_factor` to 'latency_within_cost_factor'.
    `memory_limit_bytes=None` admits each candidate up to its own model's limit
    (memory_limit_of; 5120 MB for the default cost model). A priced plan whose
    longest invocation exceeds task_timeout_margin x task_timeout_seconds is
    withheld (duration_admission) and listed in report['duration_rejections'].
    terminal_delivery='ready_union' generates completed-result delivery variants
    before memory admission; 'either' lets both return contracts compete.
    An optional admission_transform runs after delivery/union preparation and
    on lazily built continuation variants, before their memory checks.
    continuation_builder can undo diagnostic floors before native projection.
    """
    if objective not in OBJECTIVES:
        raise ValueError('v5 selects for latency, cost or latency_within_cost_factor')
    from .terminal_delivery import expand
    delivery_origins = []
    candidates, delivery_report = expand(candidates, terminal_delivery, memory_limit_bytes=memory_limit_bytes,
                                         origins=delivery_origins)
    from .union_memory import apply as union_memory_floor
    candidates = [union_memory_floor(c) for c in candidates]
    if admission_transform is not None:
        candidates = [admission_transform(c) for c in candidates]
    rows, objects, variants, unbound, timed_out = [], [], defaultdict(int), 0, []

    def row(item, index, kind, priced):
        stored = item.estimate or {}
        tie = (tuple(float(stored[k]) if isinstance(stored.get(k), (int, float)) else float('inf')
                     for k in ('predicted_seconds', 'predicted_total_usd'))
               if population_policy == 'ledger' or priced['kind'] != 'key_exchange' else ())
        return dict(index=index, variant=kind, position=len(rows), plan_id=item.plan.fingerprint,
                    ownership=str(item.ownership), tie=tie, verified=kind is None,
                    terminal_delivery=(item.execution or {}).get('terminal_delivery', 'materialized'),
                    predicted_seconds=priced['predicted_seconds'], predicted_total_usd=priced['predicted_total_usd'],
                    join=priced['join'], kind=priced['kind'], stage_widths=priced['stage_widths'],
                    max_stage_waves=priced['max_stage_waves'], task_count=priced['task_count'],
                    tiers=tier_counts(item), priced=priced)

    def within_duration(candidate, index, priced, kind):
        fits, record = duration_admission(priced, timeout_seconds=task_timeout_seconds, margin=task_timeout_margin)
        if not fits:
            timed_out.append(dict(index=index, variant=kind, plan_id=candidate.plan.fingerprint,
                                  ownership=str(candidate.ownership), tiers=tier_counts(candidate),
                                  task_count=priced['task_count'], **record))
        return fits

    for index, candidate in enumerate(candidates):
        if not admitted(candidate, memory_limit_bytes=memory_limit_bytes):
            continue
        if not binding_admissible(candidate):
            unbound += 1
            continue
        priced = price_candidate(candidate, constants, accounting=accounting, slots=slots,
                                 request_profiles=request_profiles, prices=prices, population_policy=population_policy)
        if not within_duration(candidate, index, priced, None):
            continue
        rows.append(row(candidate, index, None, priced))
        objects.append(candidate)
        if root_continuation:
            eligible, reason = root_continuation_eligible(candidate)
            if not eligible:
                variants[reason] += 1
                continue
            # Priced from the same work with the root in its closer; built and
            # admitted only if it is chosen or sets the minimum latency (below).
            priced = price_candidate(candidate, constants, accounting=accounting, slots=slots,
                                     request_profiles=request_profiles, prices=prices, continued=True,
                                     population_policy=population_policy)
            if not within_duration(candidate, index, priced, 'root_continuation'):
                variants['task_duration'] += 1
                continue
            rows.append(row(candidate, index, 'root_continuation', priced))
            objects.append(None)
            variants['priced'] += 1
    hash_joins = [r for r in rows if r['kind'] == 'key_exchange' and r['join'] != 'chunked_sort_merge']
    pool = [r for r in rows if not (hash_joins and r['kind'] == 'key_exchange' and r['join'] == 'chunked_sort_merge')]
    withheld = len(rows) - len(pool)
    while True:
        index, report = choose(pool, objective, latency_bound_factor=latency_bound_factor if objective == 'cost' else None,
                               cost_bound_factor=cost_bound_factor)
        if index is None:
            break
        # A variant decides the selection only as the chosen row or as the bound's
        # reference (the minimum latency for 'cost', the minimum cost for
        # 'latency_within_cost_factor'); a variant that is neither cannot change
        # the choice when removed. Build those, apply the memory admission, recheck.
        if objective == BOUNDED_OBJECTIVE:
            anchor = min(pool, key=lambda r: (r['predicted_total_usd'], r['predicted_seconds']))
        else:
            anchor = min(pool, key=lambda r: (r['predicted_seconds'], r['predicted_total_usd']))
        pending = [r for r in {id(r): r for r in (pool[index], anchor)}.values() if not r['verified']]
        if not pending:
            break
        for r in pending:
            built, reason = (continuation_builder or root_continuation_variant)(candidates[r['index']])
            if built is not None and admission_transform is not None:
                built = admission_transform(built)
            if built is None or not admitted(built, memory_limit_bytes=memory_limit_bytes):
                variants[reason or 'memory_admission'] += 1
                pool = [p for p in pool if p is not r]
                continue
            priced = price_candidate(built, constants, accounting=accounting, slots=slots,
                                     request_profiles=request_profiles, prices=prices, population_policy=population_policy)
            if not within_duration(built, r['index'], priced, 'root_continuation'):
                variants['task_duration'] += 1
                pool = [p for p in pool if p is not r]
                continue
            if (abs(priced['predicted_seconds'] - r['predicted_seconds']) > 1e-9
                    or abs(priced['predicted_total_usd'] - r['predicted_total_usd']) > 1e-12):
                variants['repriced'] += 1
                r.update(predicted_seconds=priced['predicted_seconds'], predicted_total_usd=priced['predicted_total_usd'],
                         priced=priced)
            r['verified'] = True
            objects[r['position']] = built
            variants['built'] += 1
    report.update(terminal_delivery=terminal_delivery, delivery_candidates=delivery_report, objective=objective, admitted=sum(r['variant'] is None for r in rows), priced_rows=len(rows),
                  sort_merge_withheld=withheld, binding_withheld=unbound, root_continuation=dict(variants),
                  duration_withheld=sum(t['variant'] is None for t in timed_out), duration_rejections=timed_out,
                  task_timeout=dict(timeout_seconds=task_timeout_seconds, margin=task_timeout_margin,
                                    limit_seconds=task_timeout_seconds * task_timeout_margin,
                                    rule='longest predicted invocation <= margin x function timeout'),
                  memory_limit_bytes=('candidate_model' if memory_limit_bytes is None else memory_limit_bytes))
    # External admission wrappers map indices back to their prepared pools.
    # Keep that contract after adding or removing delivery alternatives.
    for r in [*rows, *timed_out]:
        generated = r['index']
        r['index'] = delivery_origins[generated]
        if terminal_delivery != 'materialized':
            r['delivery_candidate_index'] = generated
    if index is None:
        return None, report, rows
    chosen = pool[index]
    return objects[chosen['position']], {**report, 'selected': {k: v for k, v in chosen.items() if k != 'priced'}}, rows
