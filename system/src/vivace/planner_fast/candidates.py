"""Evaluate memory allocations, latency and cost for a candidate plan.

The alternatives include each worker's minimum feasible memory, uniform
memory sizes, and larger memory for selected stages. The arrays are indexed
by allocation and node. Memory admission applies to every worker.
"""
from dataclasses import dataclass
from math import ceil

from heapq import heapify, heappop, heappush
import numpy as np

from .engine import engine
from . import model_enum as me
from . import terms

MIB = 1024**2


@dataclass
class Variants:
    tiers: list            # per level: array [variant, node] of memory tiers (MB)
    enum_fits: np.ndarray  # [variant] fits_memory of the enumeration estimate
    labels: list           # which rule produced each variant


def process_floors(document):
    """Return the worker's base memory footprint in bytes by memory size in MiB.

    A missing profile entry defaults to the runtime's base allocation.
    """
    return {int(tier): float(value) for tier, value in ((document.get('process_floor') or {}).get('bytes_by_tier') or {}).items()}


def _lowest_tier(tiers, needed, floor, runtime_bytes, headroom):
    """Find the smallest allocation that holds each worker's estimated memory.

    The estimate includes the base memory footprint and working memory.
    An infeasible node receives the largest size and a false flag.
    """
    out = np.full(needed.shape, tiers[-1], dtype=np.float64)
    fits = np.zeros(needed.shape, dtype=bool)
    for tier in tiers[::-1]:
        held = floor.get(int(tier), runtime_bytes) + needed - runtime_bytes
        ok = held <= (1. - headroom) * tier * MIB
        out = np.where(ok, tier, out)
        fits |= ok
    return out, fits


def add_stage_floors(variants, grid, lower, *, needed=None, within=True):
    """Append distinct assignments with a shared floor and at most one lower stage.

    For every available tier t, give each task max(t, its individual minimum).
    Also try smaller floors at one level at a time. If the level can continue
    into a single root, include that root at the smallest predecessor tier
    that covers its own minimum. The existing admission, fusion and pricing
    checks still apply to each complete assignment.
    """
    if len(grid) < 2 or (len(lower) == 1 and lower[0].size == 1):
        return variants
    if (variants.enum_fits is None) != (needed is None):
        raise ValueError("Missing tier enumeration bounds")
    # Intern distinct vectors at each level first. Wide skewed stages
    # commonly have exactly the same vector at several successive floors.
    by_level = []
    for bound in lower:
        unique = {}
        level = []
        for size in grid:
            vector = np.maximum(bound, size).astype(np.float64, copy=False)
            level.append(unique.setdefault(vector.tobytes(), vector))
        by_level.append(level)
    keys = {tuple(row.tobytes() for row in assignment) for assignment in zip(*variants.tiers)}
    additions, names = [], []

    def take(vectors, label):
        key = tuple(v.tobytes() for v in vectors)
        if key not in keys:
            keys.add(key)
            additions.append(vectors)
            names.append(label)

    for i, size in enumerate(grid):
        shared = [level[i] for level in by_level]
        take(shared, f"floor_{int(size)}")
        for d, level in enumerate(by_level):
            for j in range(i):
                if level[j] is level[i] or (j and level[j] is level[j-1]):
                    continue
                trial = shared.copy()
                trial[d] = level[j]
                if d == len(lower)-2 and lower[-1].size == 1 and trial[d].size > 1:
                    trial[-1] = np.maximum(lower[-1], trial[d].min())
                take(trial, f"floor_{int(size)}_stage_{d}_{int(grid[j])}")
    if not additions:
        return variants
    extras = [np.stack(level) for level in zip(*additions)]
    fits = variants.enum_fits
    if fits is not None:
        flags = np.full(len(additions), within, dtype=bool)
        for tier, requirement in zip(extras, needed, strict=True):
            flags &= (requirement <= tier * MIB).all(axis=1)
        fits = np.concatenate((fits, flags))
    enlarged = [np.concatenate((old, new)) for old, new in zip(variants.tiers, extras, strict=True)]
    return Variants(enlarged, fits, variants.labels + names)


def tier_variants(ctx, costs, *, levels=None, headroom=0., floor=None, runtime_bytes=0., stage_floors=False):
    """Distinct tier assignments of one plan in `tier_variants` order.

    The first assignment (`minimum_fit`) uses the lowest feasible memory
    size for each node. When levels are available, the assignment and the
    admission test use the same row bounds and base memory footprint.
    """
    tiers = ctx.tiers
    limits = tiers * MIB
    needed = [me.required_bytes(ctx, c) for c in costs]
    if levels is None:
        fit = [me.minimum_tier(ctx, n) for n in needed]
    else:
        fit = []
        for n, level in zip(needed, levels):
            envelope = np.broadcast_to(np.asarray(level['envelope'], dtype=np.float64), n.shape)
            certified = ~np.broadcast_to(np.asarray(level['unbounded'], dtype=bool), n.shape) & np.isfinite(envelope)
            other = np.broadcast_to(np.asarray(level.get('required', n), dtype=np.float64), n.shape)
            fit.append(_lowest_tier(tiers, np.where(certified, envelope, other), floor or {}, runtime_bytes, headroom))
    base = [f[0] for f in fit]
    variants = [base]
    labels = ['minimum_fit']
    within = all((c.memory <= ctx.model.memory_limit_bytes).all() for c in costs)
    fits = [all(f[1].all() for f in fit) and within]
    # an assignment is identified by the bytes of its level arrays (a repeated one is the same candidate)
    token = lambda candidate: tuple(np.asarray(level, dtype=np.float64).tobytes() for level in candidate)
    seen = {token(base)}

    def known(candidate):
        mark = token(candidate)
        if mark in seen:
            return True
        seen.add(mark)
        return False
    if len(tiers) > 1:
        largest = [n.max() if n.size else 0. for n in needed]
        for t in tiers:
            uniform = [np.full_like(b, t) for b in base]
            if known(uniform):
                continue        # a repeated assignment is the same candidate, fitting or not
            ok = all(n <= t * MIB for n in largest) and within
            variants.append(uniform); labels.append('uniform_%d' % t); fits.append(ok)
        upper = np.append(tiers[1:], tiers[-1])
        step = lambda b: upper[np.searchsorted(tiers, b)]
        for promote_leaves in (True, False):
            promoted = [step(b) if (level == 0) == promote_leaves else b for level, b in enumerate(base)]
            if known(promoted):
                continue
            ok = all((n <= p * MIB).all() for n, p in zip(needed, promoted)) and within
            variants.append(promoted); labels.append('promote_leaves' if promote_leaves else 'promote_reducers')
            fits.append(ok)
    stacked = [np.stack([v[level] for v in variants]) for level in range(len(base))]
    result = Variants(stacked, np.array(fits), labels)
    if stage_floors:
        return add_stage_floors(result, tiers, base, needed=needed, within=within)
    return result


def _floor_bytes(tier, floor, runtime_bytes):
    """Look up the worker's base memory footprint for each memory size."""
    out = np.full(tier.shape, float(runtime_bytes))
    for t, b in floor.items():
        out = np.where(tier == t, b, out)
    return out


def _union_floor(value, required, fit, tier, unbounded, level, *, runtime_bytes, memory_limit_bytes, coefficient,
                 safety):
    """`union_memory.apply` for one level: the declared-column frames of a raw ready union.

    A bounded node takes the larger of its envelope and the frames; a node on the
    measured-model fallback replaces its weighted input buffers by the frames.
    """
    frames = level.get('union_bytes')
    if frames is None:
        return value, required, fit
    frames = np.broadcast_to(frames, value.shape)
    weighted = np.broadcast_to(level['input_buffers'] * coefficient, value.shape)
    extra_bounded = np.maximum(0., runtime_bytes + frames - value)
    extra_fallback = np.maximum(0., frames - weighted)
    after = value + np.where(unbounded, extra_fallback, extra_bounded)
    needed = np.where(unbounded, required + safety * extra_fallback, np.maximum(required, value + extra_bounded))
    return after, needed, fit & (needed <= tier * MIB) & (after <= memory_limit_bytes)


def _finish(tiers, values, requireds, fits, *, floors, headroom, memory_limit_bytes, runtime_bytes):
    """The admission rule on per-level [variant, node] arrays.

    Replace the runtime allowance in each estimate with the worker's
    base memory footprint for its assigned memory size. Admit an allocation
    only when every worker fits within the available share of memory.
    """
    fit_all = np.ones(tiers[0].shape[0], dtype=bool)
    for f in fits:
        fit_all &= f.all(axis=1)
    flags = dict(fits=fit_all)
    for name, floor in floors.items():
        within = np.ones_like(fit_all)
        top = np.zeros(tiers[0].shape[0])
        needed = np.zeros(tiers[0].shape[0])
        for tier, value, required in zip(tiers, values, requireds):
            floor_bytes = _floor_bytes(tier, floor, runtime_bytes)
            held = floor_bytes + required - runtime_bytes
            within &= (held <= (1 - headroom) * tier * MIB).all(axis=1)
            top = np.maximum(top, (floor_bytes + value - runtime_bytes).max(axis=1))
            needed = np.maximum(needed, held.max(axis=1))
        flags[name + ':plain'] = fit_all & (top <= memory_limit_bytes)
        flags[name] = fit_all & within & (top <= memory_limit_bytes)
        flags[name + ':peak'] = top
        flags[name + ':required'] = needed        # the largest requirement of a task
    return flags


def admission(tiers, levels, *, fused_root, runtime_bytes, memory_limit_bytes, floors, headroom, coefficient,
              safety):
    """Memory admission of every variant of a materialized plan.

    `tiers[level]` is [variant, node].  `levels[level]` holds per node: `envelope` (bytes
    of one invocation by the structural contract), `unbounded` (the contract is not
    certified), `memory` and `required` (the enumeration estimate's predicted and
    required bytes, used for an unbounded node), and optionally `union_bytes` with
    `input_buffers` (the declared-column frames of a raw ready union).

    With `fused_root` a single-task stage may run in the invocation that closed the
    previous stage on the same tier: its requirement is the largest such chain, and
    the chain is unbounded when any task in it is (`structural_memory.admit_candidate`).
    Returns (values, requireds, unbounded) per level and per-variant flags.
    """
    values, requireds, fits, unbs, structs = [], [], [], [], []
    for index, (tier, level) in enumerate(zip(tiers, levels)):
        struct = np.broadcast_to(level['envelope'], tier.shape).astype(np.float64)
        unbounded = np.broadcast_to(level['unbounded'], tier.shape)
        if fused_root and index and tier.shape[1] == 1:
            same = tiers[index - 1] == tier          # [variant, tasks below] against the single task's tier
            chain = np.where(same & ~unbs[-1], structs[-1] - runtime_bytes, -np.inf).max(axis=1, keepdims=True)
            struct = struct + np.maximum(0., chain)
            unbounded = unbounded | (same & unbs[-1]).any(axis=1, keepdims=True)
        value = np.where(unbounded, np.broadcast_to(level['memory'], tier.shape), struct)
        required = np.where(unbounded, np.broadcast_to(level['required'], tier.shape), struct)
        fit = (required <= tier * MIB) & (value <= memory_limit_bytes)
        structs.append(struct); unbs.append(unbounded)
        value, required, fit = _union_floor(value, required, fit, tier, unbounded, level, runtime_bytes=runtime_bytes,
                                            memory_limit_bytes=memory_limit_bytes, coefficient=coefficient,
                                            safety=safety)
        values.append(value); requireds.append(required); fits.append(fit)
    flags = _finish(tiers, values, requireds, fits, floors=floors, headroom=headroom,
                    memory_limit_bytes=memory_limit_bytes, runtime_bytes=runtime_bytes)
    return (values, requireds, unbs), flags


def ready_admission(tiers, levels, extra, *, runtime_bytes, memory_limit_bytes, floors, headroom, coefficient,
                    safety):
    """Memory admission of the ready-union delivery of every variant (`terminal_delivery.variant`).

    `tiers` and `levels` are the remaining levels (the merge root is not a task); the
    last of them publishes the result parts and adds `extra` bytes (writer buffers and
    manifest framing).  No stage is fused, so a task's requirement is its own envelope, or,
    for a task without a certified one, the estimate that `admission` takes for the same task
    of the materialized delivery.
    """
    values, requireds, fits = [], [], []
    last = len(tiers) - 1
    for index, (tier, level) in enumerate(zip(tiers, levels)):
        value = required = np.broadcast_to(level['envelope'], tier.shape).astype(np.float64)
        unbounded = np.broadcast_to(level['unbounded'], tier.shape)
        if unbounded.any():
            value = np.where(unbounded, np.broadcast_to(level['memory'], tier.shape), value)
            required = np.where(unbounded, np.broadcast_to(level['required'], tier.shape), required)
        if index == last:
            value, required = value + extra, required + extra
        fit = (required <= tier * MIB) & (value <= memory_limit_bytes)
        value, required, fit = _union_floor(value, required, fit, tier, unbounded, level,
                                            runtime_bytes=runtime_bytes, memory_limit_bytes=memory_limit_bytes,
                                            coefficient=coefficient, safety=safety)
        values.append(value); requireds.append(required); fits.append(fit)
    flags = _finish(tiers, values, requireds, fits, floors=floors, headroom=headroom,
                    memory_limit_bytes=memory_limit_bytes, runtime_bytes=runtime_bytes)
    return (values, requireds), flags


def first_wave(count, capacity, held, in_place):
    """planner_v5.model.first_wave on arrays."""
    held = np.where(capacity > 1, held, 0)
    invoked = np.minimum(count, capacity - held)
    started = np.minimum(count, invoked + np.where(count > invoked, in_place, 0))
    extra = count - started
    return invoked, 1 + np.where(extra > 0, np.ceil(extra / capacity), 0)


def predict(tiers, work, constants, *, slots, accounting, prices, fused_root, control_mb, deployed, preference,
            gap_seconds, request_wave_seconds, terminal=None, continuation=None, client_submit=False):
    """`planner_v5.model.predict` for every variant of a general plan.

    `work[level]` holds per node: rows, source_bytes, source_gets, exchange_gets,
    request_waves, output_bytes, output_objects (arrays [node]) and optional
    output_transfer_seconds.  The time form (terms.task_seconds) also reads read_rounds,
    row_units, event_rows, written_bytes and read_share, and its billed source requests
    are runtime_source_gets where a record has them: the footer requests of the task's objects
    (footer_gets) and the share of the other requests that its reader keeps (`stage_units`).  `tiers[level]` is [variant, node].  A work array may also be
    [variant, node] and a terminal value [variant]: the variants of several plans with the
    same stage sizes are then priced in one call (`Pricing`); every variant's result depends
    on its own row only.

    The single task of the last stage runs in the invocation that closed the previous
    stage when `fused_root` holds and the closer has the task's tier (an ordinary
    graph), or, for the variants marked in `continuation` (root_continuation of an
    exchange graph), when the closer's tier is at least the task's.

    With client submission the caller registers the job and observes its
    completion. There is no submit or status Lambda to bill or status
    function to occupy a slot. The graph's first-wave pacing and the
    request accounting of the durable job are unchanged.
    """
    V = tiers[0].shape[0]
    all_tiers = sorted(slots)
    used = np.zeros((V, len(all_tiers)), dtype=bool)
    for tier in tiers:
        for i, t in enumerate(all_tiers):
            used[:, i] |= (tier == t).any(axis=1)
    status = np.full(V, 0. if client_submit else float(control_mb))
    undecided = np.ones(V, dtype=bool)
    for t in (() if client_submit else preference):
        if t in deployed:
            free = undecided & ~used[:, all_tiers.index(t)] if t in all_tiers else undecided
            status = np.where(free, float(t), status)
            undecided &= ~free
    capacity = {}
    for i, t in enumerate(all_tiers):
        c = np.full(V, float(slots[t]))
        capacity[t] = np.where((status == t) & used[:, i] & (c > 1), c - 1, c)
    form = terms.time_form(constants)
    job = np.zeros(V)
    gb = np.zeros(V)
    closer_gb = np.zeros(V)
    previous = np.zeros((V, len(all_tiers)), dtype=bool)
    if control_mb in all_tiers:
        previous[:, all_tiers.index(control_mb)] = True
    closer = np.full(V, float(control_mb))
    fused_tasks = np.zeros(V)
    stage_seconds, stage_dispatch, stage_fused, stage_slowest = [], [], [], []
    taus = []
    last = len(tiers) - 1
    for index, (tier, w) in enumerate(zip(tiers, work)):
        fetched = (terms.fetched_inputs(w['exchange_gets'] + np.zeros(tier.shape[1]), work[index - 1] if index else None,
                                        accounting.inline_output_bytes) if form else None)
        tau = terms.task_seconds(constants, tier, w, fetched=fetched, request_wave_seconds=request_wave_seconds)
        n = tier.shape[1]
        can_fuse = bool(index and n == 1 and index == last and (fused_root or continuation is not None))
        if not can_fuse:
            fused = np.zeros(V, dtype=bool)
        elif continuation is not None:
            fused = continuation & (closer >= tier[:, 0])
        else:
            fused = closer == tier[:, 0]
        if can_fuse:
            tau_fused = terms.task_seconds(constants, tier, w, fetched=fetched, request_wave_seconds=request_wave_seconds,
                                           closer=closer)
            tau = np.where(fused[:, None], tau_fused[:, None], tau)
        first = np.zeros(V)
        envelope = np.zeros(V)
        waves_max = np.ones(V)
        present = np.zeros((V, len(all_tiers)), dtype=bool)
        stage_tiers = set(np.unique(tier).tolist())
        for i, t in enumerate(all_tiers):
            if t not in stage_tiers:
                continue
            mask = tier == t
            count = mask.sum(axis=1).astype(np.float64)
            has = count > 0
            present[:, i] = has
            held = previous[:, i].astype(np.float64)
            in_place = ((index > 0) & previous[:, i] & (closer == t)).astype(np.float64)
            invoked, waves = first_wave(count, capacity[t], held, in_place)
            # a time form of the stage `refit_v4`: the slowest task of a stage over the forecast of a task (1 otherwise)
            longest = np.where(mask, tau, -np.inf).max(axis=1) * getattr(constants, 'slowest', 1.)
            env = waves * longest + (waves - 1) * gap_seconds
            envelope = np.where(has, np.maximum(envelope, np.where(has, env, 0.)), envelope)
            first = first + np.where(has, invoked, 0.)
            waves_max = np.where(has, np.maximum(waves_max, waves), waves_max)
        dispatch = np.where(first > 0, constants.d0 + constants.d1 * first, 0.)
        spread = np.where(first > 32, constants.s1 * (first - 16), 0.)
        seconds = dispatch + spread + envelope
        slowest = tau.argmax(axis=1)
        slow_tier = np.take_along_axis(tier, slowest[:, None], axis=1)[:, 0]
        task_gb = (tau * tier / 1024).sum(axis=1)
        # fused: the closer runs the single last task in its own invocation and memory
        seconds = np.where(fused, tau[:, 0], seconds)
        job = job + seconds
        gb = gb + np.where(fused, tau[:, 0] * closer / 1024, task_gb)
        if index:
            closer_gb = closer_gb + np.where(fused, 0., dispatch * closer / 1024)
        fused_tasks = fused_tasks + fused
        stage_seconds.append(seconds); stage_dispatch.append(np.where(fused, 0., dispatch))
        stage_fused.append(fused); stage_slowest.append(np.take_along_axis(tau, slowest[:, None], axis=1)[:, 0])
        taus.append(tau)
        if can_fuse:
            closer_new = np.where(fused, closer, slow_tier)
            keep = fused[:, None]
            row = np.zeros_like(previous)
            for i, t in enumerate(all_tiers):
                row[:, i] = closer == t
            previous = np.where(keep, row, present)
            closer = closer_new
        else:
            previous, closer = present, slow_tier
    completion = 0. if terminal is None else terminal['completion_seconds']
    if np.any(completion):
        job = job + completion
        gb = gb + completion * closer / 1024
    latency = constants.control_job_s + job
    if form:
        # the client end of the latency: submit, status and the result the client reads
        latency = latency + terms.answer_seconds(constants, terms.result_objects(work, tiers, accounting.inline_output_bytes,
                                                                                 terminal))
    after = np.zeros(V) + completion
    longest = np.zeros(V)
    decided = np.zeros(V, dtype=bool)
    for index in range(len(tiers) - 1, -1, -1):
        fused = stage_fused[index]
        candidate = stage_slowest[index] + after
        better = ~fused & ((candidate > longest) | ~decided)
        longest = np.where(better, candidate, longest)
        decided |= ~fused
        after = np.where(fused, taus[index][:, 0] + after, stage_dispatch[index])
    control_gb = (np.zeros(V) if client_submit else
                  (constants.control_job_s * control_mb + job * status) / 1024)
    count = sum(t.shape[1] for t in tiers)
    calls = count - fused_tasks + (0 if client_submit else 2)
    lambda_usd = (gb + closer_gb + control_gb) * prices['gb_second'] + calls * prices['invocation']
    units = request_units(work, [tier.shape[1] for tier in tiers], accounting, form, terminal)
    floor = request_usd(units, prices)
    return dict(seconds=latency, job=job, usd=lambda_usd + floor, lambda_usd=lambda_usd, request_usd=floor,
                max_invocation=longest, status_tier=status, task_gb=gb, closer_gb=closer_gb,
                control_gb=control_gb, fused=fused_tasks, units=dict(zip(UNITS, units)),
                taus=taus)


def fastest_tier(constants, tiers):
    """The memory size on which one-core work takes the least time (`terms.slowdown`); the largest among equals."""
    return float(max(tiers, key=lambda tier: (-float(terms.slowdown(constants, float(tier))), tier)))


UNITS = ('s3_get', 'exchange_get', 's3_put', 'wru', 'rru')


def request_usd(units, prices):
    """The price of request units (`UNITS`): GETs of the source; GETs and PUTs of the store of the exchange
    (`terms.exchange_store_prices`); DynamoDB write and read units."""
    source, fetched, puts, wru, rru = units
    if 'exchange_get' not in prices:
        prices = terms.exchange_store_prices(prices)
    return (source * prices['s3_get'] + fetched * prices['exchange_get'] + puts * prices['exchange_put']
            + wru * prices['dynamodb_wru'] + rru * prices['dynamodb_rru'])


def stage_units(record, count, accounting, form):
    """Request units of one stage of `count` tasks: (GETs of the source, GETs of exchanged objects, PUTs, write units
    of the tasks, write units of their extra output references or None, read units), each summed over the nodes of a
    row."""
    if form:
        # the footer requests of a task's objects are made whatever its window keeps of them (`footer_gets`); the
        # share of the read its reader keeps scales the other requests
        runtime = record.get('runtime_source_gets', record['source_gets'])
        footers = np.minimum(record.get('footer_gets', 0.), runtime)
        source_gets = footers + np.ceil((runtime - footers) * record.get('read_share', 1.))
    else:
        source_gets = record['source_gets']
    each = np.zeros_like(record['rows'])
    gets = np.asarray(source_gets + each, dtype=np.float64).sum(axis=-1)
    fetched = np.asarray(record['exchange_gets'] + each, dtype=np.float64).sum(axis=-1)
    objects = record['output_objects'] + each
    if 'put_objects' in record:
        puts = np.asarray(record['put_objects'], dtype=np.float64).sum(axis=-1)
    else:
        puts = terms.output_puts(record['output_bytes'], objects, accounting.inline_output_bytes).sum(axis=-1)
    references = None
    if 'output_refs' in record:
        # a task that publishes to several consumers writes one reference per consumer
        references = accounting.wru_per_ref * np.maximum(0., record['output_refs'] - 1) * count
    return gets, fetched, puts, accounting.wru_task * count, references, accounting.rru_task * count


def request_units(work, sizes, accounting, form, terminal=None):
    """The request units (`UNITS`) of a plan's job, as `predict` bills them.

    They follow from the work records and the tasks of every stage (`sizes`); no tier assignment changes them.
    Per variant: sums over the nodes of each row (a [node] array is one row for every variant).
    """
    total = 0
    puts, fetched = float(accounting.control_puts), float(accounting.control_gets)
    wru = rru = 0.
    for w, count in zip(work, sizes):
        stage_gets, stage_fetched, stage_puts, tasks, references, reads = stage_units(w, count, accounting, form)
        total = total + stage_gets
        fetched = fetched + stage_fetched
        puts = puts + stage_puts
        wru = wru + tasks
        if references is not None:
            wru = wru + references
        rru = rru + reads
    if terminal is not None:
        fetched = fetched + terminal.get('s3_get', 0)
        puts = puts + terminal.get('s3_put', 0)
    return total, fetched, puts, wru, rru


class Floor:
    """Floors of the latency and the cost of plans on one set of constants (time form): values `predict` gives no
    tier assignment of a plan less than.

    `tiers` are the memory sizes a task may get.  A stage enters as its parts (`stage_parts`, made from its work
    record once and read by both floors and by every delivery of its plan).  Latency, term by term against `predict`:

      task      network + fixed + (w0 + core) g(M) (`terms.task_parts`): the network term, the fixed term and the
                fetched inputs do not depend on the assignment, w0 + core is not negative, and g is smallest on
                `fastest_tier`
      stage     the dispatch d0 (and d1 for one task of the first wave), no spread, and one wave whose length is
                the factor of the slowest task times the longest task; more waves and the gaps between them add
      last task a single last task that may run in the invocation that closed the stage before it (`fused_root`, or a
                root continuation): the smaller of the dispatched stage and the task in its closer (no fixed work)
      client    `answer_seconds` of the result objects; without the last record, the smaller of its two forms
      terminal  the completion seconds of a ready union, which no assignment changes

    Cost (USD):

      tasks     GB-seconds (network + fixed + (w0 + core) g(M)) M of every task: the seconds no size scales on the
                smallest size, and the one-core work on the size where g(M) M is least (a task cannot do better on
                both at once)
      last task with `fuse`, the single last task without its fixed work (it may run in its closer)
      closers   the dispatch of every stage after the first is billed on the closer's size: d0 on the smallest
                size per dispatched stage
      control   the control function for the stage seconds of the latency floor on the smallest size it may have
                (`status_mb`), and its fixed part
      calls     one invocation per task (less a fused one) and two for Lambda submission
      requests  the request units of the job, which no assignment changes (`stage_units`)

    With `room`, the seconds between the plan's latency floor and the latency a row may have, the cost floor is that
    of the rows that fast (`_gb_within`): no task of a stage may then take longer than the stage's longest task of the
    latency floor plus that room (over the factor of the slowest task), so each is billed at least the least
    GB-seconds among the sizes that keep it within this.

    The forecast of an assignment adds nothing negative to these terms, so every row made from the same work records
    is at or above both floors.  Client-side preparation time and the client's requests for the result are not part
    of them (the caller adds to a row what the selection adds).
    """

    def __init__(self, constants, tiers, *, accounting, request_wave_seconds, prices=None, control_mb=None, status_mb=None,
                 client_submit=False):
        if not terms.time_form(constants):
            raise ValueError('The floors are defined on the time form')
        self.constants, self.accounting = constants, accounting
        self.prices = prices if prices is None or 'exchange_get' in prices else terms.exchange_store_prices(prices)
        self.control_mb, self.status_mb = control_mb, status_mb
        self.client_submit = client_submit
        self.tiers = sorted(float(t) for t in tiers)
        self.tier = fastest_tier(constants, self.tiers)
        self.g = float(terms.slowdown(constants, self.tier))
        self.factor = float(getattr(constants, 'slowest', 1.))
        self.request_wave_seconds = request_wave_seconds
        self.least_answer = float(min(constants.a0, constants.a0 if constants.u0 is None else constants.u0))
        self.smallest = self.tiers[0]
        self.sizes = np.array(self.tiers)[:, None]
        self.slowdowns = np.array([float(terms.slowdown(constants, tier)) for tier in self.tiers])[:, None]
        # g(M) M of one-core work is least on this size (the smallest one as long as it has at most one core)
        self.gb_unit = min(tier * float(terms.slowdown(constants, tier)) for tier in self.tiers)

    def dispatched(self, n):
        return self.constants.d0 + min(self.constants.d1, self.constants.d1 * n)

    def stage_parts(self, n, record, previous=None):
        """What the floors read of a stage of `n` tasks, from its work record (`previous`: the record of the stage
        before it): the longest task on the fastest size, the single task in its closer, the GB-seconds of its tasks
        (with and without their fixed work), its request units, and its result objects when it is the last stage.

        A selection asks for this a thousand times, once per stage of every plan, and the record of one plan holds one
        value or one array per task.  For such a record the terms of `terms.task_parts` and `stage_units` are written
        out here (a seventh of a query's planning time went into their broadcasting); any other takes `_general_parts`.
        """
        c, limit = self.constants, self.accounting.inline_output_bytes
        source, rows, out = record['source_bytes'], record['rows'], record['output_bytes']
        fields = [record[name] for name in ('source_gets', 'exchange_gets', 'read_rounds', 'read_share', 'row_units', 'event_rows',
                                            'written_bytes', 'runtime_source_gets', 'footer_gets', 'put_objects') if name in record]
        if (getattr(c, 'k_x', None) is None or type(record['output_objects']) is not float
                or type(record.get('output_refs', 0.)) is not float
                or any(type(v) is not np.ndarray or v.shape != (n,) or v.dtype != np.float64 for v in (source, rows, out, *fields))):
            return self._general_parts(n, record, previous)
        inline = False                      # every output of the stage before it travels in its commit (terms.fetched_inputs)
        if previous is not None and 'put_objects' not in previous:
            inline = previous.get('all_inline')
            if inline is None:
                before = np.asarray(previous['output_bytes'], dtype=np.float64)
                inline = previous['all_inline'] = bool(limit > 0 and ((before > 0) & (before <= limit)).all())
        single = n == 1
        pick = (lambda v: float(v[0])) if single else (lambda v: v)
        take = lambda name, default: pick(record[name]) if name in record else default
        most, least = (max, min) if single else (np.maximum, np.minimum)
        raw, exchange, share = pick(source), pick(record['exchange_gets']), take('read_share', 1.)
        read, units, events = raw * share, take('row_units', None), take('event_rows', 0.)
        if units is None:
            units = pick(rows)
        if getattr(c, 'event_count', 'rows') == 'merged':
            if single:
                units, events = (units, 0.) if raw > 0 else (0., units)
            else:
                units, events = np.where(source > 0, units, 0.), np.where(source > 0, 0., units)
        still = c.t0 * take('read_rounds', 0.) + most(0., read - c.burst_bytes) / c.sustained_bytes_per_second
        core = c.k_byte * (read + take('written_bytes', 0.)) + c.k_row * units + c.k_event * events
        core = core + c.k_x * (0. if inline else exchange)
        whole = still + core * self.g
        runtime = take('runtime_source_gets', None)
        if runtime is None:
            runtime = pick(record['source_gets'])
        footers = least(take('footer_gets', 0.), runtime)
        asked = (runtime - footers) * share
        gets = footers + (ceil(asked) if single else np.ceil(asked))
        if 'put_objects' in record:
            puts = pick(record['put_objects'])
            puts = puts if single else float(puts.sum())
        else:
            carried = np.count_nonzero((out > 0) & (out <= limit)) if limit > 0 else 0
            puts = record['output_objects'] * (n - int(carried))
        accounting = self.accounting
        writes = float(accounting.wru_task * n)
        if 'output_refs' in record:
            writes += accounting.wru_per_ref * max(0., record['output_refs'] - 1) * n
        unscaled = (still if single else float(np.sum(still))) * self.smallest
        scaled = (core if single else float(np.sum(core))) * self.gb_unit
        return dict(n=n, slow=(whole if single else float(whole.max())) + c.w0 * self.g,
                    fused=whole if single else float(whole.min()),
                    gb=(unscaled + scaled + n * c.w0 * self.gb_unit) / 1024, gb_fused=(unscaled + scaled) / 1024,
                    units=(gets if single else float(gets.sum()), exchange if single else float(exchange.sum()), puts, writes,
                           float(accounting.rru_task * n)),
                    result_object=bool(out[0] > limit), seconds=(still, core))

    def _general_parts(self, n, record, previous=None):
        """`stage_parts` of a record of any shape the pricing takes, by the terms themselves."""
        constants = self.constants
        fetched = terms.fetched_inputs(record['exchange_gets'] + np.zeros(n), previous, self.accounting.inline_output_bytes)
        network, fixed, core = terms.task_parts(constants, n, record, fetched)
        still = network + fixed
        work = core * self.g
        unscaled = float(np.sum(still)) * self.smallest
        scaled = float(np.sum(core)) * self.gb_unit
        output = np.atleast_2d(np.asarray(record['output_bytes'], dtype=np.float64) + np.zeros(1))[:, 0]
        return dict(n=n, slow=float(np.max(still + work)) + constants.w0 * self.g, fused=float(np.min(still + work)),
                    gb=(unscaled + scaled + n * constants.w0 * self.gb_unit) / 1024, gb_fused=(unscaled + scaled) / 1024,
                    units=self.units_of(n, record),
                    result_object=bool(np.min(output) > self.accounting.inline_output_bytes),
                    seconds=(still, core) if np.ndim(still + core) < 2 else None)

    def _gb_within(self, part, room):
        """GB-seconds no row of the stage is below when its latency is at most `room` above the latency floor."""
        if part.get('seconds') is None:
            return part['gb']
        still, core = part['seconds']
        seconds = still + (core + self.constants.w0) * self.slowdowns          # [size, task]
        most = (part['slow'] + room / self.factor) * (1 + Bounds.SLACK)
        billed = np.where(seconds <= most, seconds * self.sizes, np.inf).min(axis=0) / 1024
        return float(billed.sum()) * (part['n'] / billed.size)

    def units_of(self, n, record):
        """The request units of `stage_parts` for another record of the same stage (a ready union's publishing tasks)."""
        *requests, tasks, references, reads = stage_units(record, n, self.accounting, True)
        return (*(float(np.min(value)) for value in requests), float(tasks) + (0. if references is None else float(np.min(references))),
                float(reads))

    def job(self, sizes, parts, *, fuse, terminal=None):
        """The stage seconds of the latency floor (dispatch and tasks of every stage and the closing step), without
        the client end: what the control function is billed for.  `parts` are those of the first stages (all, or
        fewer: a stage without parts counts as its dispatch and the fixed work of one task)."""
        last = len(sizes) - 1
        total = 0.
        for index, n in enumerate(sizes):
            can_fuse = bool(fuse and index and index == last and n == 1)
            if index < len(parts):
                seconds = self.dispatched(n) + self.factor * parts[index]['slow']
                total += min(seconds, parts[index]['fused']) if can_fuse else seconds
            elif not can_fuse:
                total += self.dispatched(n) + self.factor * self.constants.w0 * self.g
        if terminal is not None:
            total += float(np.min(terminal['completion_seconds']))
        return total

    def answer(self, sizes, parts, terminal=None):
        """The client end of the latency floor: `answer_seconds` of the result objects of the plan
        (`terms.result_objects`); the smaller of its two forms when the last stage has no parts yet."""
        if len(parts) != len(sizes):
            return self.least_answer
        if terminal is not None:
            objects = float(sizes[-1])
        else:
            objects = 1. if sizes[-1] == 1 and parts[-1]['result_object'] else 0.
        return float(terms.answer_seconds(self.constants, np.array([objects]))[0])

    def latency(self, sizes, parts, *, fuse, terminal=None, job=None):
        """The latency floor of a plan: `sizes` are the tasks of every stage, `parts` the parts of the first stages,
        `fuse` whether the single task of the last stage may run in its closer, `terminal` the closing step of a
        ready union (`job`: the value of `job` for the same arguments when the caller has it)."""
        if job is None:
            job = self.job(sizes, parts, fuse=fuse, terminal=terminal)
        return float(self.constants.control_job_s) + job + self.answer(sizes, parts, terminal)

    def cost(self, sizes, parts, *, fuse, terminal=None, job=None, room=None):
        """The cost floor of a plan (USD) from the parts of its first stages (all of them, or fewer: a stage without
        parts counts as the fixed work, the invocation and the task units of each of its tasks); with `room`, of its
        rows that are at most this many seconds above its latency floor."""
        accounting, prices = self.accounting, self.prices
        last = len(sizes) - 1
        gb = 0.
        tasks = 0
        units = [0., float(accounting.control_gets), float(accounting.control_puts), 0., 0.]
        for index, n in enumerate(sizes):
            can_fuse = bool(fuse and index and index == last and n == 1)
            if index < len(parts):
                part = parts[index]
                gb += part['gb_fused'] if can_fuse else part['gb'] if room is None else self._gb_within(part, room)
                units = [a + b for a, b in zip(units, part['units'])]
            else:
                if not can_fuse:
                    gb += n * self.constants.w0 * self.gb_unit / 1024
                units[3] += accounting.wru_task * n
                units[4] += accounting.rru_task * n
            if index and not can_fuse:
                gb += self.dispatched(n) * self.smallest / 1024
            tasks += n - (1 if can_fuse else 0)
        if terminal is not None:
            units[1] += float(np.min(terminal.get('s3_get', 0)))
            units[2] += float(np.min(terminal.get('s3_put', 0)))
        if job is None:
            job = self.job(sizes, parts, fuse=fuse, terminal=terminal)
        if not self.client_submit:
            gb += (self.constants.control_job_s * self.control_mb + job * self.status_mb) / 1024
            tasks += 2
        return gb * prices['gb_second'] + tasks * prices['invocation'] + request_usd(units, prices)

    def of_work(self, sizes, work):
        """The parts of the first stages of a plan from their work records."""
        return [self.stage_parts(sizes[index], record, work[index - 1] if index else None) for index, record in enumerate(work)]


def latency_floor(sizes, work, constants, *, tier, fuse, accounting, request_wave_seconds, terminal=None):
    """`Floor.latency` of one plan on the memory size `tier` (the fastest of the sizes a task may get)."""
    rule = Floor(constants, [tier], accounting=accounting, request_wave_seconds=request_wave_seconds)
    return rule.latency(sizes, rule.of_work(sizes, work), fuse=fuse, terminal=terminal)


class Bounds:
    """What the rows priced so far say about the plans not yet evaluated, for a selection that takes the cheapest
    row whose compared latency is within `factor` times the smallest one (pipeline.Planner.select).

      fastest   the smallest compared latency of the priced rows
      limit     factor x fastest: a plan whose latency floor is above it has no row inside the final bound (the final
                smallest latency is not above `fastest`) and no fastest row
      cheapest  with `costs`: the least cost among the priced rows that are inside the final bound whatever the
                other plans turn out to be.  The final smallest latency is not below the smaller of `fastest` and the
                smallest latency floor of the plans not yet evaluated (`open`), so a row within `factor` times that
                value stays inside.  A plan whose cost floor is above `cheapest` has no row that is the cheapest
                inside the bound; when its latency floor is also above `fastest` it has no fastest row either.

    A plan `excluded` by its floors therefore changes neither the smallest latency nor the cheapest row inside the
    bound: the selection over the remaining rows is the selection over all rows.  The cheapest row inside the bound
    is also within the limit, so a plan is excluded as well when its rows within the limit cost more than `cheapest`.
    `SLACK` is the relative room left for rounding between a floor and the value it is compared with.
    """
    SLACK = 1e-6

    def __init__(self, factor, *, costs=True):
        self.factor, self.costs = float(factor), costs
        self.fastest, self.limit, self.cheapest = np.inf, np.inf, None
        self._seconds, self._least = np.empty(0), np.empty(0)          # by latency: the rows, the least cost up to each

    def add(self, seconds, usd):
        """Newly priced rows: their compared latency and their cost."""
        seconds = np.asarray(seconds, dtype=np.float64)
        if seconds.size:
            self.fastest = min(self.fastest, float(seconds.min()))
            # the least cost up to a row stands for the rows before it as well: only the least matters
            seconds, usd = np.concatenate([self._seconds, seconds]), np.concatenate([self._least, np.asarray(usd, dtype=np.float64)])
            order = np.argsort(seconds, kind='stable')
            self._seconds, self._least = seconds[order], np.minimum.accumulate(usd[order])

    def open(self, next_floor):
        """Before a batch of plans: `next_floor` is the smallest latency floor of the plans not yet evaluated.
        False when that plan, and so every plan after it, is above the limit."""
        self.limit = self.factor * self.fastest * (1 + self.SLACK)
        if next_floor > self.limit:
            return False
        self.cheapest = None
        if self.costs:
            inside = int(np.searchsorted(self._seconds, self.factor * min(self.fastest, next_floor), side='right'))
            if inside:
                self.cheapest = float(self._least[inside - 1])
        return True

    def excluded(self, floors):
        """Why no row with these floors is selected or is the fastest row ('latency', 'cost'), or None.
        `floors`: (latency floor, function giving the cost floor of all rows or, with `room`, of the rows at most
        that many seconds above the latency floor)."""
        least, cost = floors
        if least > self.limit:
            return 'latency'
        if self.cheapest is not None and least > self.fastest:
            most = self.cheapest * (1 + self.SLACK)
            if cost() > most or cost(room=self.limit - least) > most:
                return 'cost'
        return None


def in_floor_order(items, tighten, evaluate, price, bounds, *, first_batch=8):
    """Evaluate plans in the order of their latency floors, a batch at a time, until the next floor is above the limit.

    `items` are (latency floor, position, plan) tuples with the floor of the plan's first stage.  The first time a plan
    is the next one, `tighten(item)` makes the records of all its stages and returns its larger latency floor (None:
    the plan is left out), and the plan goes back in line with it; the second time `evaluate(item)` evaluates it.  So
    plans are priced in the order of the floors of all their stages: the smallest latency is among the first of them,
    and the smallest floor of the plans still in line, which `bounds` reads, is close to it.
    `price()` returns (rows, compared latencies, costs) of the plans evaluated since the last call.  The first batch
    holds `first_batch` plans and every later one twice the one before, so the limit follows the prices closely where
    it matters and few calls price many plans.  Returns (rows in the order they were priced, plans left out at the end).
    """
    line = [(floor, position, False, plan) for floor, position, plan in items]
    heapify(line)
    rows, waiting, size = [], 0, first_batch
    while True:
        going = bool(line) and bounds.open(line[0][0])
        if waiting and (waiting == size or not going):
            fresh, seconds, usd = price()
            rows.extend(fresh)
            bounds.add(seconds, usd)
            waiting, size = 0, 2 * size
            continue                    # the prices move the limit: look at the next plan again
        if not going:
            return rows, len(line)
        floor, position, tight, plan = heappop(line)
        if not tight:
            floor = tighten((floor, position, plan))
            if floor is not None:
                heappush(line, (floor, position, True, plan))
        elif evaluate((floor, position, plan)):
            waiting += 1


class Pricing:
    """Price requests of many plans; plans with the same stage sizes are priced in one `predict` call.

    `add` takes what `predict` takes for one plan and a function that turns the priced
    variants into result rows; `run` prices the requests and returns the rows in the order
    the requests were added.
    """
    KEYS = ('rows', 'source_bytes', 'source_gets', 'exchange_gets', 'request_waves', 'output_bytes', 'output_objects',
            'output_transfer_seconds', 'put_objects', 'read_rounds', 'row_units', 'event_rows', 'written_bytes',
            'runtime_source_gets', 'read_share', 'footer_gets')
    USED = KEYS + ('output_refs',)

    def __init__(self, constants, **common):
        self.constants, self.common, self.jobs = constants, common, []

    def add(self, tiers, work, finish, *, fused_root, terminal=None):
        self.jobs.append((tiers, work, finish, fused_root, terminal))

    def run(self):
        groups = {}
        for position, (tiers, work, _, fused_root, terminal) in enumerate(self.jobs):
            key = (tuple(t.shape[1] for t in tiers), fused_root, None if terminal is None else tuple(sorted(terminal)),
                   tuple(tuple(sorted(name for name in w if name in self.USED)) for w in work))
            groups.setdefault(key, []).append(position)
        priced = [None] * len(self.jobs)
        for (sizes, fused_root, terminal_keys, _), members in groups.items():
            jobs = [self.jobs[m] for m in members]
            counts = [job[0][0].shape[0] for job in jobs]
            if len(jobs) == 1:
                tiers, work, terminal = jobs[0][0], jobs[0][1], jobs[0][4]
            else:
                tiers = [np.concatenate([job[0][level] for job in jobs]) for level in range(len(sizes))]
                work = []
                for level, size in enumerate(sizes):
                    stacked = {}
                    for name in jobs[0][1][level]:
                        if name not in self.USED:
                            continue        # a work record also carries values other steps read (narrowed rows)
                        values = [job[1][level][name] for job in jobs]
                        if name in self.KEYS:
                            stacked[name] = np.concatenate([np.broadcast_to(np.asarray(v, dtype=np.float64), (n, size))
                                                            for v, n in zip(values, counts)])
                        else:       # one number per plan (output_refs)
                            stacked[name] = np.repeat(np.asarray(values, dtype=np.float64), counts)
                    work.append(stacked)
                terminal = None
                if terminal_keys is not None:
                    terminal = {name: np.repeat(np.asarray([job[4][name] for job in jobs], dtype=np.float64), counts)
                                for name in terminal_keys}
            out = predict(tiers, work, self.constants, fused_root=fused_root, terminal=terminal, **self.common)
            start = 0
            for member, count in zip(members, counts):
                priced[member] = {name: out[name][start:start + count] for name in ('seconds', 'usd', 'max_invocation')}
                start += count
        rows = []
        for (_, _, finish, _, _), result in zip(self.jobs, priced):
            rows.extend(finish(result))
        self.jobs = []
        return rows
