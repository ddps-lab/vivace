"""Local feasibility/cost counterfactual for ready inputs at a scalar root.
Uses only the bounds known before execution. The original planner code is read-only.
The resident window applies only to the memory side of admission and memory tiers.
"""

from dataclasses import replace
import numpy as np
from .rules import ex, feature, short
from planner_fast import join
from planner_fast import model_enum as me


def terminal(q, plan):
    """The last worker reads independently completed, disjoint pieces of the input of one terminal aggregate.
    No state join, cross-piece elimination, time alignment, or initial ordering is needed at this boundary.
    """
    t = plan.extra
    if "colocated" in t or len(plan.levels) < 2:
        return None
    if "join" in t:
        if t.get("transport") not in ("markers", "history"):
            return None
        c = t["engine_template"].plan
        r = c
        pred = list(r.children)
        assert len(pred) == plan.levels[-2].count
        assert t["kind"] == "range" and all(x.interface == pred[0].interface for x in pred)
        prev = pred[0]
    elif "exchange" in t:
        r = plan.shape.root
        prev = plan.shape.reducer
    else:
        r = plan.shape.levels[-1]
        prev = plan.shape.levels[-2]
    j = len(q.ops) - 1
    if not (
        prev.interface.summary is None
        and not prev.interface.deferred
        and prev.interface.prefix == j
        and r.interface.summary is None
        and r.interface.prefix == j + 1
        and not r.interface.deferred
        and [a.rule for a in r.actions] == ["MERGE", "LIFT", "FINALIZE"]
        and all(a.at == j for a in r.actions[1:])
    ):
        return None
    sig = tuple((op.kind, op.aggregate, op.by) for op in q.ops)
    if (
        j >= 1
        and sig[-1] == ("fold", "max", "all")
        and sig[-2] in (("at", "sum", "all"), ("at", "count_all", "all"))
    ):
        return "maximum"
    if (
        "join" in t
        and t.get("transport") == "markers"
        and sig[-2:] == (("fold", "count", "key"), ("reduce", "count", "all"))
    ):
        return "count"
    if j >= 1 and sig[-2:] == (("fold", "count", "key"), ("reduce", "mean", "all")):
        return "mean"
    if j >= 1 and sig[-1] == ("rank", "", "all") and sig[0] == ("fold", "stats", "key"):
        return "topk"
    return None


def resident(total, per_object, slots):
    # Upper bounds from the catalog (not row counts observed in previous trials).
    v = np.asarray(per_object).reshape(-1)
    assert len(v) and slots > 0 and np.isfinite(v).all() and min(v) >= 0
    assert total >= 0 and np.isfinite(total)
    return min(float(total), float(np.sort(v)[-slots:].sum()))


def patch_ordinary(p, old, slots):
    z = replace(old, variants=None, extra=old.extra.copy(), quant=list(old.quant))
    original = z.quant[-1]
    incoming = float(original.received[0])
    per_object = z.quant[-2].sent
    assert len(per_object) == z.levels[-2].count
    assert z.levels[-1].count == 1
    assert np.isfinite(incoming) and np.all(np.isfinite(original.envelope))
    assert np.isclose(incoming, np.sum(per_object)) and not np.any(original.completion)
    assert not np.any(original.extra["held_partial_bytes"])
    assert not np.any(original.extra["read_payload"])
    assert not np.any(original.extra.get("cleanup_payload", 0))
    held = resident(incoming, per_object, slots)
    q = original
    # The only variable workspace is for the buffered merge inputs. The scalar output,
    # runtime, worker's base memory footprint, and possible predecessor in the same invocation are retained.
    fixed = p.runtime_bytes + q.sent * p.kernel_bytes["encode"] + q.extra.get("encode_payload", 0)
    merge = q.extra.get("merge_payload", 0) + incoming * p.kernel_bytes["merge"]
    assert np.allclose(q.envelope, fixed + merge)
    ratio = held / incoming if incoming else 1.0
    peak = fixed + ratio * merge
    assert np.all(peak <= q.envelope + 0.001)
    z.quant[-1] = replace(original, envelope=peak)
    # Without certified widths the planner uses the enumeration memory
    # on an uncertified node or a fused predecessor. Change the ready input
    # table buffers on that path only; keep the other retained memory.
    basis = "declared"
    if not original.has_payload:
        child, ct = z.cost[-2:]
        model = p.condition.model
        allbytes = float(np.sum(child.bytes))
        buf = ct.extra["input_buffers"]
        assert np.allclose(buf, allbytes * model.merge_buffer_copies)
        live = resident(allbytes, child.bytes, slots) * model.merge_buffer_copies
        newresident = ct.resident - (buf - live) * model.memory_coefficients[0]
        assert np.all(newresident >= model.base_memory_bytes - 1e-3)
        observer = ct.envelope
        if observer is not None:
            assert z.rules[-1].observer
            rate = me.engine().observer_memory.OBSERVER_BYTES_PER_ROW[model.observer_decode]
            allrows = float(np.sum(child.rows))
            obsrows = resident(allrows, child.rows, slots)
            observer = observer - (allrows - obsrows) * rate
            assert np.all(observer >= model.base_memory_bytes - 1e-3)
        mem = newresident if observer is None else np.maximum(newresident, observer)
        z.cost = z.cost[:]
        z.cost[-1] = replace(
            ct,
            resident=newresident,
            memory=mem,
            envelope=observer,
            extra=dict(ct.extra, input_buffers=np.full_like(buf, live)),
        )
        basis = "fallback" if np.any(q.unbounded) else "rows"
    else:
        assert not np.any(original.unbounded)
    note = dict(
        total=incoming,
        held=held,
        objects=len(per_object),
        workspace_before=float(q.envelope[0]),
        workspace_after=float(peak[0]),
        basis=basis,
    )
    # Keep original.received and the I/O and CPU estimates for the entire input.
    # A ready-union memory floor also refers to a live table, not the bytes read over time.
    if "exchange" in z.extra:
        admitted = ex._admit(p, z)
        if admitted is not None and len(admitted):
            work = ex._work(p, z)
            output = ex._narrow(p, z, work) if p.row_bounds == "declared_v2" else None
            ex._request(p, z, work, output, admitted)
    else:
        levels = p._admission_levels

        def adjusted(plan):
            lv = levels(plan)
            assert plan is z
            if "union_bytes" in lv[-1]:
                lv[-1]["union_bytes"] = lv[-1]["union_bytes"] * ratio
            return lv

        assert "_admission_levels" not in p.__dict__
        p._admission_levels = adjusted
        try:
            p._rows(z)
        finally:
            del p._admission_levels
    assert (z.quant[-1].received == original.received).all()
    return z, note


def patch_join(p, old, slots):
    S = p.join_setup
    t = old.extra
    z = replace(old, variants=None, extra=t.copy())
    x = z.extra
    x.pop("continuation", None)
    x["memory"] = list(t["memory"])
    total = float(t["root_rows"][0])
    per_object = t["ready_upper"]
    assert len(per_object) == z.levels[-2].count
    held = resident(total, per_object, slots)
    scalar = x["widths"]["scalar"]
    original = t["memory"][-1]
    timed = t["transport"] == "history"
    if timed:
        assert x["roles"] == ["producer", "key", "time", "root"]
        width = 3 * scalar
    else:
        assert t["transport"] == "markers" and x["roles"] == ["producer", "key", "root"]
        raw = x["request"]["width_contracts"]["left"]["columns"]["orderkey"]
        width = scalar + len('{"key":""}') + raw["exact"]["numerator_digits"] + scalar

    def quantities(num):
        n = np.array([num])
        clean = n if timed else 1.0
        row_terms = dict(read_decode=0.0, merge=n, timeline_cleanup=clean, encode=1.0)
        payload = dict(
            read_decode=0.0,
            merge=n * width,
            timeline_cleanup=clean * (width if timed else scalar),
            encode=scalar,
        )
        m = join._memory(S, row_terms, payload)
        return m, dict(
            kind="other",
            rows=0.0,
            payload=join._sum4(0.0, payload["merge"], payload["timeline_cleanup"], scalar),
            workspace=join._workspace(S, 0.0, n, clean, 1.0),
        )

    was, features = quantities(total)
    assert np.allclose(original, was)
    x["memory"][-1], active = quantities(held)
    before = float(was[0])
    after = float(x["memory"][-1][0])
    if timed:
        x["features"] = list(t["features"])
        for key in ["payload", "workspace"]:
            assert np.allclose(t["features"][-1][key], features[key])
        x["features"][-1] = active
        const = S.constants["round"]

        def own(xx):
            return join._temporal_own_bytes([xx], const["constants"], const["active_runtime_floor_bytes"])[
                0
            ][0]

        before = float(own(features))
        after = float(own(active))
    assert after <= before + 0.001
    note = dict(
        total=total,
        held=held,
        objects=len(per_object),
        workspace_before=before,
        workspace_after=after,
    )
    rows = join._rows(S, z)
    assert x["work"] is t["work"] and x["population"] is t["population"]
    assert np.all(x["root_rows"] == t["root_rows"])
    return z, note, rows


def reprice(p, plans, origrows, slots):
    """Substitute streamed implementations only where the corresponding algebra is supported."""
    prior = p.pricing
    p.pricing = None
    altered = {}
    newrows = []
    notes = {}
    try:
        for i, old in enumerate(plans):
            target = terminal(p.condition.query, old)
            if not target:
                continue
            if "join" in old.extra:
                z, note, rows = patch_join(p, old, slots)
                newrows.extend(rows)
            else:
                z, note = patch_ordinary(p, old, slots)
            assert short(feature(z, p.condition.query)) == short(feature(old, p.condition.query))
            assert old.levels == z.levels
            altered[i] = z
            notes[i] = dict(note, kernel=target)
        if p.pricing is not None:
            newrows.extend(p.pricing.run())
    finally:
        p.pricing = prior
    pool = [altered.get(i, m) for i, m in enumerate(plans)]
    # Preserve the original planner's tie order across structural candidates.
    if not notes:
        return pool, origrows, notes
    which = {id(z): i for i, z in enumerate(pool)}
    dropped = {id(plans[i]) for i in notes}
    rows = [r for r in origrows if id(r.plan) not in dropped] + newrows
    assert all(id(r.plan) in which for r in rows)
    positions = {id(z): i for i, z in enumerate(plans)}

    def assignment(r):
        return (
            tuple(t[r.variant].tobytes() for t in r.plan.variants.tiers),
            r.delivery,
            r.label.endswith("+root_continuation"),
        )

    booked = {(positions[id(r.plan)], assignment(r)): r for r in origrows if id(r.plan) in dropped}
    matched = 0
    for r in newrows:
        k = (which[id(r.plan)], assignment(r))
        if k in booked:
            a = booked[k]
            assert np.allclose(
                (a.seconds, a.usd, a.max_invocation),
                (r.seconds, r.usd, r.max_invocation),
                rtol=1e-11,
                atol=1e-12,
            )
            matched += 1
    if slots > 10000:
        assert len(newrows) == len(booked) == matched, (
            len(newrows),
            len(booked),
            matched,
        )
    rows.sort(key=lambda r: which[id(r.plan)])
    return pool, rows, notes
