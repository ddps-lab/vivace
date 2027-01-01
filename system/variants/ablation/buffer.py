"""Peak simultaneously resident state for a streamed reducer."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from planner_fast import join, exchange as ex
from vivace.observation_exec import leaf_batching


def cap2(v):
    return 1 << int(max(1, int(v)) - 1).bit_length()


def allocated(states):
    # C++ array of 32-byte records and uint32 slots. At reallocation, count
    # the old and new capacities together. One extra possible insert is tested
    # before probing even if it updates an existing timestamp.
    arr = np.asarray(states)

    def bound(d):
        return 32 * (cap2(d) + cap2(d) // 2) + 4 * (max(256, cap2((10 * (int(d) + 1) + 6) // 7)) * 3 // 2)

    return np.array([bound(d) for d in arr], dtype=float)


def envelope(kb, slots, piece, points, payload, event_width, state_width, scalar, style):
    # Each piece belongs to one sender and one time reducer. The output is one scalar.
    assert np.all(piece <= slots) and np.all(points <= 2 * slots + 2)
    m = kb["merge"]
    end = kb["encode"] + scalar
    acc = points * (m + event_width)
    if style == "slice":
        return np.maximum(
            piece * (3 * m + payload) + acc,
            acc + points * (kb["timeline_cleanup"] + state_width) + end,
        )
    if style == "update":
        return piece * (m + payload) + acc + end
    if style == "packed":
        return piece * (m + payload) + allocated(points) + end
    if style == "append":
        return piece * (3 * m + payload) + allocated(points) + end
    raise ValueError(style)


def adjust_join(p, z, style):
    from . import row_join

    x = z.extra
    S = p.join_setup
    assert x["transport"] == "clipped" and x["roles"] == [
        "producer",
        "key",
        "time",
        "root",
    ]
    q = p.condition.query
    b = x["engine_template"].plan
    node = b.children[0]
    assert [o.rule for o in node.actions] == ["MERGE", "LIFT", "FINALIZE", "LIFT"]
    assert all(c.interface.summary is None and c.interface.prefix == 2 for c in node.children)
    assert [(a.kind, a.aggregate, a.by) for a in q.ops[2:]] == [
        ("at", "sum", "all"),
        ("fold", "max", "all"),
    ]
    w = x["widths"]
    t = x["parts"]
    recv = x["received_bound"]
    frag = np.minimum(recv, x["unsplit"].max())
    points = np.minimum(2 * recv, join._piece_events(S, x["request"], t) + 2) + 2
    eb = leaf_batching.event_state_row_bytes(SimpleNamespace(query=q), node.actions[1])
    raw, en = x["memory"][2], x["features"][2]
    previous = row_join._time_memory(S, b, z, recv)
    assert np.allclose(raw, previous.envelope)
    assert np.allclose(points * eb, previous.extra["events"]["retained_bytes"])
    assert np.allclose(previous.extra["events"]["merge"], recv * 3 + points)
    live = envelope(S.kb, recv, frag, points, w["joined"], eb, w["state"], w["scalar"], style)
    changed = dict(x, memory=x["memory"][:], features=x["features"][:])
    changed.pop("continuation", None)
    # The time-stage feature uses the existing derived structural workspace, exactly like row_join._candidate.
    assert np.all(en["rows"] == 0.0) and np.all(en["workspace"] == 0.0)
    changed["memory"][2] = S.runtime + live
    changed["features"][2] = dict(en, payload=live)
    alt = replace(z, extra=changed, variants=None)
    new = join._rows(S, alt)
    assert alt.extra["work"] is x["work"] and alt.extra["population"] is x["population"]
    for i in (0, 1, 3):
        assert np.allclose(x["admission"]["round"]["own"][i], alt.extra["admission"]["round"]["own"][i])
    assert np.allclose(
        live + S.constants["round"]["active_runtime_floor_bytes"],
        alt.extra["admission"]["round"]["own"][2],
    )
    return (
        alt,
        new,
        dict(
            input_bounds=recv.tolist(),
            object_bound=frag.tolist(),
            event_bound=points.tolist(),
            owner_bounds=x["unsplit"].tolist(),
            memory_before=raw.tolist(),
            delta_record_bytes=eb,
            joined_row_bytes=w["joined"],
        ),
    )


def admission(p, z, mode):
    x = z.extra
    assert x["transport"] == "clipped" and "exchange" in x
    red = z.quant[1]
    assert not red.extra["events"]["released"]
    assert np.all(red.sent == 1)
    act = z.shape.reducer.actions
    assert [r.rule for r in act] == ["MERGE", "LIFT", "FINALIZE", "LIFT"]
    ops = p.condition.query.ops
    a = act[1]
    assert ops[a.at].kind == "at" and ops[a.at].by == "all" and ops[a.at].aggregate in ("sum", "count_all")
    assert ops[act[3].at].kind == "fold" and ops[act[3].at].aggregate == "max"
    idx = x["exchange"]
    n = red.received
    b = np.maximum.reduceat(x["clipped"][idx.order], idx.starts)
    assert np.array_equal(np.add.reduceat(x["clipped"][idx.order], idx.starts), n)
    ep = red.extra["shapes"][a.at].endpoints
    points = np.minimum(2 * n, ep) + 2
    size = leaf_batching.event_state_row_bytes(SimpleNamespace(query=p.condition.query), a)
    assert np.allclose(points * size, red.extra["events"]["retained_bytes"])
    assert np.allclose(red.extra["events"]["merge"], 3 * n + points)
    assert not np.any(red.extra["held_partial_bytes"]) and not np.any(red.extra["read_payload"])
    if red.has_payload:
        mask = n > 0
        w = np.divide(red.extra["merge_payload"], n, out=np.zeros_like(n), where=mask)
        cw = np.divide(
            red.extra["cleanup_payload"],
            red.completion,
            out=np.zeros_like(n),
            where=red.completion > 0,
        )
        sc = red.extra["encode_payload"]
    else:
        w = cw = sc = 0.0
    dest = envelope(p.kernel_bytes, n, b, points, w, size, cw, sc, mode)
    # Where the base estimator cannot certify a byte width, preserve the more
    # conservative original estimate as well. Only the upper bound is changed.
    other = replace(z, extra=dict(x), quant=z.quant[:], variants=None)
    other.quant[1] = replace(red, envelope=p.runtime_bytes + dest)
    if np.any(red.unbounded):
        assert np.all(red.unbounded)
        cost = z.cost[1]
        guard = np.maximum(cost.memory, p.runtime_bytes + dest)
        obs = np.maximum(guard, cost.envelope) if cost.envelope is not None else guard
        other.cost = z.cost[:]
        other.cost[1] = replace(cost, memory=guard, envelope=obs)
    admitted = ex._admit(p, other)
    if admitted is not None and len(admitted):
        work = ex._work(p, other)
        assert np.all(work[1]["rows"] >= n)
        work[0]["narrowed"] = (
            other.cost[0].kernel_input_rows,
            other.cost[0].serialized,
        )
        work[1]["narrowed"] = (other.cost[1].decoded, other.cost[1].rows)
        work[2]["narrowed"] = (other.cost[2].decoded, other.cost[2].rows)
        ex._request(p, other, work, other.cost[2].rows, admitted)
    return other
