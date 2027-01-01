from . import join_control
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

from planner_fast import join
from planner_fast import model_struct as ms
from planner_fast.shape_arrays import ShapeArr, aggregate_shape
from vivace.observation_exec import compact_join, leaf_batching


def rebind(c):
    """Change the key-to-time payload and the reducer prefix only."""
    root = join_control.shift(c.plan, "C")
    assert root and root.interface == c.plan.interface
    execution = dict(c.execution)
    execution["key_exchange"] = dict(execution["key_exchange"], measurement="C")
    return replace(
        c,
        plan=root,
        compilation=replace(c.compilation, plans=[root]),
        execution=execution,
        estimate=dict(c.estimate, plan_id=root.fingerprint),
    )


def explicit_id(p, plan):
    old = join.engine_template(p, plan.extra["parent"])
    return rebind(old).plan.fingerprint


def materialize(p):
    c = p.materialize()
    return rebind(c) if p.selected.plan.extra.get("transport") == "clipped" else c


def _cover(S, request, parts):
    """One intersecting pair contributes at most one clipped piece to each time slice.

    Keep the smallest stored all-key pair bound covering each slice. An
    interval can span the entire slice without a single internal endpoint.
    The number of distinct times cannot cap the number of matching pairs.
    """
    origin = join._sketches(S, request)
    source = request["left_source"]
    us = join.engine().source_stats.epoch_us
    start = us(source["start"])
    end = us(source["end"])
    cuts = [start + (end - start) * j // parts for j in range(parts + 1)]
    records = [
        (r["bounds"], float(np.sum(r["join_upper"])))
        for r in origin["windows"].values()
        if r["right_sha256"] == request["right_source"]["sha256"]
    ]

    def guard(a, b):
        return min(j for (lo, hi), j in records if lo <= a and b <= hi)

    return np.array([guard(a, b) for a, b in zip(cuts, cuts[1:])], dtype=float)


def _by_owner(S, x):
    request = x["request"]
    right = x["right"]
    shape = x["shape"]
    sketch = join._window_sketch(S, request)
    assert sketch is not None
    whole = np.minimum(shape.joined_guard, join._range_upper(sketch, sketch["join_upper"], right.cuts))
    # At a cut an order can have only one qualifying customer intersection,
    # since each side's history is disjoint and the join key is immutable.
    source = join.engine().source_stats.load_source_stats(S.directory, request["left_source"]["sha256"])
    saved = source["join_key_sketches"][request["affinity"]["partition_field"]]
    proof = next(v for v in saved.values() if v.get("window") == sketch["window"])
    assert len(proof["buckets"]) == len(sketch["lo"]) and proof["identity_columns"]
    ids = join._range_upper(
        sketch,
        np.array([b["identities"] for b in proof["buckets"]], dtype=float),
        right.cuts,
    )
    return whole, whole + np.minimum(ids, whole) * (x["parts"] - 1)


def _time_memory(S, raw, plan, received):
    """Run the same structural work rule as a raw single-source time reducer.

    Input cardinality and output timestamps are distinct. Only the latter
    may use the source endpoint histograms after an aligned join. The prefix
    through the join and selection is evaluated at the key owner.
    """
    x = plan.extra
    q = S.c.query
    node = raw.children[0]
    ops = q.ops
    assert [a.rule for a in node.actions] == ["MERGE", "LIFT", "FINALIZE", "LIFT"]
    event = node.actions[1]
    assert event.at == 2 and ops[event.at].kind == "at" and ops[event.at].aggregate == "sum"
    assert node.children[0].interface.summary is None and node.children[0].interface.prefix == 2
    t = x["parts"]
    starts = np.arange(t, dtype=np.int64)
    w = x["widths"]
    endpoints = np.minimum(2 * received, join._piece_events(S, x["request"], t) + 2)
    group = np.ones(t)
    shape = ShapeArr(
        received,
        endpoints,
        received,
        group,
        endpoints,
        True,
        np.minimum(received, endpoints),
    )
    after = aggregate_shape(shape, ops[2])
    memo = dict(shapes=[None, None, shape, after, aggregate_shape(after, ops[3])])
    # The projected wire widths are bounded by the original joined row,
    # the existing fixed-width step state, and the final scalar.
    widths = ms._Widths([None, None, w["joined"], w["state"], w["scalar"]])
    widths.domains = tuple(None for _ in widths)
    width = SimpleNamespace(widths=lambda *args: widths)
    # Children can be represented by their total rows for the ready-input
    # path. Every key sender has the same width. No columnar state decoder.
    children = SimpleNamespace(
        sent=received,
        wire=np.full(t, w["joined"]),
        unknown=False,
        wire_reasons=False,
        count_value=False,
    )
    act_bytes = leaf_batching.event_state_row_bytes(SimpleNamespace(query=q), event)
    rule = SimpleNamespace(
        actions=node.actions,
        interface=node.interface,
        summary=node.interface.summary,
        transition=False,
        position=4,
        child_interface=node.children[0].interface,
        events=[event],
        event_bytes={2: act_bytes},
        completion=None,
        partial_position=None,
    )
    result = ms.node_quantities(
        rule,
        q,
        shape,
        time_bits=np.full(t, 64),
        time_scale=1_000_000,
        children=children,
        starts=starts,
        width=width,
        is_root=False,
        kernel_bytes=S.kb,
        runtime_bytes=S.runtime,
        memo=memo,
    )
    assert not result.unbounded.any()
    assert np.array_equal(result.received, received)
    assert np.all(result.sent == 1)
    # Even omitting all payload bytes, the memory formula charges the row and
    # two endpoint records when lifting a received interval.
    assert np.all(result.envelope >= S.runtime + 3 * S.kb["merge"] * received)
    return result


def _candidate(p, parent):
    S = p.join_setup
    prev = parent.extra
    base = join.engine_template(p, parent)
    req = prev["request"]
    q = p.condition.query
    parts = prev["parts"]
    contract = compact_join.derive(
        q,
        base.compilation.analysis,
        req["left_source"],
        req["right_source"],
        req["affinity"],
    )
    raw = join_control.controlled(base.plan, "C", q, parts, contract)
    assert raw.fingerprint == rebind(base).plan.fingerprint
    assert all(
        r.interface == u.interface and r.actions[2:] == u.actions[1:]
        for r, u in zip(raw.children, base.plan.children, strict=True)
    )
    x = {
        key: prev[key]
        for key in [
            "join",
            "request",
            "ownership",
            "kind",
            "parts",
            "roles",
            "left",
            "right",
            "shape",
            "widths",
            "leaf_levels",
            "source_bytes",
            "engine_template",
        ]
    }
    x.update(transport="clipped", intervention="C", parent=parent, raw_plan=raw.fingerprint)
    out = replace(parent, variants=None, extra=x)
    whole, send = _by_owner(S, x)
    receive = _cover(S, req, parts)
    x.update(unsplit=whole, sent_bound=send, received_bound=receive)
    red = _time_memory(S, raw, out, receive)
    # Same join as before, now retain the joined rows and their clipped copies.
    right = x["right"]
    w = x["widths"]
    guard = x["shape"].received_guard
    fields = dict(
        read_decode=right.decoded * w["decoded"]["right"],
        merge=guard * w["left"],
        timeline_cleanup=whole * w["joined"],
        encode=(whole + send) * w["joined"],
    )
    rows = dict(
        read_decode=right.decoded,
        merge=guard,
        timeline_cleanup=whole,
        encode=whole + send,
    )
    key = dict(
        kind="other",
        rows=0.0,
        payload=sum(fields.values()),
        workspace=join._workspace(S, *rows.values()),
    )
    # Keep the original process-floor and continuation checks. Pass the
    # operator-derived workspace once, with no state-input row coefficient.
    timework = dict(
        kind="time",
        rows=np.zeros(parts),
        payload=red.envelope - S.runtime,
        workspace=np.zeros(parts),
    )
    x["features"] = [prev["features"][0], key, timework, prev["features"][-1]]
    x["memory"] = [
        prev["memory"][0],
        join._memory(S, rows, fields),
        red.envelope,
        prev["memory"][-1],
    ]
    orig = prev["population"]
    keypop = orig[1].copy()
    keypop.update(sent=send, rows=keypop["rows"] - keypop["sent"] + send)
    pop = [orig[0], keypop, dict(rows=receive + 1.0), orig[-1]]
    x["population"] = pop
    # Source input work is identical. Use the declared row volumes, never
    # the state-specific uniform distribution of deltas or measured bytes.
    price_rows = [
        prev["work"][0]["rows"],
        keypop["rows"],
        receive + 1.0,
        prev["work"][-1]["rows"],
    ]
    x["work"] = join._work(S, out, pop, price_rows)
    ranked = join._rows(S, out)
    assert np.array_equal(
        x["admission"]["round"]["own"][2] - S.constants["round"]["active_runtime_floor_bytes"],
        red.envelope - S.runtime,
    )
    return out, ranked
