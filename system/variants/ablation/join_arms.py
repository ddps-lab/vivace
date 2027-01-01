from . import join_control
from dataclasses import replace
import numpy as np
from planner_fast import join
from vivace.observation_exec import compact_join
from . import row_join


def shifted(p, src, tag):
    c = join.engine_template(p, src)
    x = src.extra
    req = x["request"]
    q = p.condition.query
    rule = compact_join.derive(
        q,
        c.compilation.analysis,
        req["left_source"],
        req["right_source"],
        req["affinity"],
    )
    top = join_control.controlled(c.plan, tag, q, x["parts"], rule)
    exe = dict(c.execution, key_exchange=dict(c.execution["key_exchange"], measurement=tag))
    return replace(
        c,
        plan=top,
        compilation=replace(c.compilation, plans=[top]),
        execution=exe,
        estimate=dict(c.estimate, plan_id=top.fingerprint),
    )


def offload(p, src, tag):
    S = p.join_setup
    if tag == "C":
        # Let the original structural rule charge ready rows and both endpoints.
        z, rows = row_join._candidate(p, src)
        z.extra["engine_template"] = row_join.rebind(join.engine_template(p, src))
        assert z.extra["engine_template"].plan.fingerprint == z.extra["raw_plan"]
        return z, rows
    prev = src.extra
    x = {
        k: prev[k]
        for k in (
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
        )
    }
    x.update(
        parent=src,
        transport="history" if tag == "D" else "markers",
        intervention=tag,
        engine_template=shifted(p, src, tag),
    )
    z = replace(src, variants=None, extra=x)
    pop = [dict(r) for r in prev["population"]]
    task_rows = [w["rows"].copy() for w in prev["work"]]
    x["memory"] = list(prev["memory"])
    w = x["widths"]
    scalar = w["scalar"]

    def memory(read, merge, clean, encode, wp, wm, wc, we):
        return join._memory(
            S,
            dict(read_decode=read, merge=merge, timeline_cleanup=clean, encode=encode),
            dict(
                read_decode=read * wp,
                merge=merge * wm,
                timeline_cleanup=clean * wc,
                encode=encode * we,
            ),
        )

    if tag == "D":
        assert S.timed and x["parts"] > 1 and x["roles"] == ["producer", "key", "time", "root"]
        # The incoming state is unchanged. At most one initial interval
        # and one later interval per input endpoint in a period.
        events = join._piece_events(S, x["request"], x["parts"])
        state = prev["features"][2]["rows"]
        assert np.all(state == events + 2 * x["right"].count)
        send = events + 1.0
        # A completed, ungrouped interval has two time fields and one value.
        history = 3 * scalar
        receive = np.array([send.sum()])
        payload = join._state_payload(S)
        features = list(prev["features"])
        features[2] = dict(
            kind="time",
            rows=state,
            payload=join._sum4(0.0, state * payload, state * payload, send * history),
            workspace=join._workspace(S, 0.0, state, state, send),
        )
        features[3] = dict(
            kind="other",
            rows=0.0,
            payload=join._sum4(0.0, receive * history, receive * history, scalar),
            workspace=join._workspace(S, 0.0, receive, receive, 1.0),
        )
        x["features"] = features
        # Match the ordinary enumeration rule before temporal admission.
        count = prev["population"][2]["rows"] - 1.0
        x["memory"][2] = memory(0.0, count, count, send, 0.0, w["state"], w["state"], history)
        x["memory"][3] = memory(0.0, receive, receive, 1.0, 0.0, history, history, scalar)
        pop[2]["rows"] = pop[2]["rows"] - 1.0 + send
        pop[3]["rows"] = receive + 1.0
        task_rows[2] = task_rows[2] - 1.0 + send
        task_rows[3] = receive + 1.0
    else:
        assert tag == "E" and not S.timed and x["parts"] == 1
        req = x["request"]
        assert x["roles"] == ["producer", "key", "root"]
        # The immutable order-to-customer proof and disjoint key owners
        # bound the markers by distinct identities in the old sketch.
        sketch = join._window_sketch(S, req)
        left_stats = join.engine().source_stats.load_source_stats(S.directory, req["left_source"]["sha256"])
        declaration = next(
            s
            for s in left_stats["join_key_sketches"][req["affinity"]["partition_field"]].values()
            if s["window"] == sketch["window"]
        )
        assert declaration["identity_columns"] and len(declaration["buckets"]) == len(sketch["lo"])
        ids = np.array([a["identities"] for a in declaration["buckets"]], dtype=float)
        right = x["right"]
        cuts = right.cuts
        pairs, _ = row_join._by_owner(S, x)
        send = np.minimum(pairs, join._range_upper(sketch, ids, cuts))
        receive = np.array([min(send.sum(), ids.sum())])
        raw = req["width_contracts"]["left"]["columns"]["orderkey"]
        # The original key width convention plus one exact non-null value.
        width = scalar + len('{"key":""}') + raw["exact"]["numerator_digits"] + scalar
        shape = x["shape"]
        x["memory"][1] = memory(
            right.decoded,
            shape.received,
            np.maximum(shape.joined, 1.0),
            send,
            w["decoded"]["right"],
            w["left"],
            w["joined"],
            width,
        )
        x["memory"][2] = memory(0.0, receive, 1.0, 1.0, 0.0, width, scalar, scalar)
        pop[1].update(rows=pop[1]["rows"] - 1.0 + send, sent=send)
        pop[2]["rows"] = receive + 1.0
        task_rows[1] = task_rows[1] - 1.0 + send
        task_rows[2] = receive + 1.0
    x.update(population=pop, root_rows=receive, ready_upper=send)
    x["work"] = join._work(S, z, pop, task_rows)
    return z, join._rows(S, z)


def extend(n, p):
    fresh = []
    rows = []
    for src in p.plans:
        x = src.extra
        if x.get("kind") != "range":
            continue
        tags = "CD" if x["parts"] > 1 else "" if p.join_setup.timed else "E"
        for tag in tags:
            z, found = offload(p, src, tag)
            fresh.append(z)
            rows.extend(found)
    p.plans.extend(fresh)
    p.rows.extend(rows)
    return fresh
