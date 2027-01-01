"""Optional measurement-only placements, installed in an isolated copy of the worker."""

from dataclasses import replace
from vivace.observation_exec.algebra import NotAdmitted
from vivace.observation_exec.planner import Interface
from vivace.observation_exec.runtime_common import leaf_nodes
from vivace.observation_exec.time_exchange import (
    rows_variant,
    root_completion_variant,
)


def require(v, msg):
    if not v:
        raise NotAdmitted("JOIN_CONTROL", msg)


def shift(top, kind):
    """The final count of non-null witnesses can consume per-order markers, without counting within a key worker."""
    if kind == "C":
        return rows_variant(top)
    if kind == "D":
        return root_completion_variant(top)
    require(
        kind == "E" and top.children and all(not c.children for c in top.children),
        "need a direct merge",
    )
    lift = top.children[0].actions[-1]
    require(
        lift.rule == "LIFT"
        and lift.at == 3
        and lift.summary.end == 4
        and all(
            n.actions[-1] == lift
            and n.interface.summary == lift.summary
            and n.actions[-2].rule == "FINALIZE"
            for n in top.children
        )
        and [a.rule for a in top.actions] == ["MERGE", "FINALIZE"]
        and top.actions[1].summary == lift.summary,
        "only the last count may move",
    )
    sub = tuple(
        replace(
            n,
            actions=n.actions[:-1],
            interface=Interface(lift.at, deferred=n.interface.deferred),
        )
        for n in top.children
    )
    return replace(top, children=sub, actions=(top.actions[0], lift, *top.actions[1:]))


def controlled(root, kind, query, parts, rule):
    require(
        rule and rule.get("prefix") == 2 and len(query.ops) == 4,
        "projected filtering join required",
    )
    ok = (
        kind in ("C", "D")
        and parts > 1
        and rule["mode"] == "snapshot_bag"
        and [(a.kind, a.aggregate, a.by) for a in query.ops[2:]]
        == [("at", "sum", "all"), ("fold", "max", "all")]
    )
    ok = ok or (
        kind == "E"
        and parts == 1
        and rule["mode"] == "witness"
        and [(a.kind, a.aggregate, a.by) for a in query.ops[2:]]
        == [("fold", "count", "key"), ("reduce", "count", "all")]
    )
    require(ok, "unsupported suffix")
    new = shift(root, kind)
    require(
        new is not None and new.interface == root.interface and new.cells == root.cells,
        "final interface differed",
    )

    def shape(tree):
        return (tree.node, tree.cells, tree.sources, tuple(map(shape, tree.children)))

    require(shape(root) == shape(new), "cell assignment or tree changed")
    require(
        all(a.actions[:3] == b.actions[:3] for a, b in zip(leaf_nodes(root), leaf_nodes(new), strict=True)),
        "join prefix changed",
    )
    return new


def witness_markers(comp, node, rule, left, right, start):
    """Preserve the projected witness per identity; only the downstream COUNT observes this bag."""
    import polars as pl
    from time import perf_counter
    from vivace.observation_exec.compact_join import witness_identities
    from vivace.observation_exec.ready_merge import ColumnarReady

    require(
        rule["mode"] == "witness"
        and node.interface == Interface(3)
        and comp.query.ops[3].kind == "reduce"
        and comp.query.ops[3].aggregate == "count"
        and comp.query.ops[3].by == "all",
        "query does not observe count of witnesses",
    )
    ids = witness_identities(left, right).unique()
    require(ids.null_count() == 0, "witness key is unknown")
    # A non-null marker per qualified order. The numerical value of its inner COUNT is dead.
    table = pl.DataFrame({"key": ids.cast(pl.String)}).with_columns(
        pl.lit(1, dtype=pl.Int64).alias("value")
    )
    fields = dict(
        key=dict(kind="string", column="key"),
        value=dict(kind="scaled", column="value", scale="1"),
    )
    desc = dict(
        fields=fields,
        temporal=False,
        rows=table.height,
        state_width=0,
        has_state=False,
        encoding="intervals",
    )
    trace = dict(
        actual_kernel="join_witness_rows",
        native_join=dict(rows=table.height, method="witness", position=0),
    )
    return ColumnarReady(table, desc), dict(
        native_kernel_trace=trace,
        native_kernel_seconds=perf_counter() - start,
        compact_join_rule="witness",
        native_join_columnar=True,
        rows=table.height,
    )
