"""Restrict the outgoing edges before retaining the earliest legal placement."""

import inspect
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from planner_fast import exchange as ex
from vivace.observation_exec import time_exchange as tx, planner as pl
from . import row_exchange

ORIGINAL = pl._search_trees


def short(flags):
    return "".join(k for k in "BCD" if k in flags)


def flags_from_nodes(nodes, tx, query):
    flags = set("B" if tx else "")
    aggs = [i for i, x in enumerate(query.ops) if x.kind in ("at", "fold", "rank", "reduce")]
    for i, node in enumerate(nodes[:-1]):
        s = node.interface.summary
        if s is None:
            continue
        flags.add("X")
        if aggs and s.at == aggs[0]:
            flags.add("C")
        if any(a.rule == "FINALIZE" and a.summary.end <= s.at for a in node.actions):
            flags.add("D")
            if i > 0:
                flags.add("R")

    return "".join(sorted(flags))


def feature(plan, query):
    x = plan.extra
    if "colocated" in x:
        return ""
    if "join" in x:
        timed = any(q.kind == "at" for q in query.ops)
        if timed:
            if x.get("intervention") == "C":
                return "BDRX" if x["parts"] > 1 else ""
            if x.get("intervention") == "D":
                return "BCX"
            return "BCDRX" if x["parts"] > 1 else "CX"
        if x.get("intervention") == "E":
            return ""
        return "DX"
    if "exchange" in x:
        s = plan.shape
        return flags_from_nodes([s.producer, s.reducer, s.root], True, query)
    return flags_from_nodes(plan.shape.levels, False, query)


def make_rule(which, log):
    original = ORIGINAL
    assert which in ("C", "D") and pl._search_trees is original
    src = inspect.getsource(original)

    # At a nonroot output, test the rule BEFORE retain(). The advance loop
    # is untouched, so a Lift and Finalize on the very same worker are legal.
    @lru_cache(maxsize=None)
    def first(q):
        return next(
            (i for i, o in enumerate(q.ops) if o.kind in ("at", "fold", "rank", "reduce")),
            -1,
        )

    def skip(q, node, depth):
        if not depth or node.interface.summary is None:
            return False
        summary = node.interface.summary
        if which == "C":
            rejected = summary.at == first(q)
        else:
            rejected = any(a.rule == "FINALIZE" and a.summary.end <= summary.at for a in node.actions)
        if rejected:
            log["filtered_before_retain"] += 1
        return rejected

    # The planner calls retain(result, plan) once in each branch of visit().
    pattern = "retain(result, plan)"
    assert src.count(pattern) == 2
    src = src.replace(pattern, "if not _skip_edge(query,plan,depth): retain(result, plan)")
    ns = dict(vars(pl), _skip_edge=skip)
    exec(compile(src, "<subsequence restriction>", "exec"), ns)
    conditioned = ns["_search_trees"]

    def selected(q, layout, analysis, forest, **kw):
        # _compile_trees is called for whole physical plans. A source bundle
        # is refined directly by refine_source_bundle inside a single worker.
        parent = sys._getframe(1).f_code.co_name
        constrain = parent == "_compile_trees" and kw.get("earliest", False) and not q.inputs
        log[("apply:" if constrain else "passthrough:") + parent] += 1
        return (conditioned if constrain else original)(q, layout, analysis, forest, **kw)

    return selected


@contextmanager
def restrict(which, log):
    saved = pl._search_trees
    assert saved is ORIGINAL
    try:
        if which in ("C", "D"):
            pl._search_trees = make_rule(which, log)
        yield
    finally:
        pl._search_trees = saved


def delayed(p, src):
    # Transport the full ready time-range result. Charge an ordinary full
    # receiver even when a bounded-memory reader is available at execution.
    sh = src.shape
    root = tx.root_completion_variant(sh.root)
    if root is None:
        return None
    new = replace(sh, root=root, reducer=root.children[0])
    assert new.reducer.interface.summary is None
    assert new.alias == new.reducer.children[0]
    r = ex._plan(p, src.family, src.layout, src.extra["exchange"], new)
    r.extra.update(transport="history", parent=src)
    ex._costs(p, r)
    ex._quantities(p, r)
    admitted = ex._admit(p, r)
    assert r.quant[-1].received[0] == r.quant[-2].sent.sum()
    if admitted is not None and len(admitted):
        work = ex._work(p, r)
        output = ex._narrow(p, r, work) if p.row_bounds == "declared_v2" else None
        ex._request(p, r, work, output, admitted)
    return r


def add_single_transports(p):
    old = p.pricing
    p.pricing = None
    additional = []
    try:
        for z in p.plans:
            if "exchange" not in z.extra:
                continue
            for f in (row_exchange.stripped, delayed):
                v = f(p, z)
                if v is not None:
                    additional.append(v)
        fresh = p.pricing.run() if p.pricing is not None else []
    finally:
        p.pricing = old
    p.plans.extend(additional)
    p.rows.extend(fresh)
    return additional


def bind(p, row):
    transport = row.plan.extra.get("transport", "regular")
    c = p.materialize()
    if row.plan.extra.get("exchange") is not None and transport != "regular":
        param = dict(payload="rows") if transport == "clipped" else dict(completion="root")
        c = replace(
            c,
            execution={
                **c.execution,
                "exchange_time": dict(c.execution["exchange_time"], **param),
            },
        )
    return c
