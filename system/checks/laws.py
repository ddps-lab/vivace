"""Executable boundary cases for the companion. All inputs are small and local."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import polars as pl
from reproduction.common import require
from reproduction.example import FILES, MONTHS, clipped, cut, signed

from vivace.observation_exec.algebra import (
    AGGREGATES,
    Input,
    Op,
    Query,
    Row,
    Transition,
    canonical,
    expr,
    field,
    lit,
)
from vivace.observation_exec.analysis import analyze
from vivace.observation_exec.kernels import execute
from vivace.observation_exec.oracle import evaluate
from vivace.observation_exec.planner import compile_query, layout
from vivace.observation_exec.time_exchange_transport import slices


def compare(query, rows, inputs=None):
    expected = canonical(evaluate(query, rows, F(0), F(3), inputs))
    count = 0
    for mode in ("T", "K", "TK"):
        spec = replace(layout(("a", "b"), (F(0), F(1), F(2), F(3)), mode, 2), inputs=tuple(inputs or ()))
        compiled = compile_query(query, spec)
        require(compiled.plans, mode)
        for p in compiled.plans:
            actual = canonical(execute(compiled, p, rows, inputs=inputs)[0])
            require(actual == expected, (query, mode, p.fingerprint, expected, actual))
            count += 1
    return count


def aggregate_contexts():
    rows = [
        Row("a", "g", F(0), F(1), None),
        Row("a", "g", F(1), F(3), F(2)),
        Row("b", "g", F(0), F(2), F(4)),
    ]
    left = [Row(k, "g", F(0), F(3), F(5)) for k in ("a", "b")]
    events = [
        Row("a", "g", F(t), F(t), v) for t, v in [(0, None), (1, F(2)), (1, F(2)), (2, F(-1)), (3, F(99))]
    ]
    pairs = plans = 0
    for agg in AGGREGATES:
        plans += compare(Query((Op("fold", agg, "group"),)), rows)
        pairs += 1
        if agg == "support_bounds":
            continue
        plans += compare(Query((Op("at", agg, "group"),)), rows)
        plans += compare(Query((Op("fold", "sum", "key"), Op("reduce", agg))), rows)
        event = Input("events", "value", input_types=(("t", "number"),), time="t")
        query = Query(
            (
                Op("project", columns=("key",)),
                Op(
                    "aligned_join",
                    aggregate=agg,
                    columns=("events", "key", "key", "key", "t"),
                    assignments=(("measure", field("value")),),
                ),
            ),
            inputs=(event,),
        )
        plans += compare(query, left, {"events": events})
        pairs += 3
    require(pairs == 33, "registered aggregate contexts")
    return pairs, plans


def native_cuts():
    description = dict(
        encoding="state_changes",
        fields={
            name: dict(kind="scaled", column=column, scale="1")
            for name, column in [("__event_time", "t"), ("$s0", "s"), ("$s1", "n")]
        },
    )
    inputs = [signed(clipped(file, 31, 90)) for file in FILES]
    # The first stream changes exactly at the cut. The last has no interior
    # change over a period that follows two events netting to zero in amount.
    inputs.extend(
        [[(31, 2, 1), (59, -2, -1), (68, 3, 1), (90, -3, -1)], [(31, 0, 2), (59, 0, -2), (90, 0, 0)]]
    )
    for events in inputs:
        table = pl.DataFrame(events, schema=["t", "s", "n"], orient="row")
        results = list(slices(table, description, [(F(lo), F(hi)) for lo, hi in MONTHS], "all"))
        require(len(results) == 2, events)
        for (piece, desc), (lo, hi) in zip(results, MONTHS):
            require(
                piece.rows() == cut(events, lo, hi) and desc["rows"] == piece.height, "native boundary rows"
            )
    return len(inputs) * 2


def moments(values):
    known = [F(x) for x in values if x is not None]
    return dict(
        s=sum(known, F(0)),
        q=sum((x * x for x in known), F(0)),
        n=F(len(known)),
        rows=F(len(values)),
        lo=min(known, default=None),
        hi=max(known, default=None),
        p=bool(values),
    )


def projections():
    # Empty, NULL-only and observed groups are different continuations.
    domain = [(), (None,), (-2,), (0,), (2,), (4,), (1, 3), (2, 2), (None, 2), (0, 2, 4, 7)]
    count = 0
    for aggregate, comparison in product(
        ("count_all", "count", "sum", "mean", "min", "max"), ("lt", "le", "eq", "ne", "gt", "ge")
    ):
        q = Query((Op("at", aggregate, "group"), Op("map", expression=expr(comparison, field(), lit(2)))))
        program = next(s.observation for s in analyze(q).summaries[0] if s.observation)
        pi = program.projection
        for a, b in product(domain, repeat=2):
            sa, sb = pi.encode(moments(a)), pi.encode(moments(b))
            merged = pi.merge([sa, sb])
            require(merged == pi.encode(moments(a + b)), (aggregate, a, b, "projection merge"))
            answer = program.evaluate(merged, {"group": "g"})
            values = [v for v in a + b if v is not None]
            if aggregate == "count":
                v = len(values)
            elif aggregate == "count_all":
                v = len(a + b)
            elif not values:
                v = None
            elif aggregate == "mean":
                v = F(sum(values), len(values))
            else:
                v = {"sum": sum, "min": min, "max": max}[aggregate](values)
            x = (
                None
                if v is None
                else {"lt": v < 2, "le": v <= 2, "eq": v == 2, "ne": v != 2, "gt": v > 2, "ge": v >= 2}[
                    comparison
                ]
            )
            if not a + b:
                require(answer is None, (aggregate, comparison, "absent group"))
            else:
                require(
                    answer is not None and answer["value"] == x, (aggregate, comparison, a, b, answer, x)
                )
            count += 1
    return count


def transitions_and_rank():
    rows = [
        Row("a", "g", F(0), F(1), F(1)),
        Row("a", "g", F(1), F(3), F(2)),
        Row("b", "g", F(0), F(1), F(1)),
        Row("b", "g", F(2), F(3), F(3)),
    ]
    queries = [
        Query((Transition(fields=("value",)),)),
        Query((Op("rank", k=1, descending=False),)),
        Query((Op("at", "sum", "all"), Op("fold", "mean", "all"))),
        Query((Op("gate", by="key", expression=expr("eq", field(), lit(2))), Op("fold", "sum", "key"))),
    ]
    return sum(compare(q, rows) for q in queries)


def check():
    pairs, plans = aggregate_contexts()
    cuts = native_cuts()
    cases = projections()
    extra = transitions_and_rank()
    print(
        f"Laws     {pairs} aggregate contexts ({plans} executions), {cuts} native slices, "
        f"{cases} projection checks, {extra} checks of preceding intervals, top-k, operator composition and key semijoins"
    )
