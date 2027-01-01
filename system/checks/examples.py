"""Seven small histories and three input layouts for the exact arithmetic checks."""
from dataclasses import replace
from fractions import Fraction as F

from vivace.observation_exec.algebra import Input, Op, Query, Row, expr, field, lit
from vivace.observation_exec.planner import layout


ORDERS = [
    Row("k1", "o", F(9), F(59), F(10)),   # [Jan 10, Mar 1)  $10
    Row("k2", "o", F(68), F(90), F(20)),  # [Mar 10, Apr 1)  $20
    Row("k3", "o", F(14), F(40), F(30)),  # [Jan 15, Feb 10) $30
    Row("k4", "o", F(50), F(90), F(10)),  # [Feb 20, Apr 1)  $10
]

# Small history reused from tests/test_side_witness.py (gate) and test_compilation.py style.
def gate_rows():
    values = {"a": [20, 1, 1], "b": [1, 1, 30], "c": [1, 2, 3], "d": [5, None, 5]}
    groups = {"a": "g", "b": "h", "c": "g", "d": "h"}
    return [Row(k, groups[k], F(t), F(t + 1), None if v is None else F(v))
            for k, vs in values.items() for t, v in enumerate(vs)]


def mean_rows():
    vals = {"a": [10, 30, None, 20], "b": [5, 25, 15, 35], "c": [40, None, 0, 10], "d": [20, 20, 20, 20]}
    return [Row(k, "g" + str(i % 2), F(t), F(t + 1), None if v is None else F(v))
            for i, (k, vs) in enumerate(vals.items()) for t, v in enumerate(vs)]


# tests/test_aligned_join.py fixtures (interval join of price history with an SPS history on the same key).
def price_rows():
    brand = lambda b: (("brand", b),)
    return [Row("a", "c1", F(0), F(4), F(10), brand("B")), Row("a", "c1", F(4), F(10), F(90), brand("B")),
            Row("b", "c1", F(0), F(10), F(50), brand("X")), Row("c", "c2", F(2), F(10), None, brand("B")),
            Row("d", "c2", F(0), F(6), F(20), brand("B")), Row("d", "c1", F(6), F(10), F(20), brand("B"))]


def sps_rows():
    return [Row("a", "g", F(0), F(3), F(1)), Row("a", "g", F(3), F(10), F(3)),
            Row("b", "g", F(1), F(8), F(2)), Row("d", "g", F(0), F(10), None)]


def intersect_query():
    return Query(
        (Op("aligned_join", columns=("sps", "key", "key", "key"), assignments=(("sps", field("value")),)),
         Op("select", expression=expr("and", expr("le", field(), lit(50)), expr("ge", field("sps"), lit(2)))),
         Op("project", columns=("key", "sps"))),
        input_types=(("brand", "string"),), inputs=(Input("sps", "timeline"),))


def intersect_then_at_sum():
    q = intersect_query()
    return replace(q, ops=q.ops[:2] + (Op("at", "sum", "all"),))


THETA = 18
CASES = [
    {
        "id": "C1_order_peak_total",
        "description": "Figure 1 running example: peak total value of open orders over [Feb 1, Apr 1) = at(sum, all) then fold(max, all). Paper chain select -> at(sum) -> fold(max); every row is an open-order interval, so the select is omitted.",
        "query": Query((Op("at", "sum", "all"), Op("fold", "max", "all"))),
        "rows": ORDERS, "window": (F(31), F(90)),
        "layouts": {m: layout(("k1", "k2", "k3", "k4"), (F(31), F(59), F(90)), m, 2) for m in ("T", "K", "TK")},
    },
    {
        "id": "C2a_mean_value",
        "description": "at(mean, group) returned as a value (no threshold): full mean state (s, n) expected.",
        "query": Query((Op("at", "mean", "group"),)),
        "rows": mean_rows(), "window": (F(0), F(4)),
        "layouts": {m: layout("abcd", (F(0), F(2), F(4)), m, 2) for m in ("T", "K", "TK")},
    },
    {
        "id": "C2b_mean_threshold",
        "description": f"at(mean, group) then map(value >= {THETA}): only the threshold decision is observed; the reduced residual state is expected where admitted.",
        "query": Query((Op("at", "mean", "group"), Op("map", expression=expr("ge", field(), lit(THETA))))),
        "rows": mean_rows(), "window": (F(0), F(4)),
        "layouts": {m: layout("abcd", (F(0), F(2), F(4)), m, 2) for m in ("T", "K", "TK")},
    },
    {
        "id": "C2c_count_threshold",
        "description": "at(count_all, group) then map(value >= 2): count cut at k+1 where admitted.",
        "query": Query((Op("at", "count_all", "group"), Op("map", expression=expr("ge", field(), lit(2))))),
        "rows": mean_rows(), "window": (F(0), F(4)),
        "layouts": {m: layout("abcd", (F(0), F(2), F(4)), m, 2) for m in ("T", "K", "TK")},
    },
    {
        "id": "C3_gate_then_at_sum",
        "description": "gate(by key, value > 10 at least once in the window) then at(sum, group).",
        "query": Query((Op("gate", by="key", expression=expr("gt", field(), lit(10))), Op("at", "sum", "group"))),
        "rows": gate_rows(), "window": (F(0), F(3)),
        "layouts": {m: layout("abcd", (F(0), F(1), F(2), F(3)), m, 2) for m in ("T", "K", "TK")},
    },
    {
        "id": "C4_interval_join",
        "description": "Interval join (aligned_join on the same key) of a price history with an SPS history, then select and project (tests/test_aligned_join.py intersect_query).",
        "query": intersect_query(), "rows": price_rows(), "inputs": {"sps": sps_rows()}, "window": (F(0), F(10)),
        "layouts": {m: replace(layout("abcdz", (F(0), F(3), F(6), F(10)), m, 2), inputs=("sps",)) for m in ("T", "K", "TK")},
    },
    {
        "id": "C4b_interval_join_then_at_sum",
        "description": "Interval join and select followed by a per-instant sum (mixed chain: key-completed join, then time-completed at).",
        "query": intersect_then_at_sum(), "rows": price_rows(), "inputs": {"sps": sps_rows()}, "window": (F(0), F(10)),
        "layouts": {m: replace(layout("abcdz", (F(0), F(3), F(6), F(10)), m, 2), inputs=("sps",)) for m in ("T", "K", "TK")},
    },
]
