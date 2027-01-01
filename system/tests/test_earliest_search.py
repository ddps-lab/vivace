"""`compile_query(earliest=True)`, the client's search: of the plans of one tree with the same interface and state choices it keeps one that computes
as early as any the search with both schedules finds."""

from collections import defaultdict
from itertools import product

import pytest

from vivace.observation_exec.algebra import Op, Query, expr, field, lit
from vivace.observation_exec.planner import (
    compile_query,
    layout,
    recompile_layout,
    representative_children,
)

from .fixtures import Choice

KEYS = ("a", "b", "c", "d")
OVER = expr("gt", field(), lit(10))
QUERIES = {
    "peak of a sum": Query((Op("at", "sum", "all"), Op("fold", "max", "all"))),
    "mean of a count": Query((Op("at", "count_all", "all"), Op("fold", "mean", "all"))),
    "share of a group": Query(
        (Op("at", "mean", "group"), Op("map", expression=OVER), Op("fold", "mean", "group"))
    ),
    "means of the keys": Query((Op("fold", "mean", "key"), Op("rank", k=1))),
    "gated means": Query(
        (Op("gate", by="key", expression=OVER), Op("fold", "mean", "key"), Op("rank", k=2))
    ),
}


def groups(plans):
    out = defaultdict(list)
    for p in plans:
        out[p.node, p.state_choices].append(p)
    return out


@pytest.mark.parametrize("mode,shards", [("K", 1), ("T", 2), ("TK", 2)])
def test_the_search_keeps_the_earliest_plan_of_every_group(mode, shards):
    found = 0
    for name, query in QUERIES.items():
        spec = layout(KEYS, (0, 4, 8, 12, 16), mode, shards)
        both, one = compile_query(query, spec), compile_query(query, spec, earliest=True)
        a, b = groups(both.plans), groups(one.plans)
        assert a.keys() == b.keys(), name
        for key, plans in a.items():
            # (Equally early plans differ in the state an operator has inside one node, which nothing outside the node sees.)
            assert [p.schedule_score for p in b[key]] == [max(p.schedule_score for p in plans)], (name, key)
        again = recompile_layout(one, layout(KEYS, spec.cuts, "K", 1))
        assert again.earliest and {p.fingerprint for p in again.plans} == {
            p.fingerprint for p in compile_query(query, again.layout, earliest=True).plans
        }
        found += len(both.plans) > len(one.plans)
    assert found or mode == "K"


def test_children_are_composed_to_the_earliest_prefix_of_every_union_of_choices():
    choices = [
        [
            Choice(frozenset(((0, mode), (i % 2, "x"))), score, f"{i}-{mode}-{score}")
            for mode in ("full", "projected")
            for score in (i, 2 * i + 1)
        ]
        for i in range(5)
    ]
    best = {}
    for xs in product(*choices):
        key = frozenset().union(*(x.state_choices for x in xs))
        rank = (sum(x.schedule_score for x in xs), tuple(x.fingerprint for x in xs))
        if key not in best or rank > best[key][0]:
            best[key] = (rank, xs)
    got = {
        frozenset().union(*(x.state_choices for x in xs)): xs
        for xs in representative_children(choices, True)
    }
    assert got == {k: xs for k, (_, xs) in best.items()}
