"""Check placement counts and execute post-join schedules on small histories."""

import json
from dataclasses import replace
from fractions import Fraction as F
from random import Random

import pytest

from checks.placement_audit import eligible, join_tree, placement, run, validate
from checks.placement_search import ALL
from evaluation.scope import case_ids
from plan import BASE, SQLSession, catalogs, histories, statement
from support.planning_checks import compare, decision
from vivace.observation_exec import algebra, analysis, kernels, oracle, planner
from vivace.observation_exec.co_partition import CoPartition


def test_generation_before_memory_admission():
    """For h4/R2 some oversized plans also have unsupported merge stages."""
    counts, selections = run(case_ids(["h4/R2"]))
    validate(counts, selections)


def example(seed):
    def order(key, customer, start, end, price, status="O"):
        return algebra.Row(
            str(key), "all", F(start), F(end), F(price), (("status", status), ("custkey", str(customer)))
        )

    def balance(customer, start, end, value):
        return algebra.Row(str(customer), "all", F(start), F(end), F(value))

    # Exercise coincident endpoints, an empty join, no rows and a changed
    # price exactly at a time partition boundary.
    if seed == 0:
        return [
            order("a", 1, 0, 16, 5),
            order("b", 2, 3, 8, 40),
            order("c", 3, 8, 13, 25),
            order("d", 4, 8, 14, 100, "F"),
        ], [balance(1, 0, 16, 20), balance(2, 0, 10, 0), balance(3, 4, 16, 1), balance(4, 5, 13, 1)]
    if seed == 1:
        return [order("a", 1, 0, 16, 90)], [balance(1, 0, 16, 6000)]
    if seed == 2:
        return [], []
    if seed == 3:
        return [order("a", 1, -4, 8, 17), order("a", 1, 8, 20, 18)], [
            balance(1, 4, 8, 0),
            balance(1, 8, 16, 1),
        ]

    rng = Random(seed)

    def intervals():
        cuts = sorted({-2, 18, *(rng.randrange(0, 17) for _ in range(5))})
        return [(a, b) for a, b in zip(cuts, cuts[1:]) if rng.random() > 0.18]

    customers = [
        balance(i, a, b, rng.choice([1, 50, 99, 100, 5000])) for i in range(1, 6) for a, b in intervals()
    ]
    orders = [
        order(i, i % 5 + 1, a, b, rng.choice([1, 10, 11, 250, 89]), rng.choice("OOFO"))
        for i in range(10)
        for a, b in intervals()
    ]
    return orders, customers


def remap(orders, customers, spec):
    cuts = spec.co_partition.ownership.cuts
    keys = [cuts[0][0] - 1] + [pair[0] for pair in cuts]

    def owner(n):
        return json.dumps({"key": str(keys[(int(n) * 71 + 1) % len(keys)])}, separators=(",", ":"))

    def date(x):
        return spec.cuts[0] + (spec.cuts[-1] - spec.cuts[0]) * x / 16

    def order(row):
        fields = dict(row.attributes)
        fields["custkey"] = owner(fields["custkey"])
        return replace(row, start=date(row.start), end=date(row.end), attributes=tuple(fields.items()))

    return [order(row) for row in orders], [
        replace(row, key=owner(row.key), start=date(row.start), end=date(row.end)) for row in customers
    ]


def check(q, spec, a, tree, seeds, actual_cuts=False):
    plans = ALL(q, spec, a, (tree,))[0][0][planner.Interface(len(q.ops))]
    plans = [p for p in plans if eligible(p, q)]
    positions = {placement(p) for p in plans}
    assert len(positions) == (1 if tree.name == "direct" else 3)
    comp = planner.Compilation(q, spec, plans, [], a)
    for seed in seeds:
        orders, customers = example(seed)
        if actual_cuts:
            orders, customers = remap(orders, customers, spec)
        extra = {"cust": customers}
        ref = oracle.evaluate(q, orders, spec.cuts[0], spec.cuts[-1], extra)
        for p in plans:
            got, _ = kernels.execute(comp, p, orders, inputs=extra)
            assert algebra.canonical(got) == algebra.canonical(ref), (p.fingerprint, seed)
    return len(plans) * len(seeds)


@pytest.mark.parametrize("name,parts", [("R5", 1), ("R6", 1), ("R6", 2), ("R6", 4), ("R6", 8)])
def test_placement_answers(name, parts):
    q = SQLSession(histories()).prepare(*statement(name, window=(0, 16))).query
    contract = CoPartition((("history", "custkey"), ("cust", "key")), 3)
    cuts = tuple(range(0, 17, 16 // parts))
    layout = planner.layout(("b0", "b1", "b2"), cuts, "TK" if parts > 1 else "K", 3)
    spec = replace(layout, inputs=("cust",), co_partition=contract)
    tree = next(t for t in planner.trees(spec) if t.name == ("direct" if parts == 1 else "time_first"))
    assert check(q, spec, analysis.analyze(q), tree, range(32)) == 32 * (2 if parts == 1 else 6)


def test_placement_answers_on_catalog_cuts():
    seen = 0
    for k, c, doc, refs, _ in catalogs(BASE / "catalog", ["q60", "q32", "q39", "q31"]):
        result, selected, _ = decision(c, doc, "L", bound=False)
        compare(selected, refs[k + "L"])
        spec, a, tree = join_tree(doc["query"], result.row.plan.extra)
        seen += check(doc["query"], spec, a, tree, [0, 1, 2, 3, 4, 31], actual_cuts=True)
    assert seen == 120
