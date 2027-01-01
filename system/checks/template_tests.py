"""Execute every paper template on small histories with hand-derived answers."""

from fractions import Fraction as F

import pytest

from vivace.interval_sql import SQLSession
from support.workload import COHORTS, SPOT, histories, statement


def interval(start, end, **attributes):
    return dict(valid_from=start, valid_to=end, **attributes)


def test_tpc_history_queries():
    tables = histories()
    orders = [
        interval(0, 3, order_id="a", status="O", price=10, custkey="A"),
        interval(3, 5, order_id="a", status="F", price=10, custkey="A"),
        interval(1, 5, order_id="b", status="O", price=30, custkey="B"),
        interval(5, 7, order_id="b", status="F", price=30, custkey="B"),
        interval(4, 7, order_id="c", status="O", price=25, custkey="C"),
    ]
    balances = [
        interval(0, 2, customer_id="A", bal=50),
        interval(2, 4, customer_id="B", bal=0),
        interval(4, 7, customer_id="B", bal=4000),
        interval(0, 4, customer_id="C", bal=10),  # only touches order c
    ]
    inventory = [
        interval(a, b, part_supplier=k, stock=n)
        for k, n1, n2 in [("x", 2, 5), ("y", 3, 3), ("z", 4, 2)]
        for a, b, n in [(0, 2, n1), (2, 7, n2)]
    ]
    db = SQLSession(tables, rows=dict(orders=orders, cust=balances, inventory=inventory))
    result = lambda q: db.sql(*statement(q, window=(0, 7)))
    assert result("R2") == [{"mean_open_seconds": F(7, 2)}]
    assert result("R3a") == [{"peak_orders": 3}]
    assert result("R3b") == [{"peak_amount": 55}]
    assert result("R4") == [{"part_supplier": "z", "spread": 2}, {"part_supplier": "x", "spread": 3}]
    assert result("R5") == [{"n": 1}]
    assert result("R6") == [{"peak_amount": 30}]


def test_tpc_changes():
    current = 253402214400000000
    residence = [
        interval(a, b, customer_id=key, value=0, nationkey=n, original_app_end=stop)
        for key, end in (("a", current), ("b", 8), ("c", current))
        for a, b, n, stop in [("2000-01-01", "2004-01-01", 13, 1),
                               ("2004-01-01" if key != "c" else "2004-03-01", "2010-01-01", 24, end)]
    ]
    supply = [
        interval(a, b, part_supplier="p", value=price, supplycost=price,
                 original_app_start=a, original_app_end=b)
        for a, b, price in [(0, 2, 40), (2, 4, 43), (4, 8, 50)]
    ]
    db = SQLSession(histories(), rows=dict(residence=residence, supply=supply))
    assert db.sql(*statement("R1", window=("1992-01-01", "2010-01-01"))) == [{"customer_id": "a"}]
    assert db.sql(*statement("R7", window=(0, 8))) == [
        dict(part_supplier="p", supplycost=50, original_app_start=4, original_app_end=8,
             old_cost=43, old_start=2, old_end=4)
    ]


@pytest.mark.parametrize("dataset", COHORTS)
def test_spot_history_queries(dataset):
    ref, a, b, c = COHORTS[dataset]
    metric = "SPS" if dataset == "aws" else "Savings"
    rows = [interval(t, u, instance_id=k, Region="r", SpotPrice=F(cents, 100), **{metric: score})
            for k, t, u, cents, score in [(ref, 0, 2, 5, 0), (a, 0, 3, 2, 99),
                                          (b, 0, 3, 3, 0), (c, 0, 3, 6, 99)]]
    db = SQLSession(histories(dataset), rows=dict(spot=rows))
    results = {key: db.sql(*statement(key, dataset, window=(0, 3))) for key in SPOT}
    for name, expected in (("S1", {a, b}), ("S2", {a}), ("S3", {a, b, c}), ("S4", {b})):
        assert {x["instance_id"] for x in results[name]} == expected
        assert all((x["valid_from"], x["valid_to"]) == (0, 3) for x in results[name])
    assert results["S5"] == [dict(Region="r", average_price=F(43, 1100), minimum_price=F(2, 100),
                                  maximum_price=F(6, 100), seconds=11)]
    assert results["S6"] == []
    sql, params = statement("S6", dataset, window=(0, 3))
    assert db.sql(sql, {**params, "threshold": 1}) == [
        interval(0, 3, Region="r", n=2)
    ]
    assert results["S7"] == [interval(0, 2, cheaper=2)]
    assert results["S8"] == [interval(0, 3, instance_id=a, SpotPrice=F(2, 100))]
    assert {x["instance_id"] for x in results["S9"] if x["valid_from"] == 0} == {a, b, ref}
    assert {x["instance_id"] for x in results["S9"] if x["valid_to"] == 3} == {a, b, c}
