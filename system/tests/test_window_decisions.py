"""Rebuild the week, year, decade and matched-month examples from §6.4.3."""

from evaluation.scope import paper
from plan import BASE, catalogs
from support.planning_checks import compare, decision


def test_monthly_and_key_range_choices():
    shapes = {}
    for k, catalog, doc, ref, query in catalogs(BASE / "catalog", ["q17", "q26", "q28", "q56", "q62"]):
        result, chosen, _ = decision(catalog, doc, "L")
        compare(chosen, ref[k + "L"])
        shapes[k] = (query, result.candidate.ownership, chosen["shape"])
    for k in ("q56", "q62"):
        assert shapes[k] == ("R3a", "raw/key_ranges/32", "32+1")
    assert shapes["q28"] == ("R3a", "raw/key_ranges/16/exchange_time/16", "16+16+1")
    assert shapes["q17"] == ("S6", "T/monthly", "12+1")
    assert shapes["q26"] == ("S6", "K/extended_prefix/8/time/16/ready_union", "128+16")


def test_yearly_graph_records():
    shapes = {
        r["scale"]: (r["ownership"], r["stages"])
        for r in paper("layout-plans")
        if r["window"] == "decade" and r["query"] == "R3a" and r["layout"] == "yearly"
    }
    assert shapes == {"h4_m40": ("T/year", "10+1"), "h8_m80": ("K/footer_ranges/16/time/10", "160+10+1")}


def test_transition_templates_match_the_layout_experiment():
    """Full source scope with a decade filter on the change, as in Table 6."""
    from dataclasses import replace
    from plan import SQLSession, histories, statement
    from vivace.observation_exec.algebra import expr, field, lit
    from reproduction.common import unique
    import json

    conditions = unique(paper("bindings"), "case")
    for k, q, index, name, unit in [
        ("q49", "R1", 2, "time", 1),
        ("q53", "R7", 1, "original_app_start", 10**6),
    ]:
        session = SQLSession(histories())
        args = json.loads(conditions[k]["parameters"])
        original = session.prepare(*statement(q, window=(args["window_start"], args["window_end"])))
        limited = session.prepare((BASE.parent / "queries/vivace/layouts" / (q + ".sql")).read_text(), args)
        ops = list(original.query.ops)
        gate = ops[index].expression
        test = gate.args[0] if q == "R1" else gate
        dates = expr(
            "and",
            expr("ge", field(name), lit(946684800 * unit)),
            expr("lt", field(name), lit(1262304000 * unit)),
        )
        ops[index] = replace(ops[index], expression=expr("and", test, dates))
        assert original.window == limited.window
        assert limited.query == replace(original.query, ops=tuple(ops))
