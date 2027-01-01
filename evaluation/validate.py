"""Check the paper results and auxiliary measurements after computing them."""

from math import isfinite
from statistics import median

from reproduction.common import digest, med, near, require, total, unique

from .scope import GOALS, paper, ratio


def validate(t):
    rows = []

    def check(section, metric, value, expected, digits=0):
        near(value, expected, (section, metric), digits=digits)
        rows.append(dict(location=section, metric=metric, computed=value, expected=expected, digits=digits))

    def line(section, record, **targets):
        for col, target in targets.items():
            n, digits = target if isinstance(target, tuple) else (target, 0)
            check(section, col, record[col], n, digits)

    check("Query Q", "maximum", max(v["total"] for v in t["example-totals"]), 40)
    check("Table 3", "files", total(t["table3"], "files"), 70)
    for i, expected in enumerate((22.6, 45.2, 90.4, 180.9, 361.7, 283.1, 865.7)):
        r = t["table3"][i]
        check("Table 3", r["source"] + " rows (M)", r["rows"] / 1e6, expected, 1)
        check("Table 3", r["source"] + " mean " + r["unit"], r["mean"], 2.2 if i == 6 else 3.0, 1)
    check("§6.1", "registration (cents)", med(t["registration"], "cents"), 3.14, 2)
    answers = unique(paper("answers"), "case")
    require(answers.keys() == unique(t["table4"], "case").keys(), "Answer inventory")
    for r in answers.values():
        digest(r["answer_sha256"])
    local = unique(paper("local-dag"), "case", "goal")
    choices = unique(paper("selections"), "choice")
    require(local.keys() == {(k, g) for k in answers for g in GOALS}, "Local execution coverage")
    for (k, g), r in local.items():
        sel = choices[k + g]
        require(r["runtime_mode"] == "local_dag" and r["plan"] == sel["plan"], (k, g, "local plan"))
        require(int(r["tasks"]) == sum(map(int, sel["shape"].split("+"))), (k, g, "task count"))
        require(
            (r["rows"], r["sha256"]) == (answers[k]["canonical_rows"], answers[k]["answer_sha256"]),
            (k, g, "local-DAG and reference disagree"),
        )
    check(
        "§6.2",
        "MobilityDB h16 load and index (min)",
        sum(
            float(r["load_s"]) + float(r["partsupp_load_s"])
            for r in paper("mobility-load")
            if r["scale"] == "h16"
        )
        / 60,
        34.5,
        1,
    )
    check("Figure 6", "base total", total(t["orders"], "base_s"), 847)
    check("Figure 6", "best total", total(t["orders"], "athena_s"), 220)
    for r, (n, s, c) in zip(
        t["headlines"], [(40, 5.89, 24), (40, 3.61, 39), (18, 6.62, 54), (18, 4.78, 66)], strict=True
    ):
        line(r["workload"] + " " + r["goal"], r, cases=n, faster=n, speedup=(s, 2), savings_pct=c)
    for g, n in (("L", 40), ("C", 36)):
        check(
            "Figure 6",
            g + " faster than single",
            sum(x[g + "_total_s"] < x["single_s"] for x in t["orders"]),
            n,
        )
    check(
        "Figure 7",
        "C strictly cheapest",
        sum(v["C_cents"] < min(v["athena_cents"], v["single_cents"], v["L_cents"]) for v in t["fig7"]),
        6,
    )
    check(
        "Figure 7",
        "L cheaper than Athena and DuckDB",
        sum(v["L_cents"] < min(v["athena_cents"], v["single_cents"]) for v in t["fig7"]),
        6,
    )
    check("Figure 6", "C cheaper than L", sum(x["C_cents"] < x["L_cents"] for x in t["orders"]), 38)
    tied = {(r["source"], r["query"]) for r in t["orders"] if r["C_cents"] == r["L_cents"]}
    require(tied == {("h16", "R2"), ("h16", "R5")}, "Equal TPC-BiH bills")
    check("Figure 7", "C tied with L", len(tied), 2)
    check("Figure 7", "C lowest including ties",
          sum(v["C_cents"] <= min(v["athena_cents"], v["single_cents"], v["L_cents"]) for v in t["fig7"]), 8)
    for goal, n in (("L", 8), ("C", 7)):
        slow = {v["query"] for v in t["fig7"] if v[goal + "_total_s"] >=
                min(v["athena_s"], v["single_s"], v["ebs_s"], v["mobility_s"])}
        require(slow == (set() if goal == "L" else {"R4"}), (goal, "h16 baselines"))
        check("Figure 7", goal + " faster than baselines", len(t["fig7"]) - len(slow), n)
    for scale, n in (("h8", 7), ("h16", 8)):
        rows_ = [v for v in t["orders"] if v["source"] == scale]
        check("Figure 8 " + scale, "L faster than EC2", sum(v["L_total_s"] < v["ebs_s"] for v in rows_), n)
    require([v["query"] for v in t["orders"] if v["source"] == "h8" and v["L_total_s"] >= v["ebs_s"]]
            == ["R4"], "h8 query exception")
    for v in t["fig8"][1:]:
        require(v["L_total_s"] < min(v[c] for c in ("athena_s","single_s","ebs_s","mobility_s","C_total_s")),
                (v["scale"], "total latency"))
    line(
        "Figure 8 h1",
        t["fig8"][0],
        ebs_s=(3.33, 2),
        L_total_s=(5.515, 3),
        L_preparation_s=(1.913, 3),
        L_execution_s=(3.602, 3),
    )
    last = t["fig8"][-1]
    check("Figure 8", "h16 server/L", last["ebs_s"] / last["L_total_s"], 4.27, 2)
    check("Figure 8", "h16/h1", last["L_total_s"] / t["fig8"][0]["L_total_s"], 2.3, 1)
    check(
        "Figure 9",
        "S1–S4 L",
        median(r["L_speedup"] for r in t["spotlake"] if r["query"] in ("S1", "S2", "S3", "S4")),
        9.49,
        2,
    )
    for rec, (n, a, b, c, d) in zip(
        t["fig10a"],
        [(15, 1.45, 2.77, 1.58, 2.07), (20, 4.66, 8.17, 1.89, 1.66), (30, 1.78, 2.95, 1.34, 1.58)],
        strict=True,
    ):
        line(
            "Figure 10a " + rec["arm"],
            rec,
            cases=n,
            median_seconds=(a, 2),
            ratio_of_sums_seconds=(b, 2),
            median_usd=(c, 2),
            ratio_of_sums_usd=(d, 2),
        )
    check(
        "Figure 10a",
        "partial transfer excluding S5",
        median(r["seconds_ratio"] for r in t["removal-pairs"] if r["arm"] == "C" and r["query"] != "S5"),
        3.91,
        2,
    )
    check("Figure 10a", "input bytes", t["fig10a"][0]["median_read_bytes"], 2.91, 2)
    r3b, = (r for r in t["removal-pairs"] if r["case"] == "q36" and r["arm"] == "C")
    require(r3b["alternative_stages"] == "64+2+1", "h16 R3b partial state control")
    check("Figure 10a", "R3b no partial state", r3b["seconds_ratio"], 12.1, 1)
    for r, seconds in zip(t["fig10b"], [1.78, 3.30, 8.23, 15.61], strict=True):
        line("Figure 10b " + r["arm"], r, seconds=(seconds, 2))
    line("Figure 10b D", t["fig10b"][-1], root_s=(13.3, 1), exchange_GB=(1.27, 2))
    line(
        "§6.3",
        t["pruning"][0],
        every_plans=75203,
        earliest_plans=14800,
        every_ms=(309.4, 1),
        earliest_ms=(200.5, 1),
        decisions=116,
        identical=115,
        plans_saved_pct=(80.3, 1),
        ms_saved_pct=(35.2, 1),
    )
    for r, (n, f, h) in zip(t["memory-summary"], [(35, 1.20, 1.04), (23, 22.59, 1.66)], strict=True):
        line(
            "§6.4.1 n=" + str(n),
            r,
            cases=n,
            median_footer=(f, 2),
            median_histogram=(h, 2),
            after_idle_under=0,
        )
        require(r["warm_under"] == r["entry_already_higher"], "Peak process already over estimate at entry")
    line("Figure 11a", t["memory-summary"][1], footer_over_9=22, footer_fixed_rejected=23, footer_no_candidate=16)
    check(
        "§6.4.1", "max warm use (%)", 100 * max(r["max_deployed_fraction_LC"] for r in t["memory"]), 62.8, 1
    )
    budget = unique(t["fig11b"], "epsilon_pct")
    for a, b, c in ((0, 15, 24.6), (10, 15, 7.9), (15, 25, 9.4), (15, 100, 22.8), (100, 200, 3.4)):
        check(
            "Figure 11b",
            f"savings {a} to {b}",
            -ratio(budget[b]["total_cents"], budget[a]["total_cents"]),
            c,
            1,
        )
    check("Figure 11b", "L time increase", ratio(budget[15]["total_s"], budget[0]["total_s"]), 3.6, 1)
    for a, b, v in ((10, 15, 0.4), (15, 25, 11.9)):
        check("Figure 11b", f"time from {a} to {b}", ratio(budget[b]["total_s"], budget[a]["total_s"]), v, 1)
    for scale, l, c in (("h4","16+16+1","16+4+1"),("h16","32+16+1","32+8+1")):
        obs, = (r for r in t["orders"] if r["query"] == "R3b" and r["source"] == scale)
        require((obs["L_stages"], obs["C_stages"]) == (l, c), (scale, "R3b stage counts"))
    for r, z in zip(
        t["table5"],
        [
            (43.99, 0.60, 1.35, 11.80, 0.122, 0.534),
            (45.72, 0.64, 1.38, 12.39, 0.128, 0.552),
            (61.47, 0.89, 1.86, 9.46, 0.083, 0.412),
            (71.85, 1.06, 2.39, 9.56, 0.089, 0.438),
        ],
        strict=True,
    ):
        for name, value, digits in zip(list(r)[1:], z, (2, 2, 2, 2, 3, 3), strict=True):
            check("Table 5 " + r["method"], name, r[name], value, digits)
    for i, (a, b) in enumerate(((3.9, 5.0), (16.9, 1.1))):
        ref, actual = t["table5"][2 * i : 2 * i + 2]
        check("Table 5", actual["method"] + " time gap", ratio(actual["total_s"], ref["total_s"]), a, 1)
        check(
            "Table 5",
            actual["method"] + " cost gap",
            ratio(actual["total_cents"], ref["total_cents"]),
            b,
            1,
        )
    check("§6.4.2", "median q-error of latency ratios", med(t["q-error"], "ratio_q_error"), 1.12, 2)
    check("§6.4.2", "median q-error of latency", med(t["q-error"], "latency_q_error"), 1.42, 2)
    pools = unique(t["sensitivity"], "cutoff_pct", "goal")
    for cut, values in ((0, (7.3, 0.4)), (25, (17.0, 5.9))):
        line(f"§6.4.2 h16 {cut}%", pools[cut, "L"], time_gap_pct=(values[0], 1))
        line(f"§6.4.2 h16 {cut}%", pools[cut, "C"], cost_gap_pct=(values[1], 1))
    line("§6.4.2 h16", pools[25, "L"], passing=717, with_original=721, graphs=681)
    for goal in GOALS:
        at = {cut: {r["case"]:r["oracle"] for r in t["expanded-choices"]
                    if r["goal"] == goal and r["cutoff_pct"] == cut} for cut in (20,25)}
        require(len(at[20]) == 7 and at[20] == at[25], ("h16 oracles", goal))
    line("§6.4.2 transfer L", t["transfer"][0], time_gap_pct=(8.1, 1))
    line("§6.4.2 transfer C", t["transfer"][1], cost_gap_pct=(2.8, 1))
    for r, z in zip(
        t["table6"],
        [(53.7, 7.8, 1.2, 43.5, 7, 2.3), (4.4, 4.4, 0.6, 5.5, 5.5, 1.5), (18.7, 7, 1.4, 18.2, 7.2, 2.4)],
        strict=True,
    ):
        for field, want in zip(list(r)[1:], z, strict=True):
            check("Table 6 " + r["queries"], field, r[field], want, 1)
    for r in t["layout-inputs"]:
        line(
            "§6.4.3 " + r["scale"],
            r,
            rows_multiplier=(3.10, 2),
            read_multiplier=(2.65, 2),
            storage_multiplier=(3.0, 1),
        )
    short = [r for r in t["windows"] if r["window"] == "year"]
    # Raw times are nonnegative. Relative savings can be negative when a copy takes longer.
    savings = [r["yearly_saving_pct"] for r in short]
    require(len(savings) == 12 and all(isfinite(v) for v in savings), "Annual comparisons")
    check("§6.4.3", "2005 median saving", median(savings), 27.6, 1)
    check("§6.4.3", "2005 h4 R6 saving", min(savings), -8.8, 1)
    check("§6.4.3", "yearly wins over one year", sum(r["yearly_saving_pct"] > 0 for r in short), 11)
    require(len(short) == 12 and [(r["scale"], r["query"]) for r in short if r["yearly_saving_pct"] <= 0]
            == [("h4", "R6")], "One-year windows")
    full = [r for r in t["windows"] if r["window"] == "decade" and r["query"] not in ("R1","R7")]
    check("§6.4.3", "raw wins over ten years", sum(r["yearly_saving_pct"] < 0 for r in full), 12)
    gains = [r["yearly_best_s"] / r["yearly_vivace_s"] for r in t["table6"]]
    check("Table 6", "yearly min", min(gains), 2.9, 1)
    check("Table 6", "yearly max", max(gains), 3.6, 1)
    check("Table 6", "R3a and R3b", t["table6"][0]["yearly_best_s"] / t["table6"][0]["key_vivace_s"], 5.7, 1)
    for r in t["axis"]:
        line("§6.4.3 " + r["query"], r, ratio=(2.05 if r["query"] == "R3a" else 3.24, 2))
    for r in t["fig12ab"]:
        line("Figure 12a " + r["goal"], r, faster_after_idle=58)
    check(
        "Figure 12b",
        "idle C saving",
        -ratio(t["fig12ab"][1]["first_cents"], t["fig12ab"][1]["athena_cents"]),
        29,
    )
    for r, n in zip(t["fig12c"], (160, 210, 263, 62, 136, 185), strict=True):
        line("Figure 12c " + r["workload"] + " " + r["engine"], r, queries_per_hour=n)
    line("Figure 12d one query", t["fig12d"][0], DuckDB_s=(3.25, 2))
    line(
        "Figure 12d eight queries",
        t["fig12d"][-1],
        DuckDB_s=(20.58, 2),
        Athena_s=(7.36, 2),
        Vivace_L_total_s=(2.02, 2),
        Vivace_C_total_s=(2.64, 2),
    )
    for goal, times in (("L", (0.79, 0.94, 0.87, 0.94)), ("C", (1.20, 1.26, 1.27, 1.30))):
        for i, v in enumerate(times):
            check("Figure 12d " + goal, str(2**i) + " requests", t["fig12d"][i]["Vivace_" + goal + "_s"], v, 2)
    for g, n, start, reused in (("L",2579,1940,354),("C",1480,1097,150)):
        z, = (x for x in t["fig12ab"] if x["goal"] == g)
        line("Figure 12a " + g, z, tasks=n, first_stage_starts=start)
        check("Figure 12a " + g, "reused later", z["tasks"] - z["unused"], reused)
    return rows
