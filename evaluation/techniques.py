"""RQ2. Replanning, fixed-stage controls and pruning with paired rounds."""

from statistics import median

from reproduction.common import group, med, near, number, require, total, unique

from .scope import GOALS, identity, main_records, paper, repeats

ARMS = {"B": "Time exchange", "C": "Partial state transfer", "D": "Early reduction"}


def removals(cases):
    layouts = unique(paper("removals"), "case", "arm")
    trials = group(paper("removal-trials"), "trial_set")
    require(trials.keys() == {r["trial_set"] for r in layouts.values()}, "Replanning trials")
    clocks = {}
    for key, items in trials.items():
        repeats(items, field="trial")
        clocks[key] = {x: med(items, x) for x in ("seconds", "usd", "read_bytes", "intermediate_bytes")}
    anchors = {k: p for (k, a), p in layouts.items() if a == "A"}
    require(len(anchors) == 35 and len(layouts) == 100, "Applicable configurations")
    pairs = []
    for k, v in anchors.items():
        main = clocks[v["trial_set"]]
        for a, name in ARMS.items():
            require(((k, a) in layouts) == (a in v["active"]), (k, a, "membership"))
            if a not in v["active"]:
                continue
            removed = layouts[k, a]
            require(removed["choice"] in ("periods", "other"), (k, a, "unchanged"))
            after = clocks[removed["trial_set"]]
            row = dict(
                **identity(cases[k]),
                removed=name,
                arm=a,
                requests=int(removed["requests"]),
                original_set=v["trial_set"],
                alternative_set=removed["trial_set"],
                original_stages=v["stages"],
                alternative_stages=removed["stages"],
            )
            for f in main:
                row["original_" + f] = main[f]
                row["alternative_" + f] = after[f]
                row[f + "_ratio"] = after[f] / main[f] if main[f] else ""
            pairs.append(row)
    windows = group(paper("split-windows"), "case")
    split = {p["case"]: p for p in pairs if p["requests"] > 1}
    require(split.keys() == windows.keys() == {"q32", "q46", "q39"}, "R6 sequential windows")
    for k, sections in windows.items():
        parts = sorted(sections, key=lambda z: int(z["index"]))
        require(
            len(parts) == split[k]["requests"]
            and parts[0]["start"].startswith("2000-01-01")
            and parts[-1]["end"].startswith("2010-01-01"),
            (k, "window coverage"),
        )
        require(all(l["end"] == r["start"] for l, r in zip(parts, parts[1:])), (k, "adjacent periods"))
        require(
            max(int(v["reference_cents"]) for v in parts) == int(parts[0]["full_peak_cents"]),
            (k, "combined peak"),
        )
    summary = []
    for a, items in sorted(group(pairs, "arm").items()):
        row = dict(arm=a, removed=ARMS[a], cases=len(items))
        for f in ("seconds", "usd", "read_bytes", "intermediate_bytes"):
            ratios = [r[f + "_ratio"] for r in items if r[f + "_ratio"] != ""]
            row["median_" + f] = median(ratios) if ratios else ""
            row["ratio_of_sums_" + f] = total(items, "alternative_" + f) / total(items, "original_" + f)
            row["increased_" + f] = sum(r["alternative_" + f] > r["original_" + f] for r in items)
        summary.append(row)
    require([x["cases"] for x in summary] == [15, 20, 30], "Replanning coverage")
    return summary, pairs


def fixed():
    rows = []
    groups = group(paper("fixed-stages"), "arm")
    require(groups.keys() == {"A", *ARMS}, "Fixed-stage controls")
    for a, runs in sorted(groups.items()):
        repeats(runs, field="trial")
        require(len({r["stages"] for r in runs}) == 1, a)
        for r in runs:
            near(sum(number(r[k + "_s"]) for k in ("leaf", "reducer", "root")), number(r["seconds"]), a)
        # Use one execution for all three durations so the stack sums to
        # the measured median. Volumes use their own medians.
        run = sorted(runs, key=lambda x: number(x["seconds"]))[1]
        rows.append(
            dict(
                arm=a,
                removed=ARMS.get(a, "None"),
                stages=run["stages"],
                trial=int(run["trial"]),
                seconds=number(run["seconds"]),
                leaf_client_s=number(run["leaf_s"]),
                reducer_s=number(run["reducer_s"]),
                root_s=number(run["root_s"]),
                input_GB=med(runs, "read_bytes") / 1e9,
                exchange_GB=med(runs, "intermediate_bytes") / 1e9,
                root_rows=med(runs, "root_input_rows"),
                root_bytes=med(runs, "root_input_bytes"),
            )
        )
    return rows


def placements(cases):
    counts = unique(main_records("placement-counts", cases), "case", "search")
    timings = paper("placement-times")
    unique(timings, "round", "pair", "position")
    lookup = group(timings, "choice", "search")
    selected = unique(paper("selections"), "choice")
    for pair, runs in group(timings, "round", "pair").items():
        require(
            {r["position"] for r in runs} == {"0", "1"}
            and {r["search"] for r in runs} == {"earliest", "every"}
            and len({r["choice"] for r in runs}) == 1,
            (pair, "interleaving"),
        )
    signature = lambda r: tuple(r[x] for x in ("plan", "memory_hash", "delivery", "shape"))
    detail = []
    for k in cases:
        for g in GOALS:
            key = k + g
            row = dict(**identity(cases[k]), goal=g)
            chosen = {}
            for search in ("every", "earliest"):
                runs = lookup[key, search]
                require(sorted(r["round"] for r in runs) == ["0", "1", "2"], (key, search, "rounds"))
                require(len({signature(r) for r in runs}) == 1, (key, "unstable choice"))
                chosen[search] = signature(runs[0])
                row[search + "_ms"] = 1000 * med(runs, "ready_s")
                row[search + "_plan"] = runs[0]["plan"]
                row[search + "_memory"] = runs[0]["memory_hash"]
            require(chosen["earliest"] == signature(selected[key]), (key, "main plan"))
            row["same"] = int(chosen["earliest"] == chosen["every"])
            detail.append(row)
    summary = dict(cases=len(cases), decisions=len(detail), identical=sum(r["same"] for r in detail))
    for field in ("every", "earliest"):
        # One enumeration per configuration, two selections at different latency tolerances.
        summary[field + "_plans"] = sum(int(counts[k, field]["generated"]) for k in cases)
        summary[field + "_ms"] = med(detail, field + "_ms")
    for f in ("plans", "ms"):
        summary[f + "_saved_pct"] = 100 * (1 - summary["earliest_" + f] / summary["every_" + f])
    return [summary], detail


def axis(cases, choices):
    results = []
    for (k, axis), rows in sorted(group(paper("axis"), "case", "axis").items()):
        data = dict(**identity(cases[k]), axis=axis)
        for mode, runs in group(rows, "mode").items():
            repeats(runs, field="trial")
            require(len({r["config"] for r in runs}) == 1, (k, axis, mode))
            data[mode + "_config"] = runs[0]["config"]
            data[mode + "_stages"] = runs[0]["stages"]
            data[mode + "_s"] = median(number(t["graph_s"]) + number(t["seconds"]) for t in runs)
        require(choices[k, GOALS["L"]]["config"] == data["chosen_config"], (k, axis, "policy"))
        data["ratio"] = data["limited_s"] / data["chosen_s"]
        results.append(data)
    return results
