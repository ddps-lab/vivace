"""The measured pool, Table 5, the tolerance sweep and sensitivity to sampling."""

from collections import Counter
from statistics import median

from reproduction.common import (
    digest,
    group,
    med,
    near,
    number,
    p90,
    require,
    total,
    unique,
)

from .scope import (
    BUDGETS,
    GOALS,
    SAMPLING_GOALS,
    identity,
    main_records,
    paper,
    ratio,
    repeats,
)


def observations(rows, additional=False):
    """Medians are independent. Graph construction belongs inside the per-run time here."""
    field = "round" if additional else "repeat"
    components = ("lambda", "s3", "ddb") if additional else ("lambda", "storage", "dynamodb")
    results = {}
    for key, runs in group(rows, "case", "config").items():
        repeats(runs, field=field)
        for r in runs:
            require(int(r["min_prior" if additional else "min_prior_calls"]) > 0, (key, "warm"))
            require(
                r["answer"] in ({"exact", "stored-digest"} if additional else {"direct", "stored-digest"}),
                (key, "answer check"),
            )
            require(all(number(r[k]) > 0 for k in ("graph_s", "execution_s", "usd")), (key, "clocks"))
            near(sum(number(r[k + "_usd"]) for k in components), number(r["usd"]), (key, "bill"))
        results[key] = dict(
            execution_s=med(runs, "execution_s"),
            candidate_s=median(float(r["graph_s"]) + float(r["execution_s"]) for r in runs),
            usd=med(runs, "usd"),
        )
    return results


def minimize(points, pct):
    """Minimize cost within the latency tolerance. Break ties by latency, then by ID."""
    fastest = min(t for t, c in points.values())
    limit = (1 + pct / 100) * fastest
    choice = min(
        (key for key, (t, c) in points.items() if t <= limit), key=lambda k: (points[k][1], points[k][0], k)
    )
    return choice, fastest, limit


def prediction_errors(case, predicted, measured):
    """Compare candidate latencies and their ratios to the fastest in this configuration."""
    best_prediction = min(t for t, _ in predicted.values())
    best_measurement = min(t for t, _ in measured.values())
    require(best_prediction > 0 and best_measurement > 0, "Positive latencies for q-error")
    for config, (estimate, _) in predicted.items():
        actual, _ = measured[config]
        predicted_ratio = estimate / best_prediction
        measured_ratio = actual / best_measurement
        yield dict(
            **identity(case), config=config, predicted_s=estimate, measured_s=actual,
            predicted_ratio=predicted_ratio, measured_ratio=measured_ratio,
            ratio_q_error=max(predicted_ratio / measured_ratio, measured_ratio / predicted_ratio),
            latency_q_error=max(estimate / actual, actual / estimate),
        )


def collect(cases):
    plans = main_records("candidates", cases)
    receipts = unique(paper("selections"), "choice")
    runs = main_records("selection-trials", cases)
    values = observations(runs)
    require(
        len(values) == 596 and unique(plans, "case", "config").keys() == values.keys(),
        "candidate observations",
    )
    origin = Counter("sample" if p["sample_group"] else "budget" if p["percentages"] else "policy" for p in plans)
    require(origin == {"sample": 463, "budget": 106, "policy": 27}, ("sampling", origin))
    by_case = group(plans, "case")
    choices, sample, errors = {}, {}, []
    for k in cases:
        rows = by_case[k]
        require(7 <= len(rows) <= 15, (k, "candidate count"))
        predicted = {}
        sample[k] = {}
        for p in rows:
            cfg = p["config"]
            require(p["sample_group"] or p["percentages"] or p["restricted"], (k, cfg, "sampling"))
            predicted[cfg] = (number(p["predicted_s"]), number(p["predicted_usd"]))
            v = values[k, cfg]
            sample[k][cfg] = v["candidate_s"], v["usd"]
            for e in map(int, p["percentages"].split()):
                require(e in BUDGETS and (k, e) not in choices, (k, e, "duplicate choice"))
                choices[k, e] = dict(**p, **v)
        errors.extend(prediction_errors(cases[k], predicted, sample[k]))
        for pct in BUDGETS:
            best, _, limit = minimize(predicted, pct)
            cfg = choices[k, pct]["config"]
            require(predicted[cfg][0] <= limit + 1e-10, (k, pct, "estimated latency exceeds the tolerance"))
            near(predicted[cfg][1], predicted[best][1], (k, pct, "minimum estimated cost"))
        for g, pct in GOALS.items():
            p = choices[k, pct]
            # Sampling groups identify which plans entered the candidate pool.
            sampled = choices[k, SAMPLING_GOALS[g]]
            require([r["config"] for r in rows if {"L": "narrow", "C": "wide"}[g] in r["sample_group"].split("+")] == [sampled["config"]], (k, g))
            selection = receipts[k + g]
            for name in ("plan", "delivery", "tiers", "memory_hash"):
                require(p[name] == selection[name], (k, g, name))
            require(p["stages"] == selection["shape"], (k, g, "stages"))
            for name in ("predicted_execution_s", "predicted_usd"):
                near(number(p[name]), number(selection[name]), (k, g, name))
    require(
        len({(k, choices[k, e]["config"]) for k in cases for e in GOALS.values()}) == 112,
        "Four cases share L and C execution observations",
    )
    return choices, sample, errors


def compare(cases, choices, sample):
    result = []
    for k, points in sample.items():
        for g, pct in GOALS.items():
            oracle, fastest, limit = minimize(points, pct)
            selected = choices[k, pct]["config"]
            sec, fee = points[selected]
            t, c = points[oracle]
            result.append(
                dict(
                    **identity(cases[k]),
                    goal=g,
                    candidates=len(points),
                    selected=selected,
                    oracle=oracle,
                    fastest_s=fastest,
                    limit_s=limit,
                    selected_s=sec,
                    oracle_s=t,
                    selected_cents=100 * fee,
                    oracle_cents=100 * c,
                    within=int(sec <= limit),
                )
            )
    return result


def table5(decisions):
    rows = []
    for goal, items in group(decisions, "goal").items():
        for field, label in (("oracle", "Oracle"), ("selected", "Vivace")):
            t = [r[field + "_s"] for r in items]
            c = [r[field + "_cents"] for r in items]
            rows.append(
                dict(
                    method=f"{label} {goal}",
                    total_s=sum(t),
                    p50_s=median(t),
                    p90_s=p90(t),
                    total_cents=sum(c),
                    p50_cents=median(c),
                    p90_cents=p90(c),
                )
            )
    return rows


def tolerance(choices, cases):
    rows, detail = [], []
    for pct in BUDGETS:
        picks = [choices[k, pct] for k in cases]
        t, c = total(picks, "candidate_s"), 100 * total(picks, "usd")
        if pct == 0:
            t0, c0 = t, c
        rows.append(
            dict(epsilon_pct=pct, total_s=t, total_cents=c, relative_time=t / t0, relative_cost=c / c0)
        )
        for k in cases:
            p = choices[k, pct]
            detail.append(
                dict(
                    **identity(cases[k]),
                    epsilon_pct=pct,
                    config=p["config"],
                    seconds=p["candidate_s"],
                    cents=100 * p["usd"],
                    stages=p["stages"],
                    tiers=p["tiers"],
                )
            )
    return rows, detail


def nondominated(prices, factor):
    """Drop x if another point y is cheaper and faster by the stated factor in both axes."""
    return {
        k
        for k, (t, c) in prices.items()
        if not any(t >= factor * s and c >= factor * d for s, d in prices.values())
    }


def sensitivity(cases, choices, sample):
    """h16 without R6. Preserve the initial sample in every nested comparison."""
    prices = group(paper("h16-prices"), "case")
    keys = {k for k, v in cases.items() if v["source"] == "h16" and v["query"] != "R6"}
    require(prices.keys() == keys and sum(map(len, prices.values())) == 2229, "h16 latency and cost estimates")
    graph = unique(paper("h16-graphs"), "case", "config")
    new = observations(paper("h16-trials"), additional=True)
    require(len(new) == 622 and len(graph) == 721, "additional h16 measurements")
    for k, cfg in graph:
        r = graph[k, cfg]
        rep = r["representative"]
        dst = graph[k, rep]
        for field in ("graph", "memory"):
            digest(r[field])
            require(r[field] == dst[field], (k, cfg, "alias", field))
        require(
            dst["representative"] == rep and ((k, rep) in new) != (rep in sample[k]), (k, rep, "source")
        )
    require(len({(k, r["graph"]) for (k, _), r in graph.items()}) == 681, "physical graph count")
    stats, details = [], []
    for cutoff in (0, 10, 15, 20, 25):
        pool = {}
        survivors = logical = 0
        for k in sorted(keys):
            p = {
                i: (number(r["predicted_s"]), number(r["predicted_usd"]))
                for i, r in unique(prices[k], "config").items()
            }
            active = nondominated(p, 1 + cutoff / 100) if cutoff else set()
            ids = active | sample[k].keys()
            survivors += len(active)
            logical += len(ids)
            representatives = {graph[k, c]["representative"] for c in ids}
            require(sample[k].keys() <= representatives, (k, "missing original"))
            full = dict(sample[k])
            for c in sorted(representatives - sample[k].keys()):
                point = new[k, c]
                full[c] = point["candidate_s"], point["usd"]
            pool[k] = full
        rows = compare(cases, choices, pool)
        details.extend(dict(cutoff_pct=cutoff, **r) for r in rows)
        for g, items in group(rows, "goal").items():
            stats.append(
                dict(
                    cutoff_pct=cutoff,
                    goal=g,
                    passing=survivors,
                    with_original=logical,
                    graphs=sum(map(len, pool.values())),
                    time_gap_pct=ratio(total(items, "selected_s"), total(items, "oracle_s")),
                    cost_gap_pct=ratio(total(items, "selected_cents"), total(items, "oracle_cents")),
                    within=sum(r["within"] for r in items),
                )
            )
    require(survivors == 717 and logical == 721 and sum(map(len, pool.values())) == 681, "h16 pool")
    ids = lambda pct: {(r["case"], r["goal"]): r["oracle"] for r in details if r["cutoff_pct"] == pct}
    require(ids(20) == ids(25), "h16 oracle stability")
    return stats, details


def transfer(cases, sample, decisions):
    """Rank measured execution candidates using timing coefficients fitted on the other workload."""
    predictions = group(paper("transfer"), "case")
    reference = unique(decisions, "case", "goal")
    detail = []
    require(predictions.keys() == cases.keys(), "transfer cohorts")
    for k, rows in predictions.items():
        by_id = unique(rows, "config")
        require(by_id.keys() == sample[k].keys(), (k, "transfer population"))
        forecast = {t: (number(v["predicted_s"]), number(v["predicted_usd"])) for t, v in by_id.items()}
        for g, pct in GOALS.items():
            best, _, limit = minimize(forecast, pct)
            (picked,) = [config for config, p in by_id.items() if g in p["goals"].split()]
            near(forecast[best][1], forecast[picked][1], (k, g, "refitted selection"))
            require(forecast[picked][0] <= limit + 1e-10, (k, g, "latency tolerance after refitting"))
            ref = reference[k, g]
            sec, charge = sample[k][picked]
            detail.append(
                dict(
                    **identity(cases[k]),
                    goal=g,
                    selected=picked,
                    oracle=ref["oracle"],
                    selected_s=sec,
                    oracle_s=ref["oracle_s"],
                    selected_cents=charge * 100,
                    oracle_cents=ref["oracle_cents"],
                )
            )
    results = [
        dict(
            goal=g,
            cases=len(items),
            time_gap_pct=ratio(total(items, "selected_s"), total(items, "oracle_s")),
            cost_gap_pct=ratio(total(items, "selected_cents"), total(items, "oracle_cents")),
        )
        for g, items in group(detail, "goal").items()
    ]
    return results, detail
