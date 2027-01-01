"""Fit on one workload and rank the other workload's fixed measured pool (§6.4.2)."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
from dataclasses import replace
from pathlib import Path

# Install the offline paths and block service calls before importing the planner.
from plan import BASE, catalogs
from checks.calibration_fit import observations, fit
from planner_fast import entry
from support.planning_checks import MEASURED, OBJECTIVES
from reproduction.common import group, near, require, save, unique
from evaluation.scope import GOALS, main_records, paper, workload
from checks.study_checks import configuration

FACTORS = {g: 1 + pct / 100 for g, pct in GOALS.items()}


def train(cases):
    """Hold out whole workloads, including both goals and all of their templates."""
    workers = main_records("calibration", cases)
    require(len(workers) == 1759, "Training observations")
    profiles = {}
    for target, sources in (("TPC-BiH", {"Azure"}), ("SpotLake", {"h1", "h2", "h4"})):
        learn = {k for k, r in cases.items() if r["source"] in sources}
        test = {k for k, r in cases.items() if r["dataset"] == target}
        templates = lambda keys: {cases[k]["query"] for k in keys}
        require(not (templates(learn) & templates(test)), "Query leakage")
        rows = [r for r in workers if r["case"] in learn]
        stages, overhead, residual = observations(rows, learn)
        coeff = fit(stages, overhead, residual)
        profiles[target] = coeff
        print(
            f"{len(learn)} training configurations, {len(rows)} workers. Testing {len(test)} {target} configurations.",
            flush=True,
        )
    return profiles


def price_case(catalog, query, coefficients, sample, *, factors=FACTORS):
    """Apply one fitted profile. Only the candidate IDs of the sample are needed here."""
    setup = catalog.setup
    arms = {
        arm: dict(
            values,
            constants=replace(values["constants"], **coefficients),
            select_options=dict(values["select_options"]),
        )
        for arm, values in setup.arms.items()
    }
    for goal, factor in factors.items():
        arms[OBJECTIVES[goal]]["select_options"]["latency_bound_factor"] = factor
    result = entry.plan(
        query,
        catalog.store,
        replace(setup, arms=arms),
        arm=OBJECTIVES["L"],
        locations=catalog.paths,
        rules=MEASURED,
        bound=False,
    )
    planner = result.planner
    rows = planner.rows
    times, _ = planner.compared(rows)
    forecasts = {}
    restricted = []
    for row, seconds in zip(rows, times, strict=True):
        token = configuration(planner, row)
        if token in sample:
            require(token not in forecasts, ("Ambiguous execution candidate ID", token))
            forecasts[token] = (float(seconds), float(row.usd))
            restricted.append(row)
    require(forecasts.keys() == sample, ("Missing candidates", sample - forecasts.keys()))

    planner.rows = restricted
    picks = {}
    for goal, factor in factors.items():
        planner.condition.select_options["latency_bound_factor"] = factor
        picks[goal] = configuration(planner, planner.select())
    return forecasts, picks


def run(out=None):
    cases = workload()
    profiles = train(cases)
    links = group(main_records("candidates", cases), "case")
    forecasts = []
    for k, catalog, request, _, _ in catalogs(BASE / "catalog", sorted(cases)):
        sample = {v["config"] for v in links[k]}
        prices, selected = price_case(catalog, request, profiles[cases[k]["dataset"]], sample)
        for cfg, (seconds, usd) in sorted(prices.items()):
            forecasts.append(
                dict(
                    case=k,
                    config=cfg,
                    predicted_s=seconds,
                    predicted_usd=usd,
                    goals=" ".join(g for g in GOALS if selected[g] == cfg),
                )
            )
        require(set(selected) == GOALS.keys() and set(selected.values()) <= sample, (k, "refit choices"))
    require(len(forecasts) == 596, "Refit coverage")
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
        save(out / "transfer.csv", forecasts)
        save(out / "transfer-profiles.csv", [dict(held_out=k, **v) for k, v in profiles.items()])
    else:
        refs = unique(paper("transfer"), "case", "config")
        for r in forecasts:
            ref = refs[r["case"], r["config"]]
            require(r["goals"] == ref["goals"], (r, "choice after refit"))
            for k in ("predicted_s", "predicted_usd"):
                near(r[k], float(ref[k]), (r, k))
        for r in paper("transfer-profiles"):
            for k, v in profiles[r["held_out"]].items():
                near(v, float(r[k]), k)
    print(f"Refitted timing coefficients and ranked {len(forecasts)} measured execution candidates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Write timing coefficients, estimates and selections to a new directory"
    )
    run(parser.parse_args().out)
