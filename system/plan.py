"""Rebuild candidate plans and verify execution candidate selection offline."""

import argparse
from pathlib import Path
from support.offline import BASE, install

install()

from support.case_catalog import catalogs, bind, from_csv, SQLSession, histories, statement

__all__ = ["BASE", "catalogs", "run", "bind", "from_csv", "SQLSession", "histories", "statement"]
from support.planning_checks import OBJECTIVES, check_complete, compare, complete_pair, decision
from reproduction.common import require
from checks.study_checks import check_graphs, check_expansion, cohorts, configuration, expansion_prices, priced
from evaluation.scope import GOALS, workload, case_ids


def run(folder, requested, controls=False, *, deep=False, summary=False, experiments=False):
    """Check selected graphs. Price all candidates for controls and build their graphs only for deep checks."""
    inputs = workload()
    total = len(inputs) if requested is None else len(requested)
    selections = tasks = study_count = 0
    controls = controls or deep or experiments or requested is None
    if experiments:
        from checks.instant_check import check as check_memory
        from checks.placement_audit import check_case, validate
        from evaluation.scope import paper
        from reproduction.common import unique

        estimates = unique(paper("estimates"), "case")
        require(estimates.keys() == inputs.keys(), "Estimate coverage")
        placements, signatures = [], []
    print("Offline plan selection", flush=True)
    for index, (k, catalog, query, refs, name) in enumerate(catalogs(folder, requested), 1):
        label = f"{inputs[k]['source']}/{name}"
        if controls:
            pair = complete_pair(catalog, query, count_generated=experiments)
        else:
            pair = {goal: decision(catalog, query, goal) for goal in OBJECTIVES}
        labels = []
        for goal, (res, selected, assigned) in pair.items():
            compare(selected, refs[k + goal])
            tasks += len(assigned)
            selections += 1
            candidate = configuration(res.planner, res.row)
            if not summary:
                workers = selected["shape"].replace("+", " → ")
                sizes = ", ".join(size.replace("x", "×") for size in selected["tiers"].split())
                labels.append(
                    f"  Vivace {goal} · {GOALS[goal]}% latency tolerance · execution candidate {candidate} · plan {selected['plan']}\n"
                    f"    Workers by stage {workers} · workers × MiB {sizes}\n"
                    f"    Partitioning and exchange · {res.candidate.ownership}"
                )
            if controls:
                chosen = [
                    item["config"] for item in cohorts()[0][k]
                    if str(GOALS[goal]) in item["percentages"].split()
                ]
                require(chosen == [candidate], (k, goal, "execution candidate ID"))
                check_complete(res)
            if deep:
                # A bounded search is goal-specific and cannot share the full pool.
                bounded, again, placement = decision(catalog, query, goal)
                compare(again, refs[k + goal])
                require(assigned == placement, (k, goal, "different task assignments without cost bounds"))
                del bounded
        if controls:
            planner = pair["L"][0].planner
            rows = priced(k, planner)
            study_count += len(rows)
            extended = expansion_prices(k, planner)
            if deep:
                check_graphs(k, planner, rows)
                check_expansion(k, planner, extended)
            del rows, planner, extended
        if experiments:
            check_memory(k, catalog, query, refs, estimates[k], selection=pair["L"])
            counted, selected_plans = check_case(k, catalog, query, refs, name, earliest=pair)
            placements.extend(counted)
            signatures.extend(selected_plans)
        del pair, res
        if not summary:
            print(f"{label} ({k})", *labels, sep="\n", flush=True)
        elif index == 1 or index % 10 == 0 or index == total:
            print(f"  {index}/{total} configurations · {label}", flush=True)
    require(selections == 2 * total, "Incomplete plan selection")
    if controls:
        if requested is None:
            require(study_count == 596 and tasks == 4059, "Incomplete candidate or task coverage")
        print(f"{study_count} measured execution candidates matched, with {5 * selections} selections across latency tolerances.")
    if experiments:
        require(len(placements) == 2 * total and len(signatures) == 4 * total, "Incomplete placements")
        validate(placements, signatures)
        print(f"{total} memory comparisons and {len(signatures)} operator placement selections matched.")
    noun = "configuration" if selections == 2 else "configurations"
    print(f"{total} {noun}, {selections} selections, {tasks:,} worker memory assignments matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=BASE / "catalog")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--cases", nargs="+", default=["h16/R3b"], metavar="ID")
    select.add_argument(
        "--all", action="store_true", help="Rebuild the decisions in all 58 main configurations"
    )
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Also check estimated latency and cost and the selections across latency tolerances",
    )
    parser.add_argument("--deep", action="store_true",
                        help="Also compare bounded searches and construct every measured candidate graph")
    parser.add_argument("--experiments", action="store_true",
                        help="Include the memory and operator placement experiments in the same catalog pass")
    parser.add_argument("--summary", action="store_true", help="Show progress without individual plans")
    args = parser.parse_args()
    run(args.catalog.resolve(), None if args.all else case_ids(args.cases), args.controls,
        deep=args.deep, experiments=args.experiments, summary=args.summary)
