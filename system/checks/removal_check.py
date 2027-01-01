"""Replan each applicable configuration in Figure 10a with one technique excluded."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json

from plan import BASE, catalogs
from support.planning_checks import MEASURED
from planner_fast import entry
from reproduction.common import group, require
from evaluation.scope import case_ids, paper
from variants.ablation import rules, stream, buffer, join_arms


def price(p):
    """Start from ordinary retained placements and add legal exchange payloads."""
    if p.condition.query.inputs:
        join_arms.extend(None, p)
    else:
        rules.add_single_transports(p)
    plans, rows, _ = stream.reprice(p, p.plans[:], p.rows[:], 1)
    # A clipped exchange can also stream individual senders into a map of
    # signed timestamp increments. Charge the largest input and live map.
    clipped = [i for i, v in enumerate(plans) if v.extra.get("transport") == "clipped"]
    if not clipped:
        return plans, rows
    keep = [r for r in rows if r.plan.extra.get("transport") != "clipped"]
    previous = p.pricing
    p.pricing = None
    try:
        for i in clipped:
            if "join" in plans[i].extra:
                plans[i], updated, _ = buffer.adjust_join(p, plans[i], "packed")
                keep.extend(updated)
            else:
                plans[i] = buffer.admission(p, plans[i], "packed")
        if p.pricing is not None:
            keep.extend(p.pricing.run())
    finally:
        p.pricing = previous
    positions = {id(v): i for i, v in enumerate(plans)}
    keep.sort(key=lambda row: positions[id(row.plan)])
    return plans, keep


def compare(p, plans, rows, ref):
    k, arm = ref["case"], ref["arm"]
    p.plans = plans
    p.rows = [r for r in rows if arm not in rules.feature(r.plan, p.condition.query)]
    chosen = p.select()
    if ref["choice"] == "periods":
        require(
            not p.rows and chosen is None and arm == "B",
            (k, arm, "single-window feasibility"),
        )
        return f"{ref['requests']} windows"
    require(chosen is not None, (k, arm, "missing choice"))
    candidate = rules.bind(p, chosen)
    allocated = candidate.estimate["node_memory_mb"]
    enc = json.dumps(allocated, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    actual = candidate.plan.fingerprint, hashlib.sha256(enc).hexdigest()
    require(
        actual == (ref["program"], ref["assignment"]),
        (k, arm, actual, ref["program"], ref["assignment"]),
    )
    require(
        rules.short(rules.feature(chosen.plan, p.condition.query)) == ref["active"],
        (k, arm, "active techniques"),
    )
    return ref["stages"]


def run(keys):
    tasks = group(paper("removals"), "case")
    count = 0
    for k, catalog, doc, _, label in catalogs(BASE / "catalog", keys or sorted(tasks)):
        # A join has separate exchange variants for each legal output. For
        # single inputs, restrict outgoing messages before placement pruning.
        many = bool(doc["query"].inputs)
        widths = []
        for i, ref in enumerate(tasks[k]):
            arm = "A" if many else ref["arm"]
            if i == 0 or not many:
                limits = (
                    replace(MEASURED, exchange_time_parts=(), join_time_parts=())
                    if arm == "B"
                    else MEASURED
                )
                with rules.restrict(arm, Counter()):
                    result = entry.plan(
                        doc,
                        catalog.store,
                        catalog.setup,
                        arm="planner",
                        locations=catalog.paths,
                        prune=False,
                        bound=False,
                        rules=limits,
                    )
                p = result.planner
                plans, rows = price(p)
            widths.append(ref["arm"] + " " + compare(p, plans, rows, ref))
            count += int(ref["arm"] != "A")
        print(k, label, "  ".join(widths), flush=True)
    if not keys:
        require(count == 65, "Figure 10a coverage")
    print(count, "comparisons with one technique excluded verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases", nargs="+", help="Configurations in Figure 10a, such as h16/R3b.")
    args = cli.parse_args()
    keys = case_ids(args.cases) if args.cases else None
    if keys:
        outside = set(keys) - {x["case"] for x in paper("removals")}
        if outside:
            cli.error(f"No Figure 10a comparison for {sorted(outside)}")
    run(keys)
