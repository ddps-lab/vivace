"""Compare earliest placement with every permitted placement for each configuration."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

# plan installs the offline import path and network guard.
from plan import BASE, catalogs
from checks.placement_search import ALL, SEARCH, placements
from planner_fast import join
from support.planning_checks import check_complete, compare, complete_pair
from reproduction.common import near, read, require, save, unique
from vivace.observation_exec import broadcast_graph, planner, time_tiling
from vivace.observation_exec.runtime_common import leaf_nodes


def join_tree(query, extra):
    """Take the actual ownership contract and input cuts before a graph is built."""

    class LayoutReady(Exception):
        pass

    def capture(q, spec, analysis, forest, **kw):
        require(query == q, "Unexpected join prefix")
        raise LayoutReady(spec, analysis)

    request = extra["request"]
    build = join.range_proof if extra["kind"] == "range" else broadcast_graph.graph_for
    try:
        with patch.object(planner, "_search_trees", capture):
            build(
                query=query,
                left_manifest=extra["left"].manifest,
                right_manifest=extra["right"].manifest,
                **{
                    k: request[k]
                    for k in ("left_source", "left_footer", "right_source", "right_footer", "affinity")
                },
            )
    except LayoutReady as result:
        spec, analysis = result.args
    else:
        raise ValueError("Missing join layout")
    t = extra["parts"]
    if t > 1:
        cuts = time_tiling.window_cuts(spec, t, microseconds=True)
        spec = replace(
            planner.layout(spec.keys, cuts, "TK", len(spec.keys)),
            inputs=spec.inputs,
            co_partition=spec.co_partition,
            snapshot=spec.snapshot,
        )
    name = "time_first" if t > 1 else "direct"
    return spec, analysis, next(tree for tree in planner.trees(spec) if tree.name == name)


def eligible(root, query):
    """The output accepted by key_exchange.derive and broadcast_graph.graph_for."""
    states = {n.interface for n in leaf_nodes(root)}
    if not root.children or len(states) != 1:
        return False
    s = states.pop().summary
    if s is None or s.representation != "observation" or s.functional:
        return False
    at = [i for i, op in enumerate(query.ops) if op.kind == "at"]
    if at:
        return s.at == at[0] and s.end == s.at + 1
    return s.end == len(query.ops) and query.ops[s.at].kind == "reduce"


def placement(root):
    """Count positions of operators, preserving the other encoding choices."""
    levels = []
    nodes = [root]
    while nodes:
        at_level = {tuple((a.rule, a.at) for a in node.actions) for node in nodes}
        require(len(at_level) == 1, "Mixed operator placement")
        levels.append(at_level.pop())
        nodes = [child for node in nodes for child in node.children]
    return tuple(reversed(levels))


def check_join_shapes(query, plans):
    # The left producer count cannot change the key task's output contract.
    seen = set()
    for plan in plans:
        x = plan.extra
        if x["kind"] == "co_located":
            require(len(plan.levels) == 1, "Unexpected co-located join")
            continue
        width = x["right"].count if x["kind"] == "range" else x["left"].count
        family = (x["kind"], width, x["parts"])
        if family in seen:
            continue
        seen.add(family)
        spec, analysis, tree = join_tree(query, x)
        target = planner.Interface(len(query.ops))

        def schedules(find, early):
            tables, _ = find(query, spec, analysis, (tree,), earliest=early)
            return {placement(p) for p in tables[0].get(target, []) if eligible(p, query)}

        reduced = schedules(SEARCH, True)
        current = reduced if x["parts"] > 1 else schedules(SEARCH, False)
        expanded = schedules(ALL, False)
        require(current == reduced and len(reduced) == 1 and reduced <= expanded, family)
        if x["parts"] == 1:
            require(reduced == expanded, family)
        else:
            # Operator 2 is instant SUM and operator 3 is MAX, after the join and filter.
            def time_actions(plans):
                return {seq[1] for seq in plans}

            merged = (("MERGE", 0),)
            history = merged + (("FINALIZE", 2),)
            maximum = history + (("LIFT", 3),)
            require(time_actions(reduced) == {maximum}, family)
            require(len(expanded) == 3 and time_actions(expanded) == {maximum, history, merged}, family)


def split_key(plan):
    x = plan.extra
    return (x["ownership"], tuple(str(x[s].manifest["cuts"]) for s in ("left", "right")))


def dominated(pl):
    """Count extra rows with a faster or cheaper, no-worse original on the same split."""
    by_split = defaultdict(list)
    added = []
    seconds, _ = pl.compared(pl.rows)
    for row, t in zip(pl.rows, seconds, strict=True):
        x = row.plan.extra
        if x.get("parts", 1) <= 1:
            continue
        key = split_key(row.plan)
        if "placement" in x:
            added.append((key, t, row.usd))
        else:
            by_split[key].append((t, row.usd))
    fronts = {}
    for key, costs in by_split.items():
        times, price = zip(*sorted(costs))
        fronts[key] = (times, list(accumulate(zip(price, times), min)))
    count = 0
    for key, t, usd in added:
        if key in fronts:
            times, best = fronts[key]
            stop = bisect_right(times, t)
            if stop and best[stop - 1] < (usd, t):
                count += 1
    return count


def census(key, mode, pl):
    # An early memory rejection can hide an unsupported operation higher in
    # the tree. Only fully evaluated trees give the pre-admission count.
    require(pl.census["plans_without_fitting_tier"] == 0, (key, mode, "incomplete placement count"))
    permitted = {id(r.plan) for r in pl.rows}
    result = dict(
        case=key,
        search=mode,
        generated=len(pl.plans),
        admitted=len(permitted),
        priced=len(pl.rows),
        time_splits=0,
    )
    for p in pl.plans:
        if p.extra.get("parts", 1) > 1 and "placement" not in p.extra:
            result["time_splits"] += 1
    for label in ("history", "partial"):
        ids = {id(p) for p in pl.plans if p.extra.get("placement") == label}
        result[label + "_generated"] = len(ids)
        result[label + "_admitted"] = len(ids & permitted)
        result[label + "_priced"] = sum(id(r.plan) in ids for r in pl.rows)
    result["dominated_same_split"] = dominated(pl) if result["history_generated"] else 0
    return result


def check_case(k, catalog, doc, refs, query, earliest=None):
    """Compare operator placements, reusing an unbounded search when available."""
    is_join = bool(doc["query"].inputs)
    require(is_join == (query in ("R5", "R6")), (k, "comparison scope"))
    records, signatures = [], []
    prices = {}
    for mode in ("earliest", "every"):
        with placements(mode == "every", is_join=is_join):
            if mode == "earliest" and earliest is not None:
                pair = earliest
            else:
                pair = complete_pair(catalog, doc, count_generated=True)
            result = pair["L"][0]
            pl = result.planner
            if is_join and mode == "earliest":
                check_join_shapes(doc["query"], pl.plans)
            records.append(census(k, mode, pl))
            for goal in "LC":
                result, selection, _ = pair[goal]
                data = check_complete(result)
                if k == "q16" and goal == "L":
                    prices[mode] = data["chosen_s"], selection["predicted_usd"]
                    if mode == "every":
                        for a, b in zip(prices["earliest"], prices["every"]):
                            near(a, b, "q16L placement tie")
                if mode == "earliest":
                    compare(selection, refs[k + goal])
                signatures.append(
                    dict(
                        choice=k + goal,
                        search=mode,
                        **{s: selection[s] for s in ("plan", "memory_hash", "shape", "delivery")},
                    )
                )
            del pair, result, pl
    return records, signatures


def run(cases):
    records, signatures = [], []
    for k, c, doc, refs, query in catalogs(BASE / "catalog", cases):
        counted, selected = check_case(k, c, doc, refs, query)
        records.extend(counted)
        signatures.extend(selected)
        print(k, query, "plans", counted[1]["generated"], "->", counted[0]["generated"], flush=True)
    return records, signatures


def validate(records, signatures):
    baseline = unique(read("placement-counts"), "case", "search")
    for r in records:
        require({k: str(v) for k, v in r.items()} == baseline[r["case"], r["search"]], r)
    observed = unique(read("placement-times"), "choice", "search", "round")
    for r in signatures:
        for i in range(3):
            timing = observed[r["choice"], r["search"], str(i)]
            require(all(v == timing[k] for k, v in r.items()), (r["choice"], i, r["search"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--cases", nargs="+")
    parser.add_argument("--export", type=Path, help="Write fresh counts and choices to a new directory")
    args = parser.parse_args()
    from evaluation.scope import case_ids

    rows, selected = run(case_ids(args.cases) if args.cases else None)
    if args.all:
        require(len(rows) == 116 and len(selected) == 232, "Incomplete placement comparison")
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        save(args.export / "placement-counts.csv", rows)
        save(args.export / "placement-choices.csv", selected)
    else:
        validate(rows, selected)
    print(f"{len(rows) // 2} configurations · {len(selected)} selections across both placement searches", flush=True)
