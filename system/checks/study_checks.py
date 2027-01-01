"""Verify execution candidate sampling, latency tolerances and partitioning choices."""

import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache

from evaluation.scope import SAMPLING_GOALS
from reproduction.common import group, near, number, read, require

FAMILIES = {
    "time": {"T/monthly", "T/monthly/time", "T/year", "T/year/time", "raw/time", "time"},
    "key": {"raw/key_ranges", "K/footer_ranges", "K/leading", "K/extended_prefix", "key"},
}


def configuration(planner, row):
    """ID of an execution candidate within a configuration. It includes per-level state choices and join root execution."""
    layout = row.plan
    x = layout.extra.get("exchange")
    n = len(layout.levels)
    body = [
        str(getattr(row, "label", "")) if layout.layout < 0 else "",
        planner.condition.layouts[layout.layout].name if layout.layout >= 0 else "",
        getattr(layout.shape, "kind", ""),
        x.parts if x is not None else 0,
        layout.extra.get("ownership") or "",
        row.delivery,
        repr(layout.shape.key) if hasattr(layout.shape, "key") else repr(layout.shape),
        [level.count for level in layout.levels],
        [[int(v) for v in t[row.variant]] for t in layout.variants.tiers[:n]]
        if layout.variants is not None
        else str(getattr(row, "label", "")) + str(row.variant),
    ]
    return hashlib.sha256(json.dumps(body).encode()).hexdigest()[:14]


@lru_cache(maxsize=1)
def cohorts():
    return group(read("candidates"), "case"), group(read("policies"), "case")


def restricted(p, row, axis):
    plan = row.plan
    return (
        plan.layout >= 0
        and "exchange" not in plan.extra
        and re.sub(r"/\d+", "", p.condition.layouts[plan.layout].name) in FAMILIES[axis]
    )


def priced(key, p):
    """Resolve every scheduled ID uniquely. Never use the first occurrence of a repeated key."""
    study, policies = cohorts()
    times, _ = p.compared(p.rows)
    positions = defaultdict(list)
    tokens = [configuration(p, row) for row in p.rows]
    for i, token in enumerate(tokens):
        positions[token].append(i)
    budgets = {}
    result = {}
    for item in study[key]:
        token = item["config"]
        hits = positions[token]
        require(len(hits) == 1, (key, token, len(hits), "expected exactly one matching execution candidate"))
        i = hits[0]
        row = p.rows[i]
        near(row.usd, number(item["predicted_usd"]), (key, token, "estimated cost"))
        if item["predicted_s"]:
            near(times[i], number(item["predicted_s"]), (key, token, "comparison time"))
        if item["predicted_execution_s"]:
            near(row.seconds, number(item["predicted_execution_s"]), (key, token, "execution estimate"))
        if item["shape"]:
            require(
                "+".join(str(level.count) for level in row.plan.levels) == item["shape"],
                (key, token, "shape"),
            )
        for pct in item["percentages"].split():
            require(int(pct) not in budgets, (key, "repeated latency tolerance"))
            budgets[int(pct)] = row
        result[token] = row
    require(sorted(budgets) == [0, 5, 10, 15, 25, 50, 75, 100, 150, 200], (key, "latency tolerances"))
    opts = p.condition.select_options
    previous = opts["latency_bound_factor"]
    original = p.rows
    try:
        for pct, row in budgets.items():
            opts["latency_bound_factor"] = 1 + pct / 100
            require(p.select() is row, (key, pct, "different selected row"))
        # The archived, fixed-partition candidates are sampled at the original budget.
        # The paired axis experiment has separate records for the final L setting.
        opts["latency_bound_factor"] = 1 + SAMPLING_GOALS["L"] / 100
        for item in policies.get(key, []):
            p.rows = [r for r in original if restricted(p, r, item["axis"])]
            picked = p.select()
            require(
                (configuration(p, picked) if picked is not None else "") == item["config"],
                (key, item, "partition decision"),
            )
    finally:
        p.rows = original
        opts["latency_bound_factor"] = previous
        p.select()
    if key in seeds():
        expected = {r["sample_group"]: r["config"] for r in study[key] if r["sample_group"]}
        obtained = sample_roles(key, p, times, tokens, budgets)
        require(
            expected == obtained, (key, "changed sample", set(expected.items()) ^ set(obtained.items()))
        )
    return result


def check_graphs(key, planner, rows):
    """Check the computations even when estimated costs or plan IDs agree."""
    from collections import Counter

    from planner_fast import submit
    from support.planning_checks import PIN, PROFILE, fingerprint

    previous = planner.selected
    try:
        for item in cohorts()[0][key]:
            token = item["config"]
            planner.selected = rows[token]
            graph = submit.graph_of(
                planner.materialize(),
                PROFILE,
                pin=PIN,
                versions={int(t): "1" for t in PROFILE["dispatch_pacing_capacity"]},
                job_id="obs-local-control",
                runtime_mode="local_dag",
            )
            tiers = Counter(graph["node_memory_mb"].values())
            actual = dict(
                plan=graph["plan_id"],
                memory_hash=fingerprint(graph["node_memory_mb"]),
                continued=str(int(bool(graph.get("root_continuation")))),
                fused=str(int(bool(graph.get("fused_root")))),
                delivery=graph["terminal_delivery"],
                tiers=" ".join(f"{v}x{m}" for m, v in sorted(tiers.items())),
                stages="+".join(str(len(v)) for _, v in sorted(graph["stages"].items())),
            )
            for attr, value in actual.items():
                require(value == item[attr], (key, token, attr, "wire graph differs", item[attr], value))
    finally:
        planner.selected = previous
    return len(rows)


@lru_cache(maxsize=1)
def expansion():
    return (group(read("h16-prices"), "case"), group(read("h16-graphs"), "case"))


def expansion_prices(key, planner):
    """Compare estimated costs and latencies without building candidate graphs."""
    from reproduction.common import unique

    census, _ = expansion()
    if key not in census:
        return
    values = unique(census[key], "config")
    prices, _ = planner.compared(planner.rows)
    matches = {}
    for row, time in zip(planner.rows, prices, strict=True):
        token = configuration(planner, row)
        require(token in values and token not in matches, (key, token, "h16 census"))
        near(float(time), number(values[token]["predicted_s"]), (key, token, "estimated latency"))
        near(float(row.usd), number(values[token]["predicted_usd"]), (key, token, "estimated cost"))
        matches[token] = row
    require(matches.keys() == values.keys(), (key, "missing latency and cost estimates"))
    return matches


def check_expansion(key, planner, matches):
    """Build the extended candidate graphs only when requested."""
    from planner_fast import submit
    from support.planning_checks import PIN, PROFILE

    if matches is None:
        return
    _, measurements = expansion()
    previous = planner.selected
    original = {}
    public = {}

    def digest(x):
        return hashlib.sha256(
            json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()

    try:
        for r in measurements[key]:
            planner.selected = matches[r["config"]]
            g = submit.graph_of(
                planner.materialize(),
                PROFILE,
                pin=PIN,
                versions={int(t): "1" for t in PROFILE["dispatch_pacing_capacity"]},
                job_id="obs-local-control",
                runtime_mode="local_dag",
            )
            require(
                g["plan_id"] == r["plan"] and digest(g["node_memory_mb"]) == r["memory"],
                (key, r["config"], "expanded graph"),
            )
            clean = {k: v for k, v in g.items() if k not in {"job_id", "submitted_at_epoch_s"}}
            parts = {k: hashlib.sha256(v).hexdigest() for k, v in getattr(g, "parts", {}).items()}
            new = digest(dict(core=clean, parts=parts))
            old = r["graph"]
            require(
                original.setdefault(old, new) == new and public.setdefault(new, old) == old,
                (key, r["config"], "changed graph equivalence class"),
            )
    finally:
        planner.selected = previous
    print(
        f"{key}  {len(matches)} execution candidates evaluated, {len(matches.keys() & {r['config'] for r in measurements[key]})} candidate IDs including the original sample, "
        f"{len(public)} distinct execution graphs (expanded pool)",
        flush=True,
    )


@lru_cache(maxsize=1)
def seeds():
    return {r["case"]: int(r["seed"]) for r in read("sampling")}


def sample_roles(key, p, times, tokens, budgets):
    """Rebuild the initial sample from latency and cost estimates before varying latency tolerances or partitioning."""
    import random

    rows = p.rows
    index = {id(r): i for i, r in enumerate(rows)}
    t = [float(x) for x in times]
    u = [r.usd for r in rows]
    first = min(t)
    by_price = defaultdict(list)
    cost = lambda i: (u[i], t[i])
    for i in range(len(rows)):
        by_price[round(t[i], 12), round(u[i], 15)].append(i)
    all_ids = range(len(rows))
    old = p.selected

    def layout(i):
        plan = rows[i].plan
        return (
            plan.layout,
            plan.extra.get("ownership", ""),
            getattr(plan.shape, "kind", ""),
            getattr(plan.extra.get("exchange"), "parts", 0),
        )

    taken = {}

    def take(role, positions):
        for j in positions:
            tied = by_price[round(t[j], 12), round(u[j], 15)]
            if len(tied) > 1:
                p.rows = [rows[i] for i in tied]
                j = index[id(p.select())]
            if tokens[j] not in taken.values():
                taken[role] = tokens[j]
                return

    try:
        a, b = (index[id(budgets[SAMPLING_GOALS[g]])] for g in ("L", "C"))
        if tokens[a] == tokens[b]:
            taken["narrow+wide"] = tokens[a]
        else:
            taken.update(narrow=tokens[a], wide=tokens[b])
        take("fastest", sorted(all_ids, key=lambda i: (t[i], u[i])))
        take("cheapest", sorted(all_ids, key=cost))
        take("low-cost-near", sorted((i for i in all_ids if t[i] <= 1.1 * first), key=cost))
        take("low-cost-middle", sorted((i for i in all_ids if 1.1 * first < t[i] <= 1.3 * first), key=cost))
        initial = {layout(a), layout(b)}
        near = [i for i in all_ids if t[i] <= 2 * first]
        take(
            "other-layout",
            sorted((i for i in near if layout(i) not in initial), key=lambda i: (u[i] * t[i], t[i])),
        )
        if len(taken) < 7:
            take("low-cost-wide", sorted(near, key=cost))
        pool = [i for i in all_ids if t[i] <= 4 * first]
        random.Random(seeds()[key]).shuffle(pool)
        take("random", pool)
    finally:
        p.rows = rows
        p.selected = old
    return taken
