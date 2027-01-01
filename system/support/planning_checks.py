"""Common settings for offline plan selection and the join experiments."""

import hashlib
import json
from collections import Counter
from copy import copy
from dataclasses import replace

from planner_fast import entry, layouts, pipeline, submit
from support.planner_pin import verified
from reproduction.common import near, number, require

PIN = verified()
PROFILE = {
    "graph_validation": "identity",
    "payload_validation": "identity",
    "ordinary_payload_validation": "identity",
    "control_validation": "binding",
    "dispatch_pacing_capacity": {"512": 64, "1024": 64, "1769": 129, "3008": 64, "5120": 160, "10240": 129},
}
OBJECTIVES = {"L": "planner", "C": "cost_first"}
# The client evaluated an extra partitioning of the right input to each join.
# The fastest execution candidate sets the limit for the latency tolerance.
MEASURED = replace(layouts.RULES, join_right=(2, 4, 8, 16, 32, 64, 128))


def fingerprint(assigned):
    payload = json.dumps(assigned, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def decision(catalog, doc, goal, *, rules=MEASURED, bound=True):
    """Run a complete search for a single objective, returning only local data."""
    require(not pipeline.Planner.certified_parts, "unexpected result delivery restriction")
    res = entry.plan(
        doc,
        catalog.store,
        catalog.setup,
        arm=OBJECTIVES[goal],
        locations=catalog.paths,
        rules=rules,
        bound=bound,
    )
    require(res.candidate is not None, (doc["name"], goal, "no plan admitted"))
    return describe(res)


def describe(res):
    """Build one local graph and extract the fields in the selection records."""
    graph = submit.graph_of(
        res.candidate,
        PROFILE,
        pin=PIN,
        versions={int(k): "1" for k in PROFILE["dispatch_pacing_capacity"]},
        job_id="obs-local-replay",
        runtime_mode="local_dag",
    )
    assigned = graph["node_memory_mb"]
    sizes = Counter(assigned.values())
    shape = [len(level) for _, level in sorted(graph["stages"].items())]
    require(sum(shape) == len(assigned), "Task count in graph")
    require(set(map(str, sizes)) <= PROFILE["dispatch_pacing_capacity"].keys(), "Configured memory sizes")
    summary = dict(
        plan=graph["plan_id"],
        memory_hash=fingerprint(assigned),
        tiers=" ".join(f"{count}x{size}" for size, count in sorted(sizes.items())),
        shape="+".join(map(str, shape)),
        delivery=graph.get("terminal_delivery"),
        predicted_execution_s=float(res.row.seconds),
        predicted_usd=float(res.row.usd),
    )
    return res, summary, assigned


def complete_pair(catalog, doc, *, count_generated=False):
    """Price one common pool without a latency bound, then apply both objectives.

    An objective-dependent bound would discard candidates needed by the other
    choice. When counting generated plans, also finish structural checks
    on plans that exceed the memory budget at an early stage. Final memory
    admission still determines which candidates can be selected.
    """
    def pricing_inputs(goal):
        selection = catalog.setup.selection(OBJECTIVES[goal])
        options = dict(selection["select_options"])
        factor = options.pop("latency_bound_factor")
        common = {k: v for k, v in selection.items() if k != "arm"}
        return dict(common, select_options=options), factor

    left, _ = pricing_inputs("L")
    right, factor = pricing_inputs("C")
    require(left == right, "The two objectives need separate pricing inputs")
    require(not pipeline.Planner.certified_parts, "unexpected result delivery restriction")
    first = entry.plan(
        doc, catalog.store, catalog.setup, arm=OBJECTIVES["L"], locations=catalog.paths,
        rules=MEASURED, prune=not count_generated, bound=False,
    )
    require(first.candidate is not None, (doc["name"], "L", "no plan admitted"))
    # Keep the selected row and the mutable layout list separate. Materializing
    # a selected candidate may seal the snapshot of its layout.
    other = copy(first.planner)
    other.condition = replace(
        first.condition, arm=OBJECTIVES["C"], layouts=list(first.condition.layouts),
        select_options=dict(first.condition.select_options, latency_bound_factor=factor),
    )
    require(other.select() is not None, (doc["name"], "C", "no plan admitted"))
    second = entry.Result(other.materialize(), other, other.condition)
    return {"L": describe(first), "C": describe(second)}


def compare(actual, record):
    for key, value in actual.items():
        note = (record["choice"], key)
        if key in {"predicted_execution_s", "predicted_usd"}:
            near(value, number(record[key]), note)
        else:
            require(value == record[key], (*note, value, record[key]))


def check_complete(res):
    """Compute the latency limit from the minimum estimated latency and the latency tolerance."""
    p = res.planner
    times, _ = p.compared(p.rows)
    i = next(i for i, item in enumerate(p.rows) if item is res.row)
    fastest = float(min(times))
    factor = p.condition.select_options["latency_bound_factor"]
    limit = fastest * factor
    require(fastest > 0 and times[i] <= limit * (1 + 1e-9), "Selected candidate exceeds the latency tolerance")
    require(
        res.row.usd
        <= min(row.usd for row, t in zip(p.rows, times, strict=True) if t <= limit * (1 + 1e-9))
        * (1 + 1e-9),
        "Lower estimated cost within the latency tolerance",
    )
    return dict(priced=len(times), fastest_s=fastest, limit_s=limit, chosen_s=float(times[i]))
