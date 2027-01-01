"""Rebuild the four h16 R3b graphs of Figure 10b offline."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

from dataclasses import replace

from support.offline import BASE, install

install()
from plan import catalogs
from planner_fast import entry, submit
from support.planning_checks import MEASURED, PIN, PROFILE
from reproduction.common import require

from vivace.observation_exec import time_exchange

# Graph IDs and stages from the fixed-memory h16 experiment.
EXPECTED = {
    "A": ("e6e9c01b2dbc", [32, 16, 1], 10240),
    "B": ("4fa8ff151d3a", [128, 4, 1], 10240),
    "C": ("e8822b648120", [32, 16, 1], 10240),
    "D": ("a23f49876311", [32, 16, 1], 10240),
}


def reroute(candidate, kind):
    """Keep the chosen exchange tree and allocations fixed for C and D."""
    if kind == "C":
        root = time_exchange.rows_variant(candidate.plan)
        route = dict(payload="rows")
    elif kind == "D":
        root = time_exchange.root_completion_variant(candidate.plan)
        route = dict(completion="root")
    else:
        raise ValueError(kind)
    require(root is not None, kind)
    options = dict(candidate.execution)
    options["exchange_time"] = dict(options["exchange_time"], **route)
    return replace(
        candidate,
        compilation=replace(candidate.compilation, plans=[root]),
        plan=root,
        estimate=dict(candidate.estimate, plan_id=root.fingerprint),
        execution=options,
    )


def reselect(planner, predicate):
    planner.rows = [row for row in planner.rows if predicate(row)]
    require(planner.rows, "no eligible control")
    planner.select()
    return planner.materialize()


def candidates(catalog, doc, case):
    def solve(query, rules):
        return entry.plan(
            query,
            catalog.store,
            catalog.setup,
            arm="planner",
            locations=catalog.paths,
            rules=rules,
            bound=False,
        )

    require(case == "q36", case)
    original = solve(doc, MEASURED)
    a = original.candidate
    b = reselect(original.planner, lambda r: "exchange" not in r.plan.extra)
    return dict(A=a, B=b, C=reroute(a, "C"), D=reroute(a, "D"))


def run():
    graphs = {}
    for key, catalog, doc, _, _ in catalogs(BASE / "catalog", ["q36"]):
        for label, plan in candidates(catalog, doc, key).items():
            graph = submit.graph_of(
                plan,
                PROFILE,
                pin=PIN,
                versions={int(t): "1" for t in PROFILE["dispatch_pacing_capacity"]},
                job_id="obs-control",
                runtime_mode="local_dag",
            )
            plan_id, stages, size = EXPECTED[label]
            found = [len(nodes) for _, nodes in sorted(graph["stages"].items())]
            require(graph["plan_id"] == plan_id and found == stages, (label, graph["plan_id"], found))
            require(set(graph["node_memory_mb"].values()) == {size}, (label, "tiers"))
            graphs[label] = graph
            print(label, plan_id, found, size, "MiB")
    for a, b in (("A", "C"), ("A", "D")):
        require(
            graphs[a]["node_memory_mb"] == graphs[b]["node_memory_mb"], (a, b, "changed task assignment")
        )


if __name__ == "__main__":
    run()
