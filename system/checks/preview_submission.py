"""Build Vivace submission graphs offline using the example deployment."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
import json
from collections import Counter
from pathlib import Path

# Import plan first. It disables network access before loading the engine.
from plan import BASE, catalogs
from cloud import session
from support.planning_checks import fingerprint
from reproduction.common import read, require, unique
from evaluation.scope import case_ids, workload
from support.locations import sources, cloud


def preview(target, requested):
    """Exercise the client's public select/prepare interface with offline input."""
    idle = unique(read("idle"), "choice")
    runtime, workers = session.configure(target)
    require(
        all(
            env["Variables"]["OBSERVATION_EXCHANGE_BUCKET"] == runtime["bucket"]
            and env["Variables"]["OBSERVATION_BUCKET"] == target["source_bucket"]
            for env in workers.values()
        ),
        "inconsistent storage settings",
    )
    definitions = workload()
    inputs = sources(definitions[k] for k in (requested or definitions))
    aliases = cloud(target, inputs)
    for key, catalog, document, refs, statement in catalogs(BASE / "catalog", requested, objects=aliases):
        for goal in "LC":
            choice = key + goal
            expected = refs[choice]
            candidate = session.select(document, catalog.store, catalog.registered, catalog.paths, goal)
            config, graph = session.prepare(candidate, target)
            blobs = [json.dumps(graph, default=str).encode(), *getattr(graph, "parts", {}).values()]
            require(all(b".invalid/" not in v for v in blobs), (choice, "unresolved object URI"))
            memory = graph["node_memory_mb"]
            stages = "+".join(str(len(nodes)) for _, nodes in sorted(graph["stages"].items()))
            require(config == runtime and graph["deployment_versions"] == runtime["versions"], choice)
            require(graph["plan_id"] == expected["plan"] and stages == expected["shape"], choice)
            require(fingerprint(memory) == expected["memory_hash"], (choice, "allocation"))
            require(graph["terminal_delivery"] == expected["delivery"], (choice, "delivery"))
            first_stage = graph["stages"][min(graph["stages"])]
            owners = sorted(w["node"] if isinstance(w, dict) else w for w in first_stage)
            require(fingerprint(owners) == idle[choice]["first_stage_hash"], (choice, "first-stage tasks"))
            counts = Counter(memory.values())
            tiers = " ".join(f"{n}x{size}" for size, n in sorted(counts.items()))
            require(tiers == expected["tiers"], choice)
            yield choice, statement, graph["plan_id"], stages, tiers


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=BASE / "cloud/deployment.example.json")
    cases = cli.add_mutually_exclusive_group()
    cases.add_argument("--cases", nargs="+", default=["h16/R3b"], metavar="CASE")
    cases.add_argument("--all", action="store_true", help="Check all 58 main configurations and both Vivace settings")
    cli.add_argument("--summary", action="store_true", help="Print only the preview totals")
    args = cli.parse_args()
    settings = json.loads(args.config.read_bytes())
    selected = None if args.all else case_ids(args.cases)
    inputs = workload()
    count = 0
    for choice, query, name, stages, tiers in preview(settings, selected):
        count += 1
        if not args.summary:
            label = inputs[choice[:-1]]["source"] + "/" + query
            print(f"{label} · Vivace {choice[-1]} · plan {name} · stages {stages} · workers × MiB {tiers}")
    require(count == 2 * len(selected or inputs), "Incomplete submission preview")
    print(f"Offline submission preview matched {count} graphs for {count // 2} configurations.")
