"""Execute a selected Vivace plan on local full-size Parquet files and check its answer."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from plan import BASE, catalogs
from evaluation.scope import workload, case_ids
from evaluation.inventory import check_inputs
from support.locations import sources, local
from planner_fast import submit
from support.planning_checks import decision, compare, PIN, PROFILE
from reproduction.common import require
from support.result_check import verify
from vivace.lambda_exec.dag_async import LocalAsyncJobStore, LocalAsyncTaskQueue
from vivace.observation_exec.async_backend import submit as dispatch, handle_task, object_reference
from vivace.observation_exec.codec import ObjectStore
from vivace.observation_exec.terminal_delivery import read_result


def execute(graph, folder, case):
    """Run the durable barrier locally. Report correctness only, with one task active at a time."""
    jobs, queue = LocalAsyncJobStore(), LocalAsyncTaskQueue()
    store = ObjectStore(folder)
    dispatch(graph, store, jobs, queue)
    while len(queue):
        for message in queue.drain():
            handle_task(message, ObjectStore(folder), jobs, queue)
    job = jobs.get_job(job_id=graph["job_id"])
    require(job["status"] == "complete", (case["case"], job["status"]))
    require(len(jobs.commits) == len(graph["node_memory_mb"]), "Task count")
    ref = object_reference(store, job["final_results"]["message"])
    if graph.get("terminal_delivery") == "ready_union":
        # Keep large answer tables columnar through canonicalization.
        out = []

        def check(table):
            out.append(verify(case, table))
            return out[-1][1]

        read_result(store, ref, table_digest=check)
        return out[0]
    return verify(case, store.read_message(ref).records)


def run(root, keys, goal, save):
    cases = workload()
    check_inputs()
    aliases = local(root, sources([cases[k] for k in keys]))
    output = []
    for k, catalog, doc, ref, query in catalogs(BASE / "catalog", keys, objects=aliases):
        result, selected, assigned = decision(catalog, doc, goal)
        compare(selected, ref[k + goal])
        print(
            f"{k} {cases[k]['source']} {query} · {goal} · tasks by stage {selected['shape']} · running locally",
            flush=True,
        )
        graph = submit.graph_of(
            result.candidate,
            PROFILE,
            pin=PIN,
            versions={int(t): "1" for t in PROFILE["dispatch_pacing_capacity"]},
            job_id="obs-" + uuid4().hex,
            runtime_mode="local_dag",
        )
        with TemporaryDirectory(prefix="vivace-job-") as tmp, open(os.devnull, "w") as sink:
            with redirect_stdout(sink):
                rows, digest = execute(graph, Path(tmp), cases[k])
        label = "row" if rows == 1 else "rows"
        print(f"  {rows:,} canonical {label} matched the registered answer.", flush=True)
        output.append(
            dict(
                case=k,
                goal=goal,
                runtime_mode="local_dag",
                plan=selected["plan"],
                tasks=len(assigned),
                rows=rows,
                sha256=digest,
            )
        )
    if save:
        with save.open("x", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument(
        "cases", nargs="+", metavar="ID", help="Configuration ID, input or input/query, for example q36, h1 or Azure/S8"
    )
    cli.add_argument("--goal", choices=["L", "C"], default="L")
    cli.add_argument("--save", type=Path, help="Save answer digests to a new JSON file")
    opt = cli.parse_args()
    if opt.save and opt.save.exists():
        cli.error("Choose a new output path")
    run(opt.directory, case_ids(opt.cases), opt.goal, opt.save)
