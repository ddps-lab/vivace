"""Object-backed execution of derived plans in independent worker processes.

The same worker entrypoint accepts JSON task descriptions. This local launcher
measures process and object costs; it does not model Lambda billing or latency.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
import json
import os
import resource
import subprocess
import sys
import uuid

from .algebra import NotAdmitted
from .analysis import analyze
from .planner import Compilation, Interface
from .kernels import Message, query_id, owned_records, validate_history, execute_node
from .codec import ObjectStore, decode_records
from .serde import encode, decode


from .runtime_common import json_bytes, process_peak_rss, leaf_nodes


def prepare(root, rows, spec):
    """Admit once, clip to disjoint ownership and persist the shared source."""
    started = perf_counter()
    store = ObjectStore(Path(root))
    validate_history(rows, spec)
    sources = {}
    for tile in spec.tiles:
        message = Message(
            tile.name,
            tile.cells,
            "",
            spec.snapshot,
            Interface(0),
            owned_records(rows, tile.cells, spec),
        )
        sources[tile.name] = store.write_message("input/" + tile.name, message)
    snapshot = sha256(
        json_bytes({"sources": sources, "layout": encode(spec)})
    ).hexdigest()
    spec = replace(spec, snapshot=snapshot)
    for name, reference in list(sources.items()):
        header = json.loads(store.get(reference))
        header["snapshot"] = snapshot
        sources[name] = store.put("input/" + name + ".json", json_bytes(header))
    manifest = {
        "sources": sources,
        "layout": encode(spec),
        "snapshot_digest": snapshot,
        "preparation_seconds": perf_counter() - started,
        "metrics": store.metrics(),
    }
    store.put("input/manifest.json", json_bytes(manifest))
    return manifest


def _research_source(compilation, node, task, store):
    """Bind the legacy manual experiment at the entrypoint, outside core."""
    if not task.get("manual_functional_sources"):
        return None
    from .manual_functional import partial_message

    if len(task["inputs"]) != 1:
        raise NotAdmitted("MANUAL_QUERY", "The manual source control owns one object")
    result, metrics = partial_message(
        compilation, node, task["inputs"][0], s3_client=getattr(store, "client", None)
    )
    return result, metrics, "manual_functional_source"


def worker(root, task_reference, *, object_store=None, task_document=None):
    """Compatibility entrypoint binding research controls to the core worker."""
    from .task_exec import worker as execute_task

    return execute_task(
        root, task_reference, object_store=object_store, task_document=task_document,
        native_source_executor=_research_source,
    )


def launch(root, reference, threads):
    began = perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vivace.observation_exec.dag",
            "worker",
            str(root),
            json.dumps(reference),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "POLARS_MAX_THREADS": str(threads)},
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-12000:])
    result = json.loads(proc.stdout)
    result["metrics"].update(
        invocation_seconds=perf_counter() - began,
        control_response_bytes=len(proc.stdout.encode()),
    )
    return result


def run(
    root,
    manifest,
    compilation,
    plan,
    *,
    concurrency=4,
    threads_per_worker=2,
    vectorized=True,
    job_id=None,
    _witness_output=False,
):
    """Execute level barriers with the existing commit-once substrate."""
    from vivace.lambda_exec.dag_runtime import LocalBarrierStore, TaskCommit

    began = perf_counter()
    job = job_id or uuid.uuid4().hex
    if encode(compilation.layout) != manifest["layout"]:
        raise NotAdmitted("SOURCE_LAYOUT", "Plan and source layouts differ")
    source_names = [s for n in leaf_nodes(plan) for s in (n.sources or (n.node,))]
    if set(source_names) != set(manifest["sources"]) or len(source_names) != len(
        set(source_names)
    ):
        raise NotAdmitted("SOURCE_LAYOUT", "Plan leaves differ from source manifest")
    store = ObjectStore(Path(root))
    barrier = LocalBarrierStore()
    stages = {}
    committed = {}
    all_metrics = []
    from .side_witness import side_plans, is_witness_union

    # Earlier rounds: each consumed witness set is completed by its own plan
    # over the same prepared sources; its final message is the side input.
    side_inputs = {}
    for at, (side, side_plan) in side_plans(compilation, plan).items():
        _, measured = run(
            root, manifest, side, side_plan, concurrency=concurrency,
            threads_per_worker=threads_per_worker, vectorized=vectorized,
            _witness_output=True,
        )
        side_inputs[str(at)] = measured["output"]
        all_metrics.extend({**m, "witness_gate": at} for m in measured["tasks"])

    def order(node):
        level = 1 + max((order(c) for c in node.children), default=-1)
        stages.setdefault(level, []).append(node)
        return level

    order(plan)
    aware = bool(plan.compression)
    for level, nodes in sorted(stages.items()):
        stage = f"stage-{level}"
        expected = {n.node: n for n in nodes}
        barrier.create_stage(job_id=job, stage_id=stage, expected_task_count=len(nodes))
        requests = []
        for node in nodes:
            shallow = replace(
                node,
                children=tuple(
                    replace(c, children=(), actions=()) for c in node.children
                ),
            )
            task = {
                "job_id": job,
                "stage_id": stage,
                "task_id": node.node,
                "query_id": query_id(compilation.query),
                "query": encode(compilation.query),
                "layout": encode(compilation.layout),
                "node": encode(shallow),
                "observation_aware": aware,
                "observer_mode": compilation.analysis.observer_mode,
                "vectorized": vectorized,
                "inputs": [committed[c.node] for c in node.children]
                if node.children
                else [manifest["sources"][s] for s in (node.sources or (node.node,))],
                "output_name": f"jobs/{job}/outputs/{node.node}",
            }
            from .transition_readers import task_boundary
            task.update(task_boundary(compilation, node, manifest['sources']))
            if _witness_output and node is plan and is_witness_union(compilation, plan):
                task['publish_witness_slices'] = True
            consumed = {str(a.at) for a in node.actions if a.rule == "WITNESS"}
            if consumed:
                task["side_inputs"] = {at: side_inputs[at] for at in sorted(consumed)}
            requests.append(
                store.put(f"jobs/{job}/tasks/{node.node}.json", json_bytes(task))
            )
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(
                pool.map(lambda ref: launch(root, ref, threads_per_worker), requests)
            )
        for result in results:
            if (
                result["task_id"] not in expected
                or result["job_id"] != job
                or result["stage_id"] != stage
                or result["status"] != "ok"
                or result["query_id"] != query_id(compilation.query)
                or result["snapshot"] != compilation.layout.snapshot
            ):
                raise NotAdmitted(
                    "COMMIT_IDENTITY", "Unexpected or unsuccessful task commit"
                )
            commit = TaskCommit(
                job,
                stage,
                result["task_id"],
                0,
                "ok",
                {"message": result["output"]},
                result["metrics"],
            )
            if barrier.commit_task_once(commit):
                committed[result["task_id"]] = result["output"]
                all_metrics.append(result["metrics"])
        barrier.mark_next_stage_scheduled_once(job_id=job, stage_id=stage)
    message = store.read_message(committed[plan.node])
    if (
        message.interface != Interface(len(compilation.query.ops))
        or message.cells != compilation.layout.universe
    ):
        raise NotAdmitted("FINAL_OUTPUT", "Final object is incomplete")
    metrics = {
        "runtime_mode": "local_dag",
        "transport": "immutable_local_objects",
        "worker_isolation": "fresh_process",
        "job_id": job,
        "plan_id": plan.fingerprint,
        "output": committed[plan.node],
        "elapsed_seconds": perf_counter() - began,
        "invocations": len(all_metrics),
        "concurrency": concurrency,
        "threads_per_worker": threads_per_worker,
        "tasks": all_metrics,
        "controller_objects": store.metrics(),
        "barriers": barrier.to_metrics(),
        "source_preparation_seconds": manifest["preparation_seconds"],
        "source_objects": manifest["metrics"],
        "implementation_digest": sha256(
            b"".join(
                p.name.encode() + p.read_bytes()
                for p in sorted(Path(__file__).parent.glob("*.py"))
            )
        ).hexdigest(),
        "memory_measurement": "Linux /proc/self/status VmHWM after exec",
    }
    for name in (
        "object_bytes_read",
        "object_bytes_written",
        "get_requests",
        "put_requests",
        "cpu_seconds",
        "invocation_seconds",
    ):
        metrics[name] = sum(m[name] for m in all_metrics) + store.metrics().get(name, 0)
    metrics["peak_worker_rss_kib"] = max(m["peak_rss_kib"] for m in all_metrics)
    metrics["intermediate_payload_bytes"] = sum(
        m["output_payload_bytes"] for m in all_metrics if m["owner"] != plan.node
    )
    metrics["intermediate_message_bytes"] = sum(
        m["output_message_bytes"] for m in all_metrics if m["owner"] != plan.node
    )
    store.put(f"jobs/{job}/metrics.json", json_bytes(metrics))
    return message.records, metrics


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "worker":
        raise SystemExit("Usage: dag worker ROOT REFERENCE_JSON")
    print(
        json.dumps(worker(sys.argv[2], json.loads(sys.argv[3])), separators=(",", ":"))
    )
