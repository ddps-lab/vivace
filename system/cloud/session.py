"""Client interface for a research deployment. Only execute() contacts AWS."""

import json
import sys
import uuid
from pathlib import Path
from time import perf_counter, time_ns

HERE = Path(__file__).resolve().parent
SYSTEM = HERE.parent
sys.path[:0] = [
    str(HERE / "client"),
    str(SYSTEM),
    str(SYSTEM / "src"),
    str(SYSTEM / "src/vivace"),
    str(SYSTEM.parent),
]
import direct
import first_wave
import receive
from cloud.configure import configure
from support.catalog_io import study_settings
from planner_fast import entry, submit
from support.planning_checks import MEASURED, OBJECTIVES, PIN, PROFILE

from vivace.observation_exec import client_dispatch
from vivace.observation_exec.aws_connections import load_ca_once


def select(document, store, registered, paths, goal):
    """Use a catalog registered for the original files in the caller's account."""
    study = study_settings(registered)
    result = entry.plan(document, store, study, arm=OBJECTIVES[goal], locations=paths, rules=MEASURED)
    if result.candidate is None:
        raise ValueError("The memory check rejected all candidates")
    return result.candidate


def prepare(candidate, target):
    """Construct, validate and return the wire graph without AWS access."""
    runtime, _ = configure(target)
    graph = submit.graph_of(
        candidate,
        PROFILE,
        pin=PIN,
        versions=runtime["versions"],
        job_id="obs-" + uuid.uuid4().hex,
        runtime_mode=runtime["runtime_mode"],
    )
    if not graph.compile_submission.get("client_submit") or graph.get("dispatch") != "invoke":
        raise ValueError("The selected plan must use client submission and direct function calls")
    if graph.get("deployment_versions") != runtime["versions"]:
        raise ValueError("Version mismatch")
    return runtime, graph


def execute(candidate, target, session, *, timeout_s=125):
    """Submit one new job to a provisioned stack and return its table or records with a receipt.

    This is an opt-in, billable operation. Supply a candidate with real S3 input
    references and the same target used to configure the published workers.
    """
    building = perf_counter()
    runtime, graph = prepare(candidate, target)
    graph_s = perf_counter() - building
    if session.region_name != runtime["region"] or timeout_s <= 0:
        raise ValueError("The client region must match the deployment and the timeout must be positive")
    if "ACCOUNT_ID" in target["queue_url"] or ".invalid" in json.dumps(graph, default=str):
        raise ValueError(
            "Use a provisioned stack and real source references. The study catalog is offline."
        )
    pool = client_dispatch.ClientConnections(session)
    try:
        with pool.job(runtime) as clients:
            for endpoint in (pool.s3, pool.resource.meta.client, pool.dynamodb, pool.invoke):
                load_ca_once(endpoint)
            # Match the connection policy of the study before starting the execution clock.
            pool.invoke.get_function_configuration(
                FunctionName=runtime["functions"]["5120"], Qualifier=runtime["versions"]["5120"]
            )
            pool.s3.head_bucket(Bucket=runtime["bucket"])
            calls = first_wave.Calls(session, runtime["region"])
            try:
                runtime["answered"] = lambda: {k[1] for k in calls.answers if k[0] != "environment"}

                def wait(seconds):
                    calls.changed.wait(seconds)
                    calls.changed.clear()

                send = direct.submit(calls)
                store, jobs, meter = clients["store"], clients["jobs"], clients["meter"]
                usage = dict(part_bytes=0, started_ms=time_ns() // 1_000_000)
                began = perf_counter()
                submission = send(graph, runtime, store, jobs, clients["client"], meter)
                answer, elapsed = receive.receive(
                    graph, runtime, store, jobs, meter, began, timeout_s, wait, usage=usage
                )
                # Read committed tasks and logs separately, outside the timed query.
                usage.update(
                    finished_ms=time_ns() // 1_000_000,
                    client=meter.report(),
                    prewarms=submission["submit_profile"]["prewarm"]["sent"],
                    stages={
                        stage: [item["node"] if isinstance(item, dict) else item for item in tasks]
                        for stage, tasks in graph["stages"].items()
                    },
                    tiers=sorted(set(graph["node_memory_mb"].values())),
                    versions=runtime["versions"],
                )
                return answer, dict(
                    job_id=graph["job_id"],
                    plan=graph["plan_id"],
                    runtime_mode=runtime["runtime_mode"],
                    table_ready_s=elapsed,
                    graph_s=graph_s,
                    usage=usage,
                    resent=len(send.queue.resent),
                )
            finally:
                calls.close()
    finally:
        pool.close()
