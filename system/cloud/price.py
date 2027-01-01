"""Reconcile a completed benchmark.py run. Only --collect reads the deployment."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

SYSTEM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SYSTEM.parent), str(SYSTEM), str(SYSTEM / "src")]
from cloud.configure import configure
from evaluation.billing import compute_charge, coordination_charge, storage_charge, storage_counts
from reproduction.common import require
from vivace.observation_exec.aws_meter import merge_meter_report


PUTS = ("s3.PutObject", "s3.CreateMultipartUpload", "s3.UploadPart", "s3.CompleteMultipartUpload")
REPORT = re.compile(
    r"REPORT\s+RequestId:\s+(\S+).*?Billed Duration:\s+(\d+)\s+ms.*?Memory Size:\s+(\d+)\s+MB"
)


def committed(jobs, record):
    """A task record also persists when a small stage uses a one-row barrier."""
    tasks = {}
    for stage, names in record["usage"]["stages"].items():
        commits = jobs.get_task_commits(job_id=record["job_id"], stage_id=stage, task_ids=names)
        require(len(commits) == len(set(names)) == len(names), "Missing or repeated task")
        require({c["task_id"] for c in commits} == set(names), "Different set of committed tasks")
        for c in commits:
            require(c["task_id"] not in tasks and c["status"] == "ok", "Duplicate or failed task")
            tasks[c["task_id"]] = c["metrics"]
    return tasks


def reprice(record, tasks, messages):
    """Count each invocation once, including prewarms and roots in a previous invocation."""
    job, usage = record["job_id"], record["usage"]
    expected = {t["lambda_request_id"] for t in tasks.values()}
    meters, bills, prewarmed = {}, {}, set()
    for message in messages:
        match = REPORT.search(message)
        if match:
            request, billed, size = match.groups()
            bill = (int(billed), int(size), "Init Duration:" in message)
            require(bills.setdefault(request, bill) == bill, "Conflicting Lambda reports")
            continue
        if job not in message or not message.lstrip().startswith("{"):
            continue
        event = json.loads(message)
        if event.get("job_id") != job:
            continue
        if event.get("observation_prewarm"):
            prewarmed.add(event["observation_prewarm"]["lambda_request_id"])
        if "observation_aws" in event:
            request = event["lambda_request_id"]
            meters[request] = merge_meter_report(meters.get(request), event["observation_aws"])

    require(record["resent"] == 0, "Inspect resent invocations before pricing")
    require(expected and expected == meters.keys(), "Missing or extra worker meters")
    require(len(prewarmed) == usage["prewarms"] and expected.isdisjoint(prewarmed), "Prewarm count")
    calls = expected | prewarmed
    require(calls <= bills.keys(), "Missing Lambda reports. Wait for log delivery and collect again.")
    for m in meters.values():
        seq = m.get("_meter_report_sequences", [])
        require(seq and seq == list(range(1, len(seq) + 1)), "Missing worker meter delta")
    mib_ms = sum(bills[k][0] * bills[k][1] for k in calls)
    for t in tasks.values():
        require(int(t["memory_mb"]) == bills[t["lambda_request_id"]][1], "Deployed memory mismatch")
    workers = Counter()
    for m in meters.values():
        workers.update(m["api_attempts"])
    client = usage["client"]["api_attempts"]
    attempts = workers + Counter(client)
    data = storage_counts(
        tasks.values(),
        client,
        usage["part_bytes"],
        attempts["s3.GetObject"],
        sum(attempts[k] for k in PUTS),
        workers["s3.HeadBucket"],
    )
    for unit in ("read_units", "write_units"):
        field = "returned_ddb_" + unit
        data[unit] = sum(m[field] for m in [usage["client"], *meters.values()])
    lam, s3, ddb = compute_charge(mib_ms, len(calls)), storage_charge(data), coordination_charge(data)
    first = usage["stages"][min(usage["stages"])]
    cold = sum(bills[tasks[k]["lambda_request_id"]][2] for k in first)
    return {
        **{k: record[k] for k in ("case", "goal", "trial", "plan", "execution_s", "graph_s")},
        "tasks": len(tasks),
        "first_tasks": len(first),
        "first_with_init": cold,
        "min_prior_calls": min(t["process_invocations_before"] for t in tasks.values()),
        "calls": len(calls),
        "prewarms": len(prewarmed),
        "billed_mib_ms": mib_ms,
        **data,
        "lambda_usd": lam,
        "storage_usd": s3,
        "dynamodb_usd": ddb,
        "usd": lam + s3 + ddb,
    }


def messages(logs, runtime, row):
    """Read the worker events and text reports for the memory sizes used by this job."""
    usage = row["usage"]
    for size in set(usage["tiers"]):
        group = "/aws/lambda/" + runtime["functions"][str(size)]
        pages = logs.get_paginator("filter_log_events").paginate(
            logGroupName=group,
            startTime=usage["started_ms"] - 5000,
            endTime=usage["finished_ms"] + 30000,
            filterPattern='?REPORT ?"' + row["job_id"] + '"',
        )
        for page in pages:
            for event in page.get("events", []):
                yield event["message"]


def collect(runtime, rows):
    import boto3
    from vivace.lambda_exec.dag_async import DynamoDbAsyncJobStore

    aws = boto3.Session(region_name=runtime["region"])
    jobs = DynamoDbAsyncJobStore(
        runtime["table"], resource=aws.resource("dynamodb"), client=aws.client("dynamodb")
    )
    logs = aws.client("logs")
    return [reprice(row, committed(jobs, row), messages(logs, runtime, row)) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="New CSV for the measured costs")
    parser.add_argument(
        "--collect", action="store_true", help="Read DynamoDB and CloudWatch Logs. Charges apply."
    )
    args = parser.parse_args()
    settings = json.loads(args.config.read_bytes())
    runtime, _ = configure(settings)
    rows = [json.loads(x) for x in args.receipts.read_text().splitlines() if x.strip()]
    rows = [x for x in rows if x["phase"] != "prepare"]
    require(rows and len({r["job_id"] for r in rows}) == len(rows), "No runs or duplicate jobs")
    for row in rows:
        require(re.fullmatch("obs-[0-9a-f]{32}", row["job_id"]), "Expected a benchmark job")
        require(row["runtime_mode"] == "async_dag_remote", "Unexpected runtime")
        require(row["usage"]["versions"] == runtime["versions"], "Different function versions")
    if not args.collect:
        print(f"Offline preview · {len(rows)} executions · no service calls")
        return
    require("ACCOUNT_ID" not in settings["queue_url"], "Use a real deployment")
    require(args.out and not args.out.exists() and args.out.parent.is_dir(), "Supply a new --out path")
    priced = collect(runtime, rows)
    with args.out.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(priced[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(priced)
    print(f"Computed the cost of {len(priced)} executions. Check prior invocations before selecting warm runs.")


if __name__ == "__main__":
    main()
