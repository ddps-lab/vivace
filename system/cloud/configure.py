"""Generate the two sides of a Vivace deployment as local JSON. No IAM or service calls."""

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from vivace.paths import valid_s3_prefix

TIERS = ("512", "1024", "1769", "3008", "5120", "10240")
SLOTS = dict(zip(TIERS, (64, 64, 129, 64, 160, 129), strict=True))
FIELDS = {
    "region",
    "zone_id",
    "source_bucket",
    "exchange_bucket",
    "prefix",
    "table",
    "queue_url",
    "functions",
    "versions",
}


def expect(condition, reason):
    if not condition:
        raise ValueError(reason)


def configure(target):
    expect(set(target) == FIELDS, "Supply only the fields in deployment.example.json")
    region, zone = target["region"], target["zone_id"]
    normal, exchange = target["source_bucket"], target["exchange_bucket"]
    prefix = target["prefix"]
    # Check syntax locally. S3 decides whether this region/AZ pair supports Express One Zone.
    expect(re.fullmatch(r"[a-z]{2}(?:-[a-z]+)+-[1-9][0-9]*", region), "An AWS region is required")
    expect(re.fullmatch(r"[a-z]{3,8}[0-9]+-az[1-9][0-9]*", zone), "Use an Availability Zone ID")
    expect(
        re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", normal) and not normal.endswith("--x-s3"),
        "Expected a general purpose source bucket",
    )
    expect(
        len(exchange) <= 63
        and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?--" + zone + r"--x-s3", exchange),
        "Expected an S3 Express One Zone directory bucket ending in --" + zone + "--x-s3",
    )
    expect(valid_s3_prefix(prefix), "Use a nonempty relative S3 prefix with safe path segments")
    expect(re.fullmatch(r"[-a-zA-Z0-9_.]{3,255}", target["table"]), "DynamoDB table name")
    q = urlparse(target["queue_url"])
    expect(
        q.scheme == "https"
        and q.netloc == "sqs." + region + ".amazonaws.com"
        and re.fullmatch(r"/(?:[0-9]{12}|ACCOUNT_ID)/[a-zA-Z0-9_-]{1,80}", q.path)
        and not q.query
        and not q.fragment,
        "Regional failure queue URL",
    )
    functions = target["functions"]
    versions = target["versions"]
    expect(
        set(functions) == set(versions) == set(TIERS),
        "One function and one version for each of the six configured memory sizes",
    )
    expect(
        len(set(functions.values())) == 6
        and all(re.fullmatch(r"[\w-]{1,64}", n) for n in functions.values()),
        "Use six distinct function names",
    )
    expect(
        all(isinstance(v, str) and re.fullmatch(r"[1-9][0-9]*", v) for v in versions.values()),
        "Pin published numeric Lambda versions as strings",
    )
    queues = {m: target["queue_url"] for m in TIERS}
    runtime = dict(
        runtime_mode="async_dag_remote",
        region=region,
        table=target["table"],
        bucket=exchange,
        prefix=prefix,
        functions=functions,
        versions=versions,
        queues=queues,
        dispatch_pacing_capacity=SLOTS,
        client_submit=True,
        prewarm="after_submit",
        prewarm_lead_seconds=0.0,
        graph_transport="graph_parts_v1",
        submit_inline_max_bytes=4000000,
        receive_parts=True,
        poll_seconds=0.02,
    )
    common = dict(
        OBSERVATION_BUCKET=normal,
        OBSERVATION_EXCHANGE_BUCKET=exchange,
        OBSERVATION_PREFIX=prefix,
        OBSERVATION_TABLE=target["table"],
        OBSERVATION_FUNCTIONS=json.dumps(functions, separators=(",", ":")),
        OBSERVATION_QUEUES=json.dumps(queues, separators=(",", ":")),
        OBSERVATION_ARROW_ARCHIVE="",
        VIVACE_ASYNC_DAG_TTL_DAYS="14",
        RT_KEY=prefix + "/packages/libraries.bin",
    )
    workers = {
        k: dict(Variables=dict(**common, POLARS_MAX_THREADS="6" if k == "10240" else "3")) for k in TIERS
    }
    expect(
        all(len(json.dumps(w).encode()) < 4096 for w in workers.values()),
        "Shorten the function names or prefix",
    )
    return runtime, workers


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path)
    cli.add_argument("--out", type=Path, help="Write into a new directory. Otherwise only validate.")
    args = cli.parse_args()
    runtime, workers = configure(json.loads(args.target.read_bytes()))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for k, v in workers.items():
            (args.out / f"worker-{k}.json").write_text(json.dumps(v, indent=2) + "\n")
        (args.out / "client.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print("Checked six memory sizes and the S3 Express One Zone settings offline.")


if __name__ == "__main__":
    main()
