"""Run Query Q on two tiny Parquet objects. AWS access requires --submit."""

import argparse
import json
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cloud import session
from cloud.configure import configure
from local_example import fixture
from reproduction.common import require
from vivace.observation_exec.s3_store import S3ObjectStore

EXAMPLE = HERE / "deployment.example.json"


def query(target, directory, *, s3=None, cleanup=None):
    """Bind the object names and ETags before constructing the ownership snapshot."""
    bucket = target["source_bucket"]
    prefix = f"{target['prefix']}/inputs/smoke/{uuid4().hex}"
    locations = set()

    def bind(name, body):
        key = f"{prefix}/{name}"
        uri = f"s3://{bucket}/{key}"
        locations.add(uri)
        if s3 is None:
            return uri, '"offline-preview"'
        response = s3.put_object(Bucket=bucket, Key=key, Body=body, IfNoneMatch="*")
        cleanup.callback(s3.delete_object, Bucket=bucket, Key=key)
        return uri, response["ETag"]

    prepared, candidate = fixture(directory, bind=bind)
    candidate = replace(candidate, execution=dict(candidate.execution, client_submit=True))
    _, graph = session.prepare(candidate, target)
    widths = [len(nodes) for _, nodes in sorted(graph["stages"].items())]
    require(widths == [2, 2, 1], ("Query Q stages", widths))
    require(len(locations) == 2 and {o["s3_uri"] for o in graph["sources"].values()} == locations,
            "Query Q must read both uploaded objects")
    return prepared, candidate


def preview(target=None):
    """Exercise the deployment path offline, including the two S3 source bindings."""
    if target is None:
        target = json.loads(EXAMPLE.read_text())
    runtime, workers = configure(target)
    # Exercise the real worker namespace check without creating an SDK client.
    env = workers["5120"]["Variables"]
    store = S3ObjectStore(env["OBSERVATION_EXCHANGE_BUCKET"], env["OBSERVATION_PREFIX"], client=None)
    require(store.uri("example") == f"s3://{runtime['bucket']}/{runtime['prefix']}/example",
            "The client and workers must use the same exchange path")
    with TemporaryDirectory(prefix="vivace-preview-") as directory:
        query(target, directory)
    print("Query Q preview: two Parquet files, two leaves, two reducers and one root. No AWS calls.")


def submit(target, out=None):
    import boto3

    runtime, _ = configure(target)
    require("ACCOUNT_ID" not in target["queue_url"], "Use the output of your Terraform deployment")
    aws = boto3.Session(region_name=runtime["region"])
    with ExitStack() as cleanup:
        directory = cleanup.enter_context(TemporaryDirectory(prefix="vivace-smoke-"))
        s3 = aws.client("s3")
        cleanup.callback(s3.close)
        prepared, candidate = query(target, directory, s3=s3, cleanup=cleanup)
        records, receipt = session.execute(candidate, target, aws)
        answer = prepared.format(records)
        require(answer == [{"peak_amount": 40}], ("Query Q expected peak_amount = 40", answer))
        if out:
            row = dict(case="Query Q", goal="smoke", phase="first", trial=0,
                       execution_s=receipt["table_ready_s"], **receipt)
            with out.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
        print(f"Query Q passed on Lambda. peak_amount = 40 (USD). Job {receipt['job_id']}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=EXAMPLE, help="Terraform deployment JSON")
    cli.add_argument("--submit", action="store_true", help="Upload two inputs and invoke Lambda. Charges apply.")
    cli.add_argument("--out", type=Path, help="New JSONL receipt for price.py")
    args = cli.parse_args()
    if args.out and (not args.submit or args.out.exists() or not args.out.parent.is_dir()):
        cli.error("Use --submit and a new receipt path in an existing directory")
    target = json.loads(args.config.read_text(encoding="utf-8"))
    if args.submit:
        if args.config.resolve() == EXAMPLE.resolve() or "ACCOUNT_ID" in str(target.get("queue_url")):
            cli.error("Supply the deployment_json output from Terraform with --config")
        submit(target, args.out)
    else:
        preview(target)


if __name__ == "__main__":
    main()
