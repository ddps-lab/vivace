"""Measure one DuckDB statement on local files or on a provisioned Lambda function."""

import argparse
import base64
from fractions import Fraction
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import subprocess
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from cloud.configure import configure
from evaluation.inventory import check_inputs
from evaluation.scope import case_ids, workload, paper
from reproduction.common import require, unique
from support.locations import sources, cloud, relative

WHEEL = "https://files.pythonhosted.org/packages/ed/34/fb69a7be19b90f573b3cc890961be7b11870b77514769655657514f10a98/duckdb-1.4.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl"
PINS = {
    "wheel": "a9090089b6486f7319c92acdeed8acda022d4374032d78a465956f50fc52fabf",
    "aws": "8be78e72b5ca21142a52356813132385360cb5ab1b2542ab508206350b97d0ee",
    "httpfs": "1b9cf9cfb436ee6e7a206325a56bd5c31432ef8cd2b4714fc87ef74e32b2b931",
}


def spec(case, target, root=None):
    records = sources([case])
    uris = cloud(target, records)
    q = case["query"]
    files = {
        Path(x["name"]).stem: uris[x["uri"]] if root is None else str(root / relative(x["name"]))
        for x in records
    }
    return dict(
        query=q,
        sources=files,
        bucket=target["source_bucket"],
        prefix=target["prefix"],
        sql=(HERE.parents[1] / "queries/duckdb" / (q + ".sql")).read_text().strip().removesuffix(";"),
    )


def dependency(key):
    url = (
        WHEEL
        if key == "wheel"
        else f"https://extensions.duckdb.org/v1.4.1/linux_arm64/{key}.duckdb_extension.gz"
    )
    data = subprocess.check_output(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--max-time",
            "180",
            "--retry",
            "2",
            url,
        ]
    )
    if key != "wheel":
        data = gzip.decompress(data)
    require(hashlib.sha256(data).hexdigest() == PINS[key], "Unexpected dependency " + key)
    return data


def build(target, out):
    queries = {k: spec(case, target) for k, case in workload().items() if case["dataset"] == "TPC-BiH"}
    worker = {
        "single.py": (HERE / "single.py").read_bytes(),
        "queries.json": json.dumps(queries, sort_keys=True).encode(),
    }
    for ext in ("httpfs", "aws"):
        worker[ext + ".duckdb_extension"] = dependency(ext)
    with zipfile.ZipFile(BytesIO(dependency("wheel"))) as wheel:
        for item in wheel.infolist():
            if not item.is_dir():
                worker[item.filename] = wheel.read(item)
    with zipfile.ZipFile(out, "x") as archive:
        for filename, body in sorted(worker.items()):
            info = zipfile.ZipInfo(filename, (2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, body, compress_type=zipfile.ZIP_DEFLATED)
    print(out.name, hashlib.sha256(out.read_bytes()).hexdigest())


def verify(k, q, rows):
    """Use the same canonical encodings as the full-input checker."""
    if q == "R7":
        h = hashlib.sha256()
        for row in sorted(rows):
            h.update(("\t".join(str(int(x)) for x in row) + "\n").encode())
        digest = h.hexdigest()
    else:
        if q == "R1":
            answer = sorted(int(x) for (x,) in rows)
        elif q == "R4":
            answer = [[key[2:].replace("_", "|"), str(Fraction(v))] for key, v in rows]
        elif q == "R2":
            ((value, n),) = rows
            answer = str(Fraction(value) / int(n)) if n else None
        else:
            ((value,),) = rows
            answer = None if value is None else str(Fraction(value) / (100 if q in ("R3b", "R6") else 1))
        digest = hashlib.sha256(json.dumps(answer, separators=(",", ":")).encode()).hexdigest()
    ref = unique(paper("answers"), "case")[k]
    require(
        len(rows) == int(ref["canonical_rows"]) and digest == ref["answer_sha256"], (k, "answer mismatch")
    )
    return digest


def disk(spec):
    import duckdb

    with (
        TemporaryDirectory(prefix="ebs-") as tmp,
        duckdb.connect(
            config={
                "threads": 8,
                "memory_limit": "24GB",
                "max_temp_directory_size": "40GB",
                "temp_directory": tmp,
                "enable_external_file_cache": True,
                "enable_http_metadata_cache": False,
                "parquet_metadata_cache": False,
                "TimeZone": "UTC",
            }
        ) as db,
    ):
        for name, value in spec["sources"].items():
            db.read_parquet(value, hive_partitioning=False).create_view(name)
        began = perf_counter()
        rows = db.execute(spec["sql"]).fetchall()
        return dict(seconds=perf_counter() - began), rows


def invoke(spec, k, trial, fn, version, api, storage):
    import pyarrow.parquet as pq

    packet = json.dumps(dict(case=k, profile=trial == 0, token=uuid.uuid4().hex)).encode()
    start = perf_counter()
    call = api.invoke(
        FunctionName=fn, Qualifier=version, InvocationType="RequestResponse", Payload=packet, LogType="Tail"
    )
    require(
        not call.get("FunctionError") and call["ExecutedVersion"] == version,
        "Worker failed or version changed",
    )
    body = json.loads(call["Payload"].read())
    if "inline" in body:
        raw = base64.b64decode(body["inline"])
    else:
        require(body["key"].startswith(spec["prefix"] + "/single-results/"), "Unexpected output prefix")
        raw = storage.get_object(Bucket=spec["bucket"], Key=body["key"])["Body"].read()
    table = pq.read_table(BytesIO(raw), use_threads=False)
    elapsed = perf_counter() - start
    logs = base64.b64decode(call["LogResult"]).decode("utf-8", "replace")
    billed = re.search(r"Billed Duration: (\d+) ms", logs)
    require(billed, "No Lambda billing report")
    obs = dict(
        seconds=elapsed,
        billed_ms=int(billed[1]),
        delivery="inline" if "inline" in body else "s3",
        initialized="Init Duration:" in logs,
        requests=body.get("requests"),
    )
    return obs, list(zip(*(col.to_pylist() for col in table.columns), strict=True))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--local", type=Path, help="Read a local TPC-BiH file tree")
    group.add_argument(
        "--build", action="store_true", help="Download pinned ARM64 dependencies and create a Lambda ZIP"
    )
    group.add_argument(
        "--invoke", metavar="FUNCTION", help="Invoke a configured paid Lambda function four times per configuration"
    )
    cli.add_argument("--version")
    cli.add_argument("--config", type=Path, default=HERE / "deployment.example.json")
    cli.add_argument("--cases", nargs="+", default=["h1/R3b"])
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check_inputs()
    target = json.loads(args.config.read_bytes())
    configure(target)
    if args.out.exists() or not args.out.parent.is_dir():
        cli.error("Give a new output filename under an existing directory")
    if args.build:
        build(target, args.out)
        return
    keys = case_ids(args.cases)
    cases = workload()
    if any(cases[k]["dataset"] != "TPC-BiH" for k in keys):
        cli.error("The DuckDB comparison covers TPC-BiH only")
    if args.invoke:
        if not re.fullmatch("[1-9][0-9]*", args.version or "") or "ACCOUNT_ID" in target["queue_url"]:
            cli.error("Supply an explicit numeric --version and your own --config")
        import boto3
        from botocore.config import Config

        s = boto3.Session(region_name=target["region"])
        api = s.client("lambda", config=Config(read_timeout=920, retries={"total_max_attempts": 1}))
        storage = s.client("s3")
    with args.out.open("x") as f:
        for k in keys:
            details = spec(cases[k], target, args.local)
            times = []
            for trial in range(4):
                if args.invoke:
                    obs, rows = invoke(details, k, trial, args.invoke, args.version, api, storage)
                else:
                    obs, rows = disk(details)
                obs.update(case=k, trial=trial, answer_sha256=verify(k, details["query"], rows))
                f.write(json.dumps(obs) + "\n")
                f.flush()
                if trial:
                    times.append(obs["seconds"])
            print(k, details["query"], f"{median(times):.3f} s", flush=True)


if __name__ == "__main__":
    main()
