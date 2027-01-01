"""Athena comparison. Build a registration directory or repeat one SELECT explicitly."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cloud.configure import configure
from support.offline import BASE

sys.path.insert(0, str(BASE.parent))
from evaluation.scope import workload, case_ids, paper
from evaluation.comparison import athena_cost
from support.locations import sources, cloud
from reproduction.common import read, require, unique

COLUMNS = {
    "customer_nation_app_state": "custkey bigint, nationkey int, app_start bigint, app_end bigint",
    "customer_balance_state": "custkey bigint, acctbal_cents bigint, sys_start bigint, sys_end bigint",
    "orders_state": "orderkey bigint, custkey bigint, status string, totalprice_cents bigint, sys_start bigint, sys_end bigint",
    "partsupp_supplycost_app_state": "partkey bigint, suppkey bigint, supplycost_cents bigint, app_start bigint, app_end bigint",
    "partsupp_availqty_state": "partkey bigint, suppkey bigint, availqty int, sys_start bigint, sys_end bigint",
    "aws": "instancetype string, region string, az string, from timestamp, sps bigint, if double, spotprice double, savings bigint, ceased boolean, to timestamp",
    "azure": "instancetier string, instancetype string, region string, az string, from timestamp, if double, spotprice double, savings double, to timestamp",
}


def tables(target, keys, folder):
    """Use one symlink manifest per TPC-BiH relation or SpotLake month."""
    selected = sources(workload()[k] for k in keys)
    uris = cloud(target, selected)
    output = "s3://" + target["source_bucket"] + "/" + target["prefix"] + "/athena-inputs/"
    folder.mkdir(parents=True, exist_ok=False)
    declarations = {}
    for r in selected:
        label, path = r["name"].split("/", 1)
        monthly = label in ("aws", "azure")
        if monthly:
            schema = label
            path = path.removesuffix("_INTERVAL.parquet")
            require(len(path) == 7 and path[4] == "-", "Expected a YYYY-MM partition")
            name = f"vivace_d2_expansion_{schema}_icp_20261024"
        else:
            schema = Path(path).stem
            name = f"vivace_tpcbih_{label}_{schema}_mp16"
        columns = ", ".join(
            "`" + field + "` " + kind
            for field, kind in (item.split() for item in COLUMNS[schema].split(","))
        )
        location = output + name + "/"
        partition = "PARTITIONED BY (atom_id string)\n" if monthly else ""
        ddl = f"""CREATE EXTERNAL TABLE {name} ({columns})
{partition}ROW FORMAT SERDE 'org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe'
STORED AS INPUTFORMAT 'org.apache.hadoop.hive.ql.io.SymlinkTextInputFormat'
OUTPUTFORMAT 'org.apache.hadoop.hive.ql.io.HiveIgnoreKeyTextOutputFormat'
LOCATION '{location}';"""
        statements = declarations.setdefault(name, [ddl])
        sub = f"atom_id={path}/" if monthly else ""
        if monthly:
            statements.append(
                f"ALTER TABLE {name} ADD PARTITION (atom_id='{path}') LOCATION '{location + sub}';"
            )
        manifest = folder / "athena-inputs" / name / sub / "symlink.txt"
        manifest.parent.mkdir(exist_ok=True, parents=True)
        manifest.write_text(uris[r["uri"]] + "\n")
    (folder / "create.sql").write_text("\n\n".join("\n".join(v) for v in declarations.values()) + "\n")
    print("Created", len(declarations), "table definitions and local manifests in", folder)
    print("Destination for the contents of athena-inputs", output)


def validate(k, table):
    """Validate only after receiving the complete Arrow result."""
    sys.path.insert(0, str(BASE / "src"))
    from support.result_check import canonical_digest, frame_result, normalize

    case = workload()[k]
    q = case["query"]
    answer = unique(paper("answers"), "case")[k]
    if q.startswith("R"):
        import duckdb

        with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as con:
            con.register("returned", table)
            n, digest = canonical_digest(con, "SELECT * FROM returned", q)
    elif q == "S5":
        target = unique([r for r in read("s5-rational") if r["case"] == k], "region")
        seen = set()
        for region, mean, duration, lo, hi, _ in zip(
            *(col.to_pylist() for col in table.columns), strict=True
        ):
            require(region not in seen, "Duplicate region")
            seen.add(region)
            r = target[region]
            require(int(duration) == int(r["seconds"]), (region, "duration"))
            for field, value in (("mean", mean), ("minimum", lo), ("maximum", hi)):
                require(
                    math.isclose(float(Fraction(r[field])), float(value), rel_tol=1e-12, abs_tol=1e-12),
                    (region, field, "S5 value"),
                )
        require(seen == target.keys(), "S5 groups")
        return
    else:
        provider = case["source"].lower()
        if q in ("S7", "S8", "S9"):
            binding = json.loads(unique(paper("bindings"), "case")[k]["parameters"])
            records = zip(*(col.to_pylist() for col in table.columns), strict=True)
            n, digest = normalize(records, q, dict(start=binding["window_start"]), provider)
        else:
            import polars as pl

            _, n, digest = frame_result(pl.from_arrow(table), q, provider)
    require((n, digest) == (int(answer["canonical_rows"]), answer["answer_sha256"]), (k, "result differs"))


def run(athena, s3, db, workgroup, statement, location):
    import pyarrow as pa
    import pyarrow.parquet as parquet

    def get(uri):
        item = urlsplit(uri)
        require(item.scheme == "s3" and item.netloc and item.path, "Invalid S3 result location")
        body = s3.get_object(Bucket=item.netloc, Key=item.path.lstrip("/"))["Body"]
        try:
            return body.read()
        finally:
            body.close()

    sql = f"UNLOAD ({statement}) TO '{location}' WITH (format = 'PARQUET', compression = 'ZSTD', compression_level = 1)"
    begin = time.perf_counter()
    key = athena.start_query_execution(
        QueryString=sql,
        QueryExecutionContext={"Database": db},
        WorkGroup=workgroup,
        ResultReuseConfiguration={"ResultReuseByAgeConfiguration": {"Enabled": False}},
    )["QueryExecutionId"]
    while True:
        execution = athena.get_query_execution(QueryExecutionId=key)["QueryExecution"]
        state = execution["Status"]["State"]
        if state in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(0.05)
    require(state == "SUCCEEDED", (key, state))
    stats = execution["Statistics"]
    files = [
        line.strip() for line in get(stats["DataManifestLocation"]).decode().splitlines() if line.strip()
    ]
    require(files and all(f.startswith(location) for f in files), "Output manifest does not match this run")
    with ThreadPoolExecutor(16) as pool:
        bodies = list(pool.map(get, files))
    with ThreadPoolExecutor(4) as pool:
        table = pa.concat_tables(
            pool.map(lambda blob: parquet.read_table(io.BytesIO(blob), use_threads=False), bodies)
        )
    elapsed = time.perf_counter() - begin
    return table, dict(
        table_seconds=round(elapsed, 3),
        engine_ms=stats["EngineExecutionTimeInMillis"],
        scan_bytes=stats["DataScannedInBytes"],
        table_rows=table.num_rows,
        usd=athena_cost(stats["DataScannedInBytes"]),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=HERE / "deployment.example.json")
    cli.add_argument("--cases", nargs="+", default=["h1/R3b"])
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--setup", type=Path, help="New local directory for table definitions and symlink manifests"
    )
    choice.add_argument(
        "--submit", action="store_true", help="Run one first query and three billed repetitions"
    )
    cli.add_argument("--database")
    cli.add_argument("--workgroup")
    cli.add_argument("--form", choices=["base", "time"], default="base")
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    from evaluation.inventory import check_inputs

    check_inputs()
    keys = case_ids(a.cases)
    target = json.loads(a.config.read_bytes())
    configure(target)
    if a.setup:
        tables(target, keys, a.setup)
        return
    if (
        len(keys) != 1
        or not a.database
        or not a.workgroup
        or not a.out
        or "ACCOUNT_ID" in target["queue_url"]
    ):
        cli.error("Use a real --config, one configuration, --database, --workgroup and a new --out path")
    (k,) = keys
    path = BASE.parent / "queries/athena" / (k + "-" + a.form + ".sql")
    if not path.is_file():
        cli.error("No such SQL variant for this configuration")
    import boto3
    from botocore.config import Config

    session = boto3.Session(region_name=target["region"])
    config = Config(retries={"mode": "standard", "max_attempts": 4}, max_pool_connections=32)
    athena = session.client("athena", config=config)
    s3 = session.client("s3", config=config)
    prefix = (
        "s3://"
        + target["source_bucket"]
        + "/"
        + target["prefix"]
        + "/athena-results/"
        + uuid.uuid4().hex
        + "/"
    )
    print("Result prefix", prefix)
    with a.out.open("x") as stream:
        for i in range(4):
            answer, obs = run(
                athena,
                s3,
                a.database,
                a.workgroup,
                path.read_text().strip().removesuffix(";"),
                prefix + str(i) + "/",
            )
            validate(k, answer)
            stream.write(json.dumps(dict(case=k, form=a.form, trial=i, **obs)) + "\n")
            stream.flush()
            print(k, i, obs["table_seconds"], "s", obs["table_rows"], "verified rows", flush=True)


if __name__ == "__main__":
    main()
