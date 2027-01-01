"""Single-function TPC-BiH comparator. The package holds a fixed set of SQL statements."""

import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent


def run_query(spec, folder, trace=False, local=False):
    import duckdb

    if duckdb.__version__ != "1.4.1":
        raise RuntimeError("The comparator uses DuckDB 1.4.1")
    options = dict(
        threads=6,
        memory_limit="8GB",
        temp_directory=str(folder / "spill"),
        max_temp_directory_size=str(shutil.disk_usage(folder).free - 320 * 2**20) + "B",
        preserve_insertion_order=False,
        enable_external_file_cache=True,
        autoinstall_known_extensions=False,
        autoload_known_extensions=False,
    )
    with duckdb.connect(config=options) as db:
        db.execute("SET TimeZone='UTC'")
        if not local:
            for extension in ("httpfs", "aws"):
                name = str(HERE / (extension + ".duckdb_extension")).replace("'", "''")
                db.execute("LOAD '" + name + "'")
            bucket = spec["bucket"]
            if not re.fullmatch(r"[a-z0-9.-]+", bucket):
                raise ValueError("Unexpected input location")
            region = os.environ["AWS_REGION"]
            if not re.fullmatch(r"[a-z]{2}(?:-[a-z]+)+-[1-9][0-9]*", region):
                raise ValueError("Invalid AWS region")
            db.execute(f"""CREATE TEMPORARY SECRET direct (TYPE S3, PROVIDER credential_chain,
                      CHAIN 'env', REGION '{region}', ENDPOINT 's3.{region}.amazonaws.com',
                      SCOPE 's3://{bucket}/')""")
        if trace:
            db.execute("CALL enable_logging('HTTP')")
        for view, file in spec["sources"].items():
            db.read_parquet(file, hive_partitioning=False).create_view(view)
        query = spec["sql"]
        # Store integer aggregates as exact Parquet decimals.
        if spec["query"] == "R2":
            query = f"SELECT CAST(a AS DECIMAL(38,0)) AS duration_us, CAST(b AS BIGINT) AS order_count FROM ({query}) r(a,b)"
        elif spec["query"] in ("R3a", "R3b", "R5", "R6"):
            query = f"SELECT CAST(a AS DECIMAL(38,0)) AS answer FROM ({query}) r(a)"
        start = perf_counter()
        (n,) = db.execute(
            "COPY (" + query + ") TO ? (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 1)",
            [str(folder / "result.parquet")],
        ).fetchone()
        out = dict(query_and_write_s=perf_counter() - start, rows=n)
        if trace:
            db.execute("CALL disable_logging()")
            counts = db.execute("""SELECT request.type, count(*) FROM duckdb_logs_parsed('HTTP')
                            GROUP BY request.type""").fetchall()
            out["requests"] = {method: count for method, count in counts}
    return out


def handler(event, context):
    """Isolate the timed DuckDB process from previous tasks on a warm function."""
    from boto3 import client

    token = event["token"]
    if not re.fullmatch("[a-f0-9]{32}", token):
        raise ValueError("Expected a fresh result identifier")
    spec = json.loads((HERE / "queries.json").read_bytes())[event["case"]]
    with TemporaryDirectory(prefix="duckdb-") as temp:
        result = subprocess.run(
            [sys.executable, str(HERE / "single.py"), "--child"],
            input=json.dumps(event),
            text=True,
            capture_output=True,
            env=dict(os.environ, HOME=temp, PYTHONPATH=os.pathsep.join(sys.path)),
            timeout=max(1, context.get_remaining_time_in_millis() / 1000 - 6),
        )
        if result.returncode != 0:
            raise RuntimeError(f"DuckDB process exited with {result.returncode}")
        out = json.loads(result.stdout)
        path = Path(temp) / "result.parquet"
        size = path.stat().st_size
        if size <= 4 * 2**20:
            out["inline"] = base64.b64encode(path.read_bytes()).decode("ascii")
        else:
            key = spec["prefix"] + "/single-results/" + token + ".parquet"
            with path.open("rb") as f:
                client("s3").put_object(
                    Bucket=spec["bucket"], Key=key, Body=f, ContentLength=size, IfNoneMatch="*"
                )
            out["key"] = key
        return out


if __name__ == "__main__" and sys.argv[1:] == ["--child"]:
    event = json.load(sys.stdin)
    query = json.loads((HERE / "queries.json").read_bytes())[event["case"]]
    print(json.dumps(run_query(query, Path.home(), bool(event.get("profile")))))
