"""Prepare all eight native MobilityDB comparisons without opening a server connection."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from support.offline import BASE, install

install()

import duckdb
from evaluation.scope import ORDERS
from reproduction.common import require
from support.workload_inputs import COLUMNS, tpc_inputs


TABLES = {
    "orders_state": ("o", "orderkey bigint, custkey bigint, status text, p bigint", "custkey"),
    "customer_balance_state": ("c", "custkey bigint, b bigint", "custkey"),
    "partsupp_availqty_state": (
        "ps",
        "partkey bigint, suppkey bigint, availqty integer",
        "partkey, suppkey",
    ),
    "customer_nation_app_state": ("r1", "custkey bigint, nationkey bigint", "custkey"),
    "partsupp_supplycost_app_state": (
        "r7",
        "partkey bigint, suppkey bigint, supplycost_cents bigint",
        "partkey, suppkey",
    ),
}


def load(alias, columns, index):
    fields = ", ".join(d.split()[0] for d in columns.split(","))
    return f"""CREATE TEMP TABLE {alias}_raw ({columns}, s bigint, e bigint);
\\copy {alias}_raw FROM '{alias}.csv' WITH (FORMAT csv)
CREATE TABLE {alias}_sample AS
SELECT {fields},
       span(timestamptz 'epoch' + s * interval '1 microsecond',
            timestamptz 'epoch' + e * interval '1 microsecond') AS period
FROM {alias}_raw;
DROP TABLE pg_temp.{alias}_raw;
CREATE INDEX ON {alias}_sample USING gist(period);
CREATE INDEX ON {alias}_sample ({index});
ANALYZE {alias}_sample;
"""


def compare(q, statement):
    # Column position is part of the result contract. R7 includes both
    # validity spans, including the one immediately before an increase.
    types = {"R4": ["text", "numeric"], "R7": ["numeric"] * 8, "R2": ["numeric"] * 2}.get(q, ["numeric"])
    fields = ", ".join(f"c{i} {t}" for i, t in enumerate(types))
    return f"""\\echo Checking {q}
CREATE TEMP TABLE expected_{q} ({fields});
\\copy expected_{q} FROM 'answer-{q}.csv' WITH (FORMAT csv)
DO $check$
BEGIN
    IF EXISTS (
        WITH actual AS (
{statement}
        )
        (SELECT * FROM actual EXCEPT ALL SELECT * FROM expected_{q})
        UNION ALL
        (SELECT * FROM expected_{q} EXCEPT ALL SELECT * FROM actual)
    ) THEN
        RAISE EXCEPTION 'Unexpected result for {q}';
    END IF;
END
$check$;
"""


def timed(q, statement):
    """psql consumes each result over the local socket before printing the time."""
    lines = [r"\pset format unaligned", r"\pset tuples_only on", r"\o /dev/null", r"\timing on"]
    for trial in ("warmup", "1", "2", "3"):
        lines.extend([f"\\echo {q} {trial}", statement + ";"])
    lines.extend([r"\timing off", r"\o"])
    return "\n".join(lines)


def prepare(folder, state, timings=False):
    require(
        not folder.exists() or (folder.is_dir() and not any(folder.iterdir())),
        "Choose a new or empty directory",
    )
    folder.mkdir(parents=True, exist_ok=True)
    commands = [
        r"""\set ON_ERROR_STOP on
BEGIN;
SET LOCAL TIME ZONE 'UTC';
SELECT 'vivace_check_' || pg_backend_pid() AS check_schema \gset
CREATE SCHEMA :"check_schema";
SET LOCAL search_path TO :"check_schema", public;
"""
    ]
    if state is not None:
        commands.append("SET LOCAL work_mem = '1GB';")
    if timings:
        commands.append("SET LOCAL max_parallel_workers_per_gather = 4;")
        commands.append("SET LOCAL effective_cache_size = '24GB';")
    queries = BASE.parent / "queries"
    checks = []
    with (
        TemporaryDirectory(prefix="spans-") as temp,
        duckdb.connect(config={"threads": 2, "memory_limit": "6GB", "temp_directory": temp}) as con,
    ):
        if state is None:
            tpc_inputs(con)
        else:
            for table in TABLES:
                con.read_parquet(str(state / (table + ".parquet"))).create_view(table)
        for table, (alias, columns, index) in TABLES.items():
            con.table(table).project(",".join(COLUMNS[table])).write_csv(
                str(folder / (alias + ".csv")), header=False
            )
            commands.append(load(alias, columns, index))
        if timings:
            commands.append("SET LOCAL statement_timeout = '20min';")
        for q in ORDERS:
            print("Preparing", q, flush=True)
            native = (queries / "mobilitydb" / (q + ".sql")).read_text().strip().removesuffix(";")
            reference = (queries / "duckdb" / (q + ".sql")).read_text().strip().removesuffix(";")
            if q == "R4":
                reference = "SELECT replace(substr(k,3),'_','|'),d FROM (" + reference + ")"
            con.execute(
                "COPY (" + reference + ") TO ? (FORMAT CSV, HEADER FALSE)",
                [str(folder / f"answer-{q}.csv")],
            )
            if timings:
                commands.append(timed(q, native))
            checks.append(compare(q, native))
    commands.extend(checks)
    commands.append("ROLLBACK;\n\\echo All eight queries matched. The transaction was rolled back.\n")
    (folder / "check.sql").write_text("\n".join(commands), encoding="utf-8")
    print(f"Prepared {folder}. Run psql there in an isolated database with MobilityDB.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--state", type=Path, help="One full TPC-BiH state/ directory. Omit for the tiny fixture."
    )
    cli.add_argument(
        "--timings",
        action="store_true",
        help="Time a warmup and three runs in psql before the answer checks",
    )
    args = cli.parse_args()
    prepare(args.out, args.state, args.timings)
