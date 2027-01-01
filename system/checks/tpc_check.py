"""Optional full-size answer comparison for one TPC-BiH scale, from local Parquet."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from support.offline import BASE, install

install()

import duckdb
from checks.compare_sql import translate
from support.result_check import canonical_digest
from support.workload_inputs import COLUMNS, tpc_views

from reproduction.common import read, require, unique
from evaluation.scope import workload, ORDERS


def check(directory, scale, strict, core_only, scratch, queries=None):
    wanted = set(queries or ORDERS)
    if core_only:
        wanted -= {"R1", "R7"}
    require(wanted, "Choose a query supported by these input tables")
    inventory = unique(read("inventory"), "name")
    prefix = f"h{scale}_m{scale * 10}/state/"
    checks = 0
    with duckdb.connect(config={"threads": 2, "memory_limit": "8GB", "temp_directory": scratch}) as db:
        db.execute("SET TimeZone='UTC'")
        db.execute("SET preserve_insertion_order=false")
        for name in COLUMNS:
            file = name + ".parquet"
            expected = inventory[prefix + file]
            path = directory / file
            if core_only and "_app_" in name:
                continue
            require(path.is_file(), f"Missing input {path.name}")
            with path.open("rb") as stream:
                matches = hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"]
            if strict:
                require(matches, f"File hash mismatch for {file}")
            db.read_parquet(str(path)).create_view(name)
            n = db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            require(n == int(expected["rows"]), (file, n, expected["rows"]))
            print(
                f"{name}: {n:,} rows. Original file digest {'matches' if matches else 'differs'}.",
                flush=True,
            )
        tpc_views(db, (scale,), core_only=core_only)
        results = unique(read("answers"), "case")
        for case in workload().values():
            if case["source"] != f"h{scale}" or case["query"] not in wanted:
                continue
            k, q = case["case"], case["query"]
            gold = results[k]["answer_sha256"]
            native = BASE.parent / "queries/duckdb" / (q + ".sql")
            n, sha = canonical_digest(db, native.read_text(encoding="utf-8"), q, native=True)
            require(sha == gold, (k, q, "direct DuckDB answer differs"))
            print(f"DuckDB {k} {q}   {n:,} result rows   matched", flush=True)
            for path in sorted((BASE.parent / "queries/athena").glob(k + "-*.sql")):
                print(f"Checking {path.stem}...", flush=True)
                sql = translate(path.read_text(encoding="utf-8"))
                n, sha = canonical_digest(db, sql, q)
                require(sha == gold, (k, q, path.name, n, "answer differs"))
                print(f"{path.stem} {q}   {n:,} result rows   matched", flush=True)
                checks += 1
    expected_count = len(wanted) + len(wanted & {"R3a", "R3b", "R6"})
    require(checks == expected_count, (scale, checks, expected_count, "statement coverage"))
    print(f"Checked {checks} statement results at h{scale}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(1, 2, 4, 8, 16), required=True)
    parser.add_argument("--strict-files", action="store_true", help="Require the exact file hashes")
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Omit R1 and R7 if the additional histories are unavailable",
    )
    parser.add_argument(
        "--queries", nargs="+", choices=ORDERS, help="Repeat individual queries on this scale"
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="vivace-sql-") as temp:
        check(args.state.resolve(), args.scale, args.strict_files, args.core_only, temp, args.queries)
