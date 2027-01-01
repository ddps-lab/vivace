"""Optional check of archived SpotLake files, including the four-key comparisons."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
import csv
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory

from support.offline import BASE, install

install()

import duckdb
from support.result_check import frame_result, normalize
import sqlglot
from checks.compare_sql import translate
from reproduction.common import read, require, unique
from support.workload import COHORTS

from vivace.observation_exec.algebra import Record, canonical, jsonable


def find_files(folder, source, months):
    expected = "aws/" if source == "AWS" else "azure/"
    inventory = [r for r in read("inventory") if r["name"].startswith(expected)]
    if months == 12:
        inventory = [r for r in inventory if "2025-03" <= Path(r["name"]).name[:7] < "2026-03"]
    require(len(inventory) == months, "input selection")
    result = []
    for r in inventory:
        file = folder / Path(r["name"]).name
        require(file.is_file(), f"Missing {file.name}")
        require(file.stat().st_size == int(r["bytes"]), f"Size mismatch {file.name}")
        with file.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == r["sha256"],
                f"Digest mismatch {file.name}",
            )
        result.append(str(file))
    return result


def coalesced_input(con, sql, provider):
    """Keep the SQL filter, then coalesce in bounded batches and across batch cuts."""
    import polars as pl

    tree = sqlglot.parse_one(sql, read="duckdb")
    ctes = tree.args["with_"].expressions
    require([x.alias for x in ctes[:2]] == ["alive", "filtered"], "expected a pointwise filter")
    selection = sqlglot.parse_one("SELECT * FROM filtered")
    given = tree.args["with_"].copy()
    given.set("expressions", given.expressions[:2])
    selection.set("with_", given)
    result = con.execute(selection.sql(dialect="duckdb"))
    names = list(json.loads(COHORTS[provider][0]))
    frames = []
    for batch in result.fetch_record_batch(150_000):
        # Merging a subset of adjacent pieces is lossless even if a run
        # continues in a later batch. The final pass handles those seams.
        raw = pl.from_arrow(batch).sort([*names, "From"])
        if not raw.height:
            continue
        same = pl.all_horizontal(*(pl.col(k) == pl.col(k).shift(1) for k in names))
        start = raw.select(
            (~(same & (pl.col("From") == pl.col("To").shift(1)))).fill_null(True)
        ).to_series()
        stop = start.shift(-1, fill_value=True)
        left = raw.filter(start).select(*names, "From")
        right = raw.get_column("To").filter(stop)
        # Compact the string buffers. An Arrow slice can otherwise retain a
        # whole input batch just to store the names of a few winning keys.
        filtered = left.with_columns(right)
        frames.append(
            filtered.with_columns(pl.Series(k, filtered[k].to_list(), dtype=pl.String) for k in names)
        )
    require(frames, "empty price-selection result")
    return pl.concat(frames, rechunk=False)


def mean_result(con, query):
    """Compare exact fractional weights to local compensated SQL on S5.

    Both reductions consume the same CTE once. A plain floating SUM is retained
    as a local rounding diagnostic. The final digest uses the exact fractions.
    """
    from collections import defaultdict
    from math import isclose

    tree = sqlglot.parse_one(query, read="duckdb")
    grouped = sqlglot.parse_one(
        """SELECT Region,SpotPrice,GROUPING(SpotPrice) AS is_total,
        sum(duration_s)::HUGEINT AS duration,
        sum(SpotPrice * duration_s) AS ordinary,
        fsum(SpotPrice * duration_s) AS compensated,
        min(SpotPrice),max(SpotPrice)
        FROM weighted GROUP BY GROUPING SETS ((Region),(Region,SpotPrice))""",
        read="duckdb",
    )
    grouped.set("with_", tree.args["with_"].copy())
    pieces = con.execute(grouped.sql(dialect="duckdb")).fetchall()
    by_price = defaultdict(dict)
    totals = {}
    for g, price, is_total, w, plain, precise, lo, hi in pieces:
        if is_total:
            totals[g] = (w, plain, precise, lo, hi)
        else:
            by_price[g][F(str(price))] = int(w)
    records = []
    abs_error = []
    relative_error = []
    stable_error = []
    for region, (duration, plain, precise, low, high) in totals.items():
        values = by_price[region]
        weight = sum(values.values())
        total = sum(v * w for v, w in values.items())
        require(weight == duration and weight > 0, "S5 exposure")
        require(min(values) == F(str(low)) and max(values) == F(str(high)), "S5 price extrema")
        exact = float(total / weight)
        abs_error.append(abs(plain / weight - exact))
        relative_error.append(abs_error[-1] / abs(exact) if exact else float(abs_error[-1] != 0))
        stable_error.append(abs(precise / weight - exact))
        require(
            isclose(exact, precise / weight, rel_tol=1e-12, abs_tol=1e-12),
            "S5 mean differs under compensated summation",
        )
        records.append(
            Record(
                None,
                None,
                dict(
                    group=region,
                    value=total / weight,
                    weight=F(weight),
                    min_value=min(values),
                    max_value=max(values),
                ),
            )
        )
    require(len(records) == len(by_price), "S5 groups")
    print(
        f"Local S5 maximum error, SUM abs {max(abs_error):.3g}, relative {max(relative_error):.3g}, "
        f"FSUM abs {max(stable_error):.3g}. The archived digest uses fractions.",
        flush=True,
    )
    raw = json.dumps(jsonable(canonical(records)), ensure_ascii=False, separators=(",", ":")).encode()
    return len(totals), len(records), hashlib.sha256(raw).hexdigest()


def check(source, folder, months, scratch, queries):
    provider = source.lower()
    files = find_files(folder, source, months)
    print(f"Verified {len(files)} {source} source objects by SHA-256.", flush=True)
    from evaluation.scope import workload

    cases = workload()
    expected = unique(read("answers"), "case")
    with (BASE / "query-bindings.csv").open(encoding="utf-8", newline="") as f:
        bindings = unique(csv.DictReader(f), "case")
    table = f"vivace_d2_expansion_{source.lower()}_icp_20261024"
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB", "temp_directory": scratch}) as con:
        con.execute("SET TimeZone='UTC'")
        con.execute("CREATE MACRO map_agg(k,v) AS map(list(k),list(v))")
        con.read_parquet(files, union_by_name=True, filename=True).create_view("source_files")
        con.execute(f"""CREATE VIEW {table} AS
            SELECT * EXCLUDE(filename) REPLACE("From"::TIMESTAMP AS "From","To"::TIMESTAMP AS "To"),
                regexp_extract(filename, '([0-9]{{4}}-[0-9]{{2}})_INTERVAL.parquet$', 1) AS atom_id
            FROM source_files""")
        checked = 0
        for key, case in cases.items():
            if (
                case["source"] != source
                or case["query"] not in queries
                or case["window"] != ("1 y" if months == 12 else "33 mo")
            ):
                continue
            for form in ("base", "time") if case["kind"] == "instant" else ("base",):
                text = (BASE.parent / "queries/athena" / f"{key}-{form}.sql").read_text()
                print(f"Checking {key} {case['query']} {form}...", flush=True)
                translated = translate(text)
                if case["query"] == "S5":
                    n, size, digest = mean_result(con, translated)
                elif case["query"] in ("S7", "S8", "S9"):
                    records = con.execute(translated).fetchall()
                    size, digest = normalize(records, case["query"], bindings[key], provider)
                    n = len(records)
                elif case["query"] == "S6":
                    n, size, digest = frame_result(con.execute(translated), case["query"], provider)
                else:
                    _, size, digest = frame_result(
                        coalesced_input(con, translated, provider), case["query"], provider
                    )
                    n = size
                require(
                    size == int(expected[key]["canonical_rows"])
                    and digest == expected[key]["answer_sha256"],
                    (key, form, n, size, "answer differs from the archive"),
                )
                print(
                    f"{key} {case['query']} {form}   {n:,} rows   {size:,} canonical   matched",
                    flush=True,
                )
                checked += 1
        require(checked == sum(1 + (q in ("S6", "S7", "S8", "S9")) for q in queries), "missing statements")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", choices=("AWS", "Azure"), required=True)
    cli.add_argument(
        "--folder", type=Path, required=True, help="Local verified YYYY-MM_INTERVAL.parquet files"
    )
    cli.add_argument("--months", type=int, choices=(12, 33))
    cli.add_argument(
        "--queries",
        nargs="+",
        choices=("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"),
        default=["S7", "S8", "S9"],
    )
    cli.add_argument("--all", action="store_true", help="Check S1 through S9 for this provider and period")
    args = cli.parse_args()
    if args.all:
        args.queries = [f"S{i}" for i in range(1, 10)]
    expected_months = 33 if args.source == "AWS" else 12
    if args.months is not None and args.months != expected_months:
        cli.error("The main sample uses 33 months on AWS and 12 on Azure.")
    args.months = expected_months
    with TemporaryDirectory(prefix="vivace-spot-") as scratch:
        check(args.source, args.folder.resolve(), args.months, scratch, set(args.queries))
