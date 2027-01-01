"""Recompute key counts, boundary matches and durations for one held SpotLake input."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
import csv
import json
from pathlib import Path

from support.offline import install

install()

import duckdb
from reproduction.common import read, require, unique
from checks.spot_check import find_files
from support.workload import COHORTS


def scan(source, folder, months):
    files = find_files(folder, source, months)
    provider = source.lower()
    keycols = list(json.loads(COHORTS[provider][0]))
    columns = ", ".join('"' + k + '"' for k in keycols)
    data = source.lower() + " " + Path(files[0]).name[:7]
    series = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as db:
        db.execute("SET TimeZone='UTC'")
        for i, path in enumerate(files):
            month = Path(path).name[:7]
            db.read_parquet(path).create_view("pieces", replace=True)
            lo = f"TIMESTAMPTZ '{month}-01 00:00:00+00'"
            hi = f"({lo}+INTERVAL '1 month')"
            # Count keys exactly, accumulating their union in the selected window.
            db.execute(f"""CREATE OR REPLACE TEMP TABLE per_key AS
                SELECT {columns},count(*) AS n,
                  sum(epoch_us("To")-epoch_us("From")) AS elapsed,
                  count(*) FILTER (WHERE "From"<{lo} OR "To">{hi} OR "From">="To"
                                     OR "From" IS NULL OR "To" IS NULL) AS bad
                FROM pieces GROUP BY ALL""")
            n, keys, duration, invalid = db.execute(
                "SELECT sum(n),count(*),sum(elapsed),sum(bad) FROM per_key"
            ).fetchone()
            require(invalid == 0, (month, "invalid periods", invalid))
            if i == 0:
                db.execute(f"CREATE TEMP TABLE seen AS SELECT {columns} FROM per_key LIMIT 0")
            db.execute(f"INSERT INTO seen SELECT {columns} FROM per_key EXCEPT SELECT * FROM seen")
            (count,) = db.execute("SELECT count(*) FROM seen").fetchone()
            # Only new input files can create an artificial boundary here.
            # Set operations match nulls in equal rows, including the whole payload.
            db.execute(f"""CREATE OR REPLACE TEMP TABLE edges AS
                SELECT * EXCLUDE ("From","To"),"From"={lo} AS at_start,"To"={hi} AS at_end
                FROM pieces WHERE "From"={lo} OR "To"={hi}""")
            first, last, first_keys, last_keys = db.execute(f"""
                SELECT count(*) FILTER(WHERE at_start), count(*) FILTER(WHERE at_end),
                       count(distinct ({columns})) FILTER(WHERE at_start),
                       count(distinct ({columns})) FILTER(WHERE at_end) FROM edges""").fetchone()
            require(first == first_keys and last == last_keys, (month, "duplicate keys at boundary"))
            overlap = 0
            if i:
                (overlap,) = db.execute("""SELECT count(*) FROM (
                    SELECT * FROM preceding_end INTERSECT ALL
                    SELECT * EXCLUDE (at_start,at_end) FROM edges WHERE at_start)""").fetchone()
            db.execute("""CREATE OR REPLACE TEMP TABLE preceding_end AS
                        SELECT * EXCLUDE (at_start,at_end) FROM edges WHERE at_end""")
            series.append(
                dict(
                    data=data,
                    month=month,
                    rows=n,
                    keys=keys,
                    union_keys=count,
                    at_start=first,
                    at_end=last,
                    equal_at_previous_cut=overlap,
                    duration_us=duration,
                )
            )
            print(
                f"{month}   {n:,} pieces, {keys:,} keys, {overlap:,} equal at the previous cut", flush=True
            )
    target = unique(read("interval-lengths"), "data")[data]
    n = sum(o["rows"] for o in series)
    intervals = n - sum(o["equal_at_previous_cut"] for o in series)
    duration = sum(o["duration_us"] for o in series) / 1_000_000
    require(n == int(target["rows"]) and intervals == int(target["intervals"]), data)
    require(series[-1]["union_keys"] == int(target["distinct_keys"]), data)
    require(series[-1]["at_end"] == int(target["open_intervals"]), data)
    require(
        abs(duration / intervals - float(target["clipped_mean_s"])) < 0.00051, (data, duration / intervals)
    )
    print(
        f"{intervals:,} states after removing file cuts, mean duration {duration / intervals / 3600:.3f} hours"
    )
    return series


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("Azure", "AWS"), required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--months", type=int, choices=(12, 33), default=None)
    parser.add_argument("--out", type=Path, help="Write a new file with monthly summaries")
    args = parser.parse_args()
    months = 33 if args.source == "AWS" else 12
    if args.months is not None and args.months != months:
        parser.error("The main workloads use 33 AWS months and 12 Azure months.")
    args.months = months
    records = scan(args.source, args.folder.resolve(), args.months)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    else:
        table = [r for r in read("monthly-coverage") if r["data"] == records[0]["data"]]
        require(
            table == [{k: str(v) for k, v in row.items()} for row in records],
            "different monthly statistics",
        )
        print("Matched every monthly aggregate.")
