"""Evaluate the layout experiment's Athena SELECTs in DuckDB against the matching answer hashes."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
import hashlib
from pathlib import Path
import csv
import io
import multiprocessing as mp
from tempfile import TemporaryDirectory

from support.offline import BASE, install

install()

import duckdb
from checks.compare_sql import translate
from evaluation.scope import paper, ORDERS
from support.locations import TABLES
from reproduction.common import unique, require, group


def views(db, inputs, copies, label, query, layout):
    groups = group([r for r in paper("yearly-files") if r["scale"] == label], "relation")
    for table in TABLES[query]:
        rel = table + "_state"
        files = groups[rel]
        source = inputs / label / "state" / (rel + ".parquet")
        if layout == "key":
            db.read_parquet(str(source)).create_view(f"vivace_tpcbih_{label}_{rel}_mp16")
            continue
        directory = copies / label / rel
        paths = [str(directory / (r["year"] + ".parquet")) for r in files]
        require(all(Path(p).is_file() for p in paths), f"Build the yearly files under {directory}")
        pieces = db.read_parquet(paths, filename=True)
        if "_app_" in rel:
            # The benchmark's external table exposes physical From and To as
            # the int64 microseconds stored in the underlying timestamp fields.
            pieces.project("""* EXCLUDE(filename) REPLACE(epoch_us("From") AS "From",
                epoch_us("To") AS "To")""").create_view(f"vivace_ap1229_{label}_{rel}")
        else:
            pieces.project("""* EXCLUDE(filename),
                cast(regexp_extract(filename, '([0-9]{4})[.]parquet$', 1) as integer) AS tile_year
            """).create_view(f"vivace_sc1229_{label}_{rel}")


def verify(db, ref, text, path):
    sql = translate(text).rstrip(";")
    # Quote all fields after sorting columns by name and rows by their
    # typed values. The reference convention keeps duplicate rows.
    columns = ref["cols"].split(",")
    require(all(s.replace("_", "").isalnum() for s in columns), "Column names")
    names = sorted(r[0].lower() for r in db.execute("DESCRIBE (" + sql + ")").fetchall())
    require(columns == names, (path.name, columns, names))
    fields = [f'cast("{x}" as {"varchar" if x == "k" else "decimal(38,0)"}) as "{x}"' for x in columns]
    if ref["query"] in ("R1", "R7"):
        query = "SELECT " + ",".join(fields) + " FROM (" + sql + ") ORDER BY ALL"
        (n,) = db.execute(
            "COPY (" + query + ") TO ? (FORMAT CSV, HEADER FALSE, FORCE_QUOTE *)", [str(path)]
        ).fetchone()
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
    else:
        # The scalar and top-ten statements need no outer SQL projection.
        # Match the study's quoted, column-sorted CSV convention directly.
        cursor = db.execute(sql)
        order = sorted(range(len(cursor.description)), key=lambda i: cursor.description[i][0].lower())
        data = sorted(tuple(row[i] for i in order) for row in cursor.fetchall())
        buf = io.StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
        for r in data:
            require(
                all(col == "k" or x == int(x) for col, x in zip(names, r, strict=True)),
                (ref["match"], "unexpected fractional value"),
            )
            writer.writerow(
                [str(x) if col == "k" else str(int(x)) for col, x in zip(names, r, strict=True)]
            )
        n = len(data)
        digest = hashlib.sha256(buf.getvalue().encode()).hexdigest()
    if n != int(ref["rows"]) or digest != ref["canonical"]:
        raise ValueError(
            f"{ref['match']} in {path.stem} returned {n} rows with digest {digest}. "
            f"Expected {ref['rows']} rows with digest {ref['canonical']}."
        )


def one(inputs, copies, plan, ref, tag, temp):
    path = BASE.parent / "queries/layouts" / (tag + ".sql")
    with duckdb.connect(
        config={
            "memory_limit": "8GB",
            "threads": 2,
            "temp_directory": str(temp / "spill"),
            "preserve_insertion_order": False,
            "TimeZone": "UTC",
        }
    ) as db:
        db.execute("SET enable_progress_bar=false")
        views(db, inputs, copies, plan["scale"], plan["query"], plan["layout"])
        verify(db, ref, path.read_text(encoding="utf-8"), temp / (tag + ".csv"))


def run(inputs, copies, scale, queries, window, layout):
    label = f"h{scale}_m{scale * 10}"
    refs = unique(paper("layout-answers"), "match")
    plans = unique(paper("layout-plans"), "name")
    seen = set()
    for r in paper("layout-athena"):
        p = plans[r["name"]]
        if p["scale"] != label or p["query"] not in queries or (window and p["window"] != window):
            continue
        if layout and p["layout"] != layout:
            continue
        tag = r["name"] + "-" + r["form"]
        if tag in seen:
            continue
        seen.add(tag)
        ref = refs["_".join((label, p["window"], p["query"]))]
        print(f"Checking {tag}...", flush=True)
        # Each SELECT gets an independent engine, output file and spill area.
        # Do not silently retry or accept a failed or mismatching result.
        with TemporaryDirectory(prefix="vivace-layout-") as tmp:
            process = mp.get_context("spawn").Process(
                target=one, args=(inputs, copies, p, ref, tag, Path(tmp))
            )
            process.start()
            process.join()
            require(process.exitcode == 0, (tag, "layout check failed", process.exitcode))
        print(f"{tag} matched ({int(ref['rows']):,} rows).", flush=True)
    require(seen, "No matching queries. R1 and R7 use the decade window.")
    print(f"{len(seen)} layout statements matched at h{scale}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("copies", type=Path)
    parser.add_argument("--scale", type=int, choices=(4, 8), required=True)
    parser.add_argument("--queries", nargs="+", choices=ORDERS, default=ORDERS)
    parser.add_argument("--window", choices=("year", "decade"))
    parser.add_argument("--layout", choices=("key", "yearly"))
    a = parser.parse_args()
    run(a.inputs, a.copies, a.scale, a.queries, a.window, a.layout)
