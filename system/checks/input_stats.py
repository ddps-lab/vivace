"""Recompute Table 3 interval lengths and the 2005 footer test on generated Parquet."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
import hashlib
from pathlib import Path

from support.offline import install

install()

import duckdb
import pyarrow.parquet as pq
from reproduction.common import read, require, save, unique

INF = 253402214400000000
DECADE_END = 1262304000000000
YEAR_START, YEAR_END = 1104537600000000, 1136073600000000


def relation(con, path):
    table = con.read_parquet(str(path))
    app = "app_start" in table.columns
    start, end = ("app_start", "app_end") if app else ("sys_start", "sys_end")
    table.project(f"{start} AS lo, {end} AS hi").create_view("spans", replace=True)
    if app:
        (clip,) = con.execute(f"SELECT max(greatest(lo, if(hi<{INF},hi,lo))) FROM spans").fetchone()
    else:
        clip = DECADE_END
    n, count, duration = con.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE lo < {clip}),
               sum(least(hi, {clip}) - lo) FILTER (WHERE lo < {clip}) FROM spans
        """).fetchone()
    out = dict(rows=n, clip_end_us=clip, intervals=count, duration_us=duration)
    if app:
        return dict(**out, groups="", groups_2005="", rows_2005="")
    meta = pq.ParquetFile(path).metadata
    fields = {meta.schema.column(i).name: i for i in range(meta.num_columns)}
    kept = rows = 0
    for i in range(meta.num_row_groups):
        rg = meta.row_group(i)
        lo = rg.column(fields["sys_start"]).statistics
        hi = rg.column(fields["sys_end"]).statistics
        if lo.min < YEAR_END and hi.max > YEAR_START:
            kept += 1
            rows += rg.num_rows
    return dict(**out, groups=meta.num_row_groups, groups_2005=kept, rows_2005=rows)


def run(root, scales, out):
    result = []
    with duckdb.connect(config={"threads": 2}) as con:
        for r in read("inventory"):
            name = r["name"]
            if r["scope"] != "original" or name.split("_")[0] not in scales:
                continue
            path = root / name
            values = relation(con, path)
            require(int(r["rows"]) == values["rows"], (name, "source row count"))
            with path.open("rb") as f:
                same = hashlib.file_digest(f, "sha256").hexdigest() == r["sha256"]
            print(
                name,
                values["rows"],
                "rows,",
                "matched bytes" if same else "new physical encoding",
                flush=True,
            )
            result.append(dict(name=name, **values))
    require(len(result) == 5 * len(scales), "Five histories per scale")
    if out is not None:
        require(not out.exists(), "Choose a new CSV path")
        save(out, result)
        return
    refs = unique(read("history-lengths"), "name")
    for r in result:
        ref = refs[r["name"]]
        for k in ("duration_us", "clip_end_us", "intervals"):
            require(str(r[k]) == ref[k], (r["name"], k, "duration mismatch"))
        if str(r["rows_2005"]) != ref["rows_2005"]:
            print(
                f"{r['name']} kept {r['rows_2005']} rows in 2005. The archived file kept {ref['rows_2005']}."
            )
    print("Interval counts and durations agree.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Parent of h1_m10, h2_m20, …")
    cli.add_argument("--scales", nargs="+", default=["h1", "h2", "h4", "h8", "h16"])
    cli.add_argument("--out", type=Path, help="Write statistics to a new file instead of comparing them")
    args = cli.parse_args()
    run(args.directory, args.scales, args.out)
