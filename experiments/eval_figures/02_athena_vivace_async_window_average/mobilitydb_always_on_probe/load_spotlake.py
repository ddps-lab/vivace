"""Load the SpotLake corpus (full range or one month) into the MobilityDB container.

Feasibility probe (local Docker validation; NOT paper latency). Streams parquet month by
month into a plain Postgres interval table via COPY (memory-safe), so the full
12-month corpus (~113M rows per form) fits.

  # full 12-month ICP form -> table aws_icp
  uv run --with psycopg2-binary python load_spotlake.py --form icp
  # full 12-month natural SCD2 form -> table aws_scd2
  uv run --with psycopg2-binary python load_spotlake.py --form scd2

Both forms are provenance-locked to storage/icp_ref_normalized (the file the
VIVACE reference oracle reads); scd2 is built from it by build_natural_scd2.py.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import polars as pl
import psycopg2

FIG_DIR = Path(__file__).resolve().parents[1]
PROBE_DIR = Path(__file__).resolve().parent
SRC = {
    "icp": (FIG_DIR / "storage" / "icp_ref_normalized", "*_INTERVAL.parquet", "aws_icp"),
    "scd2": (PROBE_DIR / "staging" / "scd2", "*.parquet", "aws_scd2"),
}
COLS = ["InstanceType", "Region", "AZ", "From", "SPS", "T3", "T2",
        "IF", "OndemandPrice", "SpotPrice", "Savings", "Ceased", "To"]

DDL = """
DROP TABLE IF EXISTS {tbl};
CREATE TABLE {tbl} (
  "InstanceType" text NOT NULL, "Region" text NOT NULL, "AZ" text NOT NULL,
  "From" timestamptz NOT NULL,
  "SPS" integer, "T3" integer, "T2" integer,
  "IF" double precision, "OndemandPrice" double precision, "SpotPrice" double precision,
  "Savings" integer, "Ceased" boolean,
  "To" timestamptz NOT NULL
);
"""
COPY = ('COPY {tbl} ("InstanceType","Region","AZ","From","SPS","T3","T2",'
        '"IF","OndemandPrice","SpotPrice","Savings","Ceased","To") '
        "FROM STDIN WITH (FORMAT csv, HEADER true)")
INDEX = ('CREATE INDEX {tbl}_key_from ON {tbl} ("InstanceType","Region","AZ","From"); '
         'CREATE INDEX {tbl}_region ON {tbl} ("Region"); ANALYZE {tbl};')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--form", choices=list(SRC), default="icp")
    ap.add_argument("--months", nargs="*", default=None, help="restrict to these YYYY-MM (default all)")
    ap.add_argument("--icp-dir", type=Path, default=None,
                    help="override ICP parquet directory; files must match *_INTERVAL.parquet")
    ap.add_argument("--scd2-dir", type=Path, default=None,
                    help="override natural SCD2 parquet directory; files must match *.parquet")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=55432)
    args = ap.parse_args()

    src_dir, glob, tbl = SRC[args.form]
    if args.form == "icp" and args.icp_dir is not None:
        src_dir = args.icp_dir
    if args.form == "scd2" and args.scd2_dir is not None:
        src_dir = args.scd2_dir
    files = sorted(src_dir.glob(glob))
    if args.months:
        files = [f for f in files if any(m in f.stem for m in args.months)]
    if not files:
        raise SystemExit(f"no parquet under {src_dir} ({glob})")

    conn = psycopg2.connect(host=args.host, port=args.port, user="postgres",
                            dbname="postgres", password="postgres")
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS mobilitydb CASCADE;")
    cur.execute(DDL.format(tbl=tbl))

    t0 = time.perf_counter()
    total = 0
    for f in files:
        df = pl.read_parquet(f)
        # S3 ICP corpus has schema drift: early months omit Ceased / vary column
        # order. Fill missing Ceased=false (matches the engines' COALESCE(Ceased,
        # FALSE)) before the name-based select so raw S3 staging loads uniformly.
        if "Ceased" not in df.columns:
            df = df.with_columns(pl.lit(False).alias("Ceased"))
        df = df.select(COLS)
        for c in ("From", "To"):
            df = df.with_columns(pl.col(c).dt.convert_time_zone("UTC").dt.strftime("%Y-%m-%d %H:%M:%S+00").alias(c))
        with tempfile.NamedTemporaryFile("w+", suffix=".csv") as tmp:
            df.write_csv(tmp.name)
            with open(tmp.name) as fh:
                cur.copy_expert(COPY.format(tbl=tbl), fh)
        total += df.height
        print(f"[load] {f.stem}: +{df.height} (total {total}) {time.perf_counter()-t0:.0f}s")

    cur.execute(INDEX.format(tbl=tbl))
    cur.execute(f'SELECT count(*), count(distinct ("InstanceType","Region","AZ")) FROM {tbl};')
    n, k = cur.fetchone()
    print(f"[load] {tbl}: {n} rows, {k} keys, total {time.perf_counter()-t0:.0f}s")
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
