"""Normalize the local ICP cache into a uniform-schema reference directory.

The SpotLake ICP corpus has schema drift across months: early months omit the
``Ceased`` column and column order varies. ClickHouse (and Athena) tolerate this
via name-based Parquet projection with a ``Ceased`` default of false, but the
VIVACE local reference engine's multi-file reader needs one consistent schema.

This writes ``<out>/<YYYY-MM>_INTERVAL.parquet`` with a fixed column order and
``Ceased`` filled false where absent — semantically identical to the engines'
COALESCE(Ceased, FALSE) handling — so compute_query_results can build the golden
over multi-month windows. Reference/oracle generation only; not part of the
ClickHouse load path.

  uv run python prep_reference.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

FIG_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SRC = FIG_DIR / "storage" / "icp_basis_202503_202603"
DEFAULT_OUT = FIG_DIR / "storage" / "icp_ref_normalized"

CANONICAL = [
    "InstanceType", "Region", "AZ", "From", "SPS", "T3", "T2",
    "IF", "OndemandPrice", "SpotPrice", "Savings", "Ceased", "To",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help="dir of <YYYY-MM>.parquet ICP files")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for src in sorted(args.src.glob("*.parquet")):
        month = src.stem
        df = pl.read_parquet(src)
        if "Ceased" not in df.columns:
            df = df.with_columns(pl.lit(False).alias("Ceased"))
        df = df.select(CANONICAL)
        dst = args.out / f"{month}_INTERVAL.parquet"
        df.write_parquet(dst)
        print(f"[prep_reference] {month}: {df.height} rows -> {dst.name}")
    print(f"[prep_reference] wrote {len(list(args.out.glob('*.parquet')))} normalized reference files to {args.out}")


if __name__ == "__main__":
    main()
