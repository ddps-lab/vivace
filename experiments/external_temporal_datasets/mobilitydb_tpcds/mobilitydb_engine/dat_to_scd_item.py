"""Convert a TPC-DS dsdgen item.dat (pipe-delimited, item-only) into a
scd_item.csv matching the official MobilityDB-TPCDS encoding.

The official benchmark ships pre-built scd_item.csv only for SF1/10/50/100. To
study how Q5 scales beyond SF100, generate the item table alone with the TPC-DS
toolkit (dsdgen -table item -scale <N>) and convert it here. dsdgen emits the
i_rec_end_date as empty for the current version and inclusive ends for history;
the official scd_item.csv uses half-open touching intervals (v1.end == v2.start)
with a 9999-12-31 sentinel. We rebuild i_rec_end_date from the per-item version
chain so the loaded table is byte-compatible with the official one.

This is an *independent* TPC-DS realization, not the benchmark's distributed file.

  uv run python dat_to_scd_item.py --dat /tmp/mdb_gen/sf1000/item.dat --sf 1000
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import polars as pl

from gen_item_duckdb import COLS, to_official_scd  # same column order + official transform

ROOT = Path(__file__).resolve().parents[4]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dat", type=Path, required=True)
    ap.add_argument("--sf", type=int, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (ROOT / f"datasets/MOBILITYDB_TPCDS/sf{args.sf}/scd_item.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(
        args.dat,
        separator="|",
        has_header=False,
        new_columns=COLS,
        truncate_ragged_lines=True,
        schema_overrides={
            "i_rec_start_date": pl.Date,
            "i_rec_end_date": pl.Date,
            "i_current_price": pl.Float64,
            "i_wholesale_cost": pl.Float64,
            "i_brand_id": pl.Int64,
        },
    ).select(COLS)

    df = to_official_scd(df)
    df.write_csv(out)
    print(
        f"[dat_to_scd_item] sf{args.sf}: wrote {out}  rows={df.height} "
        f"distinct_items={df['i_item_id'].n_unique()} "
        f"brandB={df.filter(pl.col('i_brand_id') == 5004001).height} "
        f"price>80={df.filter(pl.col('i_current_price') > 80).height} "
        f"-> {out.stat().st_size/1e6:.1f} MB"
    )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
