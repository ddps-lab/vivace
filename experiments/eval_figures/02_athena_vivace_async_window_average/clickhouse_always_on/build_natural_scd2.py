"""Build a natural SCD2 source from ICP atoms (consistent provenance).

ICP stores month-clipped change-point atoms; the natural SCD2 source coalesces
adjacent same-payload atoms per entity back into full valid-from/to lifetimes.
Building it from the SAME ICP the queries/reference use guarantees the SCD2 and
ICP forms carry identical information, so both are row-level exact vs the
reference. On EC2 this runs over the authoritative S3 ICP (download to a dir),
giving a natural SCD2 source provenance-locked to the ICP corpus.

Output layout matches the loader: <out>/<YYYY-MM>.parquet, one file per
valid-from month of the coalesced natural interval.

  uv run python build_natural_scd2.py \
      --icp-dir ../storage/icp_ref_normalized --out staging_local/scd2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

PK = ["InstanceType", "Region", "AZ"]
PAYLOAD = ["SPS", "T3", "T2", "IF", "OndemandPrice", "SpotPrice", "Savings", "Ceased"]
CANONICAL = [*PK, "From", "SPS", "T3", "T2", "IF", "OndemandPrice", "SpotPrice", "Savings", "Ceased", "To"]


def _read_uniform(f: Path) -> pl.DataFrame:
    """Read one ICP file, tolerating the corpus schema drift (early months omit
    Ceased / vary column order). Missing Ceased -> false, matching the engines'
    COALESCE(Ceased, FALSE)."""
    df = pl.read_parquet(f)
    if "Ceased" not in df.columns:
        df = df.with_columns(pl.lit(False).alias("Ceased"))
    return df.select(CANONICAL)


def build(icp_dir: Path, out: Path) -> None:
    files = sorted(icp_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet under {icp_dir}")
    df = pl.concat([_read_uniform(f) for f in files]).sort([*PK, "From"])

    # A new natural run starts when the entity changes, the previous interval is
    # not time-adjacent (To != next From), or any payload column changes
    # (null-aware equality so NULL==NULL continues a run).
    prev_pk_same = pl.all_horizontal([pl.col(c) == pl.col(c).shift(1) for c in PK])
    adjacent = pl.col("From") == pl.col("To").shift(1)
    payload_same = pl.all_horizontal([pl.col(c).eq_missing(pl.col(c).shift(1)) for c in PAYLOAD])
    new_run = ~(prev_pk_same & adjacent & payload_same)
    df = df.with_columns(new_run.cum_sum().alias("_run"))

    natural = (
        df.group_by("_run", maintain_order=True)
        .agg([
            *[pl.col(c).first() for c in PK],
            pl.col("From").min().alias("From"),
            pl.col("To").max().alias("To"),
            *[pl.col(c).first() for c in PAYLOAD],
        ])
        .drop("_run")
        .with_columns(pl.col("From").dt.strftime("%Y-%m").alias("source_month"))
        .select([*PK, "From", *[c for c in PAYLOAD if c != "Ceased"], "Ceased", "To", "source_month"])
    )

    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for (sm,), part in natural.group_by(["source_month"], maintain_order=True):
        dst = out / f"{sm}.parquet"
        part.drop("source_month").write_parquet(dst)
        total += part.height
        print(f"[build_natural_scd2] {sm}: {part.height} natural intervals -> {dst.name}")
    print(f"[build_natural_scd2] {total} natural intervals across {len(list(out.glob('*.parquet')))} months")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--icp-dir", type=Path, required=True, help="dir of ICP parquet (YYYY-MM*.parquet)")
    ap.add_argument("--out", type=Path, required=True, help="output dir for <YYYY-MM>.parquet")
    args = ap.parse_args()
    build(args.icp_dir, args.out)


if __name__ == "__main__":
    main()
