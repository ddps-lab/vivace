"""Audit MobilityDB-TPCDS Q5 semantics against VIVACE interval difference."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import polars as pl


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vivace_olap.core.comparison import coalesce_interval_results  # noqa: E402
from vivace_olap.core.interval import interval_difference  # noqa: E402


DEFAULT_DATA_ROOT = REPO_ROOT / "datasets/MOBILITYDB_TPCDS"
DEFAULT_RESULTS_ROOT = DEFAULT_DATA_ROOT / "derived/q5_semantics_audit"
DEFAULT_SCALE_FACTORS = ("sf1", "sf10")


OFFICIAL_Q5_SCD_SQL = r"""
WITH ItemBrandBAll(i_item_id, FromDate, ToDate) AS (
  SELECT i_item_id, i_rec_start_date, i_rec_end_date
  FROM scd_item
  WHERE i_brand_id = 5004001 ),
ItemBrandB(i_item_id, FromDate, ToDate) AS (
  SELECT DISTINCT f.i_item_id, f.FromDate, l.ToDate
  FROM ItemBrandBAll f, ItemBrandBAll l
  WHERE f.i_item_id = l.i_item_id AND f.FromDate < l.ToDate AND NOT EXISTS (
    SELECT *
    FROM ItemBrandBAll m1
    WHERE f.i_item_id = m1.i_item_id AND f.FromDate < m1.FromDate AND
      m1.FromDate <= l.ToDate AND NOT EXISTS (
        SELECT *
        FROM ItemBrandBAll m2
        WHERE f.i_item_id = m2.i_item_id
        AND m2.FromDate < m1.FromDate AND m1.FromDate <= m2.ToDate ) ) AND
    NOT EXISTS (
      SELECT *
    FROM ItemBrandBAll m
    WHERE f.i_item_id = m.i_item_id AND
    ( ( m.FromDate < f.FromDate AND f.FromDate <= m.ToDate ) OR
      ( m.FromDate <= l.ToDate AND l.ToDate < m.ToDate ) ) ) ),
ItemPriceGT80All(i_item_id, FromDate, ToDate) AS (
  SELECT i_item_id, i_rec_start_date, i_rec_end_date
  FROM scd_item
  WHERE i_current_price > 80 ),
ItemPriceGT80(i_item_id, FromDate, ToDate) AS (
  SELECT DISTINCT f.i_item_id, f.FromDate, l.ToDate
  FROM ItemPriceGT80All f, ItemPriceGT80All l
  WHERE f.i_item_id = l.i_item_id AND f.FromDate < l.ToDate AND NOT EXISTS (
    SELECT *
    FROM ItemPriceGT80All m1
    WHERE f.i_item_id = m1.i_item_id AND f.FromDate < m1.FromDate AND
      m1.FromDate <= l.ToDate AND NOT EXISTS (
        SELECT *
        FROM ItemPriceGT80All m2
        WHERE f.i_item_id = m2.i_item_id
        AND m2.FromDate < m1.FromDate AND m1.FromDate <= m2.ToDate ) ) AND
    NOT EXISTS (
      SELECT *
    FROM ItemPriceGT80All m
    WHERE f.i_item_id = m.i_item_id AND
    ( ( m.FromDate < f.FromDate AND f.FromDate <= m.ToDate ) OR
      ( m.FromDate <= l.ToDate AND l.ToDate < m.ToDate ) ) ) ),
ItemBrandBAndNotPriceGT80All(i_item_id, FromDate, ToDate) AS (
  SELECT b1.i_item_id, b1.FromDate, b2.FromDate
  FROM ItemBrandB b1, ItemPriceGT80 b2
  WHERE b1.i_item_id = b2.i_item_id AND b1.FromDate < b2.FromDate AND
    NOT EXISTS (
      SELECT *
      FROM ItemPriceGT80 b4
      WHERE b1.i_item_id = b4.i_item_id AND
        b1.FromDate < b4.ToDate AND b4.FromDate < b2.FromDate )
  UNION
  SELECT b1.i_item_id, b2.ToDate, b1.ToDate
  FROM ItemBrandB b1, ItemPriceGT80 b2
  WHERE b1.i_item_id = b2.i_item_id AND b2.ToDate < b1.ToDate AND
    NOT EXISTS (
      SELECT *
      FROM ItemPriceGT80 b4
      WHERE b1.i_item_id = b4.i_item_id AND
        b2.ToDate < b4.ToDate AND b4.FromDate < b1.ToDate )
  UNION
  SELECT b1.i_item_id, b2.ToDate, b3.FromDate
  FROM ItemBrandB b1, ItemPriceGT80 b2, ItemPriceGT80 b3
  WHERE b2.ToDate < b3.FromDate AND
    b1.i_item_id = b2.i_item_id AND b1.i_item_id = b3.i_item_id AND
    NOT EXISTS (
      SELECT *
      FROM ItemPriceGT80 b4
      WHERE b1.i_item_id = b4.i_item_id AND
        b2.ToDate < b4.ToDate AND b4.FromDate < b3.FromDate )
)
SELECT DISTINCT f.i_item_id, f.FromDate, l.ToDate
FROM ItemBrandBAndNotPriceGT80All f, ItemBrandBAndNotPriceGT80All l
WHERE f.i_item_id = l.i_item_id AND f.FromDate < l.ToDate AND NOT EXISTS (
  SELECT *
  FROM ItemBrandBAndNotPriceGT80All m1
  WHERE f.i_item_id = m1.i_item_id AND f.FromDate < m1.FromDate AND
    m1.FromDate <= l.ToDate AND NOT EXISTS (
      SELECT *
      FROM ItemBrandBAndNotPriceGT80All m2
      WHERE f.i_item_id = m2.i_item_id AND
        m2.FromDate < m1.FromDate AND m1.FromDate <= m2.ToDate ) ) AND
NOT EXISTS (
  SELECT *
  FROM ItemBrandBAndNotPriceGT80All m
  WHERE f.i_item_id = m.i_item_id AND
  ( (m.FromDate < f.FromDate AND f.FromDate <= m.ToDate) OR
    (m.FromDate <= l.ToDate AND l.ToDate < m.ToDate) ) )
ORDER BY f.i_item_id, f.FromDate
"""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--scale-factors", nargs="+", default=list(DEFAULT_SCALE_FACTORS))
    parser.add_argument("--write-diffs", action="store_true")
    return parser.parse_args()


def _normalize_windows(df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty():
        return pl.DataFrame(
            schema={
                "i_item_id": pl.Utf8,
                "From": pl.Datetime("us", "UTC"),
                "To": pl.Datetime("us", "UTC"),
            }
        )
    return (
        df.rename({"FromDate": "From", "ToDate": "To"})
        .with_columns(
            pl.col("From").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"),
            pl.col("To").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"),
        )
        .select(["i_item_id", "From", "To"])
        .sort(["i_item_id", "From", "To"])
    )


def _official_q5_scd(csv_path: Path) -> tuple[pl.DataFrame, float]:
    con = duckdb.connect()
    con.execute(f"CREATE TABLE scd_item AS SELECT * FROM read_csv_auto('{csv_path}', HEADER=TRUE)")
    start = datetime.now(timezone.utc)
    result = con.execute(OFFICIAL_Q5_SCD_SQL).pl()
    elapsed = (datetime.now(timezone.utc) - start).total_seconds()
    return _normalize_windows(result), elapsed


def _vivace_q5_difference(csv_path: Path) -> tuple[pl.DataFrame, int]:
    raw = pl.read_csv(csv_path, try_parse_dates=True)
    intervals = (
        raw.select(
            "i_item_id",
            "i_brand_id",
            "i_current_price",
            pl.col("i_rec_start_date").alias("_FromDate"),
            pl.col("i_rec_end_date").alias("_ToDate"),
        )
        .with_columns(
            pl.col("_FromDate").cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("From"),
            pl.col("_ToDate").cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("To"),
        )
        .drop(["_FromDate", "_ToDate"])
    )
    brand = coalesce_interval_results(
        intervals.filter(pl.col("i_brand_id") == 5004001).select(["i_item_id", "From", "To"]),
        ["i_item_id"],
    ).select(["i_item_id", "From", "To"])
    price = coalesce_interval_results(
        intervals.filter(pl.col("i_current_price") > 80).select(["i_item_id", "From", "To"]),
        ["i_item_id"],
    ).select(["i_item_id", "From", "To"])
    return (
        interval_difference(brand, price, ["i_item_id"])
        .select(["i_item_id", "From", "To"])
        .sort(["i_item_id", "From", "To"]),
        intervals.height,
    )


def _write_frame(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path)


def audit_scale_factor(sf: str, data_root: Path, run_dir: Path, write_diffs: bool) -> dict[str, object]:
    csv_path = data_root / sf / "scd_item.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    official, official_elapsed_s = _official_q5_scd(csv_path)
    vivace, input_rows = _vivace_q5_difference(csv_path)
    vivace_only = vivace.join(official, on=["i_item_id", "From", "To"], how="anti")
    official_only = official.join(vivace, on=["i_item_id", "From", "To"], how="anti")
    if write_diffs:
        _write_frame(vivace_only, run_dir / f"{sf}_vivace_only.csv")
        _write_frame(official_only, run_dir / f"{sf}_official_only.csv")
    return {
        "scale_factor": sf,
        "input_rows": input_rows,
        "official_q5_scd_rows": official.height,
        "vivace_interval_difference_rows": vivace.height,
        "matching_rows": vivace.height - vivace_only.height,
        "vivace_only_rows": vivace_only.height,
        "official_only_rows": official_only.height,
        "official_duckdb_elapsed_s": official_elapsed_s,
        "vivace_only_sample": vivace_only.head(5).to_dicts(),
        "official_only_sample": official_only.head(5).to_dicts(),
    }


def main() -> None:
    args = _parse_args()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.results_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        audit_scale_factor(sf, args.data_root, run_dir, args.write_diffs)
        for sf in args.scale_factors
    ]
    (run_dir / "summary.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")
    for row in rows:
        print(
            f"{row['scale_factor']}: official={row['official_q5_scd_rows']} "
            f"vivace={row['vivace_interval_difference_rows']} "
            f"match={row['matching_rows']} "
            f"vivace_only={row['vivace_only_rows']} "
            f"official_only={row['official_only_rows']} "
            f"official_elapsed_s={row['official_duckdb_elapsed_s']:.3f}"
        )
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
