"""Materialize MobilityDB-TPCDS scd_item into VIVACE SCD2/ICP/dICP forms."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = REPO_ROOT / "datasets/MOBILITYDB_TPCDS"
DEFAULT_OUT_ROOT = DEFAULT_DATA_ROOT / "vivace_forms"
DEFAULT_SCALE_FACTORS = ("sf1", "sf10", "sf50", "sf100")
OPEN_END_SENTINEL = date(9999, 12, 31)

VALUE_COLUMNS = [
    "i_category_id",
    "i_category",
    "i_brand_id",
    "i_brand",
    "i_class_id",
    "i_class",
    "i_current_price",
    "i_wholesale_cost",
    "i_manager_id",
    "i_product_name",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--scale-factors", nargs="+", default=list(DEFAULT_SCALE_FACTORS))
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--row-group-size", type=int, default=128_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _utc_midnight(value: date) -> datetime:
    return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)


def _to_datetime_expr(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")


def _load_scd_item(path: Path) -> tuple[pl.DataFrame, dict[str, object]]:
    raw = pl.read_csv(path, try_parse_dates=True)
    intervals = (
        raw.select(
            "i_item_id",
            *VALUE_COLUMNS,
            pl.col("i_rec_start_date").alias("_FromDate"),
            pl.col("i_rec_end_date").alias("_ToDate"),
        )
        .filter(pl.col("_FromDate").is_not_null() & pl.col("_ToDate").is_not_null())
        .filter(pl.col("_FromDate") < pl.col("_ToDate"))
        .with_columns(
            _to_datetime_expr("_FromDate").alias("From"),
            _to_datetime_expr("_ToDate").alias("To"),
            pl.col("_FromDate").dt.strftime("%Y-%m").alias("source_month"),
        )
        .drop(["_FromDate", "_ToDate"])
        .sort(["i_item_id", "From"])
    )
    finite_end = raw.filter(pl.col("i_rec_end_date") < OPEN_END_SENTINEL)["i_rec_end_date"].max()
    summary = {
        "input_rows": raw.height,
        "interval_rows": intervals.height,
        "unique_items": raw["i_item_id"].n_unique(),
        "unique_categories": raw["i_category_id"].n_unique(),
        "unique_brands": raw["i_brand_id"].n_unique(),
        "min_start": raw["i_rec_start_date"].min(),
        "max_start": raw["i_rec_start_date"].max(),
        "max_finite_end": finite_end,
        "open_end_sentinel": OPEN_END_SENTINEL,
    }
    return intervals, summary


def _write_parquet(df: pl.DataFrame, path: Path, *, compression: str, row_group_size: int) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(
        path,
        compression=compression,
        row_group_size=row_group_size,
        statistics=True,
    )
    return path.stat().st_size


def _write_scd2_partitions(
    intervals: pl.DataFrame,
    root: Path,
    *,
    compression: str,
    row_group_size: int,
) -> dict[str, object]:
    rows = 0
    bytes_written = 0
    partitions = []
    for source_month in intervals["source_month"].unique().sort().to_list():
        part = intervals.filter(pl.col("source_month") == source_month).drop("source_month")
        out = root / f"source_month={source_month}" / "part-00000.parquet"
        bytes_written += _write_parquet(part, out, compression=compression, row_group_size=row_group_size)
        rows += part.height
        partitions.append({"source_month": source_month, "rows": part.height, "file": str(out)})
    return {
        "rows": rows,
        "partitions": len(partitions),
        "bytes": bytes_written,
        "partition_files": partitions,
    }


def _write_icp_and_dicp(
    intervals: pl.DataFrame,
    root: Path,
    *,
    compression: str,
    row_group_size: int,
) -> tuple[dict[str, object], dict[str, object]]:
    icp = intervals.drop("source_month").sort(["i_item_id", "From"])
    duration = (
        icp.with_columns(
            ((pl.col("To") - pl.col("From")).dt.total_microseconds().cast(pl.Int64)).alias("duration_us")
        )
        .drop("To")
        .sort(["i_item_id", "From"])
    )

    icp_file = root / "mobilitydb_tpcds_INTERVAL.parquet"
    dicp_file = root / "mobilitydb_tpcds_INTERVAL_DURATION_US.parquet"
    icp_bytes = _write_parquet(icp, icp_file, compression=compression, row_group_size=row_group_size)
    dicp_bytes = _write_parquet(duration, dicp_file, compression=compression, row_group_size=row_group_size)
    return (
        {"rows": icp.height, "bytes": icp_bytes, "file": str(icp_file)},
        {"rows": duration.height, "bytes": dicp_bytes, "file": str(dicp_file)},
    )


def _write_layout(root: Path, *, period_start: date) -> None:
    start = _utc_midnight(period_start)
    end = _utc_midnight(OPEN_END_SENTINEL)
    payload = {
        "layout_version": "2",
        "period_type": "pressure_bounded",
        "week_anchor": "monday",
        "pressure_model": {
            "source": "mobilitydb_tpcds_scd_item_single_atom",
            "forms": ["scd2", "interval", "interval_duration"],
        },
        "periods": [
            {
                "period_id": "full",
                "start": start.isoformat().replace("+00:00", "Z"),
                "end": end.isoformat().replace("+00:00", "Z"),
                "ap_file": "_unused_AP.parquet",
                "cp_files": ["_unused_CP.parquet"],
                "pressure": {
                    "interval_file": "mobilitydb_tpcds_INTERVAL.parquet",
                    "interval_duration_file": "mobilitydb_tpcds_INTERVAL_DURATION_US.parquet",
                },
            }
        ],
    }
    (root / "vivace_cold_layout.json").write_text(json.dumps(payload, indent=2) + "\n")


def _json_default(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def materialize_scale_factor(
    *,
    sf: str,
    data_root: Path,
    out_root: Path,
    compression: str,
    row_group_size: int,
    overwrite: bool,
) -> dict[str, object]:
    source = data_root / sf / "scd_item.csv"
    if not source.exists():
        raise FileNotFoundError(source)

    root = out_root / sf
    if root.exists() and not overwrite:
        summary_path = root / "materialization_summary.json"
        if summary_path.exists():
            return json.loads(summary_path.read_text())

    root.mkdir(parents=True, exist_ok=True)
    intervals, source_summary = _load_scd_item(source)
    scd2_summary = _write_scd2_partitions(
        intervals,
        root,
        compression=compression,
        row_group_size=row_group_size,
    )
    icp_summary, dicp_summary = _write_icp_and_dicp(
        intervals,
        root,
        compression=compression,
        row_group_size=row_group_size,
    )
    _write_layout(root, period_start=source_summary["min_start"])

    summary = {
        "scale_factor": sf,
        "root": str(root.relative_to(REPO_ROOT)),
        "source": str(source.relative_to(REPO_ROOT)),
        "compression": compression,
        "row_group_size": row_group_size,
        "source_summary": source_summary,
        "forms": {
            "scd2": scd2_summary,
            "interval": icp_summary,
            "interval_duration": dicp_summary,
        },
    }
    (root / "materialization_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default) + "\n"
    )
    return summary


def main() -> None:
    args = _parse_args()
    summaries = []
    for sf in args.scale_factors:
        summary = materialize_scale_factor(
            sf=sf,
            data_root=args.data_root,
            out_root=args.out_root,
            compression=args.compression,
            row_group_size=args.row_group_size,
            overwrite=args.overwrite,
        )
        summaries.append(summary)
        sizes = summary["forms"]
        print(
            f"{sf}: scd2={sizes['scd2']['bytes'] / 1024 / 1024:.2f} MiB "
            f"icp={sizes['interval']['bytes'] / 1024 / 1024:.2f} MiB "
            f"dicp={sizes['interval_duration']['bytes'] / 1024 / 1024:.2f} MiB"
        )
    manifest = {
        "out_root": str(args.out_root.relative_to(REPO_ROOT)),
        "scale_factors": args.scale_factors,
        "summaries": summaries,
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "materialization_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default) + "\n"
    )


if __name__ == "__main__":
    main()
