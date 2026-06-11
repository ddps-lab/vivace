"""Run MobilityDB-TPCDS temporal algebra queries with VIVACE primitives.

This runner targets the official ``talgebra_views.sql`` SCD semantics over
``scd_item.csv``. It intentionally uses the direct SCD interval path: the input
already carries validity intervals, so no CP/AP interval build step is needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vivace_olap.core.comparison import coalesce_interval_results  # noqa: E402
from vivace_olap.core.queries import count_timeline_from_intervals  # noqa: E402


DEFAULT_DATA_ROOT = REPO_ROOT / "datasets/MOBILITYDB_TPCDS"
DEFAULT_RESULTS_ROOT = DEFAULT_DATA_ROOT / "derived/talgebra_runs"
DEFAULT_SCALE_FACTORS = ("sf1", "sf10", "sf50", "sf100")
DEFAULT_QUERIES = ("q1", "q2", "q3", "q4", "q5", "q6")
OPEN_END_SENTINEL = date(9999, 12, 31)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run direct SCD interval MobilityDB-TPCDS temporal algebra queries "
            "with VIVACE primitives."
        )
    )
    parser.add_argument(
        "--scale-factors",
        nargs="+",
        default=list(DEFAULT_SCALE_FACTORS),
        help="Scale factor directories to run, e.g. sf1 sf10 sf50 sf100.",
    )
    parser.add_argument(
        "--queries",
        nargs="+",
        default=list(DEFAULT_QUERIES),
        choices=list(DEFAULT_QUERIES),
        help="Temporal algebra queries to run.",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--brand-id", type=int, default=5004001)
    parser.add_argument("--price-threshold", type=float, default=80.0)
    parser.add_argument("--q6-threshold", type=int, default=3)
    parser.add_argument(
        "--q6-threshold-op",
        choices=["gt", "ge"],
        default="ge",
        help=(
            "Use ge to match Q6_SCD in talgebra_views.sql. "
            "Use gt to match the MobDB expression/comment wording."
        ),
    )
    parser.add_argument(
        "--open-end-cap",
        default=OPEN_END_SENTINEL.isoformat(),
        help=(
            "Date used to cap 9999-12-31 open-ended SCD intervals. "
            "Defaults to 9999-12-31 to match the official SCD views. "
            "Use a finite date only for bounded-horizon experiments."
        ),
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--write-outputs",
        action="store_true",
        help="Write each query result as parquet under the run directory.",
    )
    return parser.parse_args()


def _date_from_iso(value: str) -> date:
    return date.fromisoformat(value)


def _json_default(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def _git_value(args: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def _environment() -> dict[str, object]:
    git_status = _git_value(["status", "--short"])
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cwd": str(REPO_ROOT),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "polars": pl.__version__,
        "git_commit": _git_value(["rev-parse", "HEAD"]),
        "git_branch": _git_value(["branch", "--show-current"]),
        "git_dirty": bool(git_status),
    }


def _load_scd_intervals(
    path: Path,
    *,
    open_end_cap: date | None,
) -> tuple[pl.DataFrame, dict[str, object]]:
    scd = pl.read_csv(path, try_parse_dates=True)
    finite_end = scd.filter(pl.col("i_rec_end_date") < OPEN_END_SENTINEL)[
        "i_rec_end_date"
    ].max()
    cap = open_end_cap or OPEN_END_SENTINEL

    intervals = (
        scd.select(
            "i_item_id",
            "i_category_id",
            "i_brand_id",
            "i_current_price",
            pl.col("i_rec_start_date").alias("From"),
            pl.when(pl.col("i_rec_end_date") >= OPEN_END_SENTINEL)
            .then(pl.lit(cap))
            .otherwise(pl.col("i_rec_end_date"))
            .alias("To"),
        )
        .filter(pl.col("From").is_not_null() & pl.col("To").is_not_null())
        .filter(pl.col("From") < pl.col("To"))
        .sort(["i_item_id", "From"])
    )

    summary = {
        "input_path": str(path.relative_to(REPO_ROOT)),
        "scd_rows": scd.height,
        "interval_rows": intervals.height,
        "unique_items": scd["i_item_id"].n_unique(),
        "unique_categories": scd["i_category_id"].n_unique(),
        "unique_brands": scd["i_brand_id"].n_unique(),
        "min_start": scd["i_rec_start_date"].min(),
        "max_start": scd["i_rec_start_date"].max(),
        "max_finite_end": finite_end,
        "open_end_cap": cap,
    }
    return intervals, summary


def _item_windows(df: pl.DataFrame) -> pl.DataFrame:
    selected = df.select(["i_item_id", "From", "To"])
    return coalesce_interval_results(selected, ["i_item_id"]).select(
        ["i_item_id", "From", "To"]
    )


def _q1(intervals: pl.DataFrame, *, brand_id: int, price_threshold: float) -> pl.DataFrame:
    del price_threshold
    return _item_windows(intervals.filter(pl.col("i_brand_id") == brand_id))


def _q2(intervals: pl.DataFrame, *, brand_id: int, price_threshold: float) -> pl.DataFrame:
    del brand_id, price_threshold
    return _item_windows(intervals)


def _q3(intervals: pl.DataFrame, *, brand_id: int, price_threshold: float) -> pl.DataFrame:
    return _item_windows(
        intervals.filter(
            (pl.col("i_brand_id") == brand_id)
            & (pl.col("i_current_price") > price_threshold)
        )
    )


def _q4(intervals: pl.DataFrame, *, brand_id: int, price_threshold: float) -> pl.DataFrame:
    return _item_windows(
        intervals.filter(
            (pl.col("i_brand_id") == brand_id)
            | (pl.col("i_current_price") > price_threshold)
        )
    )


def _q5(intervals: pl.DataFrame, *, brand_id: int, price_threshold: float) -> pl.DataFrame:
    return _item_windows(
        intervals.filter(
            (pl.col("i_brand_id") == brand_id)
            & (pl.col("i_current_price") <= price_threshold)
        )
    )


def _q6(
    intervals: pl.DataFrame,
    *,
    count_threshold: int,
    threshold_op: str,
) -> pl.DataFrame:
    item_category = coalesce_interval_results(
        intervals.select(["i_item_id", "i_category_id", "From", "To"]),
        ["i_item_id", "i_category_id"],
    )
    timeline = count_timeline_from_intervals(item_category, group_column="i_category_id")
    if threshold_op == "gt":
        filtered = timeline.filter(pl.col("count") > count_threshold)
    elif threshold_op == "ge":
        filtered = timeline.filter(pl.col("count") >= count_threshold)
    else:
        raise ValueError(f"Unsupported Q6 threshold op: {threshold_op}")
    return coalesce_interval_results(
        filtered.select(["i_category_id", "From", "To"]),
        ["i_category_id"],
    ).select(["i_category_id", "From", "To"])


QUERY_FUNCS: dict[str, Callable[..., pl.DataFrame]] = {
    "q1": _q1,
    "q2": _q2,
    "q3": _q3,
    "q4": _q4,
    "q5": _q5,
}


def _run_query_once(
    query: str,
    intervals: pl.DataFrame,
    args: argparse.Namespace,
) -> tuple[pl.DataFrame, float]:
    started = time.perf_counter()
    if query == "q6":
        result = _q6(
            intervals,
            count_threshold=args.q6_threshold,
            threshold_op=args.q6_threshold_op,
        )
    else:
        result = QUERY_FUNCS[query](
            intervals,
            brand_id=args.brand_id,
            price_threshold=args.price_threshold,
        )
    elapsed_s = time.perf_counter() - started
    return result, elapsed_s


def _result_stats(result: pl.DataFrame) -> dict[str, object]:
    stats: dict[str, object] = {
        "output_rows": result.height,
        "output_columns": result.columns,
    }
    if result.height > 0:
        stats["min_from"] = result["From"].min()
        stats["max_to"] = result["To"].max()
    return stats


def _write_summary_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "run_id",
        "scale_factor",
        "query",
        "repeat",
        "elapsed_s",
        "output_rows",
        "max_rss_kb",
        "input_rows",
        "interval_rows",
        "unique_items",
        "unique_categories",
        "unique_brands",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def _aggregate_measurements(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["scale_factor"]), str(row["query"])), []).append(row)

    aggregates: list[dict[str, object]] = []
    for (scale_factor, query), group_rows in groups.items():
        elapsed = [float(row["elapsed_s"]) for row in group_rows]
        first = group_rows[0]
        aggregates.append(
            {
                "scale_factor": scale_factor,
                "query": query,
                "repeats": len(group_rows),
                "elapsed_median_s": statistics.median(elapsed),
                "elapsed_mean_s": statistics.fmean(elapsed),
                "elapsed_min_s": min(elapsed),
                "elapsed_max_s": max(elapsed),
                "output_rows": first["output_rows"],
                "input_rows": first["input_rows"],
                "interval_rows": first["interval_rows"],
                "unique_items": first["unique_items"],
                "unique_categories": first["unique_categories"],
                "unique_brands": first["unique_brands"],
            }
        )
    return aggregates


def _write_aggregate_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "scale_factor",
        "query",
        "repeats",
        "elapsed_median_s",
        "elapsed_mean_s",
        "elapsed_min_s",
        "elapsed_max_s",
        "output_rows",
        "input_rows",
        "interval_rows",
        "unique_items",
        "unique_categories",
        "unique_brands",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def main() -> None:
    args = _parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")
    if args.warmups < 0:
        raise ValueError("--warmups must be >= 0")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.results_root / run_id
    output_dir = run_dir / "outputs"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.write_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)

    open_end_cap = _date_from_iso(args.open_end_cap) if args.open_end_cap else None
    measurements: list[dict[str, object]] = []
    scale_summaries: dict[str, dict[str, object]] = {}

    config = {
        "run_id": run_id,
        "scale_factors": args.scale_factors,
        "queries": args.queries,
        "brand_id": args.brand_id,
        "price_threshold": args.price_threshold,
        "q6_threshold": args.q6_threshold,
        "q6_threshold_op": args.q6_threshold_op,
        "open_end_cap_arg": args.open_end_cap,
        "repeats": args.repeats,
        "warmups": args.warmups,
        "write_outputs": args.write_outputs,
    }

    for sf in args.scale_factors:
        input_path = args.data_root / sf / "scd_item.csv"
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        intervals, scale_summary = _load_scd_intervals(
            input_path,
            open_end_cap=open_end_cap,
        )
        scale_summaries[sf] = scale_summary

        for query in args.queries:
            for _ in range(args.warmups):
                _run_query_once(query, intervals, args)

            final_result: pl.DataFrame | None = None
            for repeat in range(1, args.repeats + 1):
                result, elapsed_s = _run_query_once(query, intervals, args)
                final_result = result
                stats = _result_stats(result)
                row = {
                    "run_id": run_id,
                    "scale_factor": sf,
                    "query": query,
                    "repeat": repeat,
                    "elapsed_s": elapsed_s,
                    "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "input_rows": scale_summary["scd_rows"],
                    "interval_rows": scale_summary["interval_rows"],
                    "unique_items": scale_summary["unique_items"],
                    "unique_categories": scale_summary["unique_categories"],
                    "unique_brands": scale_summary["unique_brands"],
                    **stats,
                }
                measurements.append(row)
                print(
                    f"{sf} {query} repeat={repeat} "
                    f"rows={stats['output_rows']} elapsed_s={elapsed_s:.6f}"
                )

            if args.write_outputs and final_result is not None:
                final_result.write_parquet(output_dir / f"{sf}_{query}.parquet")

    aggregates = _aggregate_measurements(measurements)
    payload = {
        "environment": _environment(),
        "config": config,
        "scale_summaries": scale_summaries,
        "measurements": measurements,
        "aggregates": aggregates,
    }

    summary_json = run_dir / "summary.json"
    summary_csv = run_dir / "measurements.csv"
    aggregate_csv = run_dir / "aggregate_measurements.csv"
    summary_json.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    _write_summary_csv(measurements, summary_csv)
    _write_aggregate_csv(aggregates, aggregate_csv)
    print(f"wrote {summary_json.relative_to(REPO_ROOT)}")
    print(f"wrote {summary_csv.relative_to(REPO_ROOT)}")
    print(f"wrote {aggregate_csv.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
