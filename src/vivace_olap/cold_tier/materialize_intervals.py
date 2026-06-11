"""Materialize INTERVAL cold tier files for one or more periods.

Given an existing CDC cold tier (`CP + AP`), build per-period INTERVAL parquet
files in the same directory. Naming convention:

- ``{period_token}_INTERVAL.parquet`` — atom-closed intervals (closure form)
- ``{period_token}_INTERVAL_DURATION_US.parquet`` — atom-closed intervals
  with ``duration_us`` instead of ``To`` (duration-encoded ICP)
- ``{period_token}_INTERVAL_OPEN.parquet`` — open intervals (changed PKs only)
- ``{period_token}_INTERVAL_AP.parquet`` + ``{period_token}_INTERVAL_CP.parquet``
  — partitioned form: closure rows split by ``From == atom_start``.

The build runs ``build_intervals`` for one period at a time. For ``interval``
form, every active PK is represented; the last interval per PK closes at the
period end (artifact split — resolved at query time via adjacent-interval
algebra). For ``interval_open`` form, only PKs that changed in the period are
retained; the AP file at the period start supplies carry-in for the rest. For
``interval_partitioned`` form, the same closure output is split into two files
without changing total storage: carry-in rows (``From == atom_start``) go to the
AP file, in-range rows (``From > atom_start``) go to the CP file. Both files are
self-contained (no LEAD over PK at query time).
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from vivace_olap.core.cold_layout import (
    cp_filename,
    iter_period_starts,
    load_cold_layout,
    next_period_start,
    periods_intersecting,
    token_for_period_start,
)
from vivace_olap.core.config import resolve_dataset_spec, resolve_dataset_spec_with_override
from vivace_olap.core.file_utils import get_required_file_groups
from vivace_olap.core.interval import build_intervals
from vivace_olap.core.storage import join_data_path, path_exists


def _resolve_spec(dataset_id: str, data_path: str):
    """Use override path if it differs from the default dedup path."""
    default = resolve_dataset_spec(dataset_id)
    if data_path == default.dedup_data_path:
        return default
    return resolve_dataset_spec_with_override(dataset_id, dedup_data_path=data_path)


def _materialize_one_period(
    *,
    dataset_id: str,
    period_token: str,
    period_start: datetime,
    period_end: datetime,
    data_path: str,
    form: str,
    overwrite: bool,
    compression: str,
    row_group_size: int,
    output_root: str | None = None,
) -> dict:
    if form == "interval":
        out_name = f"{period_token}_INTERVAL.parquet"
    elif form == "interval_duration":
        out_name = f"{period_token}_INTERVAL_DURATION_US.parquet"
    elif form == "interval_open":
        out_name = f"{period_token}_INTERVAL_OPEN.parquet"
    elif form == "interval_partitioned":
        return _materialize_partitioned_period(
            dataset_id=dataset_id,
            period_token=period_token,
            period_start=period_start,
            period_end=period_end,
            data_path=data_path,
            overwrite=overwrite,
            compression=compression,
            row_group_size=row_group_size,
            output_root=output_root,
        )
    else:
        raise ValueError(f"unknown form '{form}'")

    out_path = join_data_path(output_root or data_path, out_name)
    if path_exists(out_path) and not overwrite:
        return {"period": period_token, "skipped": True, "path": out_path}

    start_iso = _format_window_dt(period_start)
    end_iso = _format_window_dt(period_end)
    spec = _resolve_spec(dataset_id, data_path)
    pk_cols = list(spec.pk_columns)
    time_col = spec.time_column

    if form in {"interval", "interval_duration"}:
        t0 = time.perf_counter()
        out = build_intervals(
            dataset=spec,
            start=start_iso,
            end=end_iso,
            filter_sentinels=False,
            include_ceased=True,
        )
        build_time = time.perf_counter() - t0
        if out.height == 0:
            raise RuntimeError(f"build_intervals returned empty for {dataset_id} {period_token}")
        if form == "interval_duration":
            out = out.with_columns(
                ((pl.col("To") - pl.col("From")).dt.total_microseconds().cast(pl.Int64)).alias("duration_us")
            ).drop("To")
    else:  # interval_open — CP-only LEAD, no carry-in row, To=NULL for last
        anchor_file, carry_in_cps, in_range_cps = get_required_file_groups(
            start_iso, end_iso, data_path
        )
        # For open form: load only the CP files inside this period (no AP).
        period_cp_files = []
        for path in in_range_cps:
            period_cp_files.append(path)
        if not period_cp_files:
            # Fall back to canonical pattern in pressure-bounded layout
            from vivace_olap.core.cold_layout import load_cold_layout, periods_intersecting
            layout = load_cold_layout(data_path)
            for period in periods_intersecting(
                datetime.strptime(start_iso, "%Y-%m-%d"),
                datetime.strptime(end_iso, "%Y-%m-%d"),
                layout,
                include_end_start=False,
            ):
                for name in period.cp_files:
                    period_cp_files.append(join_data_path(data_path, name))
        if not period_cp_files:
            raise FileNotFoundError(f"No CP files for {dataset_id} {period_token}")

        t0 = time.perf_counter()
        cp_frames = [pl.scan_parquet(p) for p in period_cp_files]
        cp_lf = pl.concat(cp_frames, how="diagonal") if len(cp_frames) > 1 else cp_frames[0]
        end_dt_utc = period_end.replace(tzinfo=timezone.utc)
        cp_lf = cp_lf.filter(
            (pl.col(time_col) > pl.lit(period_start.replace(tzinfo=timezone.utc)))
            & (pl.col(time_col) <= pl.lit(end_dt_utc))
        )
        sort_cols = [*pk_cols, time_col]
        cp_lf = cp_lf.sort(sort_cols).with_columns(
            pl.col(time_col).alias("From"),
            pl.col(time_col).shift(-1).over(pk_cols).alias("To"),
        )
        # Drop redundant Time column (its value equals From)
        out = cp_lf.drop(time_col).collect(engine="streaming")
        build_time = time.perf_counter() - t0
        if out.height == 0:
            raise RuntimeError(f"open-interval build empty for {dataset_id} {period_token}")

    out = out.sort([*pk_cols, "From"])

    t0 = time.perf_counter()
    out.write_parquet(
        out_path,
        compression=compression,
        row_group_size=row_group_size,
        statistics=True,
    )
    write_time = time.perf_counter() - t0

    size_bytes = Path(out_path).stat().st_size if Path(out_path).exists() else None
    return {
        "period": period_token,
        "form": form,
        "path": out_path,
        "rows": out.height,
        "build_s": round(build_time, 3),
        "write_s": round(write_time, 3),
        "size_mb": round(size_bytes / (1024 * 1024), 2) if size_bytes else None,
    }


def _materialize_partitioned_period(
    *,
    dataset_id: str,
    period_token: str,
    period_start: datetime,
    period_end: datetime,
    data_path: str,
    overwrite: bool,
    compression: str,
    row_group_size: int,
    output_root: str | None = None,
) -> dict:
    """Build closure intervals then split by ``From == atom_start`` into two files."""
    ap_path = join_data_path(output_root or data_path, f"{period_token}_INTERVAL_AP.parquet")
    cp_path = join_data_path(output_root or data_path, f"{period_token}_INTERVAL_CP.parquet")
    if path_exists(ap_path) and path_exists(cp_path) and not overwrite:
        return {"period": period_token, "skipped": True, "ap_path": ap_path, "cp_path": cp_path}

    start_iso = _format_window_dt(period_start)
    end_iso = _format_window_dt(period_end)
    spec = _resolve_spec(dataset_id, data_path)
    pk_cols = list(spec.pk_columns)
    period_start_utc = period_start.replace(tzinfo=timezone.utc)

    t0 = time.perf_counter()
    out = build_intervals(
        dataset=spec,
        start=start_iso,
        end=end_iso,
        filter_sentinels=False,
        include_ceased=True,
    )
    build_time = time.perf_counter() - t0
    if out.height == 0:
        raise RuntimeError(f"build_intervals returned empty for {dataset_id} {period_token}")

    ap_part = out.filter(pl.col("From") == pl.lit(period_start_utc)).sort([*pk_cols, "From"])
    cp_part = out.filter(pl.col("From") != pl.lit(period_start_utc)).sort([*pk_cols, "From"])
    if ap_part.height + cp_part.height != out.height:
        raise RuntimeError(
            f"partition row count mismatch for {dataset_id} {period_token}: "
            f"ap={ap_part.height} + cp={cp_part.height} != closure={out.height}"
        )

    t0 = time.perf_counter()
    ap_part.write_parquet(ap_path, compression=compression, row_group_size=row_group_size, statistics=True)
    cp_part.write_parquet(cp_path, compression=compression, row_group_size=row_group_size, statistics=True)
    write_time = time.perf_counter() - t0

    ap_bytes = Path(ap_path).stat().st_size if Path(ap_path).exists() else 0
    cp_bytes = Path(cp_path).stat().st_size if Path(cp_path).exists() else 0
    return {
        "period": period_token,
        "form": "interval_partitioned",
        "ap_path": ap_path,
        "cp_path": cp_path,
        "ap_rows": ap_part.height,
        "cp_rows": cp_part.height,
        "rows": ap_part.height + cp_part.height,
        "build_s": round(build_time, 3),
        "write_s": round(write_time, 3),
        "ap_size_mb": round(ap_bytes / (1024 * 1024), 2),
        "cp_size_mb": round(cp_bytes / (1024 * 1024), 2),
        "size_mb": round((ap_bytes + cp_bytes) / (1024 * 1024), 2),
    }


def materialize_periods(
    *,
    dataset_id: str,
    form: str,
    periods: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    overwrite: bool = False,
    compression: str = "zstd",
    row_group_size: int = 200_000,
    cold_root_override: str | None = None,
    output_root: str | None = None,
    explicit_periods: list[tuple[str, datetime, datetime]] | None = None,
) -> list[dict]:
    spec = resolve_dataset_spec_with_override(dataset_id, dedup_data_path=cold_root_override) if cold_root_override else resolve_dataset_spec(dataset_id)
    data_path = spec.dedup_data_path

    if explicit_periods is not None:
        # Caller supplies the atom boundaries directly (e.g. a time-atom
        # granularity sweep). Source CP/AP is still read from ``data_path``;
        # only the period grid and write target (``output_root``) change.
        period_iter = [(token, _as_utc_dt(ps), _as_utc_dt(pe)) for token, ps, pe in explicit_periods]
    else:
        layout = load_cold_layout(data_path)
        if periods is not None:
            period_iter = []
            if layout.is_explicit:
                tokens = set(periods)
                for period in layout.periods:
                    if period.period_id in tokens:
                        period_iter.append((period.period_id, period.start, period.end))
            else:
                from vivace_olap.core.cold_layout import parse_period_token
                for tok in periods:
                    period_dt = parse_period_token(tok, layout)
                    period_end = next_period_start(period_dt, layout)
                    period_iter.append((tok, period_dt, period_end))
        else:
            if start is None or end is None:
                raise ValueError("Either --periods or --start + --end must be supplied")
            start_dt = _parse_window_dt(start)
            end_dt = _parse_window_dt(end)
            period_iter = []
            if layout.is_explicit:
                for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=False):
                    period_iter.append((period.period_id, period.start, period.end))
            else:
                for ps in iter_period_starts(start_dt, end_dt, layout):
                    if ps >= end_dt:
                        break
                    pe = next_period_start(ps, layout)
                    period_iter.append((token_for_period_start(ps, layout), ps, pe))

    results = []
    for token, ps, pe in period_iter:
        print(f"[materialize] {dataset_id} {token} form={form} ({_format_window_dt(ps)} → {_format_window_dt(pe)})")
        rec = _materialize_one_period(
            dataset_id=dataset_id,
            period_token=token,
            period_start=ps,
            period_end=pe,
            data_path=data_path,
            form=form,
            overwrite=overwrite,
            compression=compression,
            row_group_size=row_group_size,
            output_root=output_root,
        )
        if rec.get("skipped"):
            print(f"  → skipped (exists): {rec.get('path') or (rec.get('ap_path'), rec.get('cp_path'))}")
        else:
            if "ap_rows" in rec and "cp_rows" in rec:
                print(
                    f"  → AP {rec['ap_rows']:,} rows ({rec['ap_size_mb']} MB) + "
                    f"CP {rec['cp_rows']:,} rows ({rec['cp_size_mb']} MB), "
                    f"total {rec['size_mb']} MB, build {rec['build_s']}s, write {rec['write_s']}s"
                )
            else:
                print(f"  → {rec['rows']:,} rows, {rec['size_mb']} MB, build {rec['build_s']}s, write {rec['write_s']}s")
        results.append(rec)
    return results


def _format_window_dt(value: datetime) -> str:
    value = value.astimezone(timezone.utc)
    if value.hour == 0 and value.minute == 0 and value.second == 0 and value.microsecond == 0:
        return value.strftime("%Y-%m-%d")
    return value.isoformat().replace("+00:00", "Z")


def _as_utc_dt(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _parse_window_dt(value: str) -> datetime:
    if "T" not in value:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def main() -> int:
    p = argparse.ArgumentParser(description="Materialize INTERVAL cold tier files.")
    p.add_argument("--dataset", required=True, help="Dataset id (e.g. aws)")
    p.add_argument(
        "--form",
        choices=["interval", "interval_duration", "interval_open", "interval_partitioned"],
        required=True,
    )
    p.add_argument("--periods", nargs="*", default=None, help="Explicit period tokens (e.g. 2025-09)")
    p.add_argument("--start", default=None, help="Range start YYYY-MM-DD")
    p.add_argument("--end", default=None, help="Range end YYYY-MM-DD")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--compression", default="zstd")
    p.add_argument("--row-group-size", type=int, default=200_000)
    p.add_argument("--cold-root", default=None, help="Override dedup_data_path (e.g. pressure-bounded layout root)")
    args = p.parse_args()

    materialize_periods(
        dataset_id=args.dataset,
        form=args.form,
        periods=args.periods,
        start=args.start,
        end=args.end,
        overwrite=args.overwrite,
        compression=args.compression,
        row_group_size=args.row_group_size,
        cold_root_override=args.cold_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
