#!/usr/bin/env python3
"""Materialize CAISO OASIS DAM LMP data into the campaign SCD2/ICP forms."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RAW_ROOT = (
    REPO_ROOT
    / "datasets"
    / "EXTERNAL_TEMPORAL_DATASETS"
    / "POWER_MARKETS"
    / "caiso_oasis"
    / "derived"
    / "prc_lmp_dam_all"
)
DEFAULT_OUT_ROOT = (
    REPO_ROOT
    / "datasets"
    / "EXTERNAL_TEMPORAL_DATASETS"
    / "POWER_MARKETS"
    / "caiso_oasis"
    / "derived"
    / "forms_prc_lmp_dam_20260302_20260604_12atom"
)
DEFAULT_DUCKDB_TEMP = (
    REPO_ROOT
    / "datasets"
    / "EXTERNAL_TEMPORAL_DATASETS"
    / "POWER_MARKETS"
    / "caiso_oasis"
    / "derived"
    / "duckdb_tmp"
)
VALUE_COLUMNS = ("LMP", "MCC", "MCE", "MCL", "MGHG")
FORMS = ("scd2", "interval", "interval_duration")


@dataclass(frozen=True)
class Period:
    token: str
    start: datetime
    end: datetime


def _parse_utc(value: str) -> datetime:
    if "T" not in value and " " not in value:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def _timestamp_literal(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _periods(start: datetime, end: datetime, count: int) -> list[Period]:
    if end <= start:
        raise ValueError("--end must be after --start")
    if count <= 0:
        raise ValueError("--atom-count must be positive")
    total_us = int((end - start).total_seconds() * 1_000_000)
    periods: list[Period] = []
    for idx in range(count):
        p_start = start + timedelta(microseconds=(total_us * idx) // count)
        p_end = start + timedelta(microseconds=(total_us * (idx + 1)) // count)
        periods.append(Period(token=f"atom_{idx:02d}", start=p_start, end=p_end))
    return periods


def _load_periods_file(path: Path) -> list[Period]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_periods = payload.get("periods") if isinstance(payload, dict) else payload
    if not isinstance(raw_periods, list):
        raise ValueError(f"{path} must contain a periods list")

    periods: list[Period] = []
    for idx, item in enumerate(raw_periods):
        if not isinstance(item, dict):
            raise ValueError(f"{path} period #{idx} must be an object")
        token = str(item.get("period_id") or item.get("token") or f"atom_{idx:02d}")
        start_value = item.get("start")
        end_value = item.get("end")
        if start_value is None or end_value is None:
            raise ValueError(f"{path} period {token} requires start and end")
        period = Period(token=token, start=_parse_utc(str(start_value)), end=_parse_utc(str(end_value)))
        if period.end <= period.start:
            raise ValueError(f"{path} period {token} end must be after start")
        if periods and period.start < periods[-1].end:
            raise ValueError(f"{path} periods must be sorted and non-overlapping")
        periods.append(period)
    if not periods:
        raise ValueError(f"{path} has no periods")
    return periods


def _connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA enable_progress_bar=false")
    con.execute(f"PRAGMA temp_directory='{_sql_path(args.duckdb_temp)}'")
    if args.memory_limit:
        con.execute(f"SET memory_limit='{args.memory_limit}'")
    if args.threads is not None:
        con.execute(f"PRAGMA threads={int(args.threads)}")
    return con


def _prepare_out_root(out_root: Path, overwrite: bool) -> None:
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"{out_root} already exists; pass --overwrite to replace it")
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)


def _create_wide_view(
    con: duckdb.DuckDBPyConnection,
    *,
    raw_root: Path,
    start: datetime,
    end: datetime,
    required_value_columns: tuple[str, ...],
) -> dict[str, object]:
    raw_glob = _sql_path(raw_root / "trade_date=*" / "part-0.parquet")
    start_ts = _timestamp_literal(start)
    end_ts = _timestamp_literal(end)
    start_trade = (start.date() - timedelta(days=1)).isoformat()
    end_trade = (end.date() + timedelta(days=1)).isoformat()
    type_list = ", ".join(f"'{column}'" for column in VALUE_COLUMNS)
    value_select = ",\n        ".join(
        f"MAX(CASE WHEN LMP_TYPE = '{column}' THEN MW END)::DOUBLE AS {column}"
        for column in VALUE_COLUMNS
    )
    non_null_filter = " AND ".join(f"{column} IS NOT NULL" for column in required_value_columns)

    con.execute(
        f"""
        CREATE TEMP VIEW caiso_lmp_wide AS
        WITH src AS (
          SELECT
            NODE,
            LMP_TYPE,
            CAST(INTERVALSTARTTIME_GMT AS TIMESTAMPTZ) AS "From",
            CAST(INTERVALENDTIME_GMT AS TIMESTAMPTZ) AS "To",
            CAST(MW AS DOUBLE) AS MW
          FROM read_parquet('{raw_glob}', hive_partitioning=true)
          WHERE trade_date >= DATE '{start_trade}'
            AND trade_date < DATE '{end_trade}'
            AND LMP_TYPE IN ({type_list})
            AND MARKET_RUN_ID = 'DAM'
            AND NODE IS NOT NULL
            AND CAST(INTERVALSTARTTIME_GMT AS TIMESTAMPTZ) < TIMESTAMPTZ '{end_ts}+00'
            AND CAST(INTERVALENDTIME_GMT AS TIMESTAMPTZ) > TIMESTAMPTZ '{start_ts}+00'
        ),
        wide AS (
          SELECT
            NODE,
            'DAM'::VARCHAR AS MARKET,
            "From",
            "To",
            {value_select}
          FROM src
          GROUP BY NODE, "From", "To"
        )
        SELECT
          NODE,
          MARKET,
          "From",
          "To",
          LMP,
          MCC,
          MCE,
          MCL,
          MGHG,
          strftime("From", '%Y-%m') AS source_month
        FROM wide
        WHERE {non_null_filter}
        """
    )
    row = con.execute(
        """
        SELECT
          COUNT(*)::BIGINT AS wide_rows,
          COUNT(DISTINCT NODE)::BIGINT AS nodes,
          COUNT(DISTINCT "From")::BIGINT AS interval_starts,
          MIN("From") AS min_from,
          MAX("To") AS max_to
        FROM caiso_lmp_wide
        """
    ).fetchone()
    return {
        "wide_rows": int(row[0]),
        "nodes": int(row[1]),
        "interval_starts": int(row[2]),
        "min_from": row[3].isoformat() if row[3] is not None else None,
        "max_to": row[4].isoformat() if row[4] is not None else None,
    }


def _copy_scd2(con: duckdb.DuckDBPyConnection, *, out_root: Path) -> dict[str, object]:
    root = out_root / "scd2"
    root.mkdir(parents=True, exist_ok=True)
    months = [
        str(row[0])
        for row in con.execute(
            "SELECT DISTINCT source_month FROM caiso_lmp_wide ORDER BY source_month"
        ).fetchall()
    ]
    files: list[dict[str, object]] = []
    t0 = time.perf_counter()
    for month in months:
        out = root / f"source_month={month}" / "data_0.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"""
            COPY (
              SELECT
                NODE,
                MARKET,
                "From",
                "To",
                LMP,
                MCC,
                MCE,
                MCL,
                MGHG
              FROM caiso_lmp_wide
              WHERE source_month = '{month}'
              ORDER BY NODE, "From"
            )
            TO '{_sql_path(out)}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000)
            """
        )
        rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{_sql_path(out)}')").fetchone()[0]
        files.append({"path": str(out), "rows": int(rows), "bytes": out.stat().st_size})
        print(f"scd2 {month}: rows={int(rows):,} bytes={out.stat().st_size / 1024 / 1024:.2f} MiB", flush=True)
    return {
        "form": "scd2",
        "root": str(root),
        "files": len(files),
        "rows": sum(int(item["rows"]) for item in files),
        "bytes": sum(int(item["bytes"]) for item in files),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "file_details": files,
    }


def _copy_atom_form(
    con: duckdb.DuckDBPyConnection,
    *,
    out_root: Path,
    scd2_source_root: Path,
    periods: list[Period],
    form: str,
) -> dict[str, object]:
    if form not in {"interval", "interval_duration"}:
        raise ValueError(form)
    root = out_root / form
    root.mkdir(parents=True, exist_ok=True)
    source_glob = _sql_path(scd2_source_root / "source_month=*" / "*.parquet")
    suffix = "_INTERVAL.parquet" if form == "interval" else "_INTERVAL_DURATION_US.parquet"
    files: list[dict[str, object]] = []
    t0 = time.perf_counter()
    for period in periods:
        out = root / f"{period.token}{suffix}"
        ps = _timestamp_literal(period.start)
        pe = _timestamp_literal(period.end)
        if form == "interval":
            select_expr = f"""
              NODE,
              MARKET,
              greatest("From", TIMESTAMPTZ '{ps}+00') AS "From",
              least("To", TIMESTAMPTZ '{pe}+00') AS "To",
              LMP,
              MCC,
              MCE,
              MCL,
              MGHG,
              TIMESTAMPTZ '{ps}+00' AS atom_start,
              TIMESTAMPTZ '{pe}+00' AS atom_end
            """
        else:
            select_expr = f"""
              NODE,
              MARKET,
              greatest("From", TIMESTAMPTZ '{ps}+00') AS "From",
              date_diff(
                'microsecond',
                greatest("From", TIMESTAMPTZ '{ps}+00'),
                least("To", TIMESTAMPTZ '{pe}+00')
              )::BIGINT AS duration_us,
              LMP,
              MCC,
              MCE,
              MCL,
              MGHG,
              TIMESTAMPTZ '{ps}+00' AS atom_start,
              TIMESTAMPTZ '{pe}+00' AS atom_end
            """
        con.execute(
            f"""
            COPY (
              SELECT {select_expr}
              FROM read_parquet('{source_glob}', hive_partitioning=true)
              WHERE "From" < TIMESTAMPTZ '{pe}+00'
                AND "To" > TIMESTAMPTZ '{ps}+00'
              ORDER BY NODE, "From"
            )
            TO '{_sql_path(out)}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000)
            """
        )
        rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{_sql_path(out)}')").fetchone()[0]
        files.append({"path": str(out), "rows": int(rows), "bytes": out.stat().st_size})
        print(
            f"{form} {period.token}: rows={int(rows):,} "
            f"bytes={out.stat().st_size / 1024 / 1024:.2f} MiB",
            flush=True,
        )
    return {
        "form": form,
        "root": str(root),
        "scd2_source_root": str(scd2_source_root),
        "files": len(files),
        "rows": sum(int(item["rows"]) for item in files),
        "bytes": sum(int(item["bytes"]) for item in files),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "file_details": files,
    }


def _write_layout(out_root: Path, periods: list[Period], forms: list[str]) -> None:
    for form in forms:
        if form not in {"interval", "interval_duration"}:
            continue
        root = out_root / form
        payload = {
            "layout_version": "2",
            "period_type": "pressure_bounded",
            "week_anchor": "monday",
            "pressure_model": {
                "source": "caiso_oasis_prc_lmp_dam",
                "atom_count": len(periods),
                "partitioning": "explicit_periods",
            },
            "periods": [],
        }
        for period in periods:
            interval_file = f"{period.token}_INTERVAL.parquet"
            duration_file = f"{period.token}_INTERVAL_DURATION_US.parquet"
            fname = interval_file if form == "interval" else duration_file
            payload["periods"].append(
                {
                    "period_id": period.token,
                    "start": period.start.isoformat().replace("+00:00", "Z"),
                    "end": period.end.isoformat().replace("+00:00", "Z"),
                    "ap_file": fname,
                    "cp_files": [fname],
                    "pressure": {
                        "interval_file": interval_file,
                        "interval_duration_file": duration_file,
                    },
                }
            )
        (root / "vivace_cold_layout.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--start", default="2026-03-02")
    parser.add_argument("--end", default="2026-06-04")
    parser.add_argument("--atom-count", type=int, default=12)
    parser.add_argument(
        "--periods-file",
        type=Path,
        default=None,
        help="JSON period layout to use instead of equal-width time periods.",
    )
    parser.add_argument(
        "--scd2-source-root",
        type=Path,
        default=None,
        help="Existing natural SCD2 root to use when materializing interval forms.",
    )
    parser.add_argument("--forms", nargs="+", choices=FORMS, default=list(FORMS))
    parser.add_argument(
        "--required-value-columns",
        nargs="+",
        choices=VALUE_COLUMNS,
        default=list(VALUE_COLUMNS),
        help="Value columns that must be present for a wide interval row to be retained.",
    )
    parser.add_argument("--duckdb-temp", type=Path, default=DEFAULT_DUCKDB_TEMP)
    parser.add_argument("--memory-limit", default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    start = _parse_utc(args.start)
    end = _parse_utc(args.end)
    periods = _load_periods_file(args.periods_file) if args.periods_file is not None else _periods(start, end, args.atom_count)
    forms = list(dict.fromkeys(args.forms))
    required_value_columns = tuple(dict.fromkeys(args.required_value_columns))
    interval_forms_requested = "interval" in forms or "interval_duration" in forms
    needs_wide = "scd2" in forms or (interval_forms_requested and args.scd2_source_root is None)

    _prepare_out_root(args.out_root, args.overwrite)
    con = _connect(args)
    run_t0 = time.perf_counter()
    wide_stats = (
        _create_wide_view(
            con,
            raw_root=args.raw_root,
            start=start,
            end=end,
            required_value_columns=required_value_columns,
        )
        if needs_wide
        else {"source": "external_scd2", "scd2_source_root": str(args.scd2_source_root)}
    )
    records: list[dict[str, object]] = []
    if "scd2" in forms or (interval_forms_requested and args.scd2_source_root is None):
        records.append(_copy_scd2(con, out_root=args.out_root))
    scd2_source_root = args.scd2_source_root or (args.out_root / "scd2")
    if "interval" in forms:
        records.append(
            _copy_atom_form(
                con,
                out_root=args.out_root,
                scd2_source_root=scd2_source_root,
                periods=periods,
                form="interval",
            )
        )
    if "interval_duration" in forms:
        records.append(
            _copy_atom_form(
                con,
                out_root=args.out_root,
                scd2_source_root=scd2_source_root,
                periods=periods,
                form="interval_duration",
            )
        )
    _write_layout(args.out_root, periods, forms)

    summary = {
        "source": "CAISO OASIS PRC_LMP DAM grp_type=ALL",
        "raw_root": str(args.raw_root),
        "out_root": str(args.out_root),
        "start": start.isoformat().replace("+00:00", "Z"),
        "end": end.isoformat().replace("+00:00", "Z"),
        "atom_count": len(periods),
        "required_value_columns": list(required_value_columns),
        "periods_file": str(args.periods_file) if args.periods_file is not None else None,
        "scd2_source_root": str(args.scd2_source_root) if args.scd2_source_root is not None else None,
        "periods": [
            {
                "period_id": period.token,
                "start": period.start.isoformat().replace("+00:00", "Z"),
                "end": period.end.isoformat().replace("+00:00", "Z"),
            }
            for period in periods
        ],
        "wide_stats": wide_stats,
        "forms": records,
        "elapsed_s": round(time.perf_counter() - run_t0, 3),
    }
    summary_path = args.out_root / "materialization_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print(summary_path)


if __name__ == "__main__":
    main()
