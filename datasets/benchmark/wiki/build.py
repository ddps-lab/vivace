#!/usr/bin/env python3
"""Build the Wikipedia revision-size benchmark SCD2/ICP forms."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
from dateutil.relativedelta import relativedelta


REPO_ROOT = Path(__file__).resolve().parents[3]
REVISION_SIZE_ROOT = (
    REPO_ROOT
    / "datasets/EXTERNAL_TEMPORAL_DATASETS/MEDIAWIKI_HISTORY/derived/revision_size"
)
FULL_FORMS_ROOT = REVISION_SIZE_ROOT / "forms_enwiki_202208_202605_halfmonth"
FULL_SCD2_ROOT = FULL_FORMS_ROOT / "scd2"
OUT_ROOT = REVISION_SIZE_ROOT / "forms_enwiki_202603_202605_month"
SCD2_ROOT = OUT_ROOT / "scd2"
ICP_ROOT = OUT_ROOT / "interval"
LAYOUT_PATH = ICP_ROOT / "vivace_cold_layout.json"

S3_ROOT = (
    "s3://vivace-spotlake-data/experiments/external_temporal_datasets/"
    "mediawiki_history/revision_size/forms_enwiki_202603_202605_month"
)
WINDOW_START = datetime(2026, 3, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 6, 1, tzinfo=timezone.utc)
CAMPAIGN_MONTHS = ("2026-03", "2026-04", "2026-05")


@dataclass(frozen=True)
class Period:
    token: str
    start: datetime
    end: datetime


def _sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _periods() -> list[Period]:
    periods: list[Period] = []
    current = WINDOW_START
    while current < WINDOW_END:
        nxt = current + relativedelta(months=1)
        periods.append(Period(token=current.strftime("%Y-%m"), start=current, end=nxt))
        current = nxt
    return periods


def _sha256_tree(root: Path, *, pattern: str = "*.parquet") -> str | None:
    if not root.exists():
        return None
    digest = hashlib.sha256()
    files = sorted(root.rglob(pattern))
    if not files:
        return None
    for path in files:
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _connect(duckdb_temp: Path, memory_limit: str | None, threads: int | None) -> duckdb.DuckDBPyConnection:
    duckdb_temp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET temp_directory = '{_sql_path(duckdb_temp)}'")
    if memory_limit:
        con.execute(f"SET memory_limit = '{memory_limit}'")
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    return con


def _count_rows(con: duckdb.DuckDBPyConnection, root: Path) -> int:
    files = sorted(root.rglob("*.parquet"))
    if not files:
        return 0
    glob = _sql_path(root / "**/*.parquet")
    return int(con.execute(f"SELECT count(*) FROM read_parquet('{glob}')").fetchone()[0])


def _count_files(root: Path, pattern: str) -> dict[str, object]:
    files = sorted(root.glob(pattern))
    return {
        "root": str(root),
        "pattern": pattern,
        "exists": root.exists(),
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files if path.exists()),
    }


def _campaign_month_files(root: Path, *, form: str) -> dict[str, object]:
    if form == "scd2":
        files_by_month = {
            month: sorted((root / f"source_month={month}").glob("*.parquet"))
            for month in CAMPAIGN_MONTHS
        }
    elif form == "icp":
        files_by_month = {
            month: [path] if (path := root / f"{month}_INTERVAL.parquet").exists() else []
            for month in CAMPAIGN_MONTHS
        }
    else:
        raise ValueError(form)
    missing = [month for month, files in files_by_month.items() if not files]
    files = [path for paths in files_by_month.values() for path in paths]
    return {
        "root": str(root),
        "months": list(CAMPAIGN_MONTHS),
        "exists": root.exists(),
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files if path.exists()),
        "missing_months": missing,
    }


def _materialize_bounded_scd2(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    SCD2_ROOT.mkdir(parents=True, exist_ok=True)
    full_glob = _sql_path(FULL_SCD2_ROOT / "source_month=*/*.parquet")
    start = _timestamp(WINDOW_START)
    end = _timestamp(WINDOW_END)
    t0 = time.perf_counter()
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE wiki_campaign_scd2 AS
        SELECT
          page_id,
          title,
          CAST("From" AS TIMESTAMPTZ) AS "From",
          CAST("To" AS TIMESTAMPTZ) AS "To",
          size,
          is_anon,
          is_minor,
          CASE
            WHEN CAST("From" AS TIMESTAMPTZ) < TIMESTAMPTZ '{start}+00'
            THEN '{CAMPAIGN_MONTHS[0]}'
            ELSE strftime(CAST("From" AS TIMESTAMPTZ), '%Y-%m')
          END AS campaign_source_month
        FROM read_parquet('{full_glob}', hive_partitioning=true)
        WHERE CAST("From" AS TIMESTAMPTZ) < TIMESTAMPTZ '{end}+00'
          AND CAST("To" AS TIMESTAMPTZ) > TIMESTAMPTZ '{start}+00'
        """
    )
    records: list[dict[str, object]] = []
    for month in CAMPAIGN_MONTHS:
        out = SCD2_ROOT / f"source_month={month}" / "data_0.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"""
            COPY (
              SELECT page_id, title, "From", "To", size, is_anon, is_minor
              FROM wiki_campaign_scd2
              WHERE campaign_source_month = '{month}'
              ORDER BY page_id, "From"
            )
            TO '{_sql_path(out)}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000)
            """
        )
        rows = int(
            con.execute(
                "SELECT count(*) FROM wiki_campaign_scd2 WHERE campaign_source_month = ?",
                [month],
            ).fetchone()[0]
        )
        records.append({"month": month, "path": str(out), "rows": rows, "bytes": out.stat().st_size})
    return {
        "form": "scd2",
        "root": str(SCD2_ROOT),
        "files": len(records),
        "rows": sum(int(record["rows"]) for record in records),
        "bytes": sum(int(record["bytes"]) for record in records),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "months": records,
    }


def _materialize_month_icp(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    ICP_ROOT.mkdir(parents=True, exist_ok=True)
    source_glob = _sql_path(SCD2_ROOT / "source_month=*/*.parquet")
    t0 = time.perf_counter()
    records: list[dict[str, object]] = []
    for period in _periods():
        out = ICP_ROOT / f"{period.token}_INTERVAL.parquet"
        ps = _timestamp(period.start)
        pe = _timestamp(period.end)
        con.execute(
            f"""
            COPY (
              SELECT
                page_id,
                title,
                greatest(CAST("From" AS TIMESTAMPTZ), TIMESTAMPTZ '{ps}+00') AS "From",
                least(CAST("To" AS TIMESTAMPTZ), TIMESTAMPTZ '{pe}+00') AS "To",
                size,
                is_anon,
                is_minor,
                TIMESTAMPTZ '{ps}+00' AS atom_start,
                TIMESTAMPTZ '{pe}+00' AS atom_end
              FROM read_parquet('{source_glob}', hive_partitioning=true)
              WHERE CAST("From" AS TIMESTAMPTZ) < TIMESTAMPTZ '{pe}+00'
                AND CAST("To" AS TIMESTAMPTZ) > TIMESTAMPTZ '{ps}+00'
              ORDER BY page_id, "From"
            )
            TO '{_sql_path(out)}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000)
            """
        )
        rows = int(con.execute(f"SELECT count(*) FROM read_parquet('{_sql_path(out)}')").fetchone()[0])
        records.append({"month": period.token, "path": str(out), "rows": rows, "bytes": out.stat().st_size})
    return {
        "form": "interval",
        "root": str(ICP_ROOT),
        "files": len(records),
        "rows": sum(int(record["rows"]) for record in records),
        "bytes": sum(int(record["bytes"]) for record in records),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "months": records,
    }


def _write_layout() -> None:
    periods = []
    for period in _periods():
        filename = f"{period.token}_INTERVAL.parquet"
        periods.append(
            {
                "period_id": period.token,
                "start": period.start.isoformat().replace("+00:00", "Z"),
                "end": period.end.isoformat().replace("+00:00", "Z"),
                "ap_file": filename,
                "cp_files": [filename],
                "pressure": {"interval_file": filename},
            }
        )
    payload = {
        "layout_version": "2",
        "period_type": "pressure_bounded",
        "week_anchor": "monday",
        "pressure_model": {
            "source": "wikipedia_revision_size_campaign",
            "atom": "month",
            "atom_count": len(periods),
            "window_start": WINDOW_START.isoformat().replace("+00:00", "Z"),
            "window_end": WINDOW_END.isoformat().replace("+00:00", "Z"),
        },
        "periods": periods,
    }
    ICP_ROOT.mkdir(parents=True, exist_ok=True)
    LAYOUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def materialize(*, overwrite: bool, duckdb_temp: Path, memory_limit: str | None, threads: int | None) -> dict[str, object]:
    if overwrite and OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    con = _connect(duckdb_temp, memory_limit, threads)
    try:
        scd2 = _materialize_bounded_scd2(con)
        icp = _materialize_month_icp(con)
        _write_layout()
        manifest = {
            "revision_source_root": str(FULL_SCD2_ROOT),
            "out_root": str(OUT_ROOT),
            "s3_root": S3_ROOT,
            "window": {
                "start": WINDOW_START.isoformat().replace("+00:00", "Z"),
                "end": WINDOW_END.isoformat().replace("+00:00", "Z"),
            },
            "atom": "month",
            "forms": [scd2, icp],
            "content_hashes": {
                "scd2_sha256": _sha256_tree(SCD2_ROOT),
                "icp_sha256": _sha256_tree(ICP_ROOT),
            },
        }
        (OUT_ROOT / "materialization_summary.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        return manifest
    finally:
        con.close()


def inspect_existing() -> dict[str, object]:
    con = duckdb.connect()
    try:
        scd2_rows = _count_rows(con, SCD2_ROOT)
        icp_rows = _count_rows(con, ICP_ROOT)
    finally:
        con.close()
    return {
        "dataset_id": "wiki_enwiki_revision_size",
        "runtime_dataset_id": "wikipedia_revision_size_campaign_202603_202605_month",
        "window": {
            "start": WINDOW_START.isoformat().replace("+00:00", "Z"),
            "end": WINDOW_END.isoformat().replace("+00:00", "Z"),
        },
        "out_root": str(OUT_ROOT),
        "s3_root": S3_ROOT,
        "forms": {
            "scd2": _campaign_month_files(SCD2_ROOT, form="scd2") | {"rows": scd2_rows},
            "icp": _campaign_month_files(ICP_ROOT, form="icp") | {"rows": icp_rows},
            "all_local_scd2": _count_files(SCD2_ROOT, "source_month=*/*.parquet"),
            "all_local_icp": _count_files(ICP_ROOT, "*_INTERVAL.parquet"),
        },
        "content_hashes": {
            "scd2_sha256": _sha256_tree(SCD2_ROOT),
            "icp_sha256": _sha256_tree(ICP_ROOT),
        },
        "layout_manifest": {
            "path": str(LAYOUT_PATH),
            "exists": LAYOUT_PATH.exists(),
        },
        "build_notes": [
            "Campaign SCD2 is bounded to rows overlapping 2026-03-01..2026-06-01.",
            "Carry-in rows with From before 2026-03-01 are staged under source_month=2026-03.",
            "Campaign ICP uses month atoms 2026-03, 2026-04, and 2026-05.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-existing", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--memory-limit", default="64GB")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--duckdb-temp", type=Path, default=REVISION_SIZE_ROOT / "duckdb_tmp")
    args = parser.parse_args()

    if args.execute:
        payload = materialize(
            overwrite=args.overwrite,
            duckdb_temp=args.duckdb_temp,
            memory_limit=args.memory_limit,
            threads=args.threads,
        )
    else:
        payload = inspect_existing()
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.check_existing:
        forms = inspect_existing()["forms"]
        scd2_ok = not forms["scd2"]["missing_months"]
        icp_ok = not forms["icp"]["missing_months"]
        return 0 if scd2_ok and icp_ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
