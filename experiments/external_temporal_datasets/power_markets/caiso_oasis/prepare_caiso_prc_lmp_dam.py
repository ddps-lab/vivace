#!/usr/bin/env python3
"""Download CAISO DAM LMP group zips and convert them to Parquet."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ROOT = REPO_ROOT / "datasets" / "EXTERNAL_TEMPORAL_DATASETS" / "POWER_MARKETS" / "caiso_oasis"
BASE_URL = "https://oasis.caiso.com/oasisapi/SingleZip"
TRADE_DATE_RE = re.compile(r"(?P<yyyymmdd>\d{8})_\d{8}_PRC_LMP_DAM_")
CSV_COLUMN_TYPES = {
    "INTERVALSTARTTIME_GMT": pa.string(),
    "INTERVALENDTIME_GMT": pa.string(),
    "OPR_DT": pa.string(),
    "OPR_HR": pa.int64(),
    "OPR_INTERVAL": pa.int64(),
    "NODE_ID_XML": pa.string(),
    "NODE_ID": pa.string(),
    "NODE": pa.string(),
    "MARKET_RUN_ID": pa.string(),
    "LMP_TYPE": pa.string(),
    "XML_DATA_ITEM": pa.string(),
    "PNODE_RESMRID": pa.string(),
    "GRP_TYPE": pa.string(),
    "POS": pa.int64(),
    "MW": pa.float64(),
    "GROUP": pa.int64(),
}


@dataclass(frozen=True)
class DayResult:
    query_date: str
    trade_date: str
    zip_path: str
    parquet_path: str
    zip_bytes: int
    parquet_bytes: int
    rows: int
    members: list[str]


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def yyyymmdd_to_iso(value: str) -> str:
    parsed = datetime.strptime(value, "%Y%m%d").date()
    return parsed.isoformat()


def query_url(query_day: date) -> str:
    params = {
        "resultformat": "6",
        "queryname": "PRC_LMP",
        "startdatetime": f"{query_day:%Y%m%d}T00:00-0000",
        "enddatetime": f"{query_day + timedelta(days=1):%Y%m%d}T00:00-0000",
        "version": "12",
        "market_run_id": "DAM",
        "grp_type": "ALL",
    }
    return f"{BASE_URL}?{urllib.parse.urlencode(params)}"


def download_zip(
    query_day: date,
    raw_dir: Path,
    timeout_seconds: int,
    retries: int,
    retry_sleep_seconds: int,
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"query_date={query_day.isoformat()}.zip"
    if out.exists() and out.stat().st_size > 0:
        return out

    req = urllib.request.Request(
        query_url(query_day),
        headers={"User-Agent": "vivace-caiso-dam-lmp-prep/1.0"},
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                payload = resp.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt >= retries:
                raise
            retry_after = exc.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                sleep_seconds = int(retry_after)
            else:
                sleep_seconds = retry_sleep_seconds * (attempt + 1)
            print(f"{query_day.isoformat()} HTTP 429; sleeping {sleep_seconds}s before retry")
            time.sleep(sleep_seconds)
    if not payload.startswith(b"PK"):
        preview = payload[:200].decode("utf-8", errors="replace")
        raise RuntimeError(f"CAISO response for {query_day} is not a zip: {preview!r}")

    with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False) as tmp:
        tmp.write(payload)
        tmp_path = Path(tmp.name)
    tmp_path.replace(out)
    return out


def convert_zip(zip_path: Path, parquet_root: Path) -> tuple[str, Path, int, list[str]]:
    tables = []
    members: list[str] = []
    trade_dates: set[str] = set()
    with ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".csv"):
                continue
            members.append(name)
            match = TRADE_DATE_RE.search(name)
            if match:
                trade_dates.add(yyyymmdd_to_iso(match.group("yyyymmdd")))
            table = pacsv.read_csv(
                pa.py_buffer(zf.read(name)),
                convert_options=pacsv.ConvertOptions(column_types=CSV_COLUMN_TYPES),
            )
            tables.append(table)

    if not tables:
        raise RuntimeError(f"no CSV members in {zip_path}")
    if len(trade_dates) != 1:
        raise RuntimeError(f"expected one trade date in {zip_path}, got {sorted(trade_dates)}")

    trade_date = next(iter(trade_dates))
    table = pa.concat_tables(tables, promote_options="default")
    out_dir = parquet_root / f"trade_date={trade_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "part-0.parquet"
    with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".parquet", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    pq.write_table(table, tmp_path, compression="zstd", compression_level=3)
    tmp_path.replace(out)
    return trade_date, out, table.num_rows, members


def existing_day_result(
    query_day: date,
    raw_dir: Path,
    parquet_root: Path,
) -> DayResult | None:
    expected_trade_date = (query_day - timedelta(days=1)).isoformat()
    parquet_path = parquet_root / f"trade_date={expected_trade_date}" / "part-0.parquet"
    if not parquet_path.exists() or parquet_path.stat().st_size <= 0:
        return None
    try:
        rows = pq.ParquetFile(parquet_path).metadata.num_rows
    except Exception:
        return None
    zip_path = raw_dir / f"query_date={query_day.isoformat()}.zip"
    return DayResult(
        query_date=query_day.isoformat(),
        trade_date=expected_trade_date,
        zip_path=str(zip_path),
        parquet_path=str(parquet_path),
        zip_bytes=zip_path.stat().st_size if zip_path.exists() else 0,
        parquet_bytes=parquet_path.stat().st_size,
        rows=rows,
        members=[],
    )


def prepare_day(
    query_day: date,
    raw_dir: Path,
    parquet_root: Path,
    timeout_seconds: int,
    retries: int,
    retry_sleep_seconds: int,
) -> DayResult:
    existing = existing_day_result(query_day, raw_dir, parquet_root)
    if existing is not None:
        return existing
    zip_path = download_zip(query_day, raw_dir, timeout_seconds, retries, retry_sleep_seconds)
    trade_date, parquet_path, rows, members = convert_zip(zip_path, parquet_root)
    return DayResult(
        query_date=query_day.isoformat(),
        trade_date=trade_date,
        zip_path=str(zip_path),
        parquet_path=str(parquet_path),
        zip_bytes=zip_path.stat().st_size,
        parquet_bytes=parquet_path.stat().st_size,
        rows=rows,
        members=members,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--end-query-date", type=parse_date, required=True)
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--retry-sleep-seconds", type=int, default=60)
    args = parser.parse_args()

    if args.days <= 0:
        raise SystemExit("--days must be positive")
    if args.concurrency <= 0:
        raise SystemExit("--concurrency must be positive")

    raw_dir = args.root / "downloads" / "prc_lmp_dam_all"
    parquet_root = args.root / "derived" / "prc_lmp_dam_all"
    query_days = [args.end_query_date - timedelta(days=i) for i in range(args.days)]

    results: list[DayResult] = []
    if args.concurrency == 1:
        for query_day in query_days:
            result = prepare_day(
                query_day,
                raw_dir,
                parquet_root,
                args.timeout_seconds,
                args.retries,
                args.retry_sleep_seconds,
            )
            results.append(result)
            print(
                f"{query_day.isoformat()} -> trade_date={result.trade_date} "
                f"rows={result.rows} parquet={result.parquet_bytes}",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(
                    prepare_day,
                    query_day,
                    raw_dir,
                    parquet_root,
                    args.timeout_seconds,
                    args.retries,
                    args.retry_sleep_seconds,
                ): query_day
                for query_day in query_days
            }
            for future in as_completed(futures):
                query_day = futures[future]
                result = future.result()
                results.append(result)
                print(
                    f"{query_day.isoformat()} -> trade_date={result.trade_date} "
                    f"rows={result.rows} parquet={result.parquet_bytes}",
                    flush=True,
                )

    results.sort(key=lambda r: r.query_date)
    manifest = {
        "source": "CAISO OASIS PRC_LMP DAM grp_type=ALL",
        "base_url": BASE_URL,
        "end_query_date": args.end_query_date.isoformat(),
        "days": args.days,
        "rows": sum(r.rows for r in results),
        "zip_bytes": sum(r.zip_bytes for r in results),
        "parquet_bytes": sum(r.parquet_bytes for r in results),
        "results": [r.__dict__ for r in results],
    }
    manifest_path = parquet_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["days", "rows", "zip_bytes", "parquet_bytes"]}, indent=2))
    print(manifest_path)


if __name__ == "__main__":
    main()
