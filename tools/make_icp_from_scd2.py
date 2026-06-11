"""Materialize a monthly ICP layout from an SCD2 source relation.

ICP (interval-clipped partitioning) clips every `[From, To)` interval at
time-chunk boundaries so each chunk file is self-contained. This is the
generation path verified against the measured campaign layouts: 11/12 SpotLake
months reproduce the measured files row-for-row, and the final month is
canonically identical after adjacent same-payload coalescing (the system's
canonical form; the measured file carries a few uncoalesced splits from live
ingestion).

Usage:
  uv run python tools/make_icp_from_scd2.py \
    --scd2-glob 'data/local/s3/.../spotlake_aws/scd2/*/*.parquet' \
    --output-dir /tmp/spotlake_icp \
    --start 2025-03 --end 2026-03 \
    --order-columns InstanceType Region AZ
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def month_range(start: str, end: str) -> list[tuple[str, str, str]]:
    months = []
    year, month = int(start[:4]), int(start[5:7])
    end_year, end_month = int(end[:4]), int(end[5:7])
    while (year, month) < (end_year, end_month):
        nxt_year, nxt_month = (year + 1, 1) if month == 12 else (year, month + 1)
        months.append(
            (f"{year}-{month:02d}", f"{year}-{month:02d}-01", f"{nxt_year}-{nxt_month:02d}-01")
        )
        year, month = nxt_year, nxt_month
    return months


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scd2-glob", required=True, help="Parquet glob of the SCD2 source")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start", required=True, help="First month, YYYY-MM")
    parser.add_argument("--end", required=True, help="End month (exclusive), YYYY-MM")
    parser.add_argument(
        "--order-columns",
        nargs="+",
        required=True,
        help="Primary-key columns for the physical sort (From/To appended)",
    )
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET threads TO {args.threads}")

    columns = [
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{args.scd2_glob}')"
        ).fetchall()
    ]
    payload = [c for c in columns if c not in {"From", "To", "source_month"}]
    select_cols = ", ".join(
        f'"{c}"' for c in columns if c != "source_month" and c not in {"From", "To"}
    )
    order_by = ", ".join(f'"{c}"' for c in [*args.order_columns, "From", "To"])

    for month_id, m_start, m_end in month_range(args.start, args.end):
        target = out_dir / f"{month_id}_INTERVAL.parquet"
        con.execute(
            f"""
            COPY (
              SELECT {select_cols},
                     greatest("From", TIMESTAMPTZ '{m_start}') AS "From",
                     least("To", TIMESTAMPTZ '{m_end}') AS "To"
              FROM read_parquet('{args.scd2_glob}')
              WHERE "From" < TIMESTAMPTZ '{m_end}' AND "To" > TIMESTAMPTZ '{m_start}'
              ORDER BY {order_by}
            ) TO '{target}' (FORMAT PARQUET)
            """
        )
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]
        print(f"{target.name}: {rows:,} rows")

    print(f"payload columns: {payload}")


if __name__ == "__main__":
    main()
