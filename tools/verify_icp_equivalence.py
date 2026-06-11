"""Verify that an ICP layout is canonically equivalent to its SCD2 source.

For each monthly chunk: clip the SCD2 source at the month boundary and compare
with the ICP file as row multisets. If the raw multisets differ, fall back to
the system's canonical form (coalesce adjacent same-payload intervals per key)
and compare again. Exact canonical equality is the same criterion the paper's
RQ1 exactness validation uses.

Usage:
  uv run python tools/verify_icp_equivalence.py \
    --scd2-glob 'data/local/s3/.../spotlake_aws/scd2/*/*.parquet' \
    --icp-dir   'data/local/s3/.../spotlake_aws/icp' \
    --start 2025-03 --end 2026-03 \
    --key-columns InstanceType Region AZ
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_icp_from_scd2 import month_range  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scd2-glob", required=True)
    parser.add_argument("--icp-dir", required=True)
    parser.add_argument("--start", help="First month, YYYY-MM (monthly layouts)")
    parser.add_argument("--end", help="End month exclusive, YYYY-MM (monthly layouts)")
    parser.add_argument(
        "--atom-files",
        action="store_true",
        help="Layout uses atom_NN_INTERVAL.parquet files carrying atom_start/atom_end columns",
    )
    parser.add_argument("--key-columns", nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not args.atom_files and not (args.start and args.end):
        parser.error("--start/--end are required for monthly layouts")

    con = duckdb.connect()
    con.execute(f"SET threads TO {args.threads}")

    columns = [
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{args.scd2_glob}')"
        ).fetchall()
    ]
    payload = [
        c for c in columns if c not in {"From", "To", "source_month", *args.key_columns}
    ]
    key = ", ".join(f'"{c}"' for c in args.key_columns)
    pay = ", ".join(f'"{c}"' for c in payload)
    all_cols = f'{key}, {pay}, "From", "To"'

    def coalesced(src: str) -> str:
        return f"""
        SELECT {key}, {pay}, min("From") AS "From", max("To") AS "To"
        FROM (
          SELECT *, sum(new_grp) OVER (PARTITION BY {key} ORDER BY "From") AS grp
          FROM (
            SELECT *, CASE WHEN lag("To") OVER (PARTITION BY {key} ORDER BY "From") = "From"
                            AND (lag(struct_pack({pay})) OVER (PARTITION BY {key} ORDER BY "From")) = struct_pack({pay})
                      THEN 0 ELSE 1 END AS new_grp
            FROM ({src})
          )
        ) GROUP BY {key}, {pay}, grp
        """

    if args.atom_files:
        chunks = []
        for icp_file in sorted(Path(args.icp_dir).glob("atom_*_INTERVAL.parquet")):
            a_start, a_end = con.execute(
                f"SELECT strftime(min(atom_start), '%Y-%m-%d %H:%M:%S%z'), "
                f"strftime(max(atom_end), '%Y-%m-%d %H:%M:%S%z') FROM read_parquet('{icp_file}')"
            ).fetchone()
            chunks.append((icp_file.stem, a_start, a_end, icp_file))
    else:
        chunks = [
            (month_id, m_start, m_end, Path(args.icp_dir) / f"{month_id}_INTERVAL.parquet")
            for month_id, m_start, m_end in month_range(args.start, args.end)
        ]

    exact_months = 0
    canonical_months = 0
    failures = 0
    for month_id, m_start, m_end, icp_file in chunks:
        if not icp_file.exists():
            print(f"SKIP {month_id}: {icp_file.name} not found")
            continue
        clip_src = f"""
          SELECT {key}, {pay},
                 greatest("From", TIMESTAMPTZ '{m_start}') AS "From",
                 least("To", TIMESTAMPTZ '{m_end}') AS "To"
          FROM read_parquet('{args.scd2_glob}')
          WHERE "From" < TIMESTAMPTZ '{m_end}' AND "To" > TIMESTAMPTZ '{m_start}'
        """
        icp_src = f"SELECT {all_cols} FROM read_parquet('{icp_file}')"
        clip_norm = f"SELECT {all_cols} FROM ({clip_src})"
        raw_diff = con.execute(
            f"""
            WITH a AS ({clip_norm}), b AS ({icp_src})
            SELECT (SELECT count(*) FROM (SELECT * FROM a EXCEPT ALL SELECT * FROM b))
                 + (SELECT count(*) FROM (SELECT * FROM b EXCEPT ALL SELECT * FROM a))
            """
        ).fetchone()[0]
        if raw_diff == 0:
            exact_months += 1
            print(f"OK        {month_id}: row-level exact")
            continue
        canon_diff = con.execute(
            f"""
            WITH a AS ({coalesced(clip_norm)}), b AS ({coalesced(icp_src)})
            SELECT (SELECT count(*) FROM (SELECT * FROM a EXCEPT ALL SELECT * FROM b))
                 + (SELECT count(*) FROM (SELECT * FROM b EXCEPT ALL SELECT * FROM a))
            """
        ).fetchone()[0]
        if canon_diff == 0:
            canonical_months += 1
            print(f"CANONICAL {month_id}: equal after adjacent same-payload coalescing")
        else:
            failures += 1
            print(f"FAIL      {month_id}: {canon_diff} canonical rows differ")

    print(
        f"\n{exact_months} exact, {canonical_months} canonical-equal, {failures} failed"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
