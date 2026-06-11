"""Run the official Q1-Q6 _MobDB temporal-algebra views on a native MobilityDB
engine and measure each query's warm latency on the same end-to-end basis as the
other RQ3 engines, then export each result as canonical [key, From, To] rows for
the equivalence check against the VIVACE reference.

Latency metric (matches the ClickHouse always-on runner, run_matrix_remote.py):
  wall_ms  = client wall of running the FULL canonical-result query co-located
             over localhost, with the result sunk server-side via
             COPY (...) TO '/dev/null' WITH (FORMAT binary) so the engine
             produces the complete result (unnest(spans()) + projection + sort)
             but no rows cross to the client -- the PostgreSQL analog of
             ClickHouse FORMAT Null. This is the comparable warm always-on
             service latency; submit-to-complete wall for Athena/BigQuery/VIVACE.
  engine_ms = server-internal Execution Time from EXPLAIN (ANALYZE) of the same
             query (diagnostic only, NOT used for the cross-engine table -- it
             excludes planning, serialization, and round-trip).

The earlier version timed `SELECT * FROM <view>` server-internal Execution Time
only. That excluded the round-trip and the unnest/sort that produces the
comparable interval result, biasing MobilityDB favorably against the other
engines' end-to-end wall; it is replaced here.

Uses a single persistent localhost connection (psycopg2) so per-call process
spawn does not enter the wall, mirroring ClickHouse's cheap localhost HTTP.

  # native EC2 (PG on localhost):
  PGPASSWORD=postgres python3 run_mobdb_queries.py --out out/sf100_ec2 --sf sf100
  # local Docker correctness rehearsal (compose maps 127.0.0.1:55432):
  PGPASSWORD=postgres python3 run_mobdb_queries.py --out out/sf1 --sf sf1 --port 55432
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import time
from pathlib import Path

import psycopg2

# (query, key column, datespanset VT column produced by the _MobDB view)
QUERIES = [
    ("q1", "i_item_id", "i_brandb_vt"),
    ("q2", "i_item_id", "b_item_anybrand_vt"),
    ("q3", "i_item_id", "i_brandbandpricegt80_vt"),
    ("q4", "i_item_id", "i_brandborpricegt80_vt"),
    ("q5", "i_item_id", "i_brandbandnotpricegt80_vt"),
    ("q6", "i_category_id", "i_gt3items_vt"),
]
EXEC_RE = re.compile(r"Execution Time:\s*([0-9.]+)\s*ms")
CSV_FIELDS = ["sf", "query", "view", "result_rows", "wall_ms", "engine_ms",
              "wall_reps_ms", "engine_reps_ms"]


def canonical_q(key: str, vt: str, view: str, ordered: bool = True) -> str:
    """Full query that produces the comparable [key, From, To] interval result by
    exploding the coalesced datespanset (spanUnion) into its component spans."""
    q = (f"SELECT {key}, lower(s)::date AS \"From\", upper(s)::date AS \"To\" "
         f"FROM (SELECT {key}, unnest(spans({vt})) AS s FROM {view}) t")
    if ordered:
        q += f" ORDER BY {key}, \"From\""
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sf", default="sf1")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5432)
    ap.add_argument("--user", default="postgres")
    ap.add_argument("--dbname", default="postgres")
    ap.add_argument("--repeats", type=int, default=5, help="measured repeats per cell")
    ap.add_argument("--warmups", type=int, default=1, help="discarded warm-up calls per cell")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    conn = psycopg2.connect(host=args.host, port=args.port, user=args.user,
                            dbname=args.dbname, password=os.environ.get("PGPASSWORD"))
    conn.autocommit = True
    cur = conn.cursor()

    timing_rows = []
    for q, key, vt in QUERIES:
        view = f"{q}_mobdb"
        cq = canonical_q(key, vt, view)

        # 1) export canonical [key, From, To] for the equivalence check
        out_csv = args.out / f"{args.sf}_{q}.csv"
        with out_csv.open("w") as fh:
            cur.copy_expert(f"COPY ({cq}) TO STDOUT WITH CSV HEADER", fh)
        nrows = max(0, sum(1 for _ in out_csv.open()) - 1)

        # 2) warm wall: server produces the full result, sunk to /dev/null
        #    (no client row transfer) -- PostgreSQL analog of ClickHouse FORMAT Null.
        sink = f"COPY ({cq}) TO '/dev/null' WITH (FORMAT binary)"
        for _ in range(args.warmups):
            cur.execute(sink)
        wall = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            cur.execute(sink)
            wall.append((time.perf_counter() - t0) * 1000.0)

        # 3) diagnostic engine_ms via EXPLAIN ANALYZE of the same query
        eng = []
        for _ in range(args.repeats):
            cur.execute(f"EXPLAIN (ANALYZE, TIMING ON) {cq}")
            out = "\n".join(r[0] for r in cur.fetchall())
            m = EXEC_RE.search(out)
            if m:
                eng.append(float(m.group(1)))

        wmed = statistics.median(wall) if wall else float("nan")
        emed = statistics.median(eng) if eng else float("nan")
        timing_rows.append({
            "sf": args.sf, "query": q, "view": view, "result_rows": nrows,
            "wall_ms": round(wmed, 3), "engine_ms": round(emed, 3),
            "wall_reps_ms": ";".join(f"{x:.3f}" for x in wall),
            "engine_reps_ms": ";".join(f"{x:.3f}" for x in eng),
        })
        print(f"  {q} ({view}): rows={nrows:>6}  wall={wmed:8.3f} ms  engine={emed:8.3f} ms")

    tpath = args.out / f"mdb_timings_{args.sf}.csv"
    with tpath.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(timing_rows)
    print(f"[run_mobdb] wrote {len(timing_rows)} timings + {len(QUERIES)} result CSVs to {args.out}")
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
