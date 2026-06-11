"""MobilityDB SpotLake matrix: warm latency + correctness for the VIVACE queries
on both input forms (ICP, natural SCD2), local Docker validation.

LATENCY IS A DOCKER REHEARSAL NUMBER, NOT PAPER-COMPARABLE. Cross-engine latency
vs the native-EC2 ClickHouse must be measured on native EC2 (same substrate). The
capped Docker sim is only comparable to the ClickHouse Docker sim. Correctness is
instance-independent.

Latency metric (mirrors run_mobdb_queries.py / the ClickHouse runner):
  wall_ms = client wall of `COPY ((query)) TO '/dev/null' (FORMAT binary)` over a
  persistent localhost connection (server produces the full result, no rows cross
  to the client) -- the PostgreSQL analog of ClickHouse FORMAT Null.

  uv run --with psycopg2-binary python run_matrix.py
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import polars as pl
import psycopg2

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mobdb_spotlake_sql import build_sql, build_native_sql, build_value_native_sql, NATIVE  # noqa: E402
from serverless_sql_baselines.common.correctness import verify_vivace_equivalence  # noqa: E402
from vivace_olap.lambda_exec.engine import compute_query_results  # noqa: E402
from vivace_olap.lambda_exec.protocol import ExecutionRequest  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[1]
REF_DIR = FIG_DIR / "storage" / "icp_ref_normalized"
QOPTS = json.loads((FIG_DIR / "config" / "query_options_aws_10query_eval.json").read_text())
OUT = Path(__file__).resolve().parent / "out"

QUERIES = ["q1", "q2", "q3_i", "q3_u", "q3_d", "q4", "aq_compare", "aq_count", "aq_winner", "aq_topk"]
WINDOWS = {
    "1m": ("2026-02-01", "2026-03-01"),
    "3m": ("2025-12-01", "2026-03-01"),
    "6m": ("2025-09-01", "2026-03-01"),
    "12m": ("2025-03-01", "2026-03-01"),
}
FORMS = {"icp": "aws_icp", "scd2": "aws_scd2"}
# native: (pre-materialized temporal table, raw table for aligned cohort plain SQL)
NATIVE_FORMS = {"icp": ("aws_icp_native", "aws_icp"), "scd2": ("aws_scd2_native", "aws_scd2")}
# value-native default tables; --value-native-suffix can point at smoke tables.
VALUE_NATIVE_FORMS = {
    "icp": ("aws_icp_value_native", "aws_icp"),
    "scd2": ("aws_scd2_value_native", "aws_scd2"),
}


def fetch(cur, sql):
    cur.execute(sql)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    return pl.DataFrame(rows, schema=cols, orient="row") if rows else pl.DataFrame({c: [] for c in cols})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=55432)
    ap.add_argument("--forms", nargs="*", default=list(FORMS))
    ap.add_argument("--windows", nargs="*", default=list(WINDOWS))
    ap.add_argument("--queries", nargs="*", default=QUERIES)
    ap.add_argument("--ref-dir", type=Path, default=REF_DIR,
                    help="ICP reference parquet directory used for correctness golden")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--no-correctness", action="store_true")
    ap.add_argument("--native", action="store_true",
                    help="query pre-materialized native temporal tables (aws_*_native) for q1-q4")
    ap.add_argument("--value-native", action="store_true",
                    help="query value-temporal tables (aws_*_value_native) for q1-q4")
    ap.add_argument("--value-native-suffix", default="",
                    help="append suffix to value-native table names, e.g. _100")
    ap.add_argument("--value-native-q2-mode", choices=("contract", "value_only", "count_only"),
                    default="contract",
                    help="q2 on value-native tables: contract includes raw interval_count; "
                         "value_only times only the temporal aggregate; count_only audits provenance count")
    ap.add_argument("--out-name", default=None)
    args = ap.parse_args()
    if args.value_native and args.value_native_q2_mode != "contract" and not args.no_correctness:
        raise SystemExit("--value-native-q2-mode other than contract is a latency/audit mode; use --no-correctness")
    OUT.mkdir(parents=True, exist_ok=True)

    conn = psycopg2.connect(host=args.host, port=args.port, user="postgres",
                            dbname="postgres", password="postgres")
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("SET statement_timeout = 0;")

    rows_out = []
    for wlabel in args.windows:
        start, end = WINDOWS[wlabel]
        golden = None
        if not args.no_correctness:
            t = time.perf_counter()
            req = ExecutionRequest(start=start, end=end, dataset="aws", queries=tuple(args.queries),
                                   mode="single", execution_backend="interval", cold_tier_form="interval",
                                   cold_root_override=str(args.ref_dir), query_options=QOPTS)
            golden = compute_query_results(req, partial_mode=False)[4]
            print(f"[ref] {wlabel} golden computed in {time.perf_counter()-t:.0f}s")

        for form in args.forms:
            for q in args.queries:
                if args.native and args.value_native:
                    raise SystemExit("--native and --value-native are mutually exclusive")
                if args.value_native:
                    val, raw = VALUE_NATIVE_FORMS[form]
                    if args.value_native_suffix:
                        val = f"{val}{args.value_native_suffix}"
                    sql = build_value_native_sql(
                        q, val, raw, start, end, QOPTS,
                        q2_mode=args.value_native_q2_mode,
                    )
                elif args.native:
                    nat, raw = NATIVE_FORMS[form]
                    sql = build_native_sql(q, nat, raw, start, end, QOPTS)
                else:
                    sql = build_sql(q, FORMS[form], start, end, QOPTS)
                # correctness
                ok, report = None, ""
                if golden is not None:
                    try:
                        cand = fetch(cur, sql)
                        res = verify_vivace_equivalence(candidate=cand, golden=golden[q], query=q, dataset="aws")
                        ok, report = res.passed, res.report
                    except Exception as exc:  # noqa: BLE001
                        ok, report = False, f"EXC {type(exc).__name__}: {str(exc)[:200]}"
                # warm latency
                sink = f"COPY (({sql})) TO '/dev/null' WITH (FORMAT binary)"
                wall = []
                try:
                    for _ in range(args.warmups):
                        cur.execute(sink)
                    for _ in range(args.repeats):
                        t0 = time.perf_counter()
                        cur.execute(sink)
                        wall.append((time.perf_counter() - t0) * 1000.0)
                    wmed = statistics.median(wall)
                except Exception as exc:  # noqa: BLE001
                    wmed = float("nan")
                    report = (report + f" | LAT_EXC {type(exc).__name__}: {str(exc)[:120]}").strip()
                tag = "NATIVE" if q in NATIVE else "plain "
                flag = "  -  " if ok is None else ("ok  " if ok else "FAIL")
                print(f"[{flag}] {wlabel} {form:5} {q:9} {tag} wall={wmed:9.1f}ms  {report[:90]}")
                rows_out.append({"window": wlabel, "form": form, "query": q, "native": q in NATIVE,
                                 "q2_mode": args.value_native_q2_mode if args.value_native and q == "q2" else "",
                                 "wall_ms": round(wmed, 1), "correct": ok,
                                 "wall_reps_ms": ";".join(f"{x:.1f}" for x in wall)})

    csv_path = OUT / (args.out_name or "mobdb_spotlake_matrix.csv")
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["window", "form", "query", "native", "q2_mode", "wall_ms", "correct", "wall_reps_ms"],
        )
        w.writeheader()
        w.writerows(rows_out)
    npass = sum(1 for r in rows_out if r["correct"])
    nchecked = sum(1 for r in rows_out if r["correct"] is not None)
    print(f"\n[matrix] wrote {csv_path}  ({npass}/{nchecked} correct)")
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
