"""Row-level correctness gate for the ClickHouse always-on baseline.

For each window, computes the exact VIVACE local reference for the ten-query
suite from the local ICP corpus, runs the ClickHouse SQL for each input form
(ICP and natural SCD2 source) against a live ClickHouse endpoint, and checks
every result against the reference with the same canonical-form contract used to
validate the Athena/BigQuery baselines (verify_vivace_equivalence).

Because the VIVACE reference is input-form independent, a pass means both
ClickHouse forms equal the reference and therefore each other — the exactness the
paper claims, now demonstrated on the always-on engine.

  uv run --with clickhouse-connect python check_correctness.py \
      --host 127.0.0.1 --port 18123

Runs on a local checkout (needs the repo). Point --host/--port at the Docker sim or,
for the cloud run, at an SSH tunnel to the EC2 instance (correctness is
latency-insensitive, so a tunnel is fine).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import clickhouse_connect
import polars as pl

from serverless_sql_baselines.common.correctness import verify_vivace_equivalence
from serverless_sql_baselines.common.sql import render_query_sql
from vivace_olap.lambda_exec.engine import compute_query_results
from vivace_olap.lambda_exec.protocol import ExecutionRequest

FIG_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = FIG_DIR / "config" / "eval_contract_aws_202603.json"
DEFAULT_QOPTS = FIG_DIR / "config" / "query_options_aws_10query_eval.json"
DEFAULT_REF = FIG_DIR / "storage" / "icp_ref_normalized"

FORMS = {
    "interval": {"interval_table": "aws_icp"},
    "scd2_source": {"scd2_table": "aws_scd2"},
}


def reference_frames(dataset, start, end, queries, qopts, ref_dir):
    req = ExecutionRequest(
        start=start, end=end, dataset=dataset, queries=tuple(queries),
        mode="single", execution_backend="interval", cold_tier_form="interval",
        cold_root_override=str(ref_dir), query_options=qopts,
    )
    _, _, _, _, results, _ = compute_query_results(req, partial_mode=False)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18123)
    ap.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    ap.add_argument("--query-options-file", type=Path, default=DEFAULT_QOPTS)
    ap.add_argument("--ref-dir", type=Path, default=DEFAULT_REF)
    ap.add_argument("--database", default="spotlake")
    ap.add_argument("--forms", nargs="*", default=list(FORMS))
    ap.add_argument("--windows", nargs="*", default=None, help="window labels (default: all)")
    args = ap.parse_args()

    contract = json.loads(args.contract.read_text())
    qopts = json.loads(args.query_options_file.read_text())
    dataset = contract["dataset"]
    queries = contract["queries"]
    windows = [w for w in contract["windows"] if args.windows is None or w["label"] in args.windows]

    ch = clickhouse_connect.get_client(host=args.host, port=args.port)
    results: list[tuple[str, str, str, bool, str]] = []
    n_pass = n_fail = 0

    for window in windows:
        start, end, label = window["start"], window["end"], window["label"]
        golden = reference_frames(dataset, start, end, queries, qopts, args.ref_dir)
        for form in args.forms:
            table_kwargs = FORMS[form]
            for q in queries:
                sql = render_query_sql(
                    dialect="clickhouse", query=q, dataset=dataset, start=start, end=end,
                    cold_tier_form=form, cohort_options=qopts.get(q),
                    clickhouse_database=args.database, **table_kwargs,
                )
                try:
                    pdf = ch.query_df(sql)
                    cand = pl.from_pandas(pdf) if len(pdf) else pl.DataFrame()
                    res = verify_vivace_equivalence(candidate=cand, golden=golden[q], query=q, dataset=dataset)
                    ok, report = res.passed, res.report
                except Exception as exc:  # noqa: BLE001
                    ok, report = False, f"EXC {type(exc).__name__}: {str(exc)[:200]}"
                results.append((label, form, q, ok, report))
                n_pass += ok
                n_fail += (not ok)
                flag = "ok  " if ok else "FAIL"
                print(f"[{flag}] {label:>3} {form:20} {q:9}  {report[:120]}")

    print(f"\n=== correctness: {n_pass} pass, {n_fail} fail ===")
    if n_fail:
        print("FAILURES:")
        for label, form, q, ok, report in results:
            if not ok:
                print(f"  {label} {form} {q}: {report[:300]}")
        raise SystemExit(1)
    print("ALL PASS — ClickHouse ICP and natural SCD2 are row-level exact vs VIVACE reference.")


if __name__ == "__main__":
    main()
