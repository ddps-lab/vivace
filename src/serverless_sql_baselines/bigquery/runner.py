"""BigQuery Omni runner for the managed serverless SQL baseline.

The query text is generated from VIVACE ``DatasetSpec`` / ``QuerySpec`` so the
managed SQL path stays aligned with the OLAP benchmark vocabulary.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from typing import Any

SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import polars as pl

from serverless_sql_baselines.common.correctness import verify_vivace_equivalence
from serverless_sql_baselines.common.metrics import RunRecord, append_record, bigquery_extract, bigquery_omni_cost_usd
from serverless_sql_baselines.common.sql import (
    SQL_COLD_TIER_FORM_ALIASES,
    SQL_COLD_TIER_FORMS,
    SUPPORTED_SQL_QUERIES,
    infer_window_periods,
    render_query_sql,
)

DEFAULT_LOCATION = 'aws-us-west-2'
DEFAULT_RUNS_OUTPUT = 'results/serverless_sql_baselines/runs.parquet'


def execute(rendered_sql: str, *, project: str, location: str):
    """Submit a BigQuery job and wait for completion."""
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise RuntimeError(
            "google-cloud-bigquery is required for BigQuery execution. "
            "Install it in the active uv environment, or use --dry-run to render SQL only."
        ) from exc

    client = bigquery.Client(project=project, location=location)
    job_config = bigquery.QueryJobConfig(use_query_cache=False)
    job = client.query(rendered_sql, job_config=job_config, location=location)
    result = job.result()
    return job, result


def result_to_polars(result: Any) -> pl.DataFrame:
    """Convert a BigQuery RowIterator into a Polars DataFrame."""
    rows = [dict(row.items()) for row in result]
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--query', required=True, choices=list(SUPPORTED_SQL_QUERIES))
    ap.add_argument('--vivace-dataset', default='aws')
    ap.add_argument('--query-spec', default=None)
    ap.add_argument('--project', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--location', default=DEFAULT_LOCATION)
    ap.add_argument('--start', required=True, help="e.g. '2025-03-01 00:00:00'")
    ap.add_argument('--end', required=True)
    ap.add_argument('--ap-boundary-month', default=None)
    ap.add_argument('--cp-months', nargs='+', default=None)
    ap.add_argument('--table-prefix', default=None)
    ap.add_argument(
        '--cold-tier-form',
        default='cdc',
        choices=list(SQL_COLD_TIER_FORMS) + sorted(SQL_COLD_TIER_FORM_ALIASES),
        help='Input form: cdc, interval/ICP, interval_duration/dICP, scd2/SCD, scd2_duration/dSCD.',
    )
    ap.add_argument('--interval-table', default=None)
    ap.add_argument('--interval-duration-table', default=None)
    ap.add_argument('--open-interval-table', default=None)
    ap.add_argument('--scd2-table', default=None)
    ap.add_argument('--scd2-duration-table', default=None)
    ap.add_argument('--output', default=None)
    ap.add_argument('--runs-output', default=DEFAULT_RUNS_OUTPUT)
    ap.add_argument('--golden', default=None)
    ap.add_argument('--sql-output', default=None)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--cohort-options-file', default=None, help='JSON file with aligned-query cohort options (aq_count/winner/topk).')
    args = ap.parse_args()

    cohort_opts = None
    if args.cohort_options_file and args.query in ('aq_count', 'aq_winner', 'aq_topk'):
        import json as _json
        full = _json.load(open(args.cohort_options_file))
        cohort_opts = full.get(args.query) or full

    periods = infer_window_periods(args.start, args.end)
    sql = render_query_sql(
        dialect='bigquery',
        query=args.query,
        dataset=args.vivace_dataset,
        query_spec=args.query_spec,
        start=args.start,
        end=args.end,
        bigquery_project=args.project,
        bigquery_dataset=args.dataset,
        table_prefix=args.table_prefix,
        ap_boundary_period=args.ap_boundary_month,
        cp_periods=args.cp_months,
        cold_tier_form=args.cold_tier_form,
        interval_table=args.interval_table,
        interval_duration_table=args.interval_duration_table,
        open_interval_table=args.open_interval_table,
        scd2_table=args.scd2_table,
        scd2_duration_table=args.scd2_duration_table,
        cohort_options=cohort_opts,
    )
    print(f'[bq.runner] Rendered SQL ({len(sql)} chars)')
    print(
        '[bq.runner] Periods: '
        f'ap={args.ap_boundary_month or periods.start_period}, '
        f'cp={list(args.cp_months or periods.cp_periods)}, '
        f'interior_ap={list(periods.interior_ap_periods)}'
    )
    if args.sql_output:
        pathlib.Path(args.sql_output).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.sql_output).write_text(sql)
    if args.dry_run:
        if not args.sql_output:
            print(sql)
        return 0
    if not args.output:
        raise ValueError('--output is required unless --dry-run is set')

    t0 = time.perf_counter()
    job, result = execute(sql, project=args.project, location=args.location)
    wall_s = time.perf_counter() - t0
    print(f'[bq.runner] Wall: {wall_s:.2f}s')

    result_df = result_to_polars(result)
    pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result_df.write_parquet(args.output)
    print(f'[bq.runner] Wrote {result_df.height} rows -> {args.output}')

    correctness_pass = False
    correctness_note = ''
    if args.golden:
        golden = pl.read_parquet(args.golden)
        verification = verify_vivace_equivalence(
            candidate=result_df,
            golden=golden,
            query=args.query,
            dataset=args.vivace_dataset,
            query_spec=args.query_spec,
        )
        correctness_pass = verification.passed
        correctness_note = verification.report
        print(f'[bq.runner] Correctness: {correctness_pass} {correctness_note}')

    raw = bigquery_extract(job)
    bytes_billed = int(raw.get('total_bytes_billed') or raw.get('total_bytes_processed') or 0)
    rec = RunRecord(
        engine='bigquery',
        query=args.query,
        dataset=args.vivace_dataset,
        representation='R3',
        window_start=args.start,
        window_end=args.end,
        wall_ms=wall_s * 1000,
        bytes_scanned=int(raw.get('total_bytes_processed', 0) or 0),
        result_rows=result_df.height,
        billed_usd=bigquery_omni_cost_usd(bytes_billed),
        correctness_pass=correctness_pass,
        correctness_note=correctness_note,
        engine_raw=raw | {'location': args.location, 'dataset': args.dataset},
    )
    append_record(rec, path=args.runs_output)
    print(f'[bq.runner] Appended metrics -> {args.runs_output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
