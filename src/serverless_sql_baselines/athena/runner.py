"""Athena runner for the managed serverless SQL baseline.

The SQL text is generated from the same ``DatasetSpec`` / ``QuerySpec`` and
merge contracts used by the VIVACE OLAP runtime. Use ``--dry-run`` to
inspect the rendered SQL without submitting an Athena query.
"""

from __future__ import annotations

import argparse
import io
import os
import pathlib
import sys
import time
from urllib.parse import urlparse

SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import polars as pl

from serverless_sql_baselines.common.correctness import verify_vivace_equivalence
from serverless_sql_baselines.common.metrics import RunRecord, append_record, athena_cost_usd, athena_extract
from serverless_sql_baselines.common.sql import (
    SQL_COLD_TIER_FORM_ALIASES,
    SQL_COLD_TIER_FORMS,
    SUPPORTED_SQL_QUERIES,
    infer_window_periods,
    render_query_sql,
)

REGION = 'us-west-2'
DEFAULT_WORKGROUP = os.environ.get('ATHENA_WORKGROUP', 'vivace_baseline')
DEFAULT_OUTPUT_LOCATION = os.environ.get('ATHENA_OUTPUT_LOCATION', 's3://vivace-spotlake-data/baseline/athena-results/')
DEFAULT_RUNS_OUTPUT = 'results/serverless_sql_baselines/runs.parquet'


class AthenaQueryTerminalError(RuntimeError):
    def __init__(self, message: str, execution: dict):
        super().__init__(message)
        self.execution = execution


class AthenaQueryTimeoutError(TimeoutError):
    def __init__(self, message: str, execution: dict):
        super().__init__(message)
        self.execution = execution


def execute(
    rendered_sql: str,
    *,
    workgroup: str,
    output_location: str,
    profile: str | None = None,
    poll_interval_s: float = 2.0,
    timeout_s: float | None = None,
) -> dict:
    """Submit an Athena query and return ``get_query_execution`` payload."""
    import boto3

    session = boto3.Session(profile_name=profile, region_name=REGION)
    athena = session.client('athena')
    start_resp = athena.start_query_execution(
        QueryString=rendered_sql,
        WorkGroup=workgroup,
        ResultConfiguration={'OutputLocation': output_location},
        ResultReuseConfiguration={
            'ResultReuseByAgeConfiguration': {'Enabled': False},
        },
    )
    qid = start_resp['QueryExecutionId']
    started = time.perf_counter()
    while True:
        execution = athena.get_query_execution(QueryExecutionId=qid)['QueryExecution']
        state = execution.get('Status', {}).get('State')
        if state == 'SUCCEEDED':
            return execution
        if state in {'FAILED', 'CANCELLED'}:
            reason = execution.get('Status', {}).get('StateChangeReason', '')
            raise AthenaQueryTerminalError(f'Athena query {qid} {state}: {reason}', execution)
        if timeout_s is not None and time.perf_counter() - started > timeout_s:
            athena.stop_query_execution(QueryExecutionId=qid)
            execution = athena.get_query_execution(QueryExecutionId=qid)['QueryExecution']
            raise AthenaQueryTimeoutError(f'Athena query {qid} exceeded timeout_s={timeout_s}', execution)
        time.sleep(poll_interval_s)


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != 's3' or not parsed.netloc or not parsed.path:
        raise ValueError(f'Expected s3:// URI, got: {uri}')
    return parsed.netloc, parsed.path.lstrip('/')


def fetch_results(execution: dict, *, profile: str) -> pl.DataFrame:
    """Load the Athena CSV result object from S3 into Polars."""
    import boto3

    output_uri = execution.get('ResultConfiguration', {}).get('OutputLocation')
    if not output_uri:
        qid = execution.get('QueryExecutionId')
        raise ValueError(f'Athena execution {qid} did not include an OutputLocation')
    bucket, key = _parse_s3_uri(output_uri)
    session = boto3.Session(profile_name=profile, region_name=REGION)
    obj = session.client('s3').get_object(Bucket=bucket, Key=key)
    data = obj['Body'].read()
    if not data:
        return pl.DataFrame()
    return pl.read_csv(io.BytesIO(data), try_parse_dates=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--query', required=True, choices=list(SUPPORTED_SQL_QUERIES))
    ap.add_argument('--dataset', default='aws')
    ap.add_argument('--query-spec', default=None)
    ap.add_argument('--start', required=True)
    ap.add_argument('--end', required=True)
    ap.add_argument('--ap-boundary-month', default=None)
    ap.add_argument('--cp-months', nargs='+', default=None)
    ap.add_argument('--database', default='vivace_baseline')
    ap.add_argument('--table-prefix', default=None)
    ap.add_argument('--s3-prefix', default=None, help='S3 prefix containing flat CP/AP parquet files')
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
    ap.add_argument('--workgroup', default=DEFAULT_WORKGROUP)
    ap.add_argument('--output-location', default=DEFAULT_OUTPUT_LOCATION)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--output', default=None, help='local parquet result path')
    ap.add_argument('--runs-output', default=DEFAULT_RUNS_OUTPUT)
    ap.add_argument('--golden', default=None, help='VIVACE Lambda golden parquet (optional)')
    ap.add_argument('--sql-output', default=None, help='write rendered SQL to a local file')
    ap.add_argument('--dry-run', action='store_true', help='render SQL and exit without calling Athena')
    ap.add_argument('--timeout-s', type=float, default=None, help='Cancel Athena query after this wall-clock limit.')
    ap.add_argument(
        '--continue-on-error',
        action='store_true',
        help='Append a RunRecord with error set and exit 0 for timeout/failure cells.',
    )
    ap.add_argument('--cohort-options-file', default=None, help='JSON file with aligned-query cohort options (aq_count/winner/topk).')
    ap.add_argument('--query-options-file', default=None, help='JSON file keyed by query name with VIVACE query options.')
    args = ap.parse_args()

    query_opts = None
    if args.query_options_file:
        import json as _json
        query_opts = _json.load(open(args.query_options_file))

    cohort_opts = None
    if args.cohort_options_file:
        import json as _json
        full = _json.load(open(args.cohort_options_file))
        cohort_opts = full.get(args.query) or full

    periods = infer_window_periods(args.start, args.end)
    sql = render_query_sql(
        dialect='athena',
        query=args.query,
        dataset=args.dataset,
        query_spec=args.query_spec,
        start=args.start,
        end=args.end,
        athena_database=args.database,
        athena_s3_prefix=args.s3_prefix,
        table_prefix=args.table_prefix,
        ap_boundary_period=args.ap_boundary_month,
        cp_periods=args.cp_months,
        cohort_options=cohort_opts,
        query_options=query_opts,
        cold_tier_form=args.cold_tier_form,
        interval_table=args.interval_table,
        interval_duration_table=args.interval_duration_table,
        open_interval_table=args.open_interval_table,
        scd2_table=args.scd2_table,
        scd2_duration_table=args.scd2_duration_table,
    )
    print(f'[athena.runner] Rendered SQL ({len(sql)} chars)')
    print(
        '[athena.runner] Periods: '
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
    try:
        execution = execute(
            sql,
            workgroup=args.workgroup,
            output_location=args.output_location,
            profile=args.profile,
            timeout_s=args.timeout_s,
        )
    except (AthenaQueryTimeoutError, AthenaQueryTerminalError) as exc:
        wall_s = time.perf_counter() - t0
        raw = athena_extract(exc.execution)
        bytes_scanned = int(raw.get('DataScannedInBytes', 0))
        rec = RunRecord(
            engine='athena',
            query=args.query,
            dataset=args.dataset,
            representation='R3',
            window_start=args.start,
            window_end=args.end,
            wall_ms=wall_s * 1000,
            bytes_scanned=bytes_scanned,
            result_rows=0,
            billed_usd=athena_cost_usd(bytes_scanned),
            correctness_pass=False,
            correctness_note='',
            engine_raw=raw | {'workgroup': args.workgroup},
            error=str(exc),
        )
        append_record(rec, path=args.runs_output)
        print(f'[athena.runner] Error: {exc}')
        print(f'[athena.runner] Appended metrics -> {args.runs_output}')
        return 0 if args.continue_on_error else 1
    wall_s = time.perf_counter() - t0
    print(f'[athena.runner] Wall: {wall_s:.2f}s')

    result_df = fetch_results(execution, profile=args.profile)
    pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result_df.write_parquet(args.output)
    print(f'[athena.runner] Wrote {result_df.height} rows -> {args.output}')

    correctness_pass = False
    correctness_note = ''
    if args.golden:
        golden = pl.read_parquet(args.golden)
        verification = verify_vivace_equivalence(
            candidate=result_df,
            golden=golden,
            query=args.query,
            dataset=args.dataset,
            query_spec=args.query_spec,
        )
        correctness_pass = verification.passed
        correctness_note = verification.report
        print(f'[athena.runner] Correctness: {correctness_pass} {correctness_note}')

    raw = athena_extract(execution)
    rec = RunRecord(
        engine='athena',
        query=args.query,
        dataset=args.dataset,
        representation='R3',
        window_start=args.start,
        window_end=args.end,
        wall_ms=wall_s * 1000,
        bytes_scanned=int(raw.get('DataScannedInBytes', 0)),
        result_rows=result_df.height,
        billed_usd=athena_cost_usd(int(raw.get('DataScannedInBytes', 0))),
        correctness_pass=correctness_pass,
        correctness_note=correctness_note,
        engine_raw=raw | {'workgroup': args.workgroup},
    )
    append_record(rec, path=args.runs_output)
    print(f'[athena.runner] Appended metrics -> {args.runs_output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
