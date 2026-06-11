"""Metrics collection helpers for serverless SQL baselines.

Usage (from a runner):

    from common.metrics import RunRecord, append_record

    rec = RunRecord(
        engine='athena',
        query='q2',
        window_start='2024-06-01T00:00:00Z',
        window_end='2024-07-01T00:00:00Z',
        cold=True,
        ...
    )
    append_record(rec, path='results/runs.parquet')
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

import polars as pl


Engine = Literal['athena', 'bigquery', 'vivace']
Q = Literal['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4']


@dataclass
class RunRecord:
    """One query execution result.

    Engines expose different metrics, so this keeps common fields plus an
    engine-specific dict.
    """

    # --- execution environment ---
    engine: Engine
    query: Q
    dataset: str = 'aws'
    representation: Literal['R1', 'R2', 'R3'] = 'R3'
    window_start: str = ''
    window_end: str = ''

    # --- execution condition ---
    cold: bool = True
    repetition: int = 0
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # --- common metrics ---
    wall_ms: float = 0.0                    # client wall clock
    bytes_scanned: int = 0                  # raw or billable bytes
    result_rows: int = 0

    # --- cost (USD) ---
    billed_usd: float = 0.0

    # --- correctness ---
    correctness_pass: bool = False
    correctness_note: str = ''

    # --- engine-specific ---
    engine_raw: dict = field(default_factory=dict)
    # Athena: {'engine_exec_ms', 'planning_ms', 'query_exec_id', 'workgroup', ...}
    # BQ:     {'total_slot_ms', 'total_bytes_billed', 'job_id', 'cache_hit', ...}

    # --- failure handling ---
    error: str | None = None


def athena_extract(query_execution: dict) -> dict:
    """Extract stable metric fields from an Athena ``QueryExecution`` dict.

    Input: `athena.get_query_execution(...)['QueryExecution']`.
    """
    stats = query_execution.get('Statistics', {}) or {}
    status = query_execution.get('Status', {}) or {}
    result_config = query_execution.get('ResultConfiguration', {}) or {}
    return {
        'QueryExecutionId': query_execution.get('QueryExecutionId'),
        'State': status.get('State'),
        'StateChangeReason': status.get('StateChangeReason'),
        'SubmissionDateTime': _iso_or_none(status.get('SubmissionDateTime')),
        'CompletionDateTime': _iso_or_none(status.get('CompletionDateTime')),
        'DataScannedInBytes': int(stats.get('DataScannedInBytes') or 0),
        'EngineExecutionTimeInMillis': int(stats.get('EngineExecutionTimeInMillis') or 0),
        'TotalExecutionTimeInMillis': int(stats.get('TotalExecutionTimeInMillis') or 0),
        'QueryPlanningTimeInMillis': int(stats.get('QueryPlanningTimeInMillis') or 0),
        'ServicePreProcessingTimeInMillis': int(stats.get('ServicePreProcessingTimeInMillis') or 0),
        'ServiceProcessingTimeInMillis': int(stats.get('ServiceProcessingTimeInMillis') or 0),
        'ResultOutputLocation': result_config.get('OutputLocation'),
    }


def bigquery_extract(job) -> dict:
    """Extract stable metric fields from a BigQuery QueryJob object.

    Input: the `job` before `bigquery.Client().query(...).result()`.
    """
    return {
        'job_id': getattr(job, 'job_id', None),
        'state': getattr(job, 'state', None),
        'total_bytes_processed': int(getattr(job, 'total_bytes_processed', 0) or 0),
        'total_bytes_billed': int(getattr(job, 'total_bytes_billed', 0) or 0),
        'total_slot_ms': int(getattr(job, 'total_slot_ms', 0) or 0),
        'cache_hit': bool(getattr(job, 'cache_hit', False)),
        'started': _iso_or_none(getattr(job, 'started', None)),
        'ended': _iso_or_none(getattr(job, 'ended', None)),
        'created': _iso_or_none(getattr(job, 'created', None)),
        'error_result': getattr(job, 'error_result', None),
        'errors': getattr(job, 'errors', None),
    }


def athena_cost_usd(bytes_scanned: int) -> float:
    """Athena on-demand rate: $5.00 per TiB scanned, 10 MiB minimum per query."""
    billable_bytes = max(bytes_scanned, 10 * 1024 * 1024)
    return (billable_bytes / (1024 ** 4)) * 5.00


def bigquery_omni_cost_usd(bytes_scanned: int) -> float:
    """BigQuery Omni on-demand rate: $9.125 per TiB scanned."""
    return (bytes_scanned / (1024 ** 4)) * 9.125


def bigquery_ondemand_cost_usd(bytes_scanned: int) -> float:
    """BigQuery standard on-demand rate: $6.25 per TiB scanned (GCS external / native, GCP region)."""
    return (bytes_scanned / (1024 ** 4)) * 6.25


def bigquery_cost_usd(bytes_scanned: int, location: str) -> float:
    """Pick the rate by location: Omni (aws-/azure- region) $9.125/TiB, standard GCP region $6.25/TiB."""
    loc = (location or "").lower()
    if loc.startswith(("aws-", "azure-")):
        return bigquery_omni_cost_usd(bytes_scanned)
    return bigquery_ondemand_cost_usd(bytes_scanned)


def append_record(rec: RunRecord, path: str) -> None:
    """Append one run record to a parquet file.

    Parquet has no true in-place append in this local workflow, so this keeps
    the file small and simple: read existing rows if present, concatenate one
    new row, then rewrite atomically from the caller's perspective.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dataclasses.asdict(rec)
    payload['engine_raw'] = json.dumps(payload['engine_raw'], sort_keys=True, default=str)
    row = pl.DataFrame([payload])
    if output.exists():
        existing = pl.read_parquet(output)
        row = pl.concat([existing, row], how='diagonal')
    row.write_parquet(output)


def _iso_or_none(value) -> str | None:
    if value is None:
        return None
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    return str(value)
