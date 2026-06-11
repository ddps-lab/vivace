from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep
from typing import Any
from urllib.parse import urlparse

import boto3
import polars as pl
from botocore.config import Config as BotoConfig

from vivace_olap.cli.run_olap_lambda_exec_matrix import (
    MatrixCase,
    _artifact_paths,
    _case_queries_label,
    _expand_cases_for_query_execution_mode,
    _expand_logical_plan_materialization_axis,
    _parse_logical_plan,
    _parse_case,
    _parse_queries,
    _parse_query_options,
    _reference_cold_root,
    _reference_oracle_environment,
    _sample_case,
    _lambda_cost_summary as _sync_lambda_cost_summary,
    effective_reference_cold_root,
)
from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.lambda_exec.custom_logical_plan import compare_custom_logical_plan_final_results
from vivace_olap.lambda_exec.dag_async import DynamoDbAsyncJobStore, S3JsonManifestStore
from vivace_olap.lambda_exec.engine import compute_query_results
from vivace_olap.lambda_exec.io import read_final_dataframe
from vivace_olap.lambda_exec.planner import build_runtime_plan
from vivace_olap.lambda_exec.protocol import OlapQueryRequest
from vivace_olap.paths import SERVERLESS_OLAP_ACTIVE_RUNTIME_ROOT
from vivace_olap.serverless_lab.contracts import compare_result_sets
from vivace_olap.serverless_lab.remote_lambda import decode_log_tail, invoke_lambda_request, parse_lambda_report
from vivace_olap.serverless_lab.service_costs import (
    LAMBDA_ARM_GB_SECOND_USD,
    LAMBDA_REQUEST_USD,
    ServiceCostLedger,
    dynamodb_request_cost_usd,
    lambda_compute_cost_usd,
    lambda_request_cost_usd,
    s3_request_cost_usd,
    sqs_request_cost_usd,
)


DEFAULT_QUERIES = ("q1", "q2", "q3_i", "q3_u", "q3_d", "q4", "aq_compare", "aq_count", "aq_winner", "aq_topk")
DEFAULT_ARTIFACT_ROOT = str(SERVERLESS_OLAP_ACTIVE_RUNTIME_ROOT / "async_dag_matrix")
QUERY_ID_LIMIT = 120
ORACLE_CACHE_VERSION = 1


def _lambda_client(*, region: str, read_timeout: int) -> Any:
    return boto3.client(
        "lambda",
        region_name=region,
        config=BotoConfig(read_timeout=read_timeout, connect_timeout=30, retries={"max_attempts": 0}),
    )


def _invoke_event(client: Any, *, function_name: str, event: dict[str, Any]) -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    t0 = perf_counter()
    raw = client.invoke(
        FunctionName=function_name,
        InvocationType="RequestResponse",
        LogType="Tail",
        Payload=json.dumps(event, default=str).encode("utf-8"),
    )
    wall_s = perf_counter() - t0
    finished = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    payload_bytes = raw["Payload"].read()
    payload = json.loads(payload_bytes.decode("utf-8")) if payload_bytes else {}
    log_tail = decode_log_tail(raw.get("LogResult"))
    return {
        "status_code": int(raw.get("StatusCode", 0)),
        "function_error": raw.get("FunctionError"),
        "executed_version": raw.get("ExecutedVersion"),
        "payload": payload,
        "report": parse_lambda_report(log_tail),
        "wall_time_s": wall_s,
        "started_at_utc": started,
        "finished_at_utc": finished,
    }


def _parse_utc_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _duration_seconds(start: str | None, end: str | None) -> float | None:
    start_dt = _parse_utc_timestamp(start)
    end_dt = _parse_utc_timestamp(end)
    if start_dt is None or end_dt is None:
        return None
    return (end_dt - start_dt).total_seconds()


def _bounded_query_id(raw: str, *, limit: int = QUERY_ID_LIMIT) -> str:
    if len(raw) <= limit:
        return raw
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    prefix_len = max(1, limit - len(digest) - 1)
    return f"{raw[:prefix_len]}-{digest}"


def _request_for_case(case: MatrixCase, *, bucket: str, exchange_prefix: str, stamp: str, repeat: int) -> OlapQueryRequest:
    query_id = _bounded_query_id(f"async-dag-matrix-{stamp}-r{repeat:02d}-{case.case_id}")
    return OlapQueryRequest(
        query_id=query_id,
        dataset=case.dataset,
        start=case.start,
        end=case.end,
        queries=case.queries,
        logical_plan=case.logical_plan,
        mode="coordinator",
        return_mode="handle",
        exchange_bucket=bucket,
        exchange_prefix=exchange_prefix,
        chunking_strategy=case.chunking_strategy,
        max_workers=case.max_workers,
        memory_budget_mb=case.memory_mb,
        cold_root_override=case.cold_root_override,
        query_options=case.query_options or {},
        cold_tier_form=case.cold_tier_form,
    )


def _query_options_for_logical_plan(
    query_options: dict[str, Any] | None,
    logical_plan: dict[str, Any] | None,
) -> dict[str, Any]:
    options = dict(query_options or {})
    if logical_plan is not None:
        options.setdefault("custom_logical_plan_global_barriers_supported", True)
    return options


def _read_json_uri(uri: str) -> dict[str, Any]:
    parsed = urlparse(uri)
    if parsed.scheme == "s3":
        return S3JsonManifestStore(parsed.netloc).read_json(uri)
    return json.loads(Path(uri).read_text())


def _task_duration_s(metrics: dict[str, Any]) -> float | None:
    for key in ("async_task_wall_s", "end_to_end_s"):
        value = metrics.get(key)
        if value is not None:
            return float(value)
    merge_metrics = metrics.get("merge_metrics")
    if isinstance(merge_metrics, dict) and merge_metrics.get("end_to_end_seconds") is not None:
        return float(merge_metrics["end_to_end_seconds"])
    return None


def _cost_component(report: dict[str, Any]) -> dict[str, Any] | None:
    if not report or report.get("billed_duration_ms") is None or report.get("memory_size_mb") is None:
        return None
    billed_ms = int(report["billed_duration_ms"])
    memory_mb = int(report["memory_size_mb"])
    gb_s = billed_ms / 1000.0 * memory_mb / 1024.0
    return {
        "billed_duration_ms": billed_ms,
        "memory_size_mb": memory_mb,
        "gb_s": gb_s,
        "compute_usd": gb_s * LAMBDA_ARM_GB_SECOND_USD,
    }


def _should_route_sync_for_low_pressure(request: OlapQueryRequest) -> tuple[bool, dict[str, Any]]:
    plan = request.runtime_plan or build_runtime_plan(request)
    worker_count = len(plan.worker_tasks)
    merge_count = len(plan.merge_tasks)
    route_sync = worker_count == 1 and merge_count == 0
    return route_sync, {
        "policy": "single_worker_no_merge_sync_fallback",
        "route": "sync" if route_sync else "async_dag",
        "worker_count": worker_count,
        "merge_count": merge_count,
        "reason": "single_worker_no_merge" if route_sync else "multi_task_or_merge_required",
        "runtime_plan": plan.to_dict(),
    }


def _estimated_cost(
    *,
    coordinator_reports: list[dict[str, Any]],
    task_metrics: list[dict[str, Any]],
    task_memory_mb: int,
    request_count: int,
    poll_count: int = 0,
    stages: list[dict[str, Any]] | None = None,
    task_commits: list[dict[str, Any]] | None = None,
    task_attempts: list[dict[str, Any]] | None = None,
    final_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    components = [component for report in coordinator_reports if (component := _cost_component(report)) is not None]
    coordinator_gb_s = sum(float(component["gb_s"]) for component in components)
    task_billed_ms = 0
    for metrics in task_metrics:
        duration_s = _task_duration_s(metrics)
        if duration_s is None:
            continue
        task_billed_ms += max(1, math.ceil(duration_s * 1000.0))
    task_gb_s = task_billed_ms / 1000.0 * task_memory_mb / 1024.0
    lambda_total_gb_s = coordinator_gb_s + task_gb_s
    service_cost = _async_dag_service_cost_ledger(
        lambda_total_gb_s=lambda_total_gb_s,
        lambda_request_count=request_count,
        poll_count=poll_count,
        stages=stages or [],
        task_commits=task_commits or [],
        task_attempts=task_attempts or [],
        final_results=final_results or {},
    )
    return {
        "lambda_cost_source": "coordinator_report_tail_plus_task_metric_estimate",
        "lambda_request_count_estimate": request_count,
        "coordinator_gb_s": coordinator_gb_s,
        "task_billed_duration_ms_estimate": task_billed_ms,
        "task_gb_s_estimate": task_gb_s,
        "lambda_total_gb_s_estimate": lambda_total_gb_s,
        **service_cost,
    }


def _json_size_bytes(value: Any) -> int:
    return len(json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8"))


def _task_output_refs(task_commits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for commit in task_commits:
        if not isinstance(commit, dict):
            continue
        outputs = commit.get("outputs")
        if not isinstance(outputs, dict):
            continue
        refs.extend(ref for ref in outputs.values() if isinstance(ref, dict))
    return refs


def _metric_seconds(value: Any) -> float:
    if isinstance(value, dict):
        for key in ("time_s", "time", "seconds", "end_to_end_seconds", "end_to_end_s"):
            raw = value.get(key)
            if raw is not None:
                try:
                    return float(raw)
                except (TypeError, ValueError):
                    return 0.0
        return 0.0
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _sum_nested_seconds(value: Any) -> float:
    if not isinstance(value, dict):
        return 0.0
    return sum(_metric_seconds(item) for item in value.values() if isinstance(item, dict))


def _worker_input_read_build_s(metrics: dict[str, Any]) -> float:
    timing = metrics.get("timing_breakdown")
    if isinstance(timing, dict) and timing.get("input_read_build_s") is not None:
        return _metric_seconds(timing.get("input_read_build_s"))
    load_inputs = metrics.get("load_replay_inputs")
    if isinstance(load_inputs, dict):
        return _metric_seconds(load_inputs)
    return (
        _metric_seconds(metrics.get("carry_in"))
        + _metric_seconds(metrics.get("in_range"))
        + _metric_seconds(metrics.get("build_intervals"))
        + _metric_seconds(metrics.get("build_carrier_plan"))
    )


def _worker_query_compute_s(metrics: dict[str, Any]) -> float:
    timing = metrics.get("timing_breakdown")
    if isinstance(timing, dict) and timing.get("query_operator_total_s") is not None:
        return _metric_seconds(timing.get("query_operator_total_s"))
    return _sum_nested_seconds(metrics.get("queries"))


def _worker_exchange_write_s(metrics: dict[str, Any]) -> float:
    timing = metrics.get("timing_breakdown")
    if isinstance(timing, dict) and timing.get("transport_total_s") is not None:
        return _metric_seconds(timing.get("transport_total_s"))
    return _sum_nested_seconds(metrics.get("write_outputs"))


def _merge_metric_sums(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    merge_metrics = metrics.get("merge_metrics")
    if not isinstance(merge_metrics, dict):
        return 0.0, 0.0, 0.0, 0.0
    read_s = _sum_nested_seconds(merge_metrics.get("load"))
    compute_s = _sum_nested_seconds(merge_metrics.get("queries"))
    write_s = _sum_nested_seconds(merge_metrics.get("write"))
    total_s = _metric_seconds(merge_metrics.get("end_to_end_seconds"))
    unattributed_s = max(total_s - read_s - compute_s - write_s, 0.0)
    return read_s, compute_s, write_s, unattributed_s


def _vivace_worker_local_breakdown(task_commits: list[dict[str, Any]]) -> dict[str, float]:
    worker_input_s = 0.0
    worker_compute_s = 0.0
    worker_write_s = 0.0
    worker_unattributed_s = 0.0
    merge_read_s = 0.0
    merge_compute_s = 0.0
    merge_write_s = 0.0
    merge_unattributed_s = 0.0

    for commit in task_commits:
        if not isinstance(commit, dict):
            continue
        metrics = commit.get("metrics")
        if not isinstance(metrics, dict):
            continue
        stage_id = str(commit.get("stage_id") or "")
        if stage_id == "stage-000-worker":
            input_s = _worker_input_read_build_s(metrics)
            compute_s = _worker_query_compute_s(metrics)
            write_s = _worker_exchange_write_s(metrics)
            total_s = _metric_seconds(metrics.get("end_to_end_s"))
            worker_input_s += input_s
            worker_compute_s += compute_s
            worker_write_s += write_s
            worker_unattributed_s += max(total_s - input_s - compute_s - write_s, 0.0)
            continue
        read_s, compute_s, write_s, unattributed_s = _merge_metric_sums(metrics)
        merge_read_s += read_s
        merge_compute_s += compute_s
        merge_write_s += write_s
        merge_unattributed_s += unattributed_s

    return {
        "vivace_worker_input_read_build_s_sum": worker_input_s,
        "vivace_worker_query_compute_s_sum": worker_compute_s,
        "vivace_worker_exchange_write_s_sum": worker_write_s,
        "vivace_worker_partial_write_s_sum": worker_write_s,
        "vivace_worker_partial_carrier_write_s_sum": worker_write_s,
        "vivace_worker_unattributed_s_sum": worker_unattributed_s,
        "vivace_merge_exchange_read_s_sum": merge_read_s,
        "vivace_merge_input_read_s_sum": merge_read_s,
        "vivace_merge_partial_carrier_read_s_sum": merge_read_s,
        "vivace_merge_compute_s_sum": merge_compute_s,
        "vivace_merge_final_write_s_sum": merge_write_s,
        "vivace_merge_unattributed_s_sum": merge_unattributed_s,
        "vivace_input_read_build_s_sum": worker_input_s,
        "vivace_local_compute_s_sum": worker_compute_s,
        "vivace_exchange_write_s_sum": worker_write_s,
        "vivace_exchange_read_s_sum": merge_read_s,
        "vivace_partial_write_s_sum": worker_write_s,
        "vivace_partial_read_s_sum": merge_read_s,
        "vivace_partial_carrier_write_s_sum": worker_write_s,
        "vivace_partial_carrier_read_s_sum": merge_read_s,
        "vivace_reduce_compute_s_sum": merge_compute_s,
        "vivace_final_write_s_sum": merge_write_s,
        "vivace_unattributed_s_sum": worker_unattributed_s + merge_unattributed_s,
    }


def _ddb_commit_transaction_wru_floor(commit: dict[str, Any]) -> int:
    commit_item_kib = max(1, math.ceil(_json_size_bytes(commit) / 1024.0))
    return 2 * (commit_item_kib + 1 + 1)


def _async_dag_service_cost_ledger(
    *,
    lambda_total_gb_s: float,
    lambda_request_count: int,
    poll_count: int,
    stages: list[dict[str, Any]],
    task_commits: list[dict[str, Any]],
    task_attempts: list[dict[str, Any]],
    final_results: dict[str, Any],
) -> dict[str, Any]:
    task_count = len(task_commits)
    stage_count = len(stages)
    output_refs = _task_output_refs(task_commits)
    output_ref_count = len(output_refs)
    result_manifest_count = 1 if final_results else 0

    ddb_read_rru = float(poll_count + 2 * task_count + max(0, stage_count))
    ddb_write_wru = float(
        2
        + sum(_ddb_commit_transaction_wru_floor(commit) for commit in task_commits if isinstance(commit, dict))
        + max(0, stage_count - 1)
        + stage_count
        + result_manifest_count
    )
    sqs_send_count = task_count
    sqs_receive_count_floor = task_count
    sqs_delete_count_floor = task_count
    sqs_request_count_floor = sqs_send_count + sqs_receive_count_floor + sqs_delete_count_floor

    task_manifest_uris = {
        str(attempt.get("task_manifest_uri"))
        for attempt in task_attempts
        if isinstance(attempt, dict) and str(attempt.get("task_manifest_uri") or "")
    }
    task_manifest_put_count = len(task_manifest_uris) if task_manifest_uris else task_count
    metrics_put_count = task_count
    s3_get_count_floor = task_count
    s3_put_count_floor = 2 + task_manifest_put_count + metrics_put_count + output_ref_count + result_manifest_count
    s3_list_count = 0
    ledger = ServiceCostLedger(
        lambda_compute_cost_usd=lambda_compute_cost_usd(lambda_total_gb_s),
        lambda_request_cost_usd=lambda_request_cost_usd(lambda_request_count),
        s3_request_cost_usd=s3_request_cost_usd(
            get_count=s3_get_count_floor,
            put_count=s3_put_count_floor,
            list_count=s3_list_count,
        ),
        dynamodb_request_cost_usd=dynamodb_request_cost_usd(
            read_request_units=ddb_read_rru,
            write_request_units=ddb_write_wru,
        ),
        sqs_request_cost_usd=sqs_request_cost_usd(sqs_request_count_floor),
        excluded_costs=(
            "CloudWatch Logs ingestion/storage",
            "S3 object storage for intermediate artifacts",
            "post-run measurement artifact extraction reads",
            "idle SQS event-source long-poll requests beyond one receive/delete per delivered message",
            "DynamoDB item-size effects beyond JSON floor estimate",
        ),
        cost_component_sources={
            "lambda_compute_cost_usd": "coordinator_report_tail_plus_task_metric_estimate_x_arm64_price",
            "lambda_request_cost_usd": "submit_status_and_task_invocation_count_estimate",
            "s3_get_cost_usd": "dag_manifest_read_floor_estimate",
            "s3_put_cost_usd": "dag_distinct_task_manifest_metrics_output_floor_estimate",
            "s3_list_cost_usd": "0",
            "dynamodb_request_cost_usd": "dag_state_transition_rru_wru_floor_estimate",
            "sqs_request_cost_usd": "send_receive_delete_floor_estimate",
            "s3_bytes_cost_usd": "0",
            "optional_observability_cost_usd": "excluded",
        },
    )
    return {
        **ledger.to_dict(),
        "query_e2e_cost_usd_estimate": ledger.estimated_execution_service_usd,
        "total_execution_service_usd_estimate": ledger.estimated_execution_service_usd,
        "s3_get_count_estimate": s3_get_count_floor,
        "s3_put_count_estimate": s3_put_count_floor,
        "s3_task_manifest_put_count_estimate": task_manifest_put_count,
        "s3_metrics_put_count_estimate": metrics_put_count,
        "s3_list_count_estimate": s3_list_count,
        "dynamodb_read_request_units_estimate": ddb_read_rru,
        "dynamodb_write_request_units_estimate": ddb_write_wru,
        "sqs_send_count_estimate": sqs_send_count,
        "sqs_receive_count_floor_estimate": sqs_receive_count_floor,
        "sqs_delete_count_floor_estimate": sqs_delete_count_floor,
        "sqs_request_count_floor_estimate": sqs_request_count_floor,
    }


def _sync_cost_projection(result: dict[str, Any]) -> dict[str, Any]:
    cost = _sync_lambda_cost_summary(result)
    return {
        "lambda_cost_source": cost.get("lambda_cost_source"),
        "lambda_request_count_estimate": cost.get("lambda_measured_request_count"),
        "coordinator_gb_s": None,
        "task_billed_duration_ms_estimate": cost.get("lambda_total_billed_duration_ms"),
        "task_gb_s_estimate": cost.get("lambda_total_gb_s"),
        "lambda_total_gb_s_estimate": cost.get("lambda_total_gb_s"),
        "lambda_compute_cost_usd_estimate": cost.get("lambda_compute_cost_usd"),
        "lambda_request_cost_usd_estimate": cost.get("lambda_request_cost_usd"),
        "query_e2e_cost_usd_estimate": cost.get("query_e2e_actual_usd"),
        "sync_lambda_cost": cost,
    }


def _run_sync_fallback_case(
    case: MatrixCase,
    *,
    repeat: int,
    function_name: str,
    bucket: str,
    exchange_prefix: str,
    stamp: str,
    client_read_timeout: int,
    reference_cold_root: str | None,
    routing_decision: dict[str, Any],
    oracle_cache_dir: str | None = None,
) -> dict[str, Any]:
    request = _request_for_case(case, bucket=bucket, exchange_prefix=exchange_prefix, stamp=stamp, repeat=repeat)
    try:
        run = invoke_lambda_request(function_name, request, read_timeout=client_read_timeout)
    except Exception as exc:
        return {
            "case": asdict(case),
            "repeat": repeat,
            "query_id": request.query_id,
            "execution_path": "sync_fallback",
            "routing_decision": routing_decision,
            "status": "client_error",
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "submit": {},
            "polls": [],
            "terminal": {},
            "poll_count": 0,
            "remote_wall_time_s": None,
            "job": {},
            "stages": [],
            "task_commits": [],
            "result_manifest": {},
            "final_results": {},
            "metrics": {},
        }

    response = run.response
    final_results = response.final_results
    metrics = dict(response.metrics or {})
    result_for_cost = {
        "metrics": metrics,
        "remote_report": run.report,
        "remote_wall_time_s": run.wall_time_s,
    }
    payload: dict[str, Any] = {
        "case": asdict(case),
        "repeat": repeat,
        "query_id": request.query_id,
        "execution_path": "sync_fallback",
        "routing_decision": routing_decision,
        "status_code": run.status_code,
        "function_error": run.function_error,
        "status": "complete" if response.status == "ok" else response.status,
        "error": response.error,
        "submit": {
            "status_code": run.status_code,
            "function_error": run.function_error,
            "executed_version": run.executed_version,
            "report": run.report,
            "wall_time_s": run.wall_time_s,
            "started_at_utc": run.invoke_started_at_utc,
            "finished_at_utc": run.invoke_finished_at_utc,
        },
        "polls": [],
        "terminal": {
            "status_code": run.status_code,
            "function_error": run.function_error,
            "report": run.report,
            "wall_time_s": run.wall_time_s,
            "finished_at_utc": run.invoke_finished_at_utc,
        },
        "poll_count": 0,
        "remote_wall_time_s": run.wall_time_s,
        "job": {},
        "stages": [],
        "task_commits": [],
        "result_manifest": {},
        "final_results": final_results,
        "metrics": {
            "worker_count": metrics.get("worker_count"),
            "merge_count": metrics.get("merge_count"),
            "task_commit_count": metrics.get("worker_count"),
            "stage_count": 0,
            "final_bytes": metrics.get("final_bytes"),
            "final_rows": metrics.get("result_rows") or {},
            "async_job_wall_s": None,
            "async_submit_to_complete_s": None,
            "poll_detection_lag_s": None,
            **_sync_cost_projection(result_for_cost),
        },
    }
    if payload["status"] == "complete" and case.compare_reference:
        payload["reference"] = _compare_reference(
            case,
            request=request,
            final_results=final_results,
            bucket=bucket,
            exchange_prefix=exchange_prefix,
            reference_cold_root=reference_cold_root,
            oracle_cache_dir=oracle_cache_dir,
        )
    return payload


def _job_artifacts(job_store: DynamoDbAsyncJobStore, *, job_id: str) -> dict[str, Any]:
    job = job_store.get_job(job_id=job_id)
    stages = job_store.list_stages(job_id=job_id)
    commits: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    for stage in stages:
        stage_id = str(stage["stage_id"])
        commits.extend(job_store.list_task_commits(job_id=job_id, stage_id=stage_id))
        attempts.extend(job_store.list_task_attempts(job_id=job_id, stage_id=stage_id))
    result_manifest = {}
    if job.get("result_manifest_uri"):
        result_manifest = _read_json_uri(str(job["result_manifest_uri"]))
    return {
        "job": job,
        "stages": stages,
        "task_commits": commits,
        "task_attempts": attempts,
        "result_manifest": result_manifest,
    }


def _compare_reference(
    case: MatrixCase,
    *,
    request: OlapQueryRequest,
    final_results: dict[str, Any],
    bucket: str,
    exchange_prefix: str,
    reference_cold_root: str | None,
    oracle_cache_dir: str | None = None,
) -> dict[str, Any]:
    if case.logical_plan is not None:
        oracle_cold_root = _reference_cold_root(case.dataset, reference_cold_root) or case.cold_root_override
        oracle_t0 = perf_counter()
        try:
            oracle_request = OlapQueryRequest(
                query_id=f"{request.query_id}-oracle",
                dataset=case.dataset,
                start=case.start,
                end=case.end,
                queries=(),
                logical_plan=case.logical_plan,
                mode="single",
                return_mode="handle",
                exchange_bucket=bucket,
                exchange_prefix=exchange_prefix,
                cold_root_override=oracle_cold_root,
                query_options=case.query_options or {},
                cold_tier_form=case.cold_tier_form,
            )
            with _reference_oracle_environment(oracle_cold_root):
                comparison = compare_custom_logical_plan_final_results(oracle_request, final_results)
            elapsed = perf_counter() - oracle_t0
            return {
                **comparison,
                "oracle_elapsed_s": elapsed,
                "oracle_compute_elapsed_s": elapsed,
                "oracle_cold_root": oracle_cold_root,
                "oracle_cache_status": "disabled",
                "oracle_cache_key": None,
                "final_materialize_s": None,
            }
        except Exception as exc:
            return {
                "all_equivalent": None,
                "oracle_cold_root": oracle_cold_root,
                "final_materialize_s": None,
                "reference_error": {"type": type(exc).__name__, "message": str(exc)},
            }
    oracle_cold_root = _reference_cold_root(case.dataset, reference_cold_root) or case.cold_root_override
    materialize_t0 = perf_counter()
    try:
        actual = {query_name: read_final_dataframe(final_results[query_name]) for query_name in case.queries}
        final_materialize_s = perf_counter() - materialize_t0
        oracle_request = OlapQueryRequest(
            query_id=f"{request.query_id}-oracle",
            dataset=case.dataset,
            start=case.start,
            end=case.end,
            queries=case.queries,
            mode="single",
            return_mode="handle",
            exchange_bucket=bucket,
            exchange_prefix=exchange_prefix,
            cold_root_override=oracle_cold_root,
            query_options=case.query_options or {},
            cold_tier_form=case.cold_tier_form,
        )
        cache_key = _oracle_cache_key(oracle_request)
        cached = _load_oracle_cache_entry(oracle_cache_dir, cache_key) if oracle_cache_dir else None
        if cached is not None:
            cache_t0 = perf_counter()
            reference = cached["reference"]
            metadata = cached["metadata"]
            dataset_spec = resolve_dataset_spec_with_override(
                case.dataset,
                dedup_data_path=str(metadata.get("oracle_cold_root") or oracle_cold_root),
            )
            query_spec = resolve_query_spec(dataset_spec, oracle_request.query_spec)
            comparison = compare_result_sets(
                actual,
                reference,
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                queries=case.queries,
                query_options=case.query_options,
            )
            return {
                "all_equivalent": all(item.get("equivalent") for item in comparison.values()),
                "comparison": comparison,
                "oracle_build_rows": metadata.get("oracle_build_rows"),
                "oracle_build_stats": metadata.get("oracle_build_stats"),
                "oracle_query_metrics": metadata.get("oracle_query_metrics"),
                "oracle_elapsed_s": perf_counter() - cache_t0,
                "oracle_compute_elapsed_s": 0.0,
                "oracle_cold_root": metadata.get("oracle_cold_root") or dataset_spec.dedup_data_path,
                "oracle_cache_status": "hit",
                "oracle_cache_key": cache_key,
                "oracle_cache_dir": str(oracle_cache_dir),
                "final_materialize_s": final_materialize_s,
            }
        oracle_t0 = perf_counter()
        with _reference_oracle_environment(oracle_cold_root):
            dataset_spec, query_spec, intervals, build_stats, reference, query_metrics = compute_query_results(
                oracle_request,
                partial_mode=False,
            )
        oracle_elapsed_s = perf_counter() - oracle_t0
        cache_write_elapsed_s = None
        if oracle_cache_dir:
            cache_write_t0 = perf_counter()
            _write_oracle_cache_entry(
                oracle_cache_dir,
                cache_key,
                reference=reference,
                metadata={
                    "oracle_build_rows": intervals.height,
                    "oracle_build_stats": build_stats,
                    "oracle_query_metrics": query_metrics,
                    "oracle_cold_root": dataset_spec.dedup_data_path,
                },
            )
            cache_write_elapsed_s = perf_counter() - cache_write_t0
        comparison = compare_result_sets(
            actual,
            reference,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            queries=case.queries,
            query_options=case.query_options,
        )
        return {
            "all_equivalent": all(item.get("equivalent") for item in comparison.values()),
            "comparison": comparison,
            "oracle_build_rows": intervals.height,
            "oracle_build_stats": build_stats,
            "oracle_query_metrics": query_metrics,
            "oracle_elapsed_s": oracle_elapsed_s,
            "oracle_compute_elapsed_s": oracle_elapsed_s,
            "oracle_cold_root": dataset_spec.dedup_data_path,
            "oracle_cache_status": "miss_written" if oracle_cache_dir else "disabled",
            "oracle_cache_key": cache_key if oracle_cache_dir else None,
            "oracle_cache_dir": str(oracle_cache_dir) if oracle_cache_dir else None,
            "oracle_cache_write_elapsed_s": cache_write_elapsed_s,
            "final_materialize_s": final_materialize_s,
        }
    except Exception as exc:
        return {
            "all_equivalent": None,
            "oracle_cold_root": oracle_cold_root,
            "final_materialize_s": perf_counter() - materialize_t0,
            "reference_error": {"type": type(exc).__name__, "message": str(exc)},
        }


def _oracle_cache_key(request: OlapQueryRequest) -> str:
    payload = {
        "version": ORACLE_CACHE_VERSION,
        "execution_backend": request.execution_backend,
        "dataset": request.dataset,
        "cold_root_override": request.cold_root_override,
        "query_spec": request.query_spec,
        "query_options": request.query_options or {},
        "logical_plan": request.logical_plan,
        "queries": list(request.queries),
        "start": request.start,
        "end": request.end,
        "instance_types": list(request.instance_types),
        "regions": list(request.regions),
        "use_anchor_points": request.use_anchor_points,
        "cold_tier_form": request.cold_tier_form,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _oracle_cache_entry_path(cache_dir: str | Path, cache_key: str) -> Path:
    return Path(cache_dir) / cache_key[:2] / cache_key


def _safe_cache_filename(query_name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in query_name)
    digest = hashlib.sha1(query_name.encode("utf-8")).hexdigest()[:12]
    return f"{safe[:80]}-{digest}.parquet"


def _load_oracle_cache_entry(cache_dir: str | Path | None, cache_key: str) -> dict[str, Any] | None:
    if not cache_dir:
        return None
    entry = _oracle_cache_entry_path(cache_dir, cache_key)
    index_path = entry / "index.json"
    if not index_path.exists():
        return None
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if int(index.get("version", -1)) != ORACLE_CACHE_VERSION:
        return None
    frames: dict[str, pl.DataFrame] = {}
    for query_name, rel_path in (index.get("results") or {}).items():
        frame_path = entry / str(rel_path)
        if not frame_path.exists():
            return None
        frames[query_name] = pl.read_parquet(frame_path)
    return {
        "metadata": dict(index.get("metadata") or {}),
        "reference": frames,
    }


def _write_oracle_cache_entry(
    cache_dir: str | Path,
    cache_key: str,
    *,
    reference: dict[str, pl.DataFrame],
    metadata: dict[str, Any],
) -> None:
    entry = _oracle_cache_entry_path(cache_dir, cache_key)
    index_path = entry / "index.json"
    if index_path.exists():
        return
    tmp = entry.with_name(f".{entry.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for query_name, frame in reference.items():
        rel_path = _safe_cache_filename(query_name)
        frame.write_parquet(tmp / rel_path, compression="zstd")
        results[query_name] = rel_path
    (tmp / "index.json").write_text(
        json.dumps(
            {
                "version": ORACLE_CACHE_VERSION,
                "cache_key": cache_key,
                "metadata": metadata,
                "results": results,
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    entry.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp.replace(entry)
    except OSError:
        if entry.exists():
            shutil.rmtree(tmp)
            return
        raise


def _run_case(
    case: MatrixCase,
    *,
    repeat: int,
    function_name: str,
    bucket: str,
    exchange_prefix: str,
    stamp: str,
    region: str,
    table_name: str,
    poll_interval_s: float,
    poll_timeout_s: float,
    client_read_timeout: int,
    async_worker_memory_mb: int,
    reference_cold_root: str | None,
    oracle_cache_dir: str | None = None,
    low_pressure_sync_fallback: bool = False,
    status_mode: str = "long_poll",
    long_poll_max_wait_s: float = 25.0,
    long_poll_internal_s: float = 0.05,
) -> dict[str, Any]:
    request = _request_for_case(case, bucket=bucket, exchange_prefix=exchange_prefix, stamp=stamp, repeat=repeat)
    route_sync = False
    routing_decision: dict[str, Any] = {"policy": "async_dag_only", "route": "async_dag"}
    if low_pressure_sync_fallback:
        route_sync, routing_decision = _should_route_sync_for_low_pressure(request)
    if route_sync:
        return _run_sync_fallback_case(
            case,
            repeat=repeat,
            function_name=function_name,
            bucket=bucket,
            exchange_prefix=exchange_prefix,
            stamp=stamp,
            client_read_timeout=client_read_timeout,
            reference_cold_root=reference_cold_root,
            routing_decision=routing_decision,
            oracle_cache_dir=oracle_cache_dir,
        )
    client = _lambda_client(region=region, read_timeout=client_read_timeout)
    job_store = DynamoDbAsyncJobStore(table_name)
    submit_event = {"dag_action": "submit", "request": request.to_dict()}
    submit = _invoke_event(client, function_name=function_name, event=submit_event)
    submit_payload = submit.get("payload") if isinstance(submit.get("payload"), dict) else {}
    if submit.get("function_error") or submit_payload.get("status") == "error":
        return {
            "case": asdict(case),
            "repeat": repeat,
            "query_id": request.query_id,
            "status": "submit_error",
            "execution_path": "async_dag",
            "routing_decision": routing_decision,
            "submit": submit,
            "polls": [],
            "terminal": submit,
            "poll_count": 0,
            "remote_wall_time_s": 0.0,
            "job": {},
            "stages": [],
            "task_commits": [],
            "result_manifest": {},
            "final_results": {},
            "metrics": {
                "worker_count": None,
                "task_commit_count": 0,
                "stage_count": 0,
                "final_bytes": 0,
                "final_rows": {},
                **_estimated_cost(
                    coordinator_reports=[submit.get("report") or {}],
                    task_metrics=[],
                    task_memory_mb=async_worker_memory_mb,
                    request_count=1,
                ),
            },
        }
    polls: list[dict[str, Any]] = []
    terminal: dict[str, Any] | None = None
    poll_started = perf_counter()
    use_long_poll = status_mode == "long_poll"

    def _status_unsupported(resp: dict[str, Any]) -> bool:
        # An old coordinator without status_wait returns an error payload that
        # names the unsupported action; detect it so the client can fall back.
        message = ""
        payload = resp.get("payload")
        if isinstance(payload, dict):
            message = str(payload.get("error", {}).get("message") or "") if isinstance(payload.get("error"), dict) else ""
        return "submit, status, or worker" in message or "status_wait" in str(resp.get("function_error") or "")

    while perf_counter() - poll_started <= poll_timeout_s:
        if use_long_poll:
            remaining = poll_timeout_s - (perf_counter() - poll_started)
            wait_s = max(1.0, min(long_poll_max_wait_s, remaining))
            status = _invoke_event(
                client,
                function_name=function_name,
                event={
                    "dag_action": "status_wait",
                    "job_id": request.query_id,
                    "max_wait_s": wait_s,
                    "poll_interval_s": long_poll_internal_s,
                },
            )
            if status.get("function_error") and _status_unsupported(status):
                # Deployed coordinator predates status_wait; fall back to polling.
                use_long_poll = False
                continue
        else:
            sleep(poll_interval_s)
            status = _invoke_event(
                client,
                function_name=function_name,
                event={"dag_action": "status", "job_id": request.query_id},
            )
        polls.append(status)
        job = status.get("payload", {}).get("job") if isinstance(status.get("payload"), dict) else None
        if isinstance(job, dict) and job.get("status") in {"complete", "failed"}:
            terminal = status
            break
        if status.get("function_error"):
            terminal = status
            break
        # long-poll returned without a terminal job: its server-side wait window
        # elapsed (timed_out); re-issue immediately with no client-side sleep.

    # Capture client-perceived latency BEFORE reading measurement artifacts.
    # _job_artifacts() below does extra DynamoDB/S3 reads that are not part of
    # the user-perceived request latency, so they must not enter remote_wall or
    # client_e2e. status_call_wall_s sums the actual status round-trips (one
    # blocking status_wait on normal long-poll completion); client_e2e is the
    # two client round-trips submit + status, the honest figure latency.
    poll_loop_wall_s = perf_counter() - poll_started
    submit_wall_s = float(submit.get("wall_time_s") or 0.0)
    status_call_wall_s = sum(float(poll.get("wall_time_s") or 0.0) for poll in polls)
    client_e2e_wall_s = submit_wall_s + status_call_wall_s

    artifacts = _job_artifacts(job_store, job_id=request.query_id)
    job = artifacts["job"]
    final_results = dict(job.get("final_results") or {})
    job_created_at = job.get("created_at") if isinstance(job, dict) else None
    job_updated_at = job.get("updated_at") if isinstance(job, dict) else None
    submit_started_at = submit.get("started_at_utc")
    terminal_finished_at = terminal.get("finished_at_utc") if isinstance(terminal, dict) else None
    async_job_wall_s = _duration_seconds(job_created_at, job_updated_at)
    async_submit_to_complete_s = _duration_seconds(submit_started_at, job_updated_at)
    poll_detection_lag_s = _duration_seconds(job_updated_at, terminal_finished_at)
    task_commits = artifacts["task_commits"]
    task_attempts = artifacts["task_attempts"]
    output_refs = _task_output_refs(task_commits)
    task_metrics = [commit.get("metrics") or {} for commit in task_commits if isinstance(commit, dict)]
    vivace_breakdown = _vivace_worker_local_breakdown(task_commits)
    coordinator_reports = [submit.get("report") or {}, *[poll.get("report") or {} for poll in polls]]
    cost = _estimated_cost(
        coordinator_reports=coordinator_reports,
        task_metrics=task_metrics,
        task_memory_mb=async_worker_memory_mb,
        request_count=1 + len(polls) + len(task_commits),
        poll_count=len(polls),
        stages=artifacts["stages"],
        task_commits=task_commits,
        task_attempts=task_attempts,
        final_results=final_results,
    )
    payload: dict[str, Any] = {
        "case": asdict(case),
        "repeat": repeat,
        "query_id": request.query_id,
        "status": job.get("status", "unknown") if job else "unknown",
        "execution_path": "async_dag",
        "routing_decision": routing_decision,
        "submit": submit,
        "polls": polls,
        "terminal": terminal,
        "poll_count": len(polls),
        "remote_wall_time_s": poll_loop_wall_s,
        "status_mode": status_mode,
        "status_call_wall_s": status_call_wall_s,
        "client_e2e_wall_s": client_e2e_wall_s,
        "job": job,
        "stages": artifacts["stages"],
        "task_attempts": task_attempts,
        "task_commits": task_commits,
        "result_manifest": artifacts["result_manifest"],
        "final_results": final_results,
        "metrics": {
            "worker_count": int(job.get("expected_worker_count", 0) or 0) if job else None,
            "task_commit_count": len(task_commits),
            "stage_count": len(artifacts["stages"]),
            "exchange_bytes": sum(int(ref.get("bytes", 0) or 0) for ref in output_refs),
            "exchange_rows": sum(int(ref.get("rows", 0) or 0) for ref in output_refs),
            "exchange_output_ref_count": len(output_refs),
            "final_bytes": sum(int(ref.get("bytes", 0) or 0) for ref in final_results.values()),
            "final_rows": {name: int(ref.get("rows", 0) or 0) for name, ref in final_results.items()},
            "async_job_wall_s": async_job_wall_s,
            "async_submit_to_complete_s": async_submit_to_complete_s,
            "poll_detection_lag_s": poll_detection_lag_s,
            **vivace_breakdown,
            **cost,
        },
    }
    if payload["status"] == "complete" and case.compare_reference:
        payload["reference"] = _compare_reference(
            case,
            request=request,
            final_results=final_results,
            bucket=bucket,
            exchange_prefix=exchange_prefix,
            reference_cold_root=reference_cold_root,
            oracle_cache_dir=oracle_cache_dir,
        )
    return payload


def _summary_row(result: dict[str, Any]) -> dict[str, Any]:
    case = result["case"]
    metrics = result.get("metrics") or {}
    stages = result.get("stages") or []
    commits = result.get("task_commits") or []
    reference = result.get("reference") or {}
    submit_report = (result.get("submit") or {}).get("report") or {}
    return {
        "case_id": case["case_id"],
        "repeat": result.get("repeat"),
        "dataset": case["dataset"],
        "start": case["start"],
        "end": case["end"],
        "queries": _case_queries_label(case),
        "execution_path": result.get("execution_path", "async_dag"),
        "routing_policy": (result.get("routing_decision") or {}).get("policy"),
        "routing_reason": (result.get("routing_decision") or {}).get("reason"),
        "chunking_strategy": case["chunking_strategy"],
        "max_workers": case["max_workers"],
        "memory_mb": case["memory_mb"],
        "cold_tier_form": case.get("cold_tier_form", "cdc"),
        "status": result.get("status"),
        "all_equivalent": reference.get("all_equivalent"),
        "poll_count": result.get("poll_count"),
        "stage_count": metrics.get("stage_count"),
        "task_commit_count": metrics.get("task_commit_count"),
        "task_attempt_count": len(result.get("task_attempts") or []),
        "worker_count": metrics.get("worker_count"),
        "stage_expected_task_total": sum(int(stage.get("expected_task_count", 0) or 0) for stage in stages),
        "failed_task_count": sum(1 for commit in commits if commit.get("status") != "ok"),
        "exchange_bytes": metrics.get("exchange_bytes"),
        "exchange_rows": metrics.get("exchange_rows"),
        "exchange_output_ref_count": metrics.get("exchange_output_ref_count"),
        "final_bytes": metrics.get("final_bytes"),
        "final_rows_json": json.dumps(metrics.get("final_rows") or {}, sort_keys=True),
        "stage_dag_metrics_json": json.dumps((result.get("result_manifest") or {}).get("stage_dag_metrics") or {}, sort_keys=True),
        "vivace_worker_input_read_build_s_sum": metrics.get("vivace_worker_input_read_build_s_sum"),
        "vivace_worker_query_compute_s_sum": metrics.get("vivace_worker_query_compute_s_sum"),
        "vivace_worker_exchange_write_s_sum": metrics.get("vivace_worker_exchange_write_s_sum"),
        "vivace_worker_partial_write_s_sum": metrics.get("vivace_worker_partial_write_s_sum"),
        "vivace_worker_partial_carrier_write_s_sum": metrics.get("vivace_worker_partial_carrier_write_s_sum"),
        "vivace_worker_unattributed_s_sum": metrics.get("vivace_worker_unattributed_s_sum"),
        "vivace_merge_exchange_read_s_sum": metrics.get("vivace_merge_exchange_read_s_sum"),
        "vivace_merge_input_read_s_sum": metrics.get("vivace_merge_input_read_s_sum"),
        "vivace_merge_partial_carrier_read_s_sum": metrics.get("vivace_merge_partial_carrier_read_s_sum"),
        "vivace_merge_compute_s_sum": metrics.get("vivace_merge_compute_s_sum"),
        "vivace_merge_final_write_s_sum": metrics.get("vivace_merge_final_write_s_sum"),
        "vivace_merge_unattributed_s_sum": metrics.get("vivace_merge_unattributed_s_sum"),
        "vivace_input_read_build_s_sum": metrics.get("vivace_input_read_build_s_sum"),
        "vivace_local_compute_s_sum": metrics.get("vivace_local_compute_s_sum"),
        "vivace_exchange_write_s_sum": metrics.get("vivace_exchange_write_s_sum"),
        "vivace_exchange_read_s_sum": metrics.get("vivace_exchange_read_s_sum"),
        "vivace_partial_write_s_sum": metrics.get("vivace_partial_write_s_sum"),
        "vivace_partial_read_s_sum": metrics.get("vivace_partial_read_s_sum"),
        "vivace_partial_carrier_write_s_sum": metrics.get("vivace_partial_carrier_write_s_sum"),
        "vivace_partial_carrier_read_s_sum": metrics.get("vivace_partial_carrier_read_s_sum"),
        "vivace_reduce_compute_s_sum": metrics.get("vivace_reduce_compute_s_sum"),
        "vivace_final_write_s_sum": metrics.get("vivace_final_write_s_sum"),
        "vivace_unattributed_s_sum": metrics.get("vivace_unattributed_s_sum"),
        "remote_wall_time_s": result.get("remote_wall_time_s"),
        "client_e2e_wall_s": result.get("client_e2e_wall_s"),
        "status_call_wall_s": result.get("status_call_wall_s"),
        "status_mode": result.get("status_mode"),
        "async_job_wall_s": metrics.get("async_job_wall_s"),
        "async_submit_to_complete_s": metrics.get("async_submit_to_complete_s"),
        "poll_detection_lag_s": metrics.get("poll_detection_lag_s"),
        "submit_wall_time_s": (result.get("submit") or {}).get("wall_time_s"),
        "coordinator_submit_billed_duration_ms": submit_report.get("billed_duration_ms"),
        "lambda_cost_source": metrics.get("lambda_cost_source"),
        "lambda_request_count_estimate": metrics.get("lambda_request_count_estimate"),
        "lambda_total_gb_s_estimate": metrics.get("lambda_total_gb_s_estimate"),
        "lambda_compute_cost_usd_estimate": metrics.get("lambda_compute_cost_usd_estimate")
        if metrics.get("lambda_compute_cost_usd_estimate") is not None
        else metrics.get("lambda_compute_cost_usd"),
        "lambda_request_cost_usd_estimate": metrics.get("lambda_request_cost_usd_estimate")
        if metrics.get("lambda_request_cost_usd_estimate") is not None
        else metrics.get("lambda_request_cost_usd"),
        "s3_request_cost_usd_estimate": metrics.get("s3_request_cost_usd"),
        "s3_get_count_estimate": metrics.get("s3_get_count_estimate"),
        "s3_put_count_estimate": metrics.get("s3_put_count_estimate"),
        "s3_task_manifest_put_count_estimate": metrics.get("s3_task_manifest_put_count_estimate"),
        "s3_metrics_put_count_estimate": metrics.get("s3_metrics_put_count_estimate"),
        "s3_list_count_estimate": metrics.get("s3_list_count_estimate"),
        "dynamodb_request_cost_usd_estimate": metrics.get("dynamodb_request_cost_usd"),
        "dynamodb_read_request_units_estimate": metrics.get("dynamodb_read_request_units_estimate"),
        "dynamodb_write_request_units_estimate": metrics.get("dynamodb_write_request_units_estimate"),
        "sqs_request_cost_usd_estimate": metrics.get("sqs_request_cost_usd"),
        "sqs_request_count_floor_estimate": metrics.get("sqs_request_count_floor_estimate"),
        "total_execution_service_usd_estimate": metrics.get("total_execution_service_usd_estimate"),
        "query_e2e_cost_usd_estimate": metrics.get("query_e2e_cost_usd_estimate"),
        "cost_component_sources_json": json.dumps(metrics.get("cost_component_sources") or {}, sort_keys=True),
        "excluded_costs_json": json.dumps(metrics.get("excluded_costs") or [], sort_keys=True),
        "sync_query_e2e_actual_usd": (metrics.get("sync_lambda_cost") or {}).get("query_e2e_actual_usd")
        if isinstance(metrics.get("sync_lambda_cost"), dict)
        else None,
        "oracle_elapsed_s": reference.get("oracle_elapsed_s"),
        "oracle_compute_elapsed_s": reference.get("oracle_compute_elapsed_s"),
        "oracle_cache_status": reference.get("oracle_cache_status"),
        "oracle_cache_key": reference.get("oracle_cache_key"),
        "final_materialize_s": reference.get("final_materialize_s"),
        "error_type": (reference.get("reference_error") or {}).get("type"),
        "error_message": (reference.get("reference_error") or {}).get("message"),
    }


def _repeat_cases(cases: list[MatrixCase], repeats: int) -> list[tuple[MatrixCase, int]]:
    repeated = []
    for repeat in range(1, repeats + 1):
        for case in cases:
            repeated.append((replace(case, case_id=f"{case.case_id}_r{repeat:02d}"), repeat))
    return repeated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run async-DAG OLAP Lambda submit/status measurement cases")
    parser.add_argument("--function-name", default=os.environ.get("VIVACE_FN", "vivace-dev-olap-lambda-exec-coordinator"))
    parser.add_argument("--bucket", default=os.environ.get("VIVACE_BUCKET", "vivace-spotlake-data"))
    parser.add_argument("--exchange-prefix", default="serverless_olap/dev/async_dag_matrix")
    parser.add_argument("--artifact-root", default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--stamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--region", default=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-west-2")
    parser.add_argument("--profile", default=None, help="AWS profile for Lambda/S3/DynamoDB client calls")
    parser.add_argument("--table-name", default=os.environ.get("VIVACE_TABLE", "vivace-dev-olap-async-dag"))
    parser.add_argument("--queries", default=",".join(DEFAULT_QUERIES))
    parser.add_argument("--query-options-json", default=None)
    parser.add_argument("--query-options-file", default=None)
    parser.add_argument(
        "--logical-plan-json",
        default=None,
        help="Optional custom logical-plan JSON object. When set, --case creates custom-plan requests instead of named-query requests.",
    )
    parser.add_argument(
        "--logical-plan-file",
        default=None,
        help="Path to a custom logical-plan JSON object. Mutually exclusive with --logical-plan-json.",
    )
    parser.add_argument(
        "--logical-plan-materialization-axis",
        choices=("none", "staged-fused"),
        default="none",
        help="Expand custom logical-plan cases into fused/staged materialization variants.",
    )
    parser.add_argument("--compare-reference", action="store_true")
    parser.add_argument("--allow-s3-reference", action="store_true")
    parser.add_argument("--reference-cold-root", default=os.environ.get("VIVACE_SHARED_COLD_ROOT"))
    parser.add_argument(
        "--oracle-cache-dir",
        default=os.environ.get("VIVACE_OLAP_ORACLE_CACHE_DIR"),
        help=(
            "Optional local cache for compare-reference oracle results. "
            "Cache keys include dataset, window, cold root/layout, queries, query options, and cold-tier form."
        ),
    )
    parser.add_argument(
        "--cold-tier-form",
        choices=["cdc", "interval", "interval_duration", "interval_open", "interval_partitioned", "scd2", "scd2_duration"],
        default="interval_duration",
    )
    parser.add_argument("--sample-days", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--poll-interval-s", type=float, default=2.0)
    parser.add_argument("--poll-timeout-s", type=float, default=900.0)
    parser.add_argument(
        "--status-mode",
        choices=("long_poll", "poll"),
        default="long_poll",
        help="long_poll: one server-side blocking status_wait call per job (default); poll: legacy client sleep+status loop.",
    )
    parser.add_argument("--long-poll-max-wait-s", type=float, default=25.0)
    parser.add_argument("--long-poll-internal-s", type=float, default=0.05)
    parser.add_argument("--client-read-timeout", type=int, default=120)
    parser.add_argument("--async-worker-memory-mb", type=int, default=5120)
    parser.add_argument(
        "--low-pressure-sync-fallback",
        action="store_true",
        help=(
            "Route single-worker/no-merge cases through the existing synchronous coordinator. "
            "This keeps durable async DAG overhead off low-pressure windows while preserving "
            "the async DAG path for multi-task plans."
        ),
    )
    parser.add_argument(
        "--query-execution-mode",
        choices=["independent"],
        default="independent",
    )
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="dataset:start:end:strategy[:max_workers[:memory_mb[:queries[:cold_root]]]]",
    )
    args = parser.parse_args()
    if args.profile:
        os.environ["AWS_PROFILE"] = args.profile

    default_queries = _parse_queries(args.queries)
    query_options = _parse_query_options(args.query_options_json, args.query_options_file)
    logical_plan = _parse_logical_plan(args.logical_plan_json, args.logical_plan_file)
    query_options = _query_options_for_logical_plan(query_options, logical_plan)
    parsed_cases = [
        _parse_case(
            raw,
            default_queries=default_queries,
            compare_reference=args.compare_reference,
            query_options=query_options,
            logical_plan=logical_plan,
            cold_tier_form=args.cold_tier_form,
        )
        for raw in args.case
    ]
    expanded_cases = _expand_cases_for_query_execution_mode(parsed_cases, query_execution_mode=args.query_execution_mode)
    materialization_cases = _expand_logical_plan_materialization_axis(
        expanded_cases,
        axis=args.logical_plan_materialization_axis,
    )
    cases = [_sample_case(case, sample_days=args.sample_days) for case in materialization_cases]
    reference_cold_root = effective_reference_cold_root(
        cases,
        reference_cold_root=args.reference_cold_root,
        allow_s3_reference=args.allow_s3_reference,
        bucket=args.bucket,
    )
    run_items = _repeat_cases(cases, args.repeats)
    results = [
        _run_case(
            case,
            repeat=repeat,
            function_name=args.function_name,
            bucket=args.bucket,
            exchange_prefix=args.exchange_prefix,
            stamp=args.stamp,
            region=args.region,
            table_name=args.table_name,
            poll_interval_s=args.poll_interval_s,
            poll_timeout_s=args.poll_timeout_s,
            status_mode=args.status_mode,
            long_poll_max_wait_s=args.long_poll_max_wait_s,
            long_poll_internal_s=args.long_poll_internal_s,
            client_read_timeout=args.client_read_timeout,
            async_worker_memory_mb=args.async_worker_memory_mb,
            reference_cold_root=reference_cold_root,
            oracle_cache_dir=args.oracle_cache_dir,
            low_pressure_sync_fallback=args.low_pressure_sync_fallback,
        )
        for case, repeat in run_items
    ]
    raw_path, table_path = _artifact_paths(Path(args.artifact_root), args.stamp)
    raw_payload = {
        "stamp": args.stamp,
        "function_name": args.function_name,
        "bucket": args.bucket,
        "exchange_prefix": args.exchange_prefix,
        "engine_path": "async_dag",
        "query_execution_mode": args.query_execution_mode,
        "case_expansion": "independent_per_query",
        "logical_plan": logical_plan,
        "logical_plan_materialization_axis": args.logical_plan_materialization_axis,
        "repeats": args.repeats,
        "low_pressure_sync_fallback": args.low_pressure_sync_fallback,
        "results": results,
    }
    raw_path.write_text(json.dumps(raw_payload, indent=2, sort_keys=True, default=str) + "\n")
    rows = [_summary_row(result) for result in results]
    with table_path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"raw_path": str(raw_path), "table_path": str(table_path), "rows": rows}, indent=2, default=str))


if __name__ == "__main__":
    main()
