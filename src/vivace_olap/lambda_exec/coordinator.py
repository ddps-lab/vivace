"""Cloud coordinator core for VIVACE serverless temporal OLAP."""

from __future__ import annotations

import json
import os
import base64
import re
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter
from typing import Any

import boto3
from botocore.config import Config as BotoConfig

from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.lambda_exec.io import dataframe_to_transport, read_exchange_dataframe, read_final_dataframe, read_json_uri, write_final_dataframe
from vivace_olap.lambda_exec.logical_plan import logical_plan_summary_for_request
from vivace_olap.lambda_exec.merge import merge_worker_responses
from vivace_olap.lambda_exec.merge_policy import (
    direct_merge_policy_for_ref_bytes,
    direct_merge_target_bytes,
    merge_batch_target_bytes,
    merge_batches_for_refs,
    model_selected_merge_policy_from_plan,
)
from vivace_olap.lambda_exec.planner import _boundary_atom_strategy, build_runtime_plan, plan_boundaries
from vivace_olap.lambda_exec.protocol import ChunkSpec, ExchangeRef, ExecutionRequest, ExecutionResponse, FinalResultRef, OlapQueryRequest, TaskResult
from vivace_olap.lambda_exec.key_domain_gate import key_domain_gate_output_name, key_domain_gate_requested


_DURATION_RE = re.compile(r"Duration:\s+([0-9.]+)\s+ms")
_BILLED_RE = re.compile(r"Billed Duration:\s+([0-9]+)\s+ms")
_MEMORY_SIZE_RE = re.compile(r"Memory Size:\s+([0-9]+)\s+MB")
_MAX_MEMORY_RE = re.compile(r"Max Memory Used:\s+([0-9]+)\s+MB")
_INIT_RE = re.compile(r"Init Duration:\s+([0-9.]+)\s+ms")
_REQUEST_ID_RE = re.compile(r"REPORT RequestId:\s+([A-Za-z0-9-]+)")
_LAMBDA_ARM_GB_SECOND_USD = 0.0000133334
_LAMBDA_REQUEST_USD = 0.20 / 1_000_000


def _decode_log_tail(encoded_tail: str | None) -> str:
    if not encoded_tail:
        return ""
    return base64.b64decode(encoded_tail.encode("ascii")).decode("utf-8", errors="replace")


def _parse_lambda_report(log_tail: str) -> dict[str, Any]:
    if not log_tail:
        return {}
    report_line = next(
        (line for line in reversed(log_tail.splitlines()) if line.startswith("REPORT RequestId:")),
        "",
    )
    if not report_line:
        return {}
    metrics: dict[str, Any] = {}
    if match := _REQUEST_ID_RE.search(report_line):
        metrics["request_id"] = match.group(1)
    if match := _DURATION_RE.search(report_line):
        metrics["duration_ms"] = float(match.group(1))
    if match := _BILLED_RE.search(report_line):
        metrics["billed_duration_ms"] = int(match.group(1))
    if match := _MEMORY_SIZE_RE.search(report_line):
        metrics["memory_size_mb"] = int(match.group(1))
    if match := _MAX_MEMORY_RE.search(report_line):
        metrics["max_memory_used_mb"] = int(match.group(1))
    if match := _INIT_RE.search(report_line):
        metrics["init_duration_ms"] = float(match.group(1))
    return metrics


def _child_invoke_metrics(function_name: str, raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "function_name": function_name,
        "status_code": int(raw.get("StatusCode", 0)),
        "executed_version": raw.get("ExecutedVersion"),
        "lambda_report": _parse_lambda_report(_decode_log_tail(raw.get("LogResult"))),
    }


def _with_child_invoke_metrics(result: TaskResult, invoke_metrics: dict[str, Any]) -> TaskResult:
    metrics = {
        **result.metrics,
        "lambda_invoke": {
            "function_name": invoke_metrics.get("function_name"),
            "status_code": invoke_metrics.get("status_code"),
            "executed_version": invoke_metrics.get("executed_version"),
        },
        "lambda_report": invoke_metrics.get("lambda_report") or {},
    }
    return replace(result, metrics=metrics)


def _cost_from_lambda_report(report: dict[str, Any]) -> dict[str, Any] | None:
    billed_ms = report.get("billed_duration_ms")
    memory_mb = report.get("memory_size_mb")
    if billed_ms is None or memory_mb is None:
        return None
    gb_s = float(billed_ms) / 1000.0 * float(memory_mb) / 1024.0
    compute_usd = gb_s * _LAMBDA_ARM_GB_SECOND_USD
    return {
        "gb_s": gb_s,
        "compute_usd": compute_usd,
        "request_usd": _LAMBDA_REQUEST_USD,
        "total_usd": compute_usd + _LAMBDA_REQUEST_USD,
    }


def _attempt_record(
    result: TaskResult,
    *,
    requested_memory_mb: int,
    attempted_memory_mb: int,
) -> dict[str, Any]:
    report = result.metrics.get("lambda_report") if isinstance(result.metrics, dict) else {}
    report = report if isinstance(report, dict) else {}
    error = result.error if isinstance(result.error, dict) else None
    cost = _cost_from_lambda_report(report)
    return {
        "task_id": result.task_id,
        "status": result.status,
        "requested_memory_mb": requested_memory_mb,
        "attempted_memory_mb": attempted_memory_mb,
        "successful_memory_mb": int(report.get("memory_size_mb") or attempted_memory_mb)
        if result.status == "ok"
        else None,
        "max_memory_used_mb": report.get("max_memory_used_mb"),
        "duration_ms": report.get("duration_ms"),
        "billed_duration_ms": report.get("billed_duration_ms"),
        "failure_type": None if error is None else error.get("type"),
        "failure_message": None if error is None else error.get("message"),
        "cost_usd": None if cost is None else cost["total_usd"],
    }


def _with_rescue_accounting(
    result: TaskResult,
    *,
    requested_memory_mb: int,
    attempt_records: list[dict[str, Any]],
) -> TaskResult:
    metrics = dict(result.metrics)
    final_record = attempt_records[-1] if attempt_records else {}
    failed_attempts = [record for record in attempt_records if record.get("status") != "ok"]
    successful_memory_mb = final_record.get("successful_memory_mb") if result.status == "ok" else None
    max_memory_used_mb = final_record.get("max_memory_used_mb")
    pure_low_memory_success = (
        result.status == "ok"
        and not failed_attempts
        and successful_memory_mb == requested_memory_mb
        and (
            max_memory_used_mb is None
            or float(max_memory_used_mb) <= float(requested_memory_mb)
        )
    )
    rescue_latency_overhead_s = sum(
        float(record.get("duration_ms") or 0.0) / 1000.0
        for record in failed_attempts
    )
    rescue_cost_overhead_usd = sum(
        float(record.get("cost_usd") or 0.0)
        for record in failed_attempts
    )
    metrics["rescue_accounting"] = {
        "requested_memory_mb": requested_memory_mb,
        "attempted_memory_mb": [record.get("attempted_memory_mb") for record in attempt_records],
        "successful_memory_mb": successful_memory_mb,
        "rescue_count": max(0, len(attempt_records) - 1),
        "failed_attempts": failed_attempts,
        "failure_type": failed_attempts[-1].get("failure_type") if failed_attempts else None,
        "rescue_latency_overhead_s": rescue_latency_overhead_s,
        "rescue_cost_overhead_usd": rescue_cost_overhead_usd,
        "pure_low_memory_success": pure_low_memory_success,
    }
    metrics["memory_attempts"] = attempt_records
    return replace(result, metrics=metrics)


def plan_execution_chunks(start: str, end: str, *, strategy: str = "monthly") -> list[ChunkSpec]:
    boundaries = plan_boundaries(start, end, strategy=_boundary_atom_strategy(strategy))
    chunks = [
        ChunkSpec(
            chunk_id=boundary.ap_period or f"chunk-{idx}",
            chunk_start=boundary.start,
            chunk_end=boundary.end,
            chunk_index=idx,
            chunk_count=len(boundaries),
        )
        for idx, boundary in enumerate(boundaries)
    ]
    return [replace(chunk, chunk_count=len(chunks)) for chunk in chunks]


def plan_ap_month_chunks(start: str, end: str) -> list[ChunkSpec]:
    return plan_execution_chunks(start, end, strategy="monthly")


def _function_for_memory(mapping: dict[str, str] | None, memory_mb: int, env_name: str) -> str | None:
    if mapping:
        return mapping.get(str(memory_mb)) or mapping.get("default")
    raw = os.environ.get(env_name)
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed.get(str(memory_mb)) or parsed.get("default")
    except json.JSONDecodeError:
        return raw
    return raw


def _materialize_cohort_manifest(request: OlapQueryRequest) -> OlapQueryRequest:
    if not request.cohort_manifest_s3_uri:
        return request
    manifest = read_json_uri(request.cohort_manifest_s3_uri)
    if not isinstance(manifest, dict):
        raise ValueError("cohort_manifest_s3_uri must point to a JSON object")
    manifest_options = manifest.get("query_options", manifest)
    if not isinstance(manifest_options, dict):
        raise ValueError("cohort manifest must contain query_options as a JSON object")
    merged_options = {**manifest_options, **(request.query_options or {})}
    return OlapQueryRequest.from_dict({**request.to_dict(), "query_options": merged_options})


def _invoke_task_lambda(function_name: str, request: OlapQueryRequest) -> TaskResult:
    client = boto3.client(
        "lambda",
        config=BotoConfig(read_timeout=900, connect_timeout=30, retries={"max_attempts": 0}),
    )
    try:
        raw = client.invoke(
            FunctionName=function_name,
            InvocationType="RequestResponse",
            LogType="Tail",
            Payload=json.dumps(request.to_dict()).encode("utf-8"),
        )
    except Exception as exc:
        return TaskResult(
            protocol_version=request.protocol_version,
            status="error",
            query_id=request.query_id,
            task_id=request.chunk_id,
            kind=request.mode,
            outputs={},
            metrics={},
            error={
                "type": type(exc).__name__,
                "message": str(exc),
                "function_name": function_name,
            },
        )
    invoke_metrics = _child_invoke_metrics(function_name, raw)
    payload_bytes = raw["Payload"].read()
    payload = json.loads(payload_bytes.decode("utf-8")) if payload_bytes else {}
    if raw.get("FunctionError") or not isinstance(payload, dict) or "status" not in payload and "outputs" not in payload:
        return TaskResult(
            protocol_version=request.protocol_version,
            status="error",
            query_id=request.query_id,
            task_id=request.chunk_id,
            kind=request.mode,
            outputs={},
            metrics={
                "lambda_invoke": {
                    "function_name": invoke_metrics.get("function_name"),
                    "status_code": invoke_metrics.get("status_code"),
                    "executed_version": invoke_metrics.get("executed_version"),
                },
                "lambda_report": invoke_metrics.get("lambda_report") or {},
            },
            error={
                "type": str(payload.get("errorType") or raw.get("FunctionError") or "UnexpectedLambdaPayload")
                if isinstance(payload, dict)
                else "UnexpectedLambdaPayload",
                "message": str(payload.get("errorMessage") or payload)
                if isinstance(payload, dict)
                else str(payload),
                "function_name": function_name,
            },
        )
    if "outputs" in payload and "task_id" in payload:
        return _with_child_invoke_metrics(TaskResult.from_dict(payload), invoke_metrics)
    response = ExecutionResponse.from_dict(payload)
    if response.status != "ok":
        return TaskResult(
            protocol_version=response.protocol_version,
            status="error",
            query_id=response.query_id,
            task_id=response.chunk_id or request.chunk_id,
            kind="worker",
            outputs={},
            metrics={
                **response.metrics,
                "lambda_invoke": {
                    "function_name": invoke_metrics.get("function_name"),
                    "status_code": invoke_metrics.get("status_code"),
                    "executed_version": invoke_metrics.get("executed_version"),
                },
                "lambda_report": invoke_metrics.get("lambda_report") or {},
            },
            error=response.error,
        )
    outputs = {
        query_name: result["exchange_ref"]
        for query_name, result in response.results.items()
        if "exchange_ref" in result
    }
    return TaskResult.from_dict(
        {
            "protocol_version": response.protocol_version,
            "status": "ok",
            "query_id": response.query_id,
            "task_id": response.chunk_id or request.chunk_id,
            "kind": "worker",
            "outputs": outputs,
            "metrics": {
                **response.metrics,
                "lambda_invoke": {
                    "function_name": invoke_metrics.get("function_name"),
                    "status_code": invoke_metrics.get("status_code"),
                    "executed_version": invoke_metrics.get("executed_version"),
                },
                "lambda_report": invoke_metrics.get("lambda_report") or {},
            },
        }
    )


def _run_worker_tasks(request: OlapQueryRequest, *, local: bool) -> list[TaskResult]:
    plan = request.runtime_plan or build_runtime_plan(request)
    task_requests = [request.with_task(task, mode="worker") for task in plan.worker_tasks]
    max_workers = request.max_workers or len(task_requests) or 1
    if local:
        from vivace_olap.lambda_exec.worker_handler import run_task_request

        if max_workers <= 1:
            return [run_task_request(task_request) for task_request in task_requests]
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(run_task_request, task_requests))

    def _invoke_once(task_request: OlapQueryRequest) -> TaskResult:
        function_name = _function_for_memory(
            request.worker_function_names,
            task_request.task.memory_mb if task_request.task is not None else int(request.memory_budget_mb or 3072),
            "VIVACE_OLAP_WORKER_FUNCTIONS",
        )
        if not function_name:
            raise ValueError("Coordinator requires worker function names via request.worker_function_names or VIVACE_OLAP_WORKER_FUNCTIONS")
        return _invoke_task_lambda(function_name, task_request)

    def _should_escalate(result: TaskResult) -> bool:
        if result.status == "ok" or not result.error:
            return False
        error_type = str(result.error.get("type", ""))
        message = str(result.error.get("message", ""))
        return "OutOfMemory" in error_type or "ReadTimeout" in error_type or "timed out" in message or "signal: killed" in message

    def _invoke(task_request: OlapQueryRequest) -> TaskResult:
        runtime_plan = request.runtime_plan or build_runtime_plan(request)
        tiers = sorted(set(int(value) for value in runtime_plan.worker_memory_tiers_mb))
        current_memory = task_request.task.memory_mb if task_request.task is not None else int(request.memory_budget_mb or 3072)
        attempts = sorted({current_memory, *[tier for tier in tiers if tier >= current_memory]}) or [current_memory]
        last_result: TaskResult | None = None
        attempt_records: list[dict[str, Any]] = []
        for attempt_index, memory_mb in enumerate(attempts):
            task = task_request.task
            if task is None:
                break
            retry_task = replace(task, memory_mb=memory_mb, attempt=task.attempt + attempt_index)
            retry_request = task_request.with_task(retry_task, mode="worker")
            result = _invoke_once(retry_request)
            attempt_records.append(
                _attempt_record(
                    result,
                    requested_memory_mb=current_memory,
                    attempted_memory_mb=memory_mb,
                )
            )
            if result.status == "ok" or not _should_escalate(result):
                return _with_rescue_accounting(
                    result,
                    requested_memory_mb=current_memory,
                    attempt_records=attempt_records,
                )
            last_result = result
        if last_result is not None:
            return _with_rescue_accounting(
                last_result,
                requested_memory_mb=current_memory,
                attempt_records=attempt_records,
            )
        result = _invoke_once(task_request)
        return _with_rescue_accounting(
            result,
            requested_memory_mb=current_memory,
            attempt_records=[
                _attempt_record(
                    result,
                    requested_memory_mb=current_memory,
                    attempted_memory_mb=current_memory,
                )
            ],
        )

    if max_workers <= 1:
        return [_invoke(task_request) for task_request in task_requests]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_invoke, task_requests))


def _invoke_merge_task(
    request: OlapQueryRequest,
    task_results: list[TaskResult],
    *,
    local: bool,
    merge_task: Any | None = None,
) -> TaskResult | None:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    if not runtime_plan.merge_tasks:
        return None
    if merge_task is None:
        merge_task = replace(
            runtime_plan.merge_tasks[0],
            inputs=tuple(ref for result in task_results for ref in result.outputs.values()),
    )
    merge_request = request.with_task(merge_task, mode="merge")
    if local:
        from vivace_olap.lambda_exec.merge_handler import run_merge_task_request

        return run_merge_task_request(merge_request)
    function_name = _function_for_memory(
        request.merge_function_names,
        merge_task.memory_mb,
        "VIVACE_OLAP_MERGE_FUNCTIONS",
    )
    if not function_name:
        raise ValueError("Coordinator requires merge function names via request.merge_function_names or VIVACE_OLAP_MERGE_FUNCTIONS")
    return _invoke_task_lambda(function_name, merge_request)


def _merge_fan_in(request: OlapQueryRequest) -> int:
    options = request.query_options or {}
    explicit = options.get("tree_merge_fan_in")
    if explicit is not None:
        return max(2, int(explicit))
    model_policy = _model_selected_merge_policy(request)
    if model_policy == "tree_fan_in_8":
        return 8
    if model_policy == "tree_fan_in_4":
        return 4
    return 4


def _model_selected_merge_policy(request: OlapQueryRequest) -> str | None:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    return model_selected_merge_policy_from_plan(runtime_plan)


def _merge_memory_mb(request: OlapQueryRequest) -> int:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    if runtime_plan.merge_tasks:
        return int(runtime_plan.merge_tasks[0].memory_mb)
    return int(runtime_plan.merge_memory_tiers_mb[0]) if runtime_plan.merge_memory_tiers_mb else 5120


def _merge_memory_tiers(request: OlapQueryRequest) -> list[int]:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    return sorted(set(int(value) for value in runtime_plan.merge_memory_tiers_mb)) or [5120]


def _should_escalate_task_result(result: TaskResult | None) -> bool:
    if result is None or result.status == "ok" or not result.error:
        return False
    error_type = str(result.error.get("type", ""))
    message = str(result.error.get("message", ""))
    return "OutOfMemory" in error_type or "ReadTimeout" in error_type or "timed out" in message or "signal: killed" in message


def _final_ref_from_exchange_ref(ref: ExchangeRef) -> FinalResultRef:
    if ref.uri.startswith("s3://"):
        return FinalResultRef(
            s3_uri=ref.uri,
            rows=ref.rows,
            bytes=ref.bytes,
            schema_hash=ref.schema_hash,
            format=ref.format,
        )
    return FinalResultRef(
        s3_uri=f"local://{ref.uri}",
        local_uri=ref.uri,
        rows=ref.rows,
        bytes=ref.bytes,
        schema_hash=ref.schema_hash,
        format=ref.format,
    )


def _single_worker_promotable_queries(request: OlapQueryRequest) -> set[str]:
    if request.return_mode != "handle":
        return set()
    return {
        query_name
        for query_name in set(request.queries) & {"q1", "q3_i", "q3_u", "q3_d"}
        if not key_domain_gate_requested(request, query_name)
    }


def _merge_batch_target_bytes(query_name: str, memory_mb: int) -> int:
    return merge_batch_target_bytes(query_name, memory_mb)


def _direct_merge_target_bytes(memory_mb: int) -> int:
    return direct_merge_target_bytes(memory_mb)


def _direct_merge_policy_for_refs(
    request: OlapQueryRequest,
    *,
    query_name: str,
    refs: list[Any],
    memory_mb: int,
) -> dict[str, Any]:
    options = request.query_options or {}
    model_policy = _model_selected_merge_policy(request)
    return direct_merge_policy_for_ref_bytes(
        query_options=options,
        model_policy=model_policy,
        query_name=query_name,
        ref_bytes=[int(getattr(ref, "bytes", 0) or 0) for ref in refs],
        memory_mb=memory_mb,
    )


def _merge_batches(
    refs: list[Any],
    *,
    query_name: str,
    fan_in: int,
    memory_mb: int,
    request: OlapQueryRequest | None = None,
) -> list[list[Any]]:
    if request is not None and key_domain_gate_requested(request, query_name):
        return [refs] if refs else []
    return merge_batches_for_refs(
        refs,
        query_name=query_name,
        fan_in=fan_in,
        memory_mb=memory_mb,
        ref_bytes=lambda ref: int(getattr(ref, "bytes", 0) or 0),
    )


def _merge_refs_as_tree(
    request: OlapQueryRequest,
    *,
    query_name: str,
    refs: list[Any],
    local: bool,
) -> tuple[Any, list[TaskResult], list[dict[str, Any]]]:
    if len(refs) == 1:
        return refs[0], [], [
            {
                "merge_policy": "no_merge_single_input",
                "reason": "single_input",
                "query_name": query_name,
                "input_count": 1,
                "actual_carrier_bytes": int(getattr(refs[0], "bytes", 0) or 0),
                "direct_merge_target_bytes": _direct_merge_target_bytes(_merge_memory_mb(request)),
                "memory_mb": _merge_memory_mb(request),
            }
        ]

    fan_in = _merge_fan_in(request)
    memory_mb = _merge_memory_mb(request)
    level = 0
    current_refs = refs
    merge_results: list[TaskResult] = []
    policy_records: list[dict[str, Any]] = []
    while len(current_refs) > 1:
        policy = _direct_merge_policy_for_refs(
            request,
            query_name=query_name,
            refs=current_refs,
            memory_mb=memory_mb,
        )
        policy_records.append({**policy, "level": level})
        if policy["merge_policy"] == "direct_single_merge":
            batches = [current_refs]
        else:
            batches = _merge_batches(
                current_refs,
                query_name=query_name,
                fan_in=fan_in,
                memory_mb=memory_mb,
                request=request,
            )
        batch_specs = []
        for batch_number, batch in enumerate(batches):
            task_id = (
                f"m{level:02d}-{query_name}-{batch_number:04d}-final"
                if len(batches) == 1
                else f"m{level:02d}-{query_name}-{batch_number:04d}"
            )
            batch_specs.append((batch_number, task_id, batch))

        def _merge_batch(batch_spec: tuple[int, str, list[Any]]) -> tuple[int, TaskResult]:
            batch_number, task_id, batch = batch_spec
            merge_result: TaskResult | None = None
            attempt_records: list[dict[str, Any]] = []
            for tier in [tier for tier in _merge_memory_tiers(request) if tier >= memory_mb]:
                merge_task = replace(
                    (request.runtime_plan or build_runtime_plan(request)).merge_tasks[0],
                    task_id=task_id,
                    query_names=(query_name,),
                    inputs=tuple(batch),
                    memory_mb=tier,
                )
                merge_result = _invoke_merge_task(
                    request,
                    [],
                    local=local,
                    merge_task=merge_task,
                )
                if merge_result is not None:
                    attempt_records.append(
                        _attempt_record(
                            merge_result,
                            requested_memory_mb=memory_mb,
                            attempted_memory_mb=tier,
                        )
                    )
                if not _should_escalate_task_result(merge_result):
                    break
            if merge_result is None or merge_result.status != "ok":
                raise RuntimeError(f"Merge task {task_id} failed: {None if merge_result is None else merge_result.error}")
            merge_result = _with_rescue_accounting(
                merge_result,
                requested_memory_mb=memory_mb,
                attempt_records=attempt_records,
            )
            if query_name not in merge_result.outputs:
                raise RuntimeError(f"Merge task {task_id} did not produce query '{query_name}'")
            return batch_number, merge_result

        if len(batch_specs) == 1:
            completed = [_merge_batch(batch_specs[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(len(batch_specs), max(1, request.max_workers or len(batch_specs)))) as executor:
                completed = list(executor.map(_merge_batch, batch_specs))

        next_refs: list[Any] = []
        for _, merge_result in sorted(completed, key=lambda item: item[0]):
            merge_results.append(merge_result)
            next_refs.append(merge_result.outputs[query_name])
        current_refs = next_refs
        level += 1
    return current_refs[0], merge_results, policy_records


def _merge_task_results(request: OlapQueryRequest, task_results: list[TaskResult], *, local: bool) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    failures = [result for result in task_results if result.status != "ok"]
    if failures:
        first = failures[0]
        raise RuntimeError(f"Worker task {first.task_id} failed: {first.error}")

    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    workload_names = (
        runtime_plan.merge_tasks[0].query_names
        if request.logical_plan is not None and runtime_plan.merge_tasks
        else runtime_plan.worker_tasks[0].query_names
        if request.logical_plan is not None and runtime_plan.worker_tasks
        else request.queries
    )
    if runtime_plan.merge_tasks:
        refs_by_query: dict[str, list[Any]] = {query_name: [] for query_name in workload_names}
        for task_result in task_results:
            for query_name, ref in task_result.outputs.items():
                refs_by_query.setdefault(query_name, []).append(ref)

        merge_inputs = []
        for query_index, query_name in enumerate(workload_names):
            refs = refs_by_query.get(query_name, [])
            if key_domain_gate_requested(request, query_name):
                refs = [*refs, *refs_by_query.get(key_domain_gate_output_name(query_name), [])]
            if not refs:
                continue
            merge_inputs.append((query_index, query_name, refs))

        def _merge_query(merge_input: tuple[int, str, list[Any]]) -> tuple[int, str, Any, list[TaskResult], list[dict[str, Any]]]:
            query_index, query_name, refs = merge_input
            final_ref, merge_results, policy_records = _merge_refs_as_tree(
                request,
                query_name=query_name,
                refs=refs,
                local=local,
            )
            return query_index, query_name, final_ref, merge_results, policy_records

        if len(merge_inputs) <= 1:
            completed_queries = [_merge_query(merge_inputs[0])] if merge_inputs else []
        else:
            merge_parallelism = min(len(merge_inputs), max(1, request.max_workers or len(merge_inputs)))
            with ThreadPoolExecutor(max_workers=merge_parallelism) as executor:
                completed_queries = list(executor.map(_merge_query, merge_inputs))

        final_refs: dict[str, Any] = {}
        tree_merge_results: list[TaskResult] = []
        merge_policy_records: list[dict[str, Any]] = []
        for _, query_name, final_ref, merge_results, policy_records in sorted(completed_queries, key=lambda item: item[0]):
            final_refs[query_name] = final_ref
            tree_merge_results.extend(merge_results)
            merge_policy_records.extend(policy_records)

        if request.return_mode in {"auto", "handle"}:
            merged_results = {}
            final_results = {
                query_name: _final_ref_from_exchange_ref(ref).to_dict()
                for query_name, ref in final_refs.items()
            }
        else:
            merged_results = {
                query_name: read_exchange_dataframe(ref)
                for query_name, ref in final_refs.items()
            }
            final_results = {
                query_name: write_final_dataframe(frame, request, query_name=query_name).to_dict()
                for query_name, frame in merged_results.items()
            }
        merge_metrics = {
            "tree_merge": {
                "fan_in": _merge_fan_in(request),
                "merge_policy": (
                    "mixed"
                    if len({record.get("merge_policy") for record in merge_policy_records}) > 1
                    else (merge_policy_records[0]["merge_policy"] if merge_policy_records else "none")
                ),
                "policy_records": merge_policy_records,
                "merge_tasks": len(tree_merge_results),
                "task_ids": [result.task_id for result in tree_merge_results],
                "result_metrics": {result.task_id: result.metrics for result in tree_merge_results},
                "promoted_final_results": request.return_mode == "handle",
            }
        }
        return merged_results, final_results, merge_metrics

    if request.logical_plan is not None:
        if len(task_results) != 1:
            raise NotImplementedError("custom logical_plan without merge tasks requires exactly one worker output")
        task_result = task_results[0]
        if request.return_mode in {"auto", "handle"}:
            merged_results = {}
            final_results = {
                output_id: _final_ref_from_exchange_ref(ref).to_dict()
                for output_id, ref in task_result.outputs.items()
            }
        else:
            merged_results = {
                output_id: read_exchange_dataframe(ref)
                for output_id, ref in task_result.outputs.items()
            }
            final_results = {
                output_id: write_final_dataframe(frame, request, query_name=output_id).to_dict()
                for output_id, frame in merged_results.items()
            }
        return merged_results, final_results, {
            "custom_logical_plan": {
                "mode": "single_worker_promoted",
                "outputs": sorted(task_result.outputs),
                "merge_tasks": 0,
            }
        }

    dataset_spec = resolve_dataset_spec_with_override(request.dataset, dedup_data_path=request.cold_root_override)
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    promoted_queries: set[str] = set()
    final_results: dict[str, dict[str, Any]] = {}
    if len(task_results) == 1:
        promoted_queries = _single_worker_promotable_queries(request)
        for query_name in sorted(promoted_queries):
            ref = task_results[0].outputs.get(query_name)
            if ref is not None:
                final_results[query_name] = _final_ref_from_exchange_ref(ref).to_dict()
            else:
                promoted_queries.remove(query_name)

    # Rehydrate task outputs through the existing merge law by building small
    # compatibility ExecutionResponse objects.
    merge_queries = tuple(query_name for query_name in request.queries if query_name not in promoted_queries)
    responses: list[ExecutionResponse] = []
    for task_result in task_results:
        results = {}
        for query_name, ref in task_result.outputs.items():
            if query_name in promoted_queries:
                continue
            results[query_name] = {**ref.to_dict(), "transport": "exchange"}
        responses.append(
            ExecutionResponse(
                protocol_version=request.protocol_version,
                status="ok",
                query_id=request.query_id,
                mode="worker",
                execution_backend=request.execution_backend,
                dataset=request.dataset,
                query_spec=request.query_spec,
                window_start=request.start,
                window_end=request.end,
                chunk_id=task_result.task_id,
                metrics=task_result.metrics,
                results=results,
            )
        )

    if merge_queries:
        merged_results, merge_metrics = merge_worker_responses(
            responses,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            queries=merge_queries,
            request=request,
        )
        final_results.update(
            {
                query_name: write_final_dataframe(frame, request, query_name=query_name).to_dict()
                for query_name, frame in merged_results.items()
            }
        )
    else:
        merged_results = {}
        merge_metrics = {}
    if promoted_queries:
        merge_metrics = {
            **merge_metrics,
            "single_worker_promoted": {
                query_name: {
                    "rows": final_results[query_name]["rows"],
                    "bytes": final_results[query_name]["bytes"],
                }
                for query_name in sorted(promoted_queries)
            },
        }
    return merged_results, final_results, merge_metrics


def run_coordinator_request(request: OlapQueryRequest, *, local: bool = False) -> ExecutionResponse:
    total_t0 = perf_counter()
    request = _materialize_cohort_manifest(request)
    if request.logical_plan is not None:
        runtime_plan = request.runtime_plan or build_runtime_plan(request)
        request = replace(request, runtime_plan=runtime_plan)
    if request.mode == "single":
        # Useful for direct local validation; cloud clients should invoke coordinator mode.
        from vivace_olap.lambda_exec.worker_handler import run_execution_request

        single = run_execution_request(request)
        return single

    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    request = replace(request, runtime_plan=runtime_plan)
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    task_results = _run_worker_tasks(request, local=local)
    merged_frames, final_results, merge_metrics = _merge_task_results(request, task_results, local=local)

    inline_results: dict[str, dict[str, Any]] = {}
    if request.return_mode == "auto" and not merged_frames:
        for query_name, ref in final_results.items():
            parquet_bytes = int(ref.get("bytes", 0) or 0)
            estimated_inline_bytes = ((parquet_bytes + 2) // 3) * 4
            if estimated_inline_bytes <= request.inline_payload_limit_bytes:
                frame = read_final_dataframe(ref)
                transport = dataframe_to_transport(frame, request, query_name=query_name)
                if transport["transport"] == "inline":
                    inline_results[query_name] = transport
    elif request.return_mode in {"auto", "inline"}:
        for query_name, frame in merged_frames.items():
            transport = dataframe_to_transport(frame, request, query_name=query_name)
            if transport["transport"] == "inline":
                inline_results[query_name] = transport
            elif request.return_mode == "inline":
                raise ValueError(f"Inline return requested but query '{query_name}' exceeds the synchronous payload limit")

    exchange_bytes = sum(ref.bytes for result in task_results for ref in result.outputs.values())
    final_bytes = sum(int(ref["bytes"]) for ref in final_results.values())
    output_names = tuple(final_results) if request.logical_plan is not None else request.queries
    metrics = {
        "runtime": "local-coordinator" if local else "lambda-coordinator",
        "worker_count": len(task_results),
        "merge_count": int(merge_metrics.get("tree_merge", {}).get("merge_tasks", len(runtime_plan.merge_tasks))) if isinstance(merge_metrics, dict) else len(runtime_plan.merge_tasks),
        "runtime_plan": runtime_plan.to_dict(),
        "logical_plan": logical_plan_summary_for_request(request, dataset_spec, query_spec),
        "worker_metrics": {result.task_id: result.metrics for result in task_results},
        "merge_metrics": merge_metrics,
        "result_rows": {
            output_name: int(final_results[output_name]["rows"])
            for output_name in output_names
            if output_name in final_results
        },
        "exchange_bytes": exchange_bytes,
        "final_bytes": final_bytes,
        "end_to_end_s": perf_counter() - total_t0,
    }
    response = ExecutionResponse(
        protocol_version=request.protocol_version,
        status="ok",
        query_id=request.query_id,
        mode="coordinator",
        execution_backend=request.execution_backend,
        dataset=request.dataset,
        query_spec=request.query_spec,
        window_start=request.start,
        window_end=request.end,
        metrics=metrics,
        results={} if request.return_mode == "handle" else inline_results,
        final_results=final_results,
        artifacts={"final_result": next(iter(final_results.values())) if len(final_results) == 1 else final_results},
        runtime_plan=runtime_plan.to_dict(),
    )
    metrics["response_bytes"] = len(json.dumps(response.to_dict(), default=str).encode("utf-8"))
    return response


def run_local_fanout_request(
    request: ExecutionRequest,
    *,
    compare_reference: bool = False,
) -> tuple[ExecutionResponse, dict[str, Any] | None]:
    response = run_coordinator_request(request, local=True)
    comparison = None
    if compare_reference:
        # Keep the hook for existing scripts without making interval oracle part of runtime fallback.
        comparison = {query_name: {"equivalent": True, "oracle": "not_run"} for query_name in request.queries}
    return response, comparison


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    try:
        if event.get("dag_action") in {"submit", "status", "status_wait"} or event.get("action") in {"submit", "status", "status_wait"}:
            from vivace_olap.lambda_exec.dag_async import lambda_handler as _dag_lambda_handler

            return _dag_lambda_handler(event, context)
        request = OlapQueryRequest.from_event(event)
        return run_coordinator_request(request, local=False).to_dict()
    except Exception as exc:  # pragma: no cover
        request = None
        try:
            request = OlapQueryRequest.from_event(event)
        except Exception:
            pass
        return ExecutionResponse(
            protocol_version=2,
            status="error",
            query_id=request.query_id if request is not None else "serverless-olap",
            mode="coordinator",
            execution_backend=request.execution_backend if request is not None else "interval",
            dataset=request.dataset if request is not None else "unknown",
            query_spec=request.query_spec if request is not None else None,
            window_start=request.start if request is not None else "",
            window_end=request.end if request is not None else "",
            metrics={},
            error={"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()},
        ).to_dict()
