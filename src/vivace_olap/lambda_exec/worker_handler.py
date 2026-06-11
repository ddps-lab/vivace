"""AP-seeded replay worker entrypoint for the OLAP Lambda runtime."""

from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Any

from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.lambda_exec.custom_logical_plan import execute_custom_logical_plan_request
from vivace_olap.lambda_exec.engine import compute_query_results
from vivace_olap.lambda_exec.io import dataframe_to_transport, write_exchange_dataframe
from vivace_olap.lambda_exec.logical_plan import logical_plan_summary_for_request
from vivace_olap.lambda_exec.merge import merge_worker_responses
from vivace_olap.lambda_exec.protocol import ExecutionRequest, ExecutionResponse, TaskResult
from vivace_olap.lambda_exec.replay import replay_request_to_carriers


def _explicit_single_carrier_replay_requested(request: ExecutionRequest) -> bool:
    if request.mode != "single" or request.execution_backend != "interval":
        return False
    options = request.query_options or {}
    if options.get("carrier_replay") is False:
        return False
    return options.get("carrier_replay") is True or options.get("transition_replay") is True


def _validate_single_carrier_replay_request(request: ExecutionRequest) -> None:
    if any(query.startswith("aq_") for query in request.queries):
        raise ValueError("single-mode carrier replay does not support aligned queries; use coordinator mode")
    options = request.query_options or {}
    q2_options = options.get("q2") if isinstance(options.get("q2"), dict) else {}
    if "q2" in request.queries and q2_options.get("bucket_by") is not None:
        raise ValueError("single-mode carrier replay does not support bucketed q2; use coordinator mode")


def _run_single_carrier_execution_request(request: ExecutionRequest) -> ExecutionResponse:
    _validate_single_carrier_replay_request(request)
    total_t0 = perf_counter()
    carrier_set = replay_request_to_carriers(request, partial_mode=True)
    partial_results = {
        query_name: dataframe_to_transport(frame, request, query_name=query_name)
        for query_name, frame in carrier_set.carriers.items()
    }
    partial_response = ExecutionResponse(
        protocol_version=request.protocol_version,
        status="ok",
        query_id=request.query_id,
        mode="worker",
        execution_backend=request.execution_backend,
        dataset=carrier_set.dataset_id,
        query_spec=carrier_set.query_spec_id,
        window_start=request.execution_start,
        window_end=request.execution_end,
        chunk_id=request.chunk_id,
        metrics=carrier_set.metrics,
        results=partial_results,
    )

    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    merged_results, merge_metrics = merge_worker_responses(
        [partial_response],
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        queries=request.queries,
        request=request,
    )
    transported: dict[str, dict[str, Any]] = {}
    peak_result_rows = 0
    for query_name, frame in merged_results.items():
        transported[query_name] = dataframe_to_transport(frame, request, query_name=query_name)
        peak_result_rows = max(peak_result_rows, frame.height)

    metrics = {
        **carrier_set.metrics,
        "merge_metrics": merge_metrics,
        "peak_result_rows": peak_result_rows,
        "result_rows": {query_name: frame.height for query_name, frame in merged_results.items()},
        "logical_plan": logical_plan_summary_for_request(request, dataset_spec, query_spec),
        "end_to_end_s": perf_counter() - total_t0,
        "single_mode_planned_replay": True,
    }
    return ExecutionResponse(
        protocol_version=request.protocol_version,
        status="ok",
        query_id=request.query_id,
        mode=request.mode,
        execution_backend=request.execution_backend,
        dataset=carrier_set.dataset_id,
        query_spec=carrier_set.query_spec_id,
        window_start=request.execution_start,
        window_end=request.execution_end,
        chunk_id=None,
        metrics=metrics,
        results=transported,
    )


def _custom_logical_plan_execution_label(request: ExecutionRequest) -> str:
    stage_dag = (request.query_options or {}).get("custom_logical_plan_stage_dag")
    if isinstance(stage_dag, dict) and stage_dag.get("enabled"):
        return "stage_dag_worker_segment"
    return "single_worker_only"


def _run_custom_logical_plan_execution_request(request: ExecutionRequest) -> ExecutionResponse:
    total_t0 = perf_counter()
    execution = execute_custom_logical_plan_request(
        request,
        execution_mode="lambda_single_interval_basis",
    )
    transported: dict[str, dict[str, Any]] = {}
    peak_result_rows = 0
    for output_id, frame in execution.outputs.items():
        transported[output_id] = dataframe_to_transport(frame, request, query_name=output_id)
        peak_result_rows = max(peak_result_rows, frame.height)

    metrics = {
        **execution.metrics,
        "peak_result_rows": peak_result_rows,
        "end_to_end_s": perf_counter() - total_t0,
        "replay_mode": "ap_seeded_custom_logical_plan_single_worker",
        "custom_logical_plan_execution": _custom_logical_plan_execution_label(request),
    }
    return ExecutionResponse(
        protocol_version=request.protocol_version,
        status="ok",
        query_id=request.query_id,
        mode=request.mode,
        execution_backend=request.execution_backend,
        dataset=execution.dataset_spec.id,
        query_spec=execution.query_spec.id,
        window_start=request.execution_start,
        window_end=request.execution_end,
        chunk_id=request.chunk_id if request.mode in {"worker", "merge"} else None,
        metrics=metrics,
        results=transported,
    )


def run_execution_request(request: ExecutionRequest) -> ExecutionResponse:
    if request.logical_plan is not None:
        return _run_custom_logical_plan_execution_request(request)
    if _explicit_single_carrier_replay_requested(request):
        return _run_single_carrier_execution_request(request)

    total_t0 = perf_counter()
    partial_mode = request.mode == "worker"
    compute_t0 = perf_counter()
    dataset_spec, query_spec, intervals, build_stats, results, query_metrics = compute_query_results(
        request,
        partial_mode=partial_mode,
    )
    compute_time_s = perf_counter() - compute_t0

    transported: dict[str, dict[str, Any]] = {}
    transport_metrics: dict[str, dict[str, Any]] = {}
    peak_result_rows = 0
    transport_total_s = 0.0
    for query_name, frame in results.items():
        transport_t0 = perf_counter()
        transported[query_name] = dataframe_to_transport(frame, request, query_name=query_name)
        transport_time_s = perf_counter() - transport_t0
        transport_total_s += transport_time_s
        transport = transported[query_name]
        transport_metrics[query_name] = {
            "time_s": transport_time_s,
            "rows": frame.height,
            "bytes": int(transport.get("bytes", transport.get("serialized_bytes", 0)) or 0),
            "inline_payload_bytes": int(transport.get("inline_payload_bytes", 0) or 0),
            "transport": transport.get("transport", ""),
        }
        peak_result_rows = max(peak_result_rows, frame.height)

    interval_size_t0 = perf_counter()
    peak_interval_mb = intervals.estimated_size("mb")
    interval_size_time_s = perf_counter() - interval_size_t0

    result_rows_t0 = perf_counter()
    result_rows = {query_name: frame.height for query_name, frame in results.items()}
    result_rows_time_s = perf_counter() - result_rows_t0

    logical_plan_t0 = perf_counter()
    logical_plan = logical_plan_summary_for_request(request, dataset_spec, query_spec)
    logical_plan_time_s = perf_counter() - logical_plan_t0

    carry_in_time_s = float(build_stats.get("carry_in", {}).get("time", 0.0) or 0.0)
    in_range_time_s = float(build_stats.get("in_range", {}).get("time", 0.0) or 0.0)
    build_intervals_time_s = float(build_stats.get("build_intervals", {}).get("time", 0.0) or 0.0)
    input_read_build_time_s = carry_in_time_s + in_range_time_s + build_intervals_time_s
    query_operator_total_s = sum(
        float(metric.get("time_s", 0.0) or 0.0)
        for metric in query_metrics.values()
        if isinstance(metric, dict)
    )
    compute_unattributed_s = max(compute_time_s - input_read_build_time_s - query_operator_total_s, 0.0)
    measured_inside_handler_s = (
        compute_time_s
        + transport_total_s
        + interval_size_time_s
        + result_rows_time_s
        + logical_plan_time_s
    )
    timing_breakdown = {
        "compute_query_results_s": compute_time_s,
        "input_read_build_s": input_read_build_time_s,
        "query_operator_total_s": query_operator_total_s,
        "compute_unattributed_s": compute_unattributed_s,
        "transport_total_s": transport_total_s,
        "interval_size_s": interval_size_time_s,
        "result_rows_s": result_rows_time_s,
        "logical_plan_summary_s": logical_plan_time_s,
        "measured_inside_handler_s": measured_inside_handler_s,
    }

    metrics = {
        "execution_backend": request.execution_backend,
        "carry_in": build_stats.get("carry_in"),
        "in_range": build_stats.get("in_range"),
        "build_intervals": build_stats.get("build_intervals"),
        "queries": query_metrics,
        "transport": transport_metrics,
        "peak_result_rows": peak_result_rows,
        "peak_interval_mb": peak_interval_mb,
        "result_rows": result_rows,
        "logical_plan": logical_plan,
        "timing_breakdown": timing_breakdown,
        "end_to_end_s": perf_counter() - total_t0,
        "replay_mode": "ap_seeded_interval_replay",
    }
    return ExecutionResponse(
        protocol_version=request.protocol_version,
        status="ok",
        query_id=request.query_id,
        mode=request.mode,
        execution_backend=request.execution_backend,
        dataset=dataset_spec.id,
        query_spec=query_spec.id,
        window_start=request.execution_start,
        window_end=request.execution_end,
        chunk_id=request.chunk_id if request.mode in {"worker", "merge"} else None,
        metrics=metrics,
        results=transported,
    )


def run_task_request(request: ExecutionRequest) -> TaskResult:
    total_t0 = perf_counter()
    if request.logical_plan is not None:
        execution = execute_custom_logical_plan_request(
            request,
            execution_mode="lambda_worker_interval_basis",
        )
        write_metrics: dict[str, Any] = {}

        def _write_custom_output(item: tuple[str, Any]) -> tuple[str, Any, dict[str, Any]]:
            output_id, frame = item
            write_t0 = perf_counter()
            ref = write_exchange_dataframe(
                frame,
                request,
                task_id=request.chunk_id,
                query_name=output_id,
            )
            return output_id, ref, {
                "rows": frame.height,
                "bytes": ref.bytes,
                "time_s": perf_counter() - write_t0,
            }

        items = list(execution.outputs.items())
        if len(items) <= 1:
            written = [_write_custom_output(item) for item in items]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(items))) as executor:
                written = list(executor.map(_write_custom_output, items))
        outputs = {}
        for output_id, ref, metrics in written:
            outputs[output_id] = ref
            write_metrics[output_id] = metrics
        return TaskResult(
            protocol_version=request.protocol_version,
            status="ok",
            query_id=request.query_id,
            task_id=request.chunk_id,
            kind="worker",
            outputs=outputs,
            metrics={
                "dataset": execution.dataset_spec.id,
                "query_spec": execution.query_spec.id,
                "window_start": request.execution_start,
                "window_end": request.execution_end,
                **execution.metrics,
                "result_rows": {output_id: frame.height for output_id, frame in execution.outputs.items()},
                "exchange_bytes": sum(ref.bytes for ref in outputs.values()),
                "write_outputs": write_metrics,
                "end_to_end_s": perf_counter() - total_t0,
                "replay_mode": "ap_seeded_custom_logical_plan_single_worker",
                "custom_logical_plan_execution": _custom_logical_plan_execution_label(request),
            },
        )
    carrier_set = replay_request_to_carriers(request, partial_mode=True)
    results = carrier_set.carriers
    write_metrics: dict[str, Any] = {}

    def _write_output(item: tuple[str, Any]) -> tuple[str, Any, dict[str, Any]]:
        query_name, frame = item
        write_t0 = perf_counter()
        ref = write_exchange_dataframe(
            frame,
            request,
            task_id=request.chunk_id,
            query_name=query_name,
        )
        return query_name, ref, {
            "rows": frame.height,
            "bytes": ref.bytes,
            "time_s": perf_counter() - write_t0,
        }

    items = list(results.items())
    if len(items) <= 1:
        written = [_write_output(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(items))) as executor:
            written = list(executor.map(_write_output, items))
    outputs = {}
    for query_name, ref, metrics in written:
        outputs[query_name] = ref
        write_metrics[query_name] = metrics
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    return TaskResult(
        protocol_version=request.protocol_version,
        status="ok",
        query_id=request.query_id,
        task_id=request.chunk_id,
        kind="worker",
        outputs=outputs,
        metrics={
            "dataset": carrier_set.dataset_id,
            "query_spec": carrier_set.query_spec_id,
            "window_start": request.execution_start,
            "window_end": request.execution_end,
            **carrier_set.metrics,
            "logical_plan": logical_plan_summary_for_request(request, dataset_spec, query_spec),
            "result_rows": {query_name: frame.height for query_name, frame in results.items()},
            "exchange_bytes": sum(ref.bytes for ref in outputs.values()),
            "write_outputs": write_metrics,
            "end_to_end_s": perf_counter() - total_t0,
        },
    )


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    if event.get("lambada_like_action"):
        from vivace_olap.lambda_exec.lambada_like import lambda_handler as _lambada_like_handler

        return _lambada_like_handler(event, context)
    if event.get("dag_action") == "worker" or event.get("action") == "worker" or "Records" in event:
        from vivace_olap.lambda_exec.dag_async import lambda_handler as _dag_lambda_handler

        return _dag_lambda_handler(event, context)
    try:
        request = ExecutionRequest.from_event(event)
        if request.task is not None:
            response_payload = run_task_request(request).to_dict()
        else:
            response = run_execution_request(request)
            response_t0 = perf_counter()
            response_payload = response.to_dict()
            response_to_dict_s = perf_counter() - response_t0
            metrics = response_payload.get("metrics")
            if isinstance(metrics, dict):
                timing = metrics.setdefault("timing_breakdown", {})
                if isinstance(timing, dict):
                    timing["handler_response_to_dict_s"] = response_to_dict_s
        return response_payload
    except Exception as exc:  # pragma: no cover - exercised by runtime failures
        request = None
        try:
            request = ExecutionRequest.from_event(event)
        except Exception:
            pass
        response = ExecutionResponse(
            protocol_version=2,
            status="error",
            query_id=request.query_id if request is not None else "serverless-olap",
            mode=request.mode if request is not None else "worker",
            execution_backend=request.execution_backend if request is not None else "interval",
            dataset=request.dataset if request is not None else "unknown",
            query_spec=request.query_spec if request is not None else None,
            window_start=request.execution_start if request is not None else "",
            window_end=request.execution_end if request is not None else "",
            chunk_id=request.chunk_id if request is not None else None,
            metrics={},
            results={},
            error={"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()},
        )
        return response.to_dict()
