"""AWS Lambda entrypoint for OLAP merge tasks."""

from __future__ import annotations

import traceback
from time import perf_counter
from typing import Any

from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.lambda_exec.io import write_exchange_dataframe
from vivace_olap.lambda_exec.merge import merge_worker_responses
from vivace_olap.lambda_exec.protocol import ExecutionResponse, OlapQueryRequest, TaskResult


def run_merge_task_request(request: OlapQueryRequest) -> TaskResult:
    task_start = perf_counter()
    if request.task is None or request.task.kind != "merge":
        raise ValueError("merge mode requires a merge TaskSpec")

    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)

    responses: list[ExecutionResponse] = []
    for ref in request.task.inputs:
        if ref.query_name is None:
            raise ValueError(f"Merge input {ref.uri} is missing query_name")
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
                chunk_id=ref.task_id,
                metrics={},
                results={ref.query_name: {**ref.to_dict(), "transport": "exchange"}},
            )
        )

    algebra_start = perf_counter()
    merged_results, merge_metrics = merge_worker_responses(
        responses,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        queries=request.task.query_names,
        request=request,
        finalize_q2=request.task.task_id.endswith("-final"),
    )
    merge_metrics["algebra_seconds"] = perf_counter() - algebra_start

    outputs = {}
    write_metrics = {}
    for query_name, frame in merged_results.items():
        write_start = perf_counter()
        outputs[query_name] = write_exchange_dataframe(
            frame,
            request,
            task_id=request.task.task_id,
            query_name=query_name,
        )
        write_metrics[query_name] = {
            "rows": frame.height,
            "bytes": outputs[query_name].bytes,
            "seconds": perf_counter() - write_start,
        }
    merge_metrics["write"] = write_metrics
    merge_metrics["end_to_end_seconds"] = perf_counter() - task_start
    return TaskResult(
        protocol_version=request.protocol_version,
        status="ok",
        query_id=request.query_id,
        task_id=request.task.task_id,
        kind="merge",
        outputs=outputs,
        metrics={
            "merge_metrics": merge_metrics,
            "result_rows": {name: frame.height for name, frame in merged_results.items()},
        },
    )


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    request = None
    try:
        request = OlapQueryRequest.from_event(event)
        return run_merge_task_request(request).to_dict()
    except Exception as exc:  # pragma: no cover
        return TaskResult(
            protocol_version=2,
            status="error",
            query_id=request.query_id if request is not None else "serverless-olap",
            task_id=request.task.task_id if request is not None and request.task is not None else "merge",
            kind="merge",
            outputs={},
            metrics={},
            error={"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()},
        ).to_dict()
