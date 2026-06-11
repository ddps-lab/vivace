"""Local durable-DAG prototype for the OLAP Lambda runtime.

This module keeps the existing worker compute and merge laws intact, but routes
worker completion through an explicit local barrier store so duplicate commit
and stage completion semantics can be tested without AWS SQS/DynamoDB backends.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.lambda_exec.io import dataframe_to_transport, read_final_dataframe
from vivace_olap.lambda_exec.logical_plan import logical_plan_summary_for_request
from vivace_olap.lambda_exec.planner import build_runtime_plan
from vivace_olap.lambda_exec.protocol import ExecutionResponse, ExchangeRef, OlapQueryRequest, TaskResult
from vivace_olap.lambda_exec.worker_handler import run_task_request


@dataclass(frozen=True)
class TaskCommit:
    job_id: str
    stage_id: str
    task_id: str
    attempt: int
    status: str
    outputs: dict[str, ExchangeRef]
    metrics: dict[str, Any]
    error: dict[str, Any] | None = None


@dataclass
class StageBarrier:
    job_id: str
    stage_id: str
    expected_task_count: int
    commits: dict[str, TaskCommit] = field(default_factory=dict)
    scheduled_next_stage: bool = False

    @property
    def completed_task_count(self) -> int:
        return len(self.commits)

    @property
    def complete(self) -> bool:
        return self.completed_task_count == self.expected_task_count


class LocalBarrierStore:
    """In-memory barrier store with commit-once task semantics."""

    def __init__(self) -> None:
        self._barriers: dict[tuple[str, str], StageBarrier] = {}
        self.duplicate_commit_count = 0

    def create_stage(self, *, job_id: str, stage_id: str, expected_task_count: int) -> StageBarrier:
        key = (job_id, stage_id)
        if key in self._barriers:
            raise ValueError(f"Stage barrier already exists: {job_id}/{stage_id}")
        barrier = StageBarrier(
            job_id=job_id,
            stage_id=stage_id,
            expected_task_count=expected_task_count,
        )
        self._barriers[key] = barrier
        return barrier

    def get_stage(self, *, job_id: str, stage_id: str) -> StageBarrier:
        return self._barriers[(job_id, stage_id)]

    def commit_task_once(self, commit: TaskCommit) -> bool:
        barrier = self.get_stage(job_id=commit.job_id, stage_id=commit.stage_id)
        if commit.task_id in barrier.commits:
            self.duplicate_commit_count += 1
            return False
        barrier.commits[commit.task_id] = commit
        return True

    def mark_next_stage_scheduled_once(self, *, job_id: str, stage_id: str) -> bool:
        barrier = self.get_stage(job_id=job_id, stage_id=stage_id)
        if barrier.scheduled_next_stage:
            return False
        if not barrier.complete:
            raise ValueError(f"Stage is not complete: {job_id}/{stage_id}")
        barrier.scheduled_next_stage = True
        return True

    def to_metrics(self) -> dict[str, Any]:
        stages = {}
        for (job_id, stage_id), barrier in self._barriers.items():
            stages[f"{job_id}/{stage_id}"] = {
                "expected_task_count": barrier.expected_task_count,
                "completed_task_count": barrier.completed_task_count,
                "complete": barrier.complete,
                "scheduled_next_stage": barrier.scheduled_next_stage,
            }
        return {
            "stage_count": len(self._barriers),
            "duplicate_commit_count": self.duplicate_commit_count,
            "stages": stages,
        }


class LocalTaskQueue:
    """Simple FIFO queue used by the local DAG runner tests."""

    def __init__(self) -> None:
        self._items: list[Any] = []

    def enqueue(self, item: Any) -> None:
        self._items.append(item)

    def drain(self) -> list[Any]:
        items = list(self._items)
        self._items.clear()
        return items

    def __len__(self) -> int:
        return len(self._items)


def _task_result_from_commit(commit: TaskCommit) -> TaskResult:
    return TaskResult(
        protocol_version=2,
        status=commit.status,
        query_id=commit.job_id,
        task_id=commit.task_id,
        kind="worker",
        outputs=commit.outputs,
        metrics=commit.metrics,
        error=commit.error,
    )


def _ordered_worker_results(worker_tasks: tuple[Any, ...], barrier: StageBarrier) -> list[TaskResult]:
    results: list[TaskResult] = []
    for task in worker_tasks:
        if task.task_id not in barrier.commits:
            raise RuntimeError(f"Missing commit for worker task {task.task_id}")
        results.append(_task_result_from_commit(barrier.commits[task.task_id]))
    return results


def run_local_dag_request(
    request: OlapQueryRequest,
    *,
    barrier_store: LocalBarrierStore | None = None,
    task_queue: LocalTaskQueue | None = None,
) -> ExecutionResponse:
    """Run a request through a local durable-DAG compatibility path.

    This path intentionally reuses the current worker function and merge laws.
    The behavior under test is the local job/stage barrier around worker
    completion.
    """

    from vivace_olap.lambda_exec.coordinator import _materialize_cohort_manifest, _merge_task_results

    total_t0 = perf_counter()
    request = _materialize_cohort_manifest(request)
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    request = OlapQueryRequest.from_dict({**request.to_dict(), "runtime_plan": runtime_plan.to_dict()})
    if request.mode == "single":
        raise ValueError("local DAG runtime expects coordinator/fanout mode, not single mode")

    barrier_store = barrier_store or LocalBarrierStore()
    task_queue = task_queue or LocalTaskQueue()
    worker_stage_id = "stage-000-worker"
    barrier_store.create_stage(
        job_id=request.query_id,
        stage_id=worker_stage_id,
        expected_task_count=len(runtime_plan.worker_tasks),
    )

    for task in runtime_plan.worker_tasks:
        task_queue.enqueue(task)

    worker_t0 = perf_counter()
    for task in task_queue.drain():
        task_request = request.with_task(task, mode="worker")
        result = run_task_request(task_request)
        barrier_store.commit_task_once(
            TaskCommit(
                job_id=request.query_id,
                stage_id=worker_stage_id,
                task_id=task.task_id,
                attempt=task.attempt,
                status=result.status,
                outputs=result.outputs,
                metrics=result.metrics,
                error=result.error,
            )
        )
    worker_stage_s = perf_counter() - worker_t0

    worker_barrier = barrier_store.get_stage(job_id=request.query_id, stage_id=worker_stage_id)
    if not worker_barrier.complete:
        raise RuntimeError(
            f"Worker stage incomplete: {worker_barrier.completed_task_count}/"
            f"{worker_barrier.expected_task_count}"
        )
    barrier_store.mark_next_stage_scheduled_once(job_id=request.query_id, stage_id=worker_stage_id)
    task_results = _ordered_worker_results(runtime_plan.worker_tasks, worker_barrier)

    merge_t0 = perf_counter()
    merged_frames, final_results, merge_metrics = _merge_task_results(request, task_results, local=True)
    merge_stage_s = perf_counter() - merge_t0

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

    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    exchange_bytes = sum(ref.bytes for result in task_results for ref in result.outputs.values())
    final_bytes = sum(int(ref["bytes"]) for ref in final_results.values())
    output_names = tuple(final_results) if request.logical_plan is not None else request.queries
    metrics = {
        "runtime": "local-durable-dag",
        "worker_count": len(task_results),
        "merge_count": int(merge_metrics.get("tree_merge", {}).get("merge_tasks", len(runtime_plan.merge_tasks)))
        if isinstance(merge_metrics, dict)
        else len(runtime_plan.merge_tasks),
        "runtime_plan": runtime_plan.to_dict(),
        "logical_plan": logical_plan_summary_for_request(request, dataset_spec, query_spec),
        "worker_metrics": {result.task_id: result.metrics for result in task_results},
        "merge_metrics": merge_metrics,
        "dag_metrics": {
            **barrier_store.to_metrics(),
            "worker_stage_s": worker_stage_s,
            "merge_stage_s": merge_stage_s,
        },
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

