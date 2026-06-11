"""Local harnesses for serverless OLAP experiments."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import polars as pl

from vivace_olap.core.config import resolve_dataset_spec, resolve_query_spec
from vivace_olap.lambda_exec.coordinator import plan_execution_chunks, run_coordinator_request
from vivace_olap.lambda_exec.custom_logical_plan import (
    compare_custom_logical_plan_outputs,
    compute_custom_logical_plan_reference,
)
from vivace_olap.lambda_exec.engine import compute_query_results
from vivace_olap.lambda_exec.io import load_transport_dataframe, read_final_dataframe, serialize_dataframe
from vivace_olap.lambda_exec.merge import compare_result_sets as compare_runtime_result_sets
from vivace_olap.lambda_exec.protocol import ExecutionRequest, ExecutionResponse
from vivace_olap.ir import logical_plan_from_dict
from vivace_olap.paths import REPO_ROOT
from vivace_olap.serverless_lab.artifacts import to_jsonable
from vivace_olap.serverless_lab.contracts import compare_query_frames, contract_summaries, merge_query_frames


DEFAULT_WORKER_MODULE = "vivace_olap.serverless_lab.worker_cli"


@dataclass(frozen=True)
class ReferenceBundle:
    dataset_id: str
    query_spec_id: str
    build_stats: dict[str, Any]
    query_metrics: dict[str, Any]
    results: dict[str, pl.DataFrame]
    elapsed_s: float
    trial_maxrss_kb: int | None


def default_worker_command(worker_module: str = DEFAULT_WORKER_MODULE) -> list[str]:
    return ["uv", "run", "python", "-m", worker_module]


def _compact_result_transport(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "transport": result.get("transport"),
        "format": result.get("format"),
        "rows": result.get("rows"),
        "serialized_bytes": result.get("serialized_bytes"),
        "inline_payload_bytes": result.get("inline_payload_bytes"),
        "local_path": result.get("local_path"),
        "s3_key": result.get("s3_key"),
        "spill": result.get("transport") in {"local", "s3"},
    }


def _summarize_response(response: ExecutionResponse) -> dict[str, Any]:
    return {
        "status": response.status,
        "query_id": response.query_id,
        "mode": response.mode,
        "dataset": response.dataset,
        "query_spec": response.query_spec,
        "window_start": response.window_start,
        "window_end": response.window_end,
        "chunk_id": response.chunk_id,
        "metrics": response.metrics,
        "results": {
            query_name: _compact_result_transport(result)
            for query_name, result in response.results.items()
        },
        "error": response.error,
    }


def _dataframe_payload_summary(frame: pl.DataFrame) -> dict[str, Any]:
    payload = serialize_dataframe(frame)
    inline_payload_bytes = ((len(payload) + 2) // 3) * 4
    return {
        "rows": frame.height,
        "serialized_bytes": len(payload),
        "inline_payload_bytes": inline_payload_bytes,
        "estimated_size_mb": frame.estimated_size("mb"),
    }


def _frame_map_from_response(
    response: ExecutionResponse,
    queries: tuple[str, ...],
) -> dict[str, pl.DataFrame]:
    return {
        query_name: load_transport_dataframe(response.results[query_name])
        for query_name in queries
        if query_name in response.results
    }


def _coordinator_frame_map_from_response(
    response: ExecutionResponse,
    queries: tuple[str, ...],
) -> dict[str, pl.DataFrame]:
    frames: dict[str, pl.DataFrame] = {}
    for query_name in queries:
        if query_name in response.final_results:
            frames[query_name] = read_final_dataframe(response.final_results[query_name])
        elif query_name in response.results:
            frames[query_name] = load_transport_dataframe(response.results[query_name])
    return frames


def _request_output_names(request: ExecutionRequest) -> tuple[str, ...]:
    if request.logical_plan is None:
        return request.queries
    return tuple(logical_plan_from_dict(request.logical_plan).outputs)


def _worker_env(worker_env: dict[str, str] | None) -> dict[str, str]:
    env = os.environ.copy()
    if worker_env:
        env.update(worker_env)
    src_path = str(REPO_ROOT / "src")
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries = existing_pythonpath.split(os.pathsep)
        if src_path not in pythonpath_entries:
            env["PYTHONPATH"] = os.pathsep.join([src_path, existing_pythonpath])
    else:
        env["PYTHONPATH"] = src_path
    return env


@contextmanager
def _temporary_env(overrides: dict[str, str] | None):
    if not overrides:
        yield
        return
    prior = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _build_process_error_response(
    request: ExecutionRequest,
    *,
    returncode: int,
    stdout: str,
    stderr: str,
) -> ExecutionResponse:
    return ExecutionResponse(
        protocol_version=request.protocol_version,
        status="error",
        query_id=request.query_id,
        mode=request.mode,
        execution_backend=request.execution_backend,
        dataset=request.dataset,
        query_spec=request.query_spec,
        window_start=request.execution_start,
        window_end=request.execution_end,
        chunk_id=request.chunk_id if request.mode == "worker" else None,
        metrics={},
        results={},
        error={
            "type": "SubprocessFailure",
            "message": f"worker subprocess exited with code {returncode}",
            "stdout_tail": stdout[-4000:],
            "stderr_tail": stderr[-4000:],
        },
    )


def run_subprocess_request(
    request: ExecutionRequest,
    *,
    worker_command: list[str] | None = None,
    worker_module: str = DEFAULT_WORKER_MODULE,
    worker_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    command = list(worker_command) if worker_command is not None else default_worker_command(worker_module)

    with tempfile.TemporaryDirectory(prefix="serverless_lab_") as tmpdir:
        request_path = os.path.join(tmpdir, "request.json")
        response_path = os.path.join(tmpdir, "response.json")
        with open(request_path, "w") as handle:
            handle.write(json.dumps(request.to_dict(), indent=2))

        t0 = perf_counter()
        completed = subprocess.run(
            command + ["--request-file", request_path, "--output", response_path],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=_worker_env(worker_env),
            check=False,
        )
        elapsed_s = perf_counter() - t0

        payload: dict[str, Any] | None = None
        if os.path.exists(response_path):
            with open(response_path) as handle:
                payload = json.load(handle)

    if payload is None:
        response = _build_process_error_response(
            request,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
        payload = response.to_dict()
        payload["trial_maxrss_kb"] = None
    else:
        response = ExecutionResponse.from_dict(payload)

    return {
        "request": request.to_dict(),
        "response": response,
        "response_summary": _summarize_response(response),
        "wall_time_s": elapsed_s,
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
        "trial_maxrss_kb": payload.get("trial_maxrss_kb"),
    }


def prepare_reference_bundle(request: ExecutionRequest) -> ReferenceBundle:
    reference_request = ExecutionRequest.from_dict(
        {
            **request.to_dict(),
            "mode": "single",
        }
    )
    t0 = perf_counter()
    dataset_spec, query_spec, _, build_stats, reference_results, query_metrics = compute_query_results(
        reference_request,
        partial_mode=False,
    )
    return ReferenceBundle(
        dataset_id=dataset_spec.id,
        query_spec_id=query_spec.id,
        build_stats=build_stats,
        query_metrics=query_metrics,
        results=reference_results,
        elapsed_s=perf_counter() - t0,
        trial_maxrss_kb=None,
    )


def prepare_subprocess_reference_bundle(
    request: ExecutionRequest,
    *,
    worker_command: list[str] | None = None,
    worker_module: str = DEFAULT_WORKER_MODULE,
    worker_env: dict[str, str] | None = None,
) -> ReferenceBundle:
    single_request = ExecutionRequest.from_dict({**request.to_dict(), "mode": "single"})
    worker_run = run_subprocess_request(
        single_request,
        worker_command=worker_command,
        worker_module=worker_module,
        worker_env=worker_env,
    )
    response: ExecutionResponse = worker_run["response"]
    if response.status != "ok":
        raise RuntimeError(f"Reference subprocess failed: {response.error}")
    dataset_spec = resolve_dataset_spec(single_request.dataset)
    query_spec = resolve_query_spec(dataset_spec, single_request.query_spec)
    return ReferenceBundle(
        dataset_id=dataset_spec.id,
        query_spec_id=query_spec.id,
        build_stats=response.metrics.get("build_intervals", {}),
        query_metrics=response.metrics.get("queries", {}),
        results=_frame_map_from_response(response, single_request.queries),
        elapsed_s=worker_run["wall_time_s"],
        trial_maxrss_kb=worker_run["trial_maxrss_kb"],
    )


def _worker_runs_to_frames(
    worker_runs: list[dict[str, Any]],
    queries: tuple[str, ...],
) -> dict[str, list[pl.DataFrame]]:
    frames_by_query: dict[str, list[pl.DataFrame]] = {query_name: [] for query_name in queries}
    for worker_run in worker_runs:
        response: ExecutionResponse = worker_run["response"]
        if response.status != "ok":
            continue
        for query_name, frame in _frame_map_from_response(response, queries).items():
            frames_by_query[query_name].append(frame)
    return frames_by_query


def _query_spill_summary(worker_runs: list[dict[str, Any]], queries: tuple[str, ...]) -> tuple[list[str], dict[str, int]]:
    spilled_queries: set[str] = set()
    spill_counts: dict[str, int] = {query_name: 0 for query_name in queries}
    for worker_run in worker_runs:
        response: ExecutionResponse = worker_run["response"]
        for query_name, result in response.results.items():
            if result.get("transport") in {"local", "s3"}:
                spilled_queries.add(query_name)
                spill_counts[query_name] = spill_counts.get(query_name, 0) + 1
    return sorted(spilled_queries), spill_counts


def _merged_spill_queries(
    merged_frames: dict[str, pl.DataFrame],
    *,
    inline_payload_limit_bytes: int,
) -> list[str]:
    spill_queries: list[str] = []
    for query_name, frame in merged_frames.items():
        payload_summary = _dataframe_payload_summary(frame)
        if payload_summary["inline_payload_bytes"] > inline_payload_limit_bytes:
            spill_queries.append(query_name)
    return sorted(spill_queries)


def _all_queries_exact(comparison: dict[str, Any] | None, queries: tuple[str, ...]) -> bool | None:
    if comparison is None:
        return None
    return all(bool(comparison.get(query_name, {}).get("equivalent")) for query_name in queries)


def run_single_reference(
    request: ExecutionRequest,
    *,
    worker_command: list[str] | None = None,
    worker_module: str = DEFAULT_WORKER_MODULE,
    worker_env: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    single_request = ExecutionRequest.from_dict({**request.to_dict(), "mode": "single"})
    worker_run = run_subprocess_request(
        single_request,
        worker_command=worker_command,
        worker_module=worker_module,
        worker_env=worker_env,
    )
    response: ExecutionResponse = worker_run["response"]
    dataset_spec = resolve_dataset_spec(single_request.dataset)
    query_spec = resolve_query_spec(dataset_spec, single_request.query_spec)
    spilled_queries, spill_counts = _query_spill_summary([worker_run], single_request.queries)

    artifact = {
        "schema_version": 1,
        "lab_mode": "single-reference",
        "request": single_request.to_dict(),
        "contracts": contract_summaries(single_request.queries, dataset_spec, query_spec),
        "summary": {
            "status": response.status,
            "end_to_end_s": worker_run["wall_time_s"],
            "trial_maxrss_kb": worker_run["trial_maxrss_kb"],
            "query_rows": {query_name: result.get("rows") for query_name, result in response.results.items()},
            "spilled_queries": spilled_queries,
            "spill_counts": spill_counts,
        },
        "worker_run": worker_run["response_summary"],
    }

    csv_rows = [
        {
            "lab_mode": "single-reference",
            "dataset": single_request.dataset,
            "query_spec": single_request.query_spec or query_spec.id,
            "start": single_request.start,
            "end": single_request.end,
            "queries": ",".join(single_request.queries),
            "chunk_count": 1,
            "max_workers": 1,
            "inline_payload_limit_bytes": single_request.inline_payload_limit_bytes,
            "status": response.status,
            "all_queries_exact": "",
            "end_to_end_s": worker_run["wall_time_s"],
            "worker_time_s": worker_run["wall_time_s"],
            "merge_time_s": 0.0,
            "reference_time_s": "",
            "reference_compare_s": "",
            "reference_trial_maxrss_kb": worker_run["trial_maxrss_kb"],
            "peak_worker_rss_kb": worker_run["trial_maxrss_kb"],
            "spilled_queries": ",".join(spilled_queries),
            "spill_counts": spill_counts,
        }
    ]
    return to_jsonable(artifact), csv_rows


def run_coordinator_local(
    request: ExecutionRequest,
    *,
    compare_reference: bool = False,
    worker_env: dict[str, str] | None = None,
    reference_bundle: ReferenceBundle | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the same coordinator/worker/merge code path used by Lambda, locally."""
    coordinator_request = ExecutionRequest.from_dict({**request.to_dict(), "mode": "coordinator"})
    dataset_spec = resolve_dataset_spec(coordinator_request.dataset)
    query_spec = resolve_query_spec(dataset_spec, coordinator_request.query_spec)
    chunks = plan_execution_chunks(
        coordinator_request.start,
        coordinator_request.end,
        strategy=coordinator_request.chunking_strategy or "monthly",
    )

    total_t0 = perf_counter()
    with _temporary_env(worker_env):
        response = run_coordinator_request(coordinator_request, local=True)
    runtime_end_to_end_s = perf_counter() - total_t0

    actual_frames = (
        _coordinator_frame_map_from_response(response, _request_output_names(coordinator_request))
        if response.status == "ok"
        else {}
    )

    reference_summary = None
    comparison = None
    comparison_all_equivalent = None
    reference_compare_s = None
    if compare_reference and response.status == "ok":
        reference_t0 = perf_counter()
        if coordinator_request.logical_plan is not None:
            with _temporary_env(worker_env):
                custom_reference = compute_custom_logical_plan_reference(coordinator_request)
            custom_comparison = compare_custom_logical_plan_outputs(actual_frames, custom_reference)
            comparison = custom_comparison["comparison"]
            comparison_all_equivalent = bool(custom_comparison["all_equivalent"])
            reference_summary = {
                "dataset": custom_reference.dataset_spec.id,
                "query_spec": custom_reference.query_spec.id,
                "elapsed_s": custom_comparison["reference_metrics"].get("build_intervals", {}).get("elapsed_s"),
                "trial_maxrss_kb": None,
                "build_stats": custom_comparison["reference_metrics"].get("build_intervals", {}),
                "query_metrics": custom_comparison["reference_metrics"],
                "query_rows": {
                    output_id: frame.height
                    for output_id, frame in custom_reference.outputs.items()
                },
                "logical_plan": custom_comparison["reference_metrics"].get("logical_plan"),
                "extra_actual_outputs": custom_comparison["extra_actual_outputs"],
            }
        else:
            with _temporary_env(worker_env):
                bundle = reference_bundle or prepare_reference_bundle(coordinator_request)
            reference_summary = {
                "dataset": bundle.dataset_id,
                "query_spec": bundle.query_spec_id,
                "elapsed_s": bundle.elapsed_s,
                "trial_maxrss_kb": bundle.trial_maxrss_kb,
                "build_stats": bundle.build_stats,
                "query_metrics": bundle.query_metrics,
                "query_rows": {
                    query_name: frame.height
                    for query_name, frame in bundle.results.items()
                    if query_name in coordinator_request.queries
                },
            }
            comparison = compare_runtime_result_sets(
                actual_frames,
                bundle.results,
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                queries=coordinator_request.queries,
                request=coordinator_request,
            )
            comparison_all_equivalent = _all_queries_exact(comparison, coordinator_request.queries)
        reference_compare_s = perf_counter() - reference_t0

    metrics = response.metrics or {}
    output_names = _request_output_names(coordinator_request)
    artifact = {
        "schema_version": 1,
        "lab_mode": "coordinator-local",
        "request": coordinator_request.to_dict(),
        "contracts": contract_summaries(coordinator_request.queries, dataset_spec, query_spec),
        "chunk_count": len(chunks),
        "compare_reference": compare_reference,
        "summary": {
            "status": response.status,
            "worker_count": metrics.get("worker_count"),
            "merge_count": metrics.get("merge_count"),
            "end_to_end_s": metrics.get("end_to_end_s", runtime_end_to_end_s),
            "wall_time_s": runtime_end_to_end_s,
            "reference_time_s": reference_summary["elapsed_s"] if reference_summary else None,
            "reference_compare_s": reference_compare_s,
            "reference_trial_maxrss_kb": reference_summary["trial_maxrss_kb"] if reference_summary else None,
            "all_queries_exact": comparison_all_equivalent,
            "final_rows": {
                output_name: result.get("rows")
                for output_name, result in response.final_results.items()
            },
            "inline_rows": {
                output_name: result.get("rows")
                for output_name, result in response.results.items()
            },
        },
        "response": response.to_dict(),
        "runtime_plan": metrics.get("runtime_plan"),
        "reference": reference_summary,
        "comparison": comparison,
    }

    csv_rows = [
        {
            "lab_mode": "coordinator-local",
            "dataset": coordinator_request.dataset,
            "query_spec": coordinator_request.query_spec or query_spec.id,
            "start": coordinator_request.start,
            "end": coordinator_request.end,
            "queries": ",".join(output_names),
            "chunk_count": len(chunks),
            "max_workers": coordinator_request.max_workers or len(chunks) or 1,
            "inline_payload_limit_bytes": coordinator_request.inline_payload_limit_bytes,
            "status": response.status,
            "all_queries_exact": artifact["summary"]["all_queries_exact"],
            "end_to_end_s": artifact["summary"]["end_to_end_s"],
            "worker_time_s": "",
            "merge_time_s": "",
            "reference_time_s": artifact["summary"]["reference_time_s"],
            "reference_compare_s": artifact["summary"]["reference_compare_s"],
            "reference_trial_maxrss_kb": artifact["summary"]["reference_trial_maxrss_kb"],
            "peak_worker_rss_kb": "",
            "spilled_queries": "",
            "spill_counts": {},
        }
    ]
    return to_jsonable(artifact), csv_rows


def run_fanout_local(
    request: ExecutionRequest,
    *,
    compare_reference: bool = False,
    worker_command: list[str] | None = None,
    worker_module: str = DEFAULT_WORKER_MODULE,
    worker_env: dict[str, str] | None = None,
    reference_bundle: ReferenceBundle | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    coordinator_request = ExecutionRequest.from_dict({**request.to_dict(), "mode": "coordinator"})
    dataset_spec = resolve_dataset_spec(coordinator_request.dataset)
    query_spec = resolve_query_spec(dataset_spec, coordinator_request.query_spec)
    chunks = plan_execution_chunks(
        coordinator_request.start,
        coordinator_request.end,
        strategy=coordinator_request.chunking_strategy or "monthly",
    )
    worker_requests = [coordinator_request.with_chunk(chunk) for chunk in chunks]
    max_workers = coordinator_request.max_workers or len(worker_requests) or 1

    total_t0 = perf_counter()
    worker_t0 = perf_counter()
    if max_workers == 1:
        worker_runs = [
            run_subprocess_request(
                worker_request,
                worker_command=worker_command,
                worker_module=worker_module,
                worker_env=worker_env,
            )
            for worker_request in worker_requests
        ]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            worker_runs = list(
                executor.map(
                    lambda worker_request: run_subprocess_request(
                        worker_request,
                        worker_command=worker_command,
                        worker_module=worker_module,
                        worker_env=worker_env,
                    ),
                    worker_requests,
                )
            )
    worker_time_s = perf_counter() - worker_t0

    failed_runs = [worker_run for worker_run in worker_runs if worker_run["response"].status != "ok"]
    if failed_runs:
        first_failure = failed_runs[0]["response_summary"]
        artifact = {
            "schema_version": 1,
            "lab_mode": "fanout-local",
            "request": coordinator_request.to_dict(),
            "contracts": contract_summaries(coordinator_request.queries, dataset_spec, query_spec),
            "chunk_count": len(chunks),
            "compare_reference": compare_reference,
            "summary": {
                "status": "error",
                "worker_time_s": worker_time_s,
                "merge_time_s": 0.0,
                "end_to_end_s": perf_counter() - total_t0,
                "worker_failures": len(failed_runs),
            },
            "worker_runs": [worker_run["response_summary"] for worker_run in worker_runs],
            "error": {"first_failure": first_failure},
        }
        csv_rows = [
            {
                "lab_mode": "fanout-local",
                "dataset": coordinator_request.dataset,
                "query_spec": coordinator_request.query_spec or query_spec.id,
                "start": coordinator_request.start,
                "end": coordinator_request.end,
                "queries": ",".join(coordinator_request.queries),
                "chunk_count": len(chunks),
                "max_workers": max_workers,
                "inline_payload_limit_bytes": coordinator_request.inline_payload_limit_bytes,
                "status": "error",
                "all_queries_exact": "",
                "end_to_end_s": artifact["summary"]["end_to_end_s"],
                "worker_time_s": worker_time_s,
                "merge_time_s": 0.0,
                "reference_time_s": "",
                "reference_compare_s": "",
                "peak_worker_rss_kb": max(
                    (worker_run["trial_maxrss_kb"] or 0) for worker_run in worker_runs
                ),
                "spilled_queries": "",
                "spill_counts": {},
            }
        ]
        return to_jsonable(artifact), csv_rows

    merge_t0 = perf_counter()
    frames_by_query = _worker_runs_to_frames(worker_runs, coordinator_request.queries)
    merged_frames, merge_metrics = merge_query_frames(
        frames_by_query,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        queries=coordinator_request.queries,
    )
    merge_time_s = perf_counter() - merge_t0
    runtime_end_to_end_s = perf_counter() - total_t0

    reference_summary = None
    comparison = None
    reference_compare_s = None
    if compare_reference:
        reference_t0 = perf_counter()
        bundle = reference_bundle or prepare_subprocess_reference_bundle(
            coordinator_request,
            worker_command=worker_command,
            worker_module=worker_module,
            worker_env=worker_env,
        )
        reference_summary = {
            "dataset": bundle.dataset_id,
            "query_spec": bundle.query_spec_id,
            "elapsed_s": bundle.elapsed_s,
            "trial_maxrss_kb": bundle.trial_maxrss_kb,
            "build_stats": bundle.build_stats,
            "query_metrics": bundle.query_metrics,
            "query_rows": {
                query_name: frame.height
                for query_name, frame in bundle.results.items()
                if query_name in coordinator_request.queries
            },
        }
        comparison = compare_query_frames(
            merged_frames,
            bundle.results,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            queries=coordinator_request.queries,
        )
        reference_compare_s = perf_counter() - reference_t0

    worker_spilled_queries, spill_counts = _query_spill_summary(worker_runs, coordinator_request.queries)
    merged_spilled_queries = _merged_spill_queries(
        merged_frames,
        inline_payload_limit_bytes=coordinator_request.inline_payload_limit_bytes,
    )
    spilled_queries = sorted(set(worker_spilled_queries) | set(merged_spilled_queries))
    artifact = {
        "schema_version": 1,
        "lab_mode": "fanout-local",
        "request": coordinator_request.to_dict(),
        "contracts": contract_summaries(coordinator_request.queries, dataset_spec, query_spec),
        "chunk_count": len(chunks),
        "compare_reference": compare_reference,
        "summary": {
            "status": "ok",
            "worker_count": len(worker_runs),
            "worker_time_s": worker_time_s,
            "merge_time_s": merge_time_s,
            "end_to_end_s": runtime_end_to_end_s,
            "reference_time_s": reference_summary["elapsed_s"] if reference_summary else None,
            "reference_compare_s": reference_compare_s,
            "reference_trial_maxrss_kb": reference_summary["trial_maxrss_kb"] if reference_summary else None,
            "all_queries_exact": _all_queries_exact(comparison, coordinator_request.queries),
            "spilled_queries": spilled_queries,
            "worker_spilled_queries": worker_spilled_queries,
            "merged_spill_queries": merged_spilled_queries,
            "spill_counts": spill_counts,
            "peak_worker_rss_kb": max((worker_run["trial_maxrss_kb"] or 0) for worker_run in worker_runs),
            "merged_rows": {query_name: frame.height for query_name, frame in merged_frames.items()},
            "merged_payloads": {
                query_name: _dataframe_payload_summary(frame)
                for query_name, frame in merged_frames.items()
            },
        },
        "worker_runs": [worker_run["response_summary"] | {"wall_time_s": worker_run["wall_time_s"], "trial_maxrss_kb": worker_run["trial_maxrss_kb"]} for worker_run in worker_runs],
        "merge_metrics": merge_metrics,
        "reference": reference_summary,
        "comparison": comparison,
    }

    csv_rows = [
        {
            "lab_mode": "fanout-local",
            "dataset": coordinator_request.dataset,
            "query_spec": coordinator_request.query_spec or query_spec.id,
            "start": coordinator_request.start,
            "end": coordinator_request.end,
            "queries": ",".join(coordinator_request.queries),
            "chunk_count": len(chunks),
            "max_workers": max_workers,
            "inline_payload_limit_bytes": coordinator_request.inline_payload_limit_bytes,
            "status": "ok",
            "all_queries_exact": artifact["summary"]["all_queries_exact"],
            "end_to_end_s": artifact["summary"]["end_to_end_s"],
            "worker_time_s": worker_time_s,
            "merge_time_s": merge_time_s,
            "reference_time_s": artifact["summary"]["reference_time_s"],
            "reference_compare_s": artifact["summary"]["reference_compare_s"],
            "reference_trial_maxrss_kb": artifact["summary"]["reference_trial_maxrss_kb"],
            "peak_worker_rss_kb": artifact["summary"]["peak_worker_rss_kb"],
            "spilled_queries": ",".join(spilled_queries),
            "spill_counts": spill_counts,
        }
    ]
    return to_jsonable(artifact), csv_rows


def run_scaling_sweep(
    request: ExecutionRequest,
    *,
    concurrency_values: list[int],
    compare_reference: bool = False,
    worker_command: list[str] | None = None,
    worker_module: str = DEFAULT_WORKER_MODULE,
    worker_env: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base_request = ExecutionRequest.from_dict({**request.to_dict(), "mode": "coordinator"})
    reference_bundle = None
    if compare_reference:
        reference_bundle = prepare_subprocess_reference_bundle(
            base_request,
            worker_command=worker_command,
            worker_module=worker_module,
            worker_env=worker_env,
        )
    sweep: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for concurrency in concurrency_values:
        artifact, rows = run_fanout_local(
            ExecutionRequest.from_dict({**base_request.to_dict(), "max_workers": concurrency}),
            compare_reference=compare_reference,
            worker_command=worker_command,
            worker_module=worker_module,
            worker_env=worker_env,
            reference_bundle=reference_bundle,
        )
        sweep.append(
            {
                "max_workers": concurrency,
                "summary": artifact["summary"],
                "merge_metrics": artifact.get("merge_metrics"),
                "comparison": artifact.get("comparison"),
            }
        )
        csv_rows.extend(
            [
                row | {"sweep_max_workers": concurrency, "lab_mode": "scaling-sweep-point"}
                for row in rows
            ]
        )

    artifact = {
        "schema_version": 1,
        "lab_mode": "scaling-sweep",
        "request": base_request.to_dict(),
        "compare_reference": compare_reference,
        "chunk_count": len(
            plan_execution_chunks(
                base_request.start,
                base_request.end,
                strategy=base_request.chunking_strategy or "monthly",
            )
        ),
        "reference": {
            "dataset": reference_bundle.dataset_id,
            "query_spec": reference_bundle.query_spec_id,
            "elapsed_s": reference_bundle.elapsed_s,
            "trial_maxrss_kb": reference_bundle.trial_maxrss_kb,
            "build_stats": reference_bundle.build_stats,
            "query_metrics": reference_bundle.query_metrics,
        } if reference_bundle else None,
        "sweep": sweep,
    }
    return to_jsonable(artifact), csv_rows
