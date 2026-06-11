"""Local serverless-lab harness for isolated fan-out and scaling studies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import polars as pl

from vivace_olap.core.config import resolve_dataset_spec, resolve_query_spec
from vivace_olap.lambda_exec.coordinator import plan_ap_month_chunks
from vivace_olap.lambda_exec.io import dataframe_to_transport, load_transport_dataframe
from vivace_olap.lambda_exec.protocol import DEFAULT_INLINE_PAYLOAD_LIMIT_BYTES, ExecutionRequest
from vivace_olap.serverless_lab.artifacts import (
    append_csv_rows,
    build_note_path,
    build_raw_json_path,
    build_summary_csv_path,
    default_stamp,
    write_json,
    write_markdown,
)
from vivace_olap.serverless_lab.contracts import compare_query_results, describe_contracts, merge_query_results
from vivace_olap.serverless_lab.subprocess_runner import SubprocessExecutionResult, run_execution_subprocess


@dataclass(frozen=True)
class ArtifactOptions:
    stamp: str
    tag: str | None = None
    raw_output: Path | None = None
    summary_csv: Path | None = None
    note_output: Path | None = None


def _load_response_frames(response_payload: dict[str, Any], queries: tuple[str, ...]) -> dict[str, pl.DataFrame]:
    frames: dict[str, pl.DataFrame] = {}
    for query_name in queries:
        if query_name in response_payload["results"]:
            frames[query_name] = load_transport_dataframe(response_payload["results"][query_name])
    return frames


def _build_request(
    *,
    mode: str,
    dataset: str,
    start: str,
    end: str,
    query_id: str,
    query_spec: str | None,
    queries: list[str] | None,
    instance_types: list[str] | None,
    regions: list[str] | None,
    local_spill_dir: str | None,
    inline_payload_limit_bytes: int,
    max_workers: int | None,
) -> ExecutionRequest:
    return ExecutionRequest.from_dict(
        {
            "mode": mode,
            "dataset": dataset,
            "query_id": query_id,
            "query_spec": query_spec,
            "queries": queries,
            "start": start,
            "end": end,
            "instance_types": instance_types,
            "regions": regions,
            "local_spill_dir": local_spill_dir,
            "inline_payload_limit_bytes": inline_payload_limit_bytes,
            "max_workers": max_workers,
        }
    )


def _compact_result_metrics(results: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        query_name: {
            "transport": result.get("transport"),
            "rows": result.get("rows"),
            "serialized_bytes": result.get("serialized_bytes"),
            "inline_payload_bytes": result.get("inline_payload_bytes"),
            "local_path": result.get("local_path"),
            "s3_key": result.get("s3_key"),
        }
        for query_name, result in results.items()
    }


def _spilled_queries(results: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(
        query_name
        for query_name, result in results.items()
        if result.get("transport") not in {None, "inline"}
    )


def _max_serialized_bytes(results: dict[str, dict[str, Any]]) -> int:
    return max((int(result.get("serialized_bytes") or 0) for result in results.values()), default=0)


def _all_exact(comparison: dict[str, Any] | None) -> bool | None:
    if comparison is None:
        return None
    return all(bool(entry.get("equivalent")) for entry in comparison.values())


def _summary_row(
    *,
    kind: str,
    dataset: str,
    start: str,
    end: str,
    queries: tuple[str, ...],
    chunk_count: int,
    max_workers: int | None,
    inline_payload_limit_bytes: int,
    response_results: dict[str, dict[str, Any]],
    response_metrics: dict[str, Any],
    comparison: dict[str, Any] | None,
    max_worker_rss_kb: int | None,
    reference_rss_kb: int | None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "dataset": dataset,
        "start": start,
        "end": end,
        "queries": ",".join(queries),
        "chunk_count": chunk_count,
        "max_workers": max_workers,
        "inline_payload_limit_bytes": inline_payload_limit_bytes,
        "end_to_end_s": response_metrics.get("end_to_end_s"),
        "worker_time_s": response_metrics.get("worker_time_s"),
        "merge_time_s": response_metrics.get("merge_time_s"),
        "max_serialized_bytes": _max_serialized_bytes(response_results),
        "spilled_queries": ",".join(_spilled_queries(response_results)),
        "exact_all": _all_exact(comparison),
        "max_worker_trial_maxrss_gb": (
            (max_worker_rss_kb / (1024.0 * 1024.0)) if max_worker_rss_kb is not None else None
        ),
        "reference_trial_maxrss_gb": (
            (reference_rss_kb / (1024.0 * 1024.0)) if reference_rss_kb is not None else None
        ),
    }


def _build_reference_request(request: ExecutionRequest, scratch_root: Path) -> ExecutionRequest:
    return ExecutionRequest.from_dict(
        {
            **request.to_dict(),
            "mode": "single",
            "query_id": f"{request.query_id}-reference",
            "local_spill_dir": str(scratch_root / "reference_spill"),
            "inline_payload_limit_bytes": 1,
            "max_workers": None,
        }
    )


def _run_reference_once(
    request: ExecutionRequest,
    *,
    scratch_root: Path,
    env_overrides: dict[str, str] | None,
) -> tuple[SubprocessExecutionResult, dict[str, pl.DataFrame]]:
    reference_request = _build_reference_request(request, scratch_root)
    reference_run = run_execution_subprocess(
        reference_request,
        scratch_dir=scratch_root / "reference",
        env_overrides=env_overrides,
    )
    reference_frames = _load_response_frames(reference_run.response_payload, request.queries)
    return reference_run, reference_frames


def _worker_record(run: SubprocessExecutionResult) -> dict[str, Any]:
    return {
        "chunk_id": run.response.chunk_id,
        "status": run.response.status,
        "wall_time_s": run.wall_time_s,
        "trial_maxrss_kb": run.trial_maxrss_kb,
        "metrics": run.response.metrics,
        "results": _compact_result_metrics(run.response.results),
        "error": run.response.error,
    }


def _execute_single_reference(
    request: ExecutionRequest,
    *,
    artifact_options: ArtifactOptions | None = None,
    scratch_dir: Path | None = None,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    dataset_spec = resolve_dataset_spec(request.dataset)
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=str(scratch_dir) if scratch_dir is not None else None) as tmpdir:
        scratch_root = Path(tmpdir)
        run = run_execution_subprocess(
            request,
            scratch_dir=scratch_root / "single",
            env_overrides=env_overrides,
        )

    payload = {
        "kind": "single-reference",
        "dataset": dataset_spec.id,
        "query_spec": query_spec.id,
        "window": {"start": request.start, "end": request.end},
        "query_id": request.query_id,
        "queries": list(request.queries),
        "contracts": describe_contracts(
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            queries=request.queries,
        ),
        "response": run.response.compact_dict(),
        "trial_maxrss_kb": run.trial_maxrss_kb,
        "wall_time_s": run.wall_time_s,
    }

    if artifact_options is not None:
        raw_output = artifact_options.raw_output or build_raw_json_path(
            kind="single_reference",
            dataset=dataset_spec.id,
            start=request.start,
            end=request.end,
            stamp=artifact_options.stamp,
            tag=artifact_options.tag,
        )
        summary_csv = artifact_options.summary_csv or build_summary_csv_path(stamp=artifact_options.stamp)
        payload["artifact_paths"] = {
            "raw_json": str(raw_output),
            "summary_csv": str(summary_csv),
        }
        write_json(raw_output, payload)
        append_csv_rows(
            summary_csv,
            [
                _summary_row(
                    kind="single_reference",
                    dataset=dataset_spec.id,
                    start=request.start,
                    end=request.end,
                    queries=request.queries,
                    chunk_count=1,
                    max_workers=None,
                    inline_payload_limit_bytes=request.inline_payload_limit_bytes,
                    response_results=run.response.results,
                    response_metrics=run.response.metrics,
                    comparison=None,
                    max_worker_rss_kb=run.trial_maxrss_kb,
                    reference_rss_kb=run.trial_maxrss_kb,
                )
            ],
        )
    return payload


def _execute_fanout_local(
    request: ExecutionRequest,
    *,
    compare_reference: bool,
    scratch_dir: Path | None = None,
    env_overrides: dict[str, str] | None = None,
    precomputed_reference: tuple[SubprocessExecutionResult, dict[str, pl.DataFrame]] | None = None,
) -> dict[str, Any]:
    dataset_spec = resolve_dataset_spec(request.dataset)
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=str(scratch_dir) if scratch_dir is not None else None) as tmpdir:
        scratch_root = Path(tmpdir)
        chunks = plan_ap_month_chunks(request.start, request.end)
        worker_requests = [request.with_chunk(chunk) for chunk in chunks]
        max_workers = request.max_workers or len(worker_requests) or 1

        reference_run: SubprocessExecutionResult | None = None
        reference_frames: dict[str, pl.DataFrame] | None = None
        if precomputed_reference is not None:
            reference_run, reference_frames = precomputed_reference
        elif compare_reference:
            reference_run, reference_frames = _run_reference_once(
                request,
                scratch_root=scratch_root,
                env_overrides=env_overrides,
            )

        worker_t0 = perf_counter()
        if max_workers == 1:
            worker_runs = [
                run_execution_subprocess(
                    worker_request,
                    scratch_dir=scratch_root / "workers",
                    env_overrides=env_overrides,
                )
                for worker_request in worker_requests
            ]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                worker_runs = list(
                    executor.map(
                        lambda worker_request: run_execution_subprocess(
                            worker_request,
                            scratch_dir=scratch_root / "workers",
                            env_overrides=env_overrides,
                        ),
                        worker_requests,
                    )
                )
        worker_time_s = perf_counter() - worker_t0

        if any(worker_run.response.status != "ok" for worker_run in worker_runs):
            first_failure = next(worker_run for worker_run in worker_runs if worker_run.response.status != "ok")
            raise RuntimeError(
                f"Worker {first_failure.response.chunk_id} failed: {first_failure.response.error}"
            )

        frames_by_query: dict[str, list[pl.DataFrame]] = {query_name: [] for query_name in request.queries}
        for worker_run in worker_runs:
            worker_frames = _load_response_frames(worker_run.response_payload, request.queries)
            for query_name, frame in worker_frames.items():
                frames_by_query[query_name].append(frame)

        merge_t0 = perf_counter()
        merged_frames, merge_metrics = merge_query_results(
            frames_by_query,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            queries=request.queries,
        )
        merge_time_s = perf_counter() - merge_t0

        transport_request = ExecutionRequest.from_dict(
            {
                **request.to_dict(),
                "mode": "single",
                "query_id": f"{request.query_id}-merged",
            }
        )
        merged_results = {
            query_name: dataframe_to_transport(frame, transport_request, query_name=query_name)
            for query_name, frame in merged_frames.items()
        }

        comparison = None
        if compare_reference:
            assert reference_frames is not None
            comparison = compare_query_results(
                merged_frames,
                reference_frames,
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                queries=request.queries,
            )

        payload = {
            "kind": "fanout-local",
            "dataset": dataset_spec.id,
            "query_spec": query_spec.id,
            "window": {"start": request.start, "end": request.end},
            "query_id": request.query_id,
            "queries": list(request.queries),
            "contracts": describe_contracts(
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                queries=request.queries,
            ),
            "chunking": {
                "strategy": "ap_month",
                "chunks": [chunk.to_dict() for chunk in chunks],
                "max_workers": max_workers,
            },
            "reference": (
                None
                if reference_run is None
                else {
                    "response": reference_run.response.compact_dict(),
                    "trial_maxrss_kb": reference_run.trial_maxrss_kb,
                    "wall_time_s": reference_run.wall_time_s,
                }
            ),
            "workers": [_worker_record(worker_run) for worker_run in worker_runs],
            "merge": {
                "worker_time_s": worker_time_s,
                "merge_time_s": merge_time_s,
                "end_to_end_s": worker_time_s + merge_time_s,
                "result_rows": {query_name: frame.height for query_name, frame in merged_frames.items()},
                "contract_metrics": merge_metrics,
                "results": _compact_result_metrics(merged_results),
                "comparison": comparison,
            },
        }
    return payload


def _render_scaling_note(
    *,
    dataset: str,
    start: str,
    end: str,
    stamp: str,
    raw_json_path: Path,
    summary_csv_path: Path,
    rows: list[dict[str, Any]],
) -> str:
    lines = [
        f"# Serverless Lab Scaling Sweep ({stamp})",
        "",
        f"- dataset: `{dataset}`",
        f"- window: `{start} .. {end}`",
        f"- raw artifact: `{raw_json_path}`",
        f"- summary csv: `{summary_csv_path}`",
        "",
        "## Cases",
        "",
    ]
    baseline = None
    for row in rows:
        if baseline is None:
            baseline = row.get("end_to_end_s")
        speedup = None
        if baseline and row.get("end_to_end_s"):
            speedup = baseline / row["end_to_end_s"]
        speedup_text = f"{speedup:.2f}x" if speedup is not None else "n/a"
        lines.append(
            "- "
            f"workers={row['max_workers']}, "
            f"end_to_end={row['end_to_end_s']:.3f}s, "
            f"merge={row.get('merge_time_s'):.3f}s, "
            f"spill=[{row.get('spilled_queries') or '-'}], "
            f"exact={row.get('exact_all')}, "
            f"speedup_vs_1={speedup_text}"
        )
    return "\n".join(lines) + "\n"


def run_single_reference(
    *,
    dataset: str,
    start: str,
    end: str,
    query_spec: str | None = None,
    queries: list[str] | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    query_id: str = "serverless-lab",
    local_spill_dir: str | None = None,
    inline_payload_limit_bytes: int = DEFAULT_INLINE_PAYLOAD_LIMIT_BYTES,
    scratch_dir: str | None = None,
    env_overrides: dict[str, str] | None = None,
    stamp: str | None = None,
    artifact_tag: str | None = None,
    raw_output: Path | None = None,
    summary_csv: Path | None = None,
) -> dict[str, Any]:
    request = _build_request(
        mode="single",
        dataset=dataset,
        start=start,
        end=end,
        query_id=query_id,
        query_spec=query_spec,
        queries=queries,
        instance_types=instance_types,
        regions=regions,
        local_spill_dir=local_spill_dir,
        inline_payload_limit_bytes=inline_payload_limit_bytes,
        max_workers=None,
    )
    return _execute_single_reference(
        request,
        artifact_options=ArtifactOptions(
            stamp=stamp or default_stamp(),
            tag=artifact_tag,
            raw_output=raw_output,
            summary_csv=summary_csv,
        ),
        scratch_dir=Path(scratch_dir) if scratch_dir is not None else None,
        env_overrides=env_overrides,
    )


def run_fanout_local(
    *,
    dataset: str,
    start: str,
    end: str,
    query_spec: str | None = None,
    queries: list[str] | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    query_id: str = "serverless-lab",
    local_spill_dir: str | None = None,
    inline_payload_limit_bytes: int = DEFAULT_INLINE_PAYLOAD_LIMIT_BYTES,
    max_workers: int | None = None,
    compare_reference: bool = False,
    scratch_dir: str | None = None,
    env_overrides: dict[str, str] | None = None,
    stamp: str | None = None,
    artifact_tag: str | None = None,
    raw_output: Path | None = None,
    summary_csv: Path | None = None,
) -> dict[str, Any]:
    request = _build_request(
        mode="coordinator",
        dataset=dataset,
        start=start,
        end=end,
        query_id=query_id,
        query_spec=query_spec,
        queries=queries,
        instance_types=instance_types,
        regions=regions,
        local_spill_dir=local_spill_dir,
        inline_payload_limit_bytes=inline_payload_limit_bytes,
        max_workers=max_workers,
    )
    payload = _execute_fanout_local(
        request,
        compare_reference=compare_reference,
        scratch_dir=Path(scratch_dir) if scratch_dir is not None else None,
        env_overrides=env_overrides,
    )
    artifact_options = ArtifactOptions(
        stamp=stamp or default_stamp(),
        tag=artifact_tag,
        raw_output=raw_output,
        summary_csv=summary_csv,
    )
    raw_output_path = artifact_options.raw_output or build_raw_json_path(
        kind="fanout_local",
        dataset=dataset,
        start=start,
        end=end,
        stamp=artifact_options.stamp,
        tag=artifact_options.tag,
    )
    summary_csv_path = artifact_options.summary_csv or build_summary_csv_path(stamp=artifact_options.stamp)
    payload["artifact_paths"] = {
        "raw_json": str(raw_output_path),
        "summary_csv": str(summary_csv_path),
    }
    write_json(raw_output_path, payload)
    append_csv_rows(
        summary_csv_path,
        [
            _summary_row(
                kind="fanout_local",
                dataset=dataset,
                start=start,
                end=end,
                queries=tuple(payload["queries"]),
                chunk_count=len(payload["chunking"]["chunks"]),
                max_workers=payload["chunking"]["max_workers"],
                inline_payload_limit_bytes=inline_payload_limit_bytes,
                response_results=payload["merge"]["results"],
                response_metrics=payload["merge"],
                comparison=payload["merge"]["comparison"],
                max_worker_rss_kb=max(
                    (
                        worker["trial_maxrss_kb"]
                        for worker in payload["workers"]
                        if worker["trial_maxrss_kb"] is not None
                    ),
                    default=None,
                ),
                reference_rss_kb=(
                    payload["reference"]["trial_maxrss_kb"] if payload["reference"] is not None else None
                ),
            )
        ],
    )
    return payload


def run_scaling_sweep(
    *,
    dataset: str,
    start: str,
    end: str,
    concurrency_values: list[int],
    query_spec: str | None = None,
    queries: list[str] | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    query_id: str = "serverless-lab",
    local_spill_dir: str | None = None,
    inline_payload_limit_bytes: int = DEFAULT_INLINE_PAYLOAD_LIMIT_BYTES,
    compare_reference: bool = False,
    scratch_dir: str | None = None,
    env_overrides: dict[str, str] | None = None,
    stamp: str | None = None,
    artifact_tag: str | None = None,
    raw_output: Path | None = None,
    summary_csv: Path | None = None,
    note_output: Path | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    effective_stamp = stamp or default_stamp()
    summary_csv_path = summary_csv or build_summary_csv_path(stamp=effective_stamp)
    raw_output_path = raw_output or build_raw_json_path(
        kind="scaling_sweep",
        dataset=dataset,
        start=start,
        end=end,
        stamp=effective_stamp,
        tag=artifact_tag,
    )
    note_output_path = note_output or build_note_path(
        kind="scaling_sweep",
        dataset=dataset,
        start=start,
        end=end,
        stamp=effective_stamp,
        tag=artifact_tag,
    )

    base_request = _build_request(
        mode="coordinator",
        dataset=dataset,
        start=start,
        end=end,
        query_id=query_id,
        query_spec=query_spec,
        queries=queries,
        instance_types=instance_types,
        regions=regions,
        local_spill_dir=local_spill_dir,
        inline_payload_limit_bytes=inline_payload_limit_bytes,
        max_workers=None,
    )
    shared_reference: tuple[SubprocessExecutionResult, dict[str, pl.DataFrame]] | None = None
    if compare_reference:
        scratch_root = Path(scratch_dir) if scratch_dir is not None else None
        with TemporaryDirectory(dir=str(scratch_root) if scratch_root is not None else None) as tmpdir:
            tmp_root = Path(tmpdir)
            shared_reference = _run_reference_once(
                base_request,
                scratch_root=tmp_root,
                env_overrides=env_overrides,
            )

    for max_workers in concurrency_values:
        request = ExecutionRequest.from_dict(
            {
                **base_request.to_dict(),
                "query_id": f"{query_id}-w{max_workers}",
                "max_workers": max_workers,
            }
        )
        case = _execute_fanout_local(
            request,
            compare_reference=compare_reference,
            scratch_dir=Path(scratch_dir) if scratch_dir is not None else None,
            env_overrides=env_overrides,
            precomputed_reference=shared_reference,
        )
        case_raw_output = build_raw_json_path(
            kind="fanout_local",
            dataset=dataset,
            start=start,
            end=end,
            stamp=effective_stamp,
            tag=f"{artifact_tag or 'sweep'}_w{max_workers}",
        )
        case["artifact_paths"] = {
            "raw_json": str(case_raw_output),
            "summary_csv": str(summary_csv_path),
        }
        write_json(case_raw_output, case)
        row = _summary_row(
            kind="scaling_sweep_case",
            dataset=dataset,
            start=start,
            end=end,
            queries=tuple(case["queries"]),
            chunk_count=len(case["chunking"]["chunks"]),
            max_workers=max_workers,
            inline_payload_limit_bytes=inline_payload_limit_bytes,
            response_results=case["merge"]["results"],
            response_metrics=case["merge"],
            comparison=case["merge"]["comparison"],
            max_worker_rss_kb=max(
                (
                    worker["trial_maxrss_kb"]
                    for worker in case["workers"]
                    if worker["trial_maxrss_kb"] is not None
                ),
                default=None,
            ),
            reference_rss_kb=(
                case["reference"]["trial_maxrss_kb"] if case["reference"] is not None else None
            ),
        )
        append_csv_rows(summary_csv_path, [row])
        rows.append(row)
        cases.append(
            {
                "max_workers": max_workers,
                "artifact_paths": case["artifact_paths"],
                "merge": case["merge"],
                "reference": case["reference"],
                "chunking": case["chunking"],
            }
        )

    payload = {
        "kind": "scaling-sweep",
        "dataset": dataset,
        "window": {"start": start, "end": end},
        "concurrency_values": concurrency_values,
        "cases": cases,
        "summary_rows": rows,
        "artifact_paths": {
            "raw_json": str(raw_output_path),
            "summary_csv": str(summary_csv_path),
            "note_md": str(note_output_path),
        },
    }
    write_json(raw_output_path, payload)
    write_markdown(
        note_output_path,
        _render_scaling_note(
            dataset=dataset,
            start=start,
            end=end,
            stamp=effective_stamp,
            raw_json_path=raw_output_path,
            summary_csv_path=summary_csv_path,
            rows=rows,
        ),
    )
    return payload
