from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from vivace_olap.lambda_exec.engine import compute_query_results
from vivace_olap.lambda_exec.custom_logical_plan import compare_custom_logical_plan_final_results
from vivace_olap.lambda_exec.io import read_final_dataframe
from vivace_olap.lambda_exec.planner import build_runtime_plan
from vivace_olap.lambda_exec.protocol import OlapQueryRequest
from vivace_olap.core.config import get_registered_dataset_spec
from vivace_olap.paths import SERVERLESS_OLAP_ACTIVE_RUNTIME_ROOT
from vivace_olap.serverless_lab.contracts import compare_result_sets
from vivace_olap.serverless_lab.remote_lambda import invoke_lambda_request


DEFAULT_QUERIES = ("q1", "q2", "q3_i", "q3_u", "q3_d", "q4")
DEFAULT_ARTIFACT_ROOT = str(SERVERLESS_OLAP_ACTIVE_RUNTIME_ROOT)
LAMBDA_PRICING_ARCHITECTURE = "arm64"
LAMBDA_ARM_GB_SECOND_USD = 0.0000133334
LAMBDA_REQUEST_USD = 0.20 / 1_000_000


@dataclass(frozen=True)
class MatrixCase:
    case_id: str
    dataset: str
    start: str
    end: str
    queries: tuple[str, ...]
    chunking_strategy: str | None
    max_workers: int | None
    memory_mb: int | None
    compare_reference: bool
    cold_root_override: str | None = None
    query_options: dict[str, Any] | None = None
    logical_plan: dict[str, Any] | None = None
    logical_plan_variant: str | None = None
    cold_tier_form: str = "cdc"


def _case_id(
    *,
    dataset: str,
    start: str,
    end: str,
    strategy: str | None,
    memory_mb: int | None,
    max_workers: int | None,
    queries: tuple[str, ...],
    logical_plan: dict[str, Any] | None = None,
) -> str:
    window = f"{start.replace('-', '')}_{end.replace('-', '')}"
    workload = _logical_plan_workload_id(logical_plan) if logical_plan is not None else "-".join(queries)
    strategy_label = strategy or "auto"
    memory_label = memory_mb if memory_mb is not None else "auto"
    concurrency_label = max_workers if max_workers is not None else "auto"
    return f"{dataset}_{window}_{strategy_label}_m{memory_label}_c{concurrency_label}_{workload}"


def _logical_plan_workload_id(logical_plan: dict[str, Any]) -> str:
    plan_id = str(logical_plan.get("plan_id", "custom_logical_plan"))
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in plan_id.lower())
    return f"logical_{safe}"


def _case_id_with_suffix(case_id: str, suffix: str | None) -> str:
    return f"{case_id}_{suffix}" if suffix else case_id


def _cold_root_case_suffix(cold_root: str | None) -> str | None:
    if not cold_root:
        return None
    digest = hashlib.sha1(cold_root.rstrip("/").encode("utf-8")).hexdigest()[:12]
    return f"root_{digest}"


def _parse_queries(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_QUERIES
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _parse_query_options(raw_json: str | None, json_path: str | None) -> dict[str, Any] | None:
    if raw_json and json_path:
        raise ValueError("Use only one of --query-options-json or --query-options-file")
    raw = raw_json
    if json_path:
        raw = Path(json_path).read_text()
    if raw is None:
        return None
    options = json.loads(raw)
    if not isinstance(options, dict):
        raise ValueError("query options must decode to a JSON object")
    return options


def _parse_logical_plan(raw_json: str | None, json_path: str | None) -> dict[str, Any] | None:
    if raw_json and json_path:
        raise ValueError("Use only one of --logical-plan-json or --logical-plan-file")
    raw = raw_json
    if json_path:
        raw = Path(json_path).read_text()
    if raw is None:
        return None
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("logical plan must decode to a JSON object")
    return payload


def _parse_case(
    raw: str,
    *,
    default_queries: tuple[str, ...],
    compare_reference: bool,
    query_options: dict[str, Any] | None = None,
    logical_plan: dict[str, Any] | None = None,
    cold_tier_form: str = "cdc",
) -> MatrixCase:
    # cold_root may contain "://" (e.g. s3://bucket/path). Cap splits at 7 so the
    # final segment keeps the colons in the URI.
    parts = raw.split(":", maxsplit=7)
    if len(parts) < 4:
        raise ValueError("case must be dataset:start:end:strategy[:max_workers[:memory_mb[:queries[:cold_root]]]]")
    dataset, start, end, strategy = parts[:4]
    if strategy in {"auto", "none", "planner"}:
        chunking_strategy: str | None = None
        max_workers: int | None = None
        memory_mb: int | None = None
    else:
        chunking_strategy = strategy
        max_workers = int(parts[4]) if len(parts) > 4 and parts[4] else 1
        memory_mb = int(parts[5]) if len(parts) > 5 and parts[5] else 3072
    queries = () if logical_plan is not None else _parse_queries(parts[6]) if len(parts) > 6 and parts[6] else default_queries
    cold_root = parts[7] if len(parts) > 7 and parts[7] else None
    case_id = _case_id(
        dataset=dataset,
        start=start,
        end=end,
        strategy=chunking_strategy,
        memory_mb=memory_mb,
        max_workers=max_workers,
        queries=queries,
        logical_plan=logical_plan,
    )
    if cold_tier_form != "cdc":
        case_id = _case_id_with_suffix(case_id, f"form_{cold_tier_form}")
    case_id = _case_id_with_suffix(case_id, _cold_root_case_suffix(cold_root))
    return MatrixCase(
        case_id=case_id,
        dataset=dataset,
        start=start,
        end=end,
        queries=queries,
        chunking_strategy=chunking_strategy,
        max_workers=max_workers,
        memory_mb=memory_mb,
        compare_reference=compare_reference,
        cold_root_override=cold_root,
        query_options=query_options,
        logical_plan=logical_plan,
        cold_tier_form=cold_tier_form,
    )


def _replace_case_queries(case: MatrixCase, queries: tuple[str, ...]) -> MatrixCase:
    case_id = _case_id(
        dataset=case.dataset,
        start=case.start,
        end=case.end,
        strategy=case.chunking_strategy,
        memory_mb=case.memory_mb,
        max_workers=case.max_workers,
        queries=queries,
    )
    if case.cold_tier_form != "cdc":
        case_id = _case_id_with_suffix(case_id, f"form_{case.cold_tier_form}")
    case_id = _case_id_with_suffix(case_id, _cold_root_case_suffix(case.cold_root_override))
    return replace(
        case,
        queries=queries,
        case_id=case_id,
    )


def _expand_cases_for_query_execution_mode(
    cases: list[MatrixCase],
    *,
    query_execution_mode: str,
) -> list[MatrixCase]:
    if query_execution_mode != "independent":
        raise ValueError(
            "Bundled named-query execution is not a supported performance mode; "
            f"got query_execution_mode={query_execution_mode!r}."
        )

    expanded: list[MatrixCase] = []
    for case in cases:
        if case.logical_plan is not None:
            expanded.append(case)
            continue
        expanded.extend(_replace_case_queries(case, (query_name,)) for query_name in case.queries)
    return expanded


def _logical_plan_options_with_materialization(
    query_options: dict[str, Any] | None,
    *,
    mode: str,
) -> dict[str, Any]:
    options = copy.deepcopy(query_options) if query_options is not None else {}
    logical_options = options.get("logical_plan") if isinstance(options.get("logical_plan"), dict) else {}
    logical_options = copy.deepcopy(logical_options)
    if mode == "fused":
        logical_options.update(
            {
                "materialize_windows": False,
                "materialize_step_timeline": False,
                "materialize_node_ids": [],
            }
        )
    elif mode == "staged":
        logical_options.update(
            {
                "materialize_windows": True,
                "materialize_step_timeline": True,
            }
        )
    else:
        raise ValueError(f"Unsupported logical-plan materialization mode: {mode}")
    options["logical_plan"] = logical_options
    return options


def _expand_logical_plan_materialization_axis(
    cases: list[MatrixCase],
    *,
    axis: str,
) -> list[MatrixCase]:
    if axis == "none":
        return cases
    if axis != "staged-fused":
        raise ValueError(f"Unsupported logical-plan materialization axis: {axis}")
    expanded: list[MatrixCase] = []
    for case in cases:
        if case.logical_plan is None:
            expanded.append(case)
            continue
        for mode in ("fused", "staged"):
            expanded.append(
                replace(
                    case,
                    case_id=_case_id_with_suffix(case.case_id, f"lp_{mode}"),
                    query_options=_logical_plan_options_with_materialization(case.query_options, mode=mode),
                    logical_plan_variant=mode,
                )
            )
    return expanded


def _artifact_paths(root: Path, stamp: str) -> tuple[Path, Path]:
    raw_dir = root / "raw"
    table_dir = root / "tables"
    raw_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    return (
        raw_dir / f"serverless_olap_matrix_{stamp}.json",
        table_dir / f"serverless_olap_matrix_{stamp}.csv",
    )


def _sample_case(case: MatrixCase, *, sample_days: int | None) -> MatrixCase:
    if sample_days is None:
        return case
    start_dt = datetime.strptime(case.start, "%Y-%m-%d")
    end_dt = min(datetime.strptime(case.end, "%Y-%m-%d"), start_dt + timedelta(days=sample_days))
    sampled_end = end_dt.strftime("%Y-%m-%d")
    case_id = _case_id(
        dataset=case.dataset,
        start=case.start,
        end=sampled_end,
        strategy=case.chunking_strategy,
        memory_mb=case.memory_mb,
        max_workers=case.max_workers,
        queries=case.queries,
        logical_plan=case.logical_plan,
    )
    if case.cold_tier_form != "cdc":
        case_id = _case_id_with_suffix(case_id, f"form_{case.cold_tier_form}")
    case_id = _case_id_with_suffix(case_id, _cold_root_case_suffix(case.cold_root_override))
    case_id = _case_id_with_suffix(
        case_id,
        f"lp_{case.logical_plan_variant}" if case.logical_plan_variant else None,
    )
    return replace(
        case,
        end=sampled_end,
        case_id=f"{case_id}_sample{sample_days}d",
    )


def _request_for_case(case: MatrixCase, *, bucket: str, exchange_prefix: str, stamp: str) -> OlapQueryRequest:
    query_id = f"olap-matrix-{stamp}-{case.case_id}"[:120]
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


def _is_s3_path(path: str | None) -> bool:
    return bool(path and path.startswith("s3://"))


@contextmanager
def _reference_oracle_environment(cold_root: str | None):
    if not _is_s3_path(cold_root):
        yield
        return

    prior_region = os.environ.get("AWS_REGION")
    prior_default_region = os.environ.get("AWS_DEFAULT_REGION")
    if prior_region is None:
        os.environ["AWS_REGION"] = "us-west-2"
    if prior_default_region is None:
        os.environ["AWS_DEFAULT_REGION"] = os.environ.get("AWS_REGION", "us-west-2")
    try:
        yield
    finally:
        if prior_region is None:
            os.environ.pop("AWS_REGION", None)
        else:
            os.environ["AWS_REGION"] = prior_region
        if prior_default_region is None:
            os.environ.pop("AWS_DEFAULT_REGION", None)
        else:
            os.environ["AWS_DEFAULT_REGION"] = prior_default_region


def _reference_cold_root(dataset: str, root: str | None) -> str | None:
    if not root:
        return None
    spec = get_registered_dataset_spec(dataset)
    normalized = root.rstrip("/")
    if root.startswith("s3://"):
        if spec.s3_dedup_data_path is not None and normalized == spec.s3_dedup_data_path.rstrip("/"):
            return normalized
        bucket_root = normalized
        bucket_suffix = bucket_root.removeprefix("s3://")
        if "/" not in bucket_suffix:
            if spec.s3_dedup_data_path is None:
                raise ValueError(f"Dataset '{dataset}' does not provide an S3 cold path")
            suffix = spec.s3_dedup_data_path.removeprefix("s3://vivace-spotlake-data").lstrip("/")
            return f"{bucket_root}/{suffix}"
        return f"{normalized}/{dataset}"
    if normalized == str(spec.dedup_data_path).rstrip("/"):
        return normalized
    return str(Path(root) / dataset)


def _uses_s3_reference(case: MatrixCase, reference_cold_root: str | None) -> bool:
    if reference_cold_root:
        return _is_s3_path(reference_cold_root)
    if case.cold_root_override:
        return _is_s3_path(case.cold_root_override)
    if os.environ.get(f"VIVACE_SHARED_COLD_ROOT_{case.dataset.upper().replace('-', '_')}", "").strip():
        return False
    if os.environ.get("VIVACE_SHARED_COLD_ROOT", "").strip():
        return False
    return os.environ.get("VIVACE_OLAP_DATA_MODE", "").strip().lower() == "s3"


def effective_reference_cold_root(
    cases: list[MatrixCase],
    *,
    reference_cold_root: str | None,
    allow_s3_reference: bool,
    bucket: str,
) -> str | None:
    """Resolve the provider-parent oracle root used by remote exactness checks.

    Remote Lambda measurements read the cold tier from S3 unless a case provides
    an explicit cold-root override. When the caller explicitly allows an S3
    reference and did not provide a local/shared reference root, use the same S3
    bucket for the local oracle. This keeps remote exactness comparisons from
    silently comparing S3 Lambda output against a stale local cache.
    """
    if reference_cold_root:
        return reference_cold_root
    if not allow_s3_reference:
        return None
    if any(case.cold_root_override for case in cases):
        return None
    for case in cases:
        dataset_env = f"VIVACE_SHARED_COLD_ROOT_{case.dataset.upper().replace('-', '_')}"
        if os.environ.get(dataset_env, "").strip():
            return None
    if os.environ.get("VIVACE_SHARED_COLD_ROOT", "").strip():
        return None
    return f"s3://{bucket}"


def _validate_reference_policy(
    cases: list[MatrixCase],
    *,
    reference_cold_root: str | None,
    allow_s3_reference: bool,
) -> None:
    offenders = [
        case.case_id
        for case in cases
        if case.compare_reference and _uses_s3_reference(case, reference_cold_root)
    ]
    if offenders and not allow_s3_reference:
        raise ValueError(
            "--compare-reference would build the local oracle from S3 for these cases: "
            + ", ".join(offenders)
            + ". Use VIVACE_SHARED_COLD_ROOT=datasets/cold_cache or --reference-cold-root "
            + "for measurement runs; pass --allow-s3-reference only for explicit S3 exactness validation."
        )


def _plan_only_case(case: MatrixCase, *, bucket: str, exchange_prefix: str, stamp: str) -> dict[str, Any]:
    request = _request_for_case(case, bucket=bucket, exchange_prefix=exchange_prefix, stamp=stamp)
    plan = build_runtime_plan(request)
    return {
        "case": asdict(case),
        "query_id": request.query_id,
        "status": "plan_only",
        "runtime_plan": plan.to_dict(),
        "metrics": {
            "worker_count": len(plan.worker_tasks),
            "merge_count": len(plan.merge_tasks),
            "planner_reason": plan.planner_reason,
        },
        "final_results": {},
        "remote_report": {},
    }


def _run_case(
    case: MatrixCase,
    *,
    function_name: str,
    bucket: str,
    exchange_prefix: str,
    stamp: str,
    client_read_timeout: int,
    reference_cold_root: str | None,
) -> dict[str, Any]:
    request = _request_for_case(case, bucket=bucket, exchange_prefix=exchange_prefix, stamp=stamp)
    query_id = request.query_id
    try:
        run = invoke_lambda_request(function_name, request, read_timeout=client_read_timeout)
    except Exception as exc:
        return {
            "case": asdict(case),
            "query_id": query_id,
            "status_code": None,
            "function_error": None,
            "status": "client_error",
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "metrics": {},
            "final_results": {},
            "remote_report": {},
            "remote_wall_time_s": None,
        }
    response = run.response
    payload: dict[str, Any] = {
        "case": asdict(case),
        "query_id": query_id,
        "status_code": run.status_code,
        "function_error": run.function_error,
        "status": response.status,
        "error": response.error,
        "metrics": response.metrics,
        "final_results": response.final_results,
        "remote_report": run.report,
        "remote_wall_time_s": run.wall_time_s,
        "invoke_started_at_utc": run.invoke_started_at_utc,
        "invoke_finished_at_utc": run.invoke_finished_at_utc,
    }
    if response.status != "ok" or not case.compare_reference:
        return payload

    if case.logical_plan is not None:
        oracle_cold_root = _reference_cold_root(case.dataset, reference_cold_root) or case.cold_root_override
        oracle_request = OlapQueryRequest(
            query_id=f"{query_id}-oracle",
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
        )
        materialize_t0 = perf_counter()
        try:
            with _reference_oracle_environment(oracle_cold_root):
                comparison = compare_custom_logical_plan_final_results(oracle_request, response.final_results)
            payload["reference"] = {
                **comparison,
                "oracle_elapsed_s": None,
                "oracle_cold_root": oracle_cold_root,
                "final_materialize_s": perf_counter() - materialize_t0,
            }
        except Exception as exc:
            payload["reference"] = {
                "all_equivalent": None,
                "oracle_cold_root": oracle_cold_root,
                "final_materialize_s": perf_counter() - materialize_t0,
                "reference_error": {"type": type(exc).__name__, "message": str(exc)},
            }
        return payload

    oracle_cold_root = _reference_cold_root(case.dataset, reference_cold_root) or case.cold_root_override
    materialize_t0 = perf_counter()
    try:
        actual = {query_name: read_final_dataframe(response.final_results[query_name]) for query_name in case.queries}
        final_materialize_s = perf_counter() - materialize_t0
        oracle_request = OlapQueryRequest(
            query_id=f"{query_id}-oracle",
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
        )
        oracle_t0 = perf_counter()
        with _reference_oracle_environment(oracle_cold_root):
            dataset_spec, query_spec, intervals, build_stats, reference, query_metrics = compute_query_results(
                oracle_request,
                partial_mode=False,
            )
        oracle_elapsed_s = perf_counter() - oracle_t0
        comparison = compare_result_sets(
            actual,
            reference,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            queries=case.queries,
        )
        payload["reference"] = {
            "all_equivalent": all(item.get("equivalent") for item in comparison.values()),
            "comparison": comparison,
            "oracle_build_rows": intervals.height,
            "oracle_build_stats": build_stats,
            "oracle_query_metrics": query_metrics,
            "oracle_elapsed_s": oracle_elapsed_s,
            "oracle_cold_root": dataset_spec.dedup_data_path,
            "final_materialize_s": final_materialize_s,
        }
    except Exception as exc:
        payload["reference"] = {
            "all_equivalent": None,
            "oracle_cold_root": oracle_cold_root,
            "final_materialize_s": perf_counter() - materialize_t0,
            "reference_error": {"type": type(exc).__name__, "message": str(exc)},
        }
    return payload


def _cost_component(report: dict[str, Any]) -> dict[str, Any] | None:
    billed_ms = report.get("billed_duration_ms")
    memory_mb = report.get("memory_size_mb")
    if billed_ms is None or memory_mb is None:
        return None
    billed_duration_ms = int(billed_ms)
    memory_size_mb = int(memory_mb)
    init_duration_ms = report.get("init_duration_ms")
    gb_s = billed_duration_ms / 1000.0 * memory_size_mb / 1024.0
    return {
        "billed_duration_ms": billed_duration_ms,
        "memory_size_mb": memory_size_mb,
        "init_duration_ms": None if init_duration_ms is None else float(init_duration_ms),
        "gb_s": gb_s,
        "compute_usd": gb_s * LAMBDA_ARM_GB_SECOND_USD,
    }


def _worker_lambda_reports(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    worker_metrics = metrics.get("worker_metrics") or {}
    reports = []
    for task_metrics in worker_metrics.values():
        if isinstance(task_metrics, dict):
            report = task_metrics.get("lambda_report")
            if isinstance(report, dict) and report:
                reports.append(report)
    return reports


def _merge_lambda_reports(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    merge_metrics = metrics.get("merge_metrics") or {}
    if not isinstance(merge_metrics, dict):
        return []
    tree_merge = merge_metrics.get("tree_merge") or {}
    if not isinstance(tree_merge, dict):
        return []
    result_metrics = tree_merge.get("result_metrics") or {}
    reports = []
    for task_metrics in result_metrics.values():
        if isinstance(task_metrics, dict):
            report = task_metrics.get("lambda_report")
            if isinstance(report, dict) and report:
                reports.append(report)
    return reports


def _max_report_metric(reports: list[dict[str, Any]], key: str) -> float | None:
    values: list[float] = []
    for report in reports:
        value = report.get(key)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return max(values) if values else None


def _max_worker_metric(metrics: dict[str, Any], key: str) -> float | None:
    worker_metrics = metrics.get("worker_metrics") or {}
    values: list[float] = []
    for task_metrics in worker_metrics.values():
        if not isinstance(task_metrics, dict):
            continue
        value = task_metrics.get(key)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return max(values) if values else None


def _planner_decision(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result.get("metrics") or {}
    runtime_plan = result.get("runtime_plan")
    if not isinstance(runtime_plan, dict):
        runtime_plan = metrics.get("runtime_plan")
    if not isinstance(runtime_plan, dict):
        return {}
    decision = runtime_plan.get("planner_decision") or {}
    return decision if isinstance(decision, dict) else {}


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pct_error(predicted: Any, actual: Any) -> float | None:
    predicted_float = _float_or_none(predicted)
    actual_float = _float_or_none(actual)
    if predicted_float is None or actual_float is None or actual_float == 0:
        return None
    return abs(predicted_float - actual_float) / abs(actual_float) * 100.0


def _selected_planner_candidate(decision: dict[str, Any]) -> dict[str, Any]:
    selected_id = decision.get("selected_m7_candidate_id") or decision.get("model_selected_candidate_id")
    for candidate in decision.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        if selected_id is not None and candidate.get("candidate_id") == selected_id:
            return candidate
    for candidate in decision.get("candidates") or []:
        if isinstance(candidate, dict) and candidate.get("selected") is True:
            return candidate
    return {}


def _candidate_gate_values(candidate: dict[str, Any]) -> dict[str, Any]:
    feasibility = candidate.get("feasibility")
    if not isinstance(feasibility, dict):
        return {}
    gate_values = feasibility.get("gate_values")
    return gate_values if isinstance(gate_values, dict) else {}


def _rescue_accounting_records(result: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = result.get("metrics") or {}
    records: list[dict[str, Any]] = []

    def _append(task_metrics: Any) -> None:
        if not isinstance(task_metrics, dict):
            return
        rescue = task_metrics.get("rescue_accounting")
        if isinstance(rescue, dict):
            records.append(rescue)

    for task_metrics in (metrics.get("worker_metrics") or {}).values():
        _append(task_metrics)
    merge_metrics = metrics.get("merge_metrics") or {}
    tree_merge = merge_metrics.get("tree_merge") if isinstance(merge_metrics, dict) else {}
    result_metrics = (tree_merge or {}).get("result_metrics") if isinstance(tree_merge, dict) else {}
    for task_metrics in (result_metrics or {}).values():
        _append(task_metrics)
    return records


def _rescue_accounting_summary(result: dict[str, Any]) -> dict[str, Any]:
    records = _rescue_accounting_records(result)
    if not records:
        return {
            "rescue_task_count": 0,
            "rescue_count": 0,
            "rescue_failed_attempts": 0,
            "pure_low_memory_success_all": None,
            "max_successful_memory_mb": None,
            "max_attempted_memory_mb": None,
            "rescue_latency_overhead_s": 0.0,
            "rescue_cost_overhead_usd": 0.0,
        }

    def _float_values(key: str) -> list[float]:
        values: list[float] = []
        for record in records:
            value = record.get(key)
            if value is None:
                continue
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                continue
        return values

    attempted: list[float] = []
    for record in records:
        for value in record.get("attempted_memory_mb") or ():
            try:
                attempted.append(float(value))
            except (TypeError, ValueError):
                continue

    def _count_value(value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, (list, tuple)):
            return len(value)
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    rescue_counts = [_count_value(record.get("rescue_count", 0)) for record in records]
    failed_attempts = [_count_value(record.get("failed_attempts", 0)) for record in records]
    return {
        "rescue_task_count": sum(1 for count in rescue_counts if count > 0),
        "rescue_count": sum(rescue_counts),
        "rescue_failed_attempts": sum(failed_attempts),
        "pure_low_memory_success_all": all(record.get("pure_low_memory_success") is True for record in records),
        "max_successful_memory_mb": max(_float_values("successful_memory_mb"), default=None),
        "max_attempted_memory_mb": max(attempted, default=None),
        "rescue_latency_overhead_s": sum(_float_values("rescue_latency_overhead_s")),
        "rescue_cost_overhead_usd": sum(_float_values("rescue_cost_overhead_usd")),
    }


def _tree_merge_metrics(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result.get("metrics") or {}
    merge_metrics = metrics.get("merge_metrics") or {}
    if not isinstance(merge_metrics, dict):
        return {}
    tree_merge = merge_metrics.get("tree_merge") or {}
    return tree_merge if isinstance(tree_merge, dict) else {}


def _merge_policy_summary(result: dict[str, Any]) -> dict[str, Any]:
    tree_merge = _tree_merge_metrics(result)
    policy_records = tree_merge.get("policy_records") or []
    actual_bytes = [
        int(record.get("actual_carrier_bytes", 0) or 0)
        for record in policy_records
        if isinstance(record, dict)
    ]
    decision = _planner_decision(result)
    predicted_policy = decision.get("predicted_merge_policy") if isinstance(decision, dict) else {}
    if not isinstance(predicted_policy, dict):
        predicted_policy = {}
    return {
        "predicted_merge_policy": predicted_policy.get("merge_policy"),
        "predicted_merge_policy_reason": predicted_policy.get("reason"),
        "merge_policy": tree_merge.get("merge_policy"),
        "merge_policy_record_count": len(policy_records),
        "max_actual_carrier_bytes": max(actual_bytes, default=None),
    }


def _lambda_cost_summary(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result.get("metrics") or {}
    coordinator_report = result.get("remote_report") or {}
    worker_reports = _worker_lambda_reports(metrics)
    merge_reports = _merge_lambda_reports(metrics)
    reports = [report for report in [coordinator_report, *worker_reports, *merge_reports] if report]
    components = [component for report in reports if (component := _cost_component(report)) is not None]
    worker_components = [component for report in worker_reports if (component := _cost_component(report)) is not None]
    merge_components = [component for report in merge_reports if (component := _cost_component(report)) is not None]
    coordinator_component = _cost_component(coordinator_report) if coordinator_report else None
    expected_request_count = 1 + int(metrics.get("worker_count") or 0) + int(metrics.get("merge_count") or 0)
    measured_request_count = len(components)
    compute_gb_s = sum(float(component["gb_s"]) for component in components)
    compute_usd = sum(float(component["compute_usd"]) for component in components)
    request_usd = measured_request_count * LAMBDA_REQUEST_USD
    missing_report_count = max(0, expected_request_count - measured_request_count)
    cold_start_count = sum(1 for component in components if component["init_duration_ms"] is not None)
    worker_cold_start_count = sum(1 for component in worker_components if component["init_duration_ms"] is not None)
    merge_cold_start_count = sum(1 for component in merge_components if component["init_duration_ms"] is not None)
    coordinator_cold_start_count = (
        0
        if coordinator_component is None or coordinator_component["init_duration_ms"] is None
        else 1
    )
    total_init_duration_ms = sum(
        float(component["init_duration_ms"])
        for component in components
        if component["init_duration_ms"] is not None
    )
    return {
        "lambda_cost_source": (
            "cloudwatch_report_tail"
            if expected_request_count > 0 and missing_report_count == 0
            else "partial_cloudwatch_report_tail"
        ),
        "lambda_pricing_architecture": LAMBDA_PRICING_ARCHITECTURE,
        "lambda_compute_price_per_gb_s_usd": LAMBDA_ARM_GB_SECOND_USD,
        "lambda_expected_request_count": expected_request_count,
        "lambda_measured_request_count": measured_request_count,
        "lambda_missing_report_count": missing_report_count,
        "lambda_cold_start_count": cold_start_count,
        "coordinator_cold_start_count": coordinator_cold_start_count,
        "worker_cold_start_count": worker_cold_start_count,
        "merge_cold_start_count": merge_cold_start_count,
        "lambda_total_init_duration_ms": total_init_duration_ms,
        "coordinator_billed_duration_ms": None if coordinator_component is None else coordinator_component["billed_duration_ms"],
        "worker_billed_duration_ms": sum(int(component["billed_duration_ms"]) for component in worker_components),
        "merge_billed_duration_ms": sum(int(component["billed_duration_ms"]) for component in merge_components),
        "lambda_total_billed_duration_ms": sum(int(component["billed_duration_ms"]) for component in components),
        "lambda_total_gb_s": compute_gb_s,
        "lambda_compute_cost_usd": compute_usd,
        "lambda_request_cost_usd": request_usd,
        "query_e2e_actual_usd": compute_usd + request_usd,
    }


def _summary_row(result: dict[str, Any]) -> dict[str, Any]:
    case = result["case"]
    metrics = result.get("metrics") or {}
    report = result.get("remote_report") or {}
    reference = result.get("reference") or {}
    lambda_cost = _lambda_cost_summary(result)
    worker_reports = _worker_lambda_reports(metrics)
    merge_reports = _merge_lambda_reports(metrics)
    decision = _planner_decision(result)
    selected_candidate = _selected_planner_candidate(decision)
    selected_gate_values = _candidate_gate_values(selected_candidate)
    rejected_summary = decision.get("rejected_candidate_summary") if isinstance(decision, dict) else {}
    ap_grouping = decision.get("ap_grouping") if isinstance(decision, dict) else {}
    if not isinstance(ap_grouping, dict):
        ap_grouping = {}
    rescue_summary = _rescue_accounting_summary(result)
    merge_policy_summary = _merge_policy_summary(result)
    predicted_latency_ms = (
        None
        if decision.get("predicted_latency_s") is None
        else float(decision["predicted_latency_s"]) * 1000.0
    )
    actual_latency_s = result.get("remote_wall_time_s")
    if actual_latency_s is None:
        actual_latency_s = metrics.get("end_to_end_s")
    actual_latency_ms = None if actual_latency_s is None else float(actual_latency_s) * 1000.0
    predicted_cost_usd = decision.get("predicted_cost_usd")
    lambda_actual_cost_usd = lambda_cost.get("query_e2e_actual_usd")
    predicted_carrier_bytes = decision.get("predicted_carrier_bytes")
    actual_carrier_bytes = merge_policy_summary.get("max_actual_carrier_bytes")
    predicted_worker_peak_mb = decision.get("predicted_peak_memory_mb")
    actual_worker_peak_mb = _max_report_metric(worker_reports, "max_memory_used_mb")
    predicted_merge_payload_bytes = selected_gate_values.get("predicted_merge_payload_bytes")
    actual_merge_payload_bytes = actual_carrier_bytes
    return {
        "case_id": case["case_id"],
        "dataset": case["dataset"],
        "start": case["start"],
        "end": case["end"],
        "queries": _case_queries_label(case),
        "logical_plan_variant": case.get("logical_plan_variant"),
        "chunking_strategy": case["chunking_strategy"],
        "max_workers": case["max_workers"],
        "memory_mb": case["memory_mb"],
        "cold_tier_form": case.get("cold_tier_form", "cdc"),
        "status": result.get("status"),
        "all_equivalent": reference.get("all_equivalent"),
        "oracle_cold_root": reference.get("oracle_cold_root"),
        "worker_count": metrics.get("worker_count"),
        "merge_count": metrics.get("merge_count"),
        "response_bytes": metrics.get("response_bytes"),
        "exchange_bytes": metrics.get("exchange_bytes"),
        "final_bytes": metrics.get("final_bytes"),
        "end_to_end_s": metrics.get("end_to_end_s"),
        "remote_wall_time_s": result.get("remote_wall_time_s"),
        "oracle_elapsed_s": reference.get("oracle_elapsed_s"),
        "final_materialize_s": reference.get("final_materialize_s"),
        "lambda_duration_ms": report.get("duration_ms"),
        "billed_duration_ms": report.get("billed_duration_ms"),
        "max_memory_used_mb": report.get("max_memory_used_mb"),
        "worker_max_memory_used_mb": _max_report_metric(worker_reports, "max_memory_used_mb"),
        "merge_max_memory_used_mb": _max_report_metric(merge_reports, "max_memory_used_mb"),
        "worker_peak_interval_mb": _max_worker_metric(metrics, "peak_interval_mb"),
        "planner_selected_candidate_id": decision.get("selected_candidate_id"),
        "planner_selection_mode": decision.get("planner_selection_mode"),
        "planner_model_selection_applied": decision.get("model_selection_applied"),
        "planner_selected_m7_candidate_id": decision.get("selected_m7_candidate_id"),
        "planner_candidate_count": decision.get("candidate_count"),
        "planner_prediction_status": decision.get("prediction_status"),
        "planner_prediction_model_source": decision.get("prediction_model_source"),
        "planner_current_m7_candidate_id": decision.get("current_m7_candidate_id"),
        "planner_model_selected_candidate_id": decision.get("model_selected_candidate_id"),
        "planner_predicted_peak_memory_mb": decision.get("predicted_peak_memory_mb"),
        "planner_predicted_working_set_bytes": decision.get("predicted_working_set_bytes"),
        "planner_predicted_carrier_bytes": decision.get("predicted_carrier_bytes"),
        "planner_predicted_latency_s": decision.get("predicted_latency_s"),
        "planner_predicted_cost_usd": decision.get("predicted_cost_usd"),
        "predicted_latency_ms": predicted_latency_ms,
        "actual_latency_ms": actual_latency_ms,
        "latency_error_pct": _pct_error(predicted_latency_ms, actual_latency_ms),
        "predicted_lambda_cost_usd": predicted_cost_usd,
        "actual_lambda_cost_usd": lambda_actual_cost_usd,
        "cost_error_pct": _pct_error(predicted_cost_usd, lambda_actual_cost_usd),
        "predicted_carrier_bytes": predicted_carrier_bytes,
        "actual_carrier_bytes": actual_carrier_bytes,
        "carrier_bytes_error_pct": _pct_error(predicted_carrier_bytes, actual_carrier_bytes),
        "predicted_worker_peak_mb": predicted_worker_peak_mb,
        "actual_worker_peak_mb": actual_worker_peak_mb,
        "worker_memory_error_pct": _pct_error(predicted_worker_peak_mb, actual_worker_peak_mb),
        "predicted_merge_payload_bytes": predicted_merge_payload_bytes,
        "actual_merge_payload_bytes": actual_merge_payload_bytes,
        "merge_payload_error_pct": _pct_error(predicted_merge_payload_bytes, actual_merge_payload_bytes),
        "planner_rejected_candidate_count": (
            rejected_summary.get("count") if isinstance(rejected_summary, dict) else None
        ),
        "ap_grouping_enabled": ap_grouping.get("enabled"),
        "ap_grouping_atom_count": ap_grouping.get("ap_atom_count"),
        "ap_grouping_chunk_count": ap_grouping.get("chunk_count"),
        "ap_grouping_target_bytes": ap_grouping.get("target_bytes"),
        **merge_policy_summary,
        **rescue_summary,
        **lambda_cost,
        "error_type": (result.get("error") or {}).get("type"),
        "error_message": (result.get("error") or {}).get("message"),
    }


def _case_queries_label(case: dict[str, Any]) -> str:
    queries = case.get("queries") or []
    if queries:
        return ",".join(queries)
    logical_plan = case.get("logical_plan") or {}
    return f"logical_plan:{logical_plan.get('plan_id', 'custom')}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run coordinator-first OLAP Lambda exactness/measurement cases")
    parser.add_argument("--function-name", default="vivace-dev-olap-lambda-exec-coordinator")
    parser.add_argument("--bucket", default="vivace-spotlake-data")
    parser.add_argument("--exchange-prefix", default="serverless_olap/dev")
    parser.add_argument("--artifact-root", default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--stamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--queries", default=",".join(DEFAULT_QUERIES))
    parser.add_argument(
        "--query-options-json",
        default=None,
        help="Optional JSON object merged into each coordinator request query_options.",
    )
    parser.add_argument(
        "--query-options-file",
        default=None,
        help="Optional JSON file merged into each coordinator request query_options.",
    )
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
    parser.add_argument(
        "--cold-tier-form",
        choices=["cdc", "interval", "interval_duration", "interval_open", "interval_partitioned", "scd2", "scd2_duration"],
        default="cdc",
        help="Cold tier form to pass to Lambda requests.",
    )
    parser.add_argument(
        "--reference-cold-root",
        default=os.environ.get("VIVACE_SHARED_COLD_ROOT"),
        help="Provider-parent local cold root for oracle comparison, e.g. datasets/cold_cache. "
        "Defaults to VIVACE_SHARED_COLD_ROOT when set.",
    )
    parser.add_argument(
        "--allow-s3-reference",
        action="store_true",
        help="Allow --compare-reference to build the local oracle from S3. Use only for explicit S3 exactness checks.",
    )
    parser.add_argument("--plan-only", action="store_true", help="Build and record runtime plans without invoking Lambda.")
    parser.add_argument("--sample-days", type=int, default=None, help="Shorten every case to the first N days for quick pressure probes.")
    parser.add_argument("--client-read-timeout", type=int, default=900, help="Lambda invoke read timeout in seconds.")
    parser.add_argument(
        "--case-concurrency",
        type=int,
        default=1,
        help="Run independent cases in parallel (each case still fan-outs internally). Default 1 keeps prior sequential behavior.",
    )
    parser.add_argument(
        "--query-execution-mode",
        choices=["independent"],
        default="independent",
        help=(
            "How to run multi-query cases. 'independent' expands q1,q2,... into separate "
            "coordinator requests for per-operator latency. Bundled named-query execution is "
            "intentionally unavailable in this runner."
        ),
    )
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="dataset:start:end:strategy[:max_workers[:memory_mb[:queries[:cold_root]]]]",
    )
    args = parser.parse_args()

    default_queries = _parse_queries(args.queries)
    query_options = _parse_query_options(args.query_options_json, args.query_options_file)
    logical_plan = _parse_logical_plan(args.logical_plan_json, args.logical_plan_file)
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
    expanded_cases = _expand_cases_for_query_execution_mode(
        parsed_cases,
        query_execution_mode=args.query_execution_mode,
    )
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
    _validate_reference_policy(
        cases,
        reference_cold_root=reference_cold_root,
        allow_s3_reference=args.allow_s3_reference,
    )
    if args.plan_only:
        results = [
            _plan_only_case(
                case,
                bucket=args.bucket,
                exchange_prefix=args.exchange_prefix,
                stamp=args.stamp,
            )
            for case in cases
        ]
    else:
        concurrency = max(1, int(args.case_concurrency))
        if concurrency == 1:
            results = [
                _run_case(
                    case,
                    function_name=args.function_name,
                    bucket=args.bucket,
                    exchange_prefix=args.exchange_prefix,
                    stamp=args.stamp,
                    client_read_timeout=args.client_read_timeout,
                    reference_cold_root=reference_cold_root,
                )
                for case in cases
            ]
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [
                    executor.submit(
                        _run_case,
                        case,
                        function_name=args.function_name,
                        bucket=args.bucket,
                        exchange_prefix=args.exchange_prefix,
                        stamp=args.stamp,
                        client_read_timeout=args.client_read_timeout,
                        reference_cold_root=reference_cold_root,
                    )
                    for case in cases
                ]
                results = [f.result() for f in futures]

    raw_path, table_path = _artifact_paths(Path(args.artifact_root), args.stamp)
    raw_payload = {
        "stamp": args.stamp,
        "function_name": args.function_name,
        "bucket": args.bucket,
        "exchange_prefix": args.exchange_prefix,
        "query_execution_mode": args.query_execution_mode,
        "case_expansion": "independent_per_query",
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
