from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import polars as pl

from vivace_olap.core.aligned import (
    top_k_timeline_intervals,
    winner_timeline_from_top_k,
)
from vivace_olap.core.comparison import (
    canonicalize_q4_threshold_intervals,
    coalesce_interval_results,
    compare_q2_aggregates,
    dataframes_equal_exact,
)
from vivace_olap.core.config import resolve_dataset_spec
from vivace_olap.core.file_utils import get_in_range_anchor_files, get_required_files
from vivace_olap.core.queries import (
    q1_predicate_windows,
    q2_duration_weighted_aggregation,
    q3_d_difference_windows,
    q3_i_intersection_windows,
    q3_u_union_windows,
    q4_count_timeline,
)
from vivace_olap.core.storage import filter_existing_paths
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.lambda_exec.planner import build_runtime_plan
from vivace_olap.cli.run_olap_lambda_exec_matrix import (
    MatrixCase,
    _artifact_paths,
    _expand_cases_for_query_execution_mode,
    _run_case,
    _summary_row,
    _validate_reference_policy,
)
from vivace_olap.paths import SERVERLESS_OLAP_ACTIVE_RUNTIME_ROOT
from vivace_olap.serverless_lab.runner import run_coordinator_local
from vivace_olap.workloads.definitions import WorkloadSpec
from vivace_olap.workloads.registry import get_workload, load_workloads, workloads_for_suite, workloads_for_trigger


SYNTHETIC_PK_COLUMNS = ["InstanceType", "Region", "AZ"]


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)


def _selected_workloads(args: argparse.Namespace) -> tuple[WorkloadSpec, ...]:
    selectors = [bool(args.workload), bool(args.suite), bool(args.trigger)]
    if sum(selectors) > 1:
        raise ValueError("Use only one of --workload, --suite, or --trigger")
    if args.workload:
        return (get_workload(args.workload, include_disabled=args.include_disabled),)
    if args.suite:
        return workloads_for_suite(args.suite, include_disabled=args.include_disabled)
    if args.trigger:
        return workloads_for_trigger(args.trigger, include_disabled=args.include_disabled)
    return load_workloads(include_disabled=args.include_disabled)


def _request_for_workload(workload: WorkloadSpec, *, spill_root: Path) -> ExecutionRequest:
    if workload.window is None:
        raise ValueError("coordinator_local workloads require a window")
    local_spill_dir = spill_root / workload.id
    return ExecutionRequest.from_dict(
        {
            "mode": "coordinator",
            "query_id": workload.id,
            "execution_backend": workload.execution.backend or "interval",
            "dataset": workload.dataset,
            "query_spec": workload.query_spec,
            "query_options": workload.query_options,
            "queries": list(workload.queries),
            "logical_plan": workload.logical_plan,
            "start": workload.window.start,
            "end": workload.window.end,
            "return_mode": "auto",
            "local_spill_dir": str(local_spill_dir),
            "chunking_strategy": workload.execution.chunking_strategy,
            "max_workers": workload.execution.max_workers,
            "memory_budget_mb": workload.execution.memory_mb,
            "cold_tier_form": workload.execution.options.get("cold_tier_form", "cdc"),
        }
    )


def _env_for_workload(workload: WorkloadSpec) -> dict[str, str]:
    env: dict[str, str] = {}
    if workload.execution.data_mode:
        env["VIVACE_OLAP_DATA_MODE"] = workload.execution.data_mode
    aws_region = workload.execution.options.get("aws_region")
    if aws_region:
        env["AWS_REGION"] = str(aws_region)
        env["AWS_DEFAULT_REGION"] = str(aws_region)
    return env


@contextmanager
def _temporary_env(env: dict[str, str]):
    previous = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _skip_result(workload: WorkloadSpec, reason: str) -> dict[str, Any]:
    return {
        "id": workload.id,
        "suite": workload.suite_id,
        "target": workload.execution.target,
        "status": "skipped",
        "reason": reason,
    }


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def _synthetic_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows)


def _synthetic_check(
    name: str,
    equivalent: bool,
    *,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "equivalent": bool(equivalent),
        "details": details or {},
    }


def _intervals_equal(left: pl.DataFrame, right: pl.DataFrame, columns: list[str]) -> bool:
    return dataframes_equal_exact(left.select(columns), right.select(columns), columns)


def _clip_intervals(intervals: pl.DataFrame, *, start: datetime, end: datetime) -> pl.DataFrame:
    if intervals.height == 0:
        return intervals
    return (
        intervals
        .filter((pl.col("From") < pl.lit(end)) & (pl.col("To") > pl.lit(start)))
        .with_columns(
            [
                pl.max_horizontal(pl.col("From"), pl.lit(start)).alias("From"),
                pl.min_horizontal(pl.col("To"), pl.lit(end)).alias("To"),
            ]
        )
        .filter(pl.col("From") < pl.col("To"))
    )


def _run_synthetic_carry_in_boundary(_workload: WorkloadSpec) -> list[dict[str, Any]]:
    intervals = _synthetic_frame(
        [
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1),
                "To": _utc(2024, 6, 2),
                "SpotPrice": 0.04,
            },
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 2),
                "To": _utc(2024, 6, 3),
                "SpotPrice": 0.07,
            },
        ]
    )
    actual = q1_predicate_windows(intervals, "SpotPrice", 0.05, "lt")
    expected = _synthetic_frame(
        [
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1),
                "To": _utc(2024, 6, 2),
            }
        ]
    )
    return [
        _synthetic_check(
            "q1_carry_in_boundary",
            _intervals_equal(actual, expected, [*SYNTHETIC_PK_COLUMNS, "From", "To"]),
            details={"actual_rows": actual.height, "expected_rows": expected.height},
        )
    ]


def _run_synthetic_duration_weighted(_workload: WorkloadSpec) -> list[dict[str, Any]]:
    intervals = _synthetic_frame(
        [
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 0),
                "To": _utc(2024, 6, 1, 1),
                "T3": 2.0,
            },
            {
                "InstanceType": "c5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 1),
                "To": _utc(2024, 6, 1, 4),
                "T3": 6.0,
            },
        ]
    )
    actual = q2_duration_weighted_aggregation(intervals, "T3", ["Region"])
    expected = pl.DataFrame(
        {
            "Region": ["us-east-1"],
            "twa_T3": [5.0],
            "total_duration_s": [14_400],
            "min_T3": [2.0],
            "max_T3": [6.0],
        }
    )
    comparison = compare_q2_aggregates(
        actual,
        expected,
        group_columns=["Region"],
        value_column="T3",
    )
    return [
        _synthetic_check(
            "q2_duration_weighted_average",
            bool(comparison["equivalent"]),
            details={
                "max_abs_diff": comparison["max_abs_diff"],
                "duration_equal": comparison["duration_equal"],
            },
        )
    ]


def _run_synthetic_safe_cheap(_workload: WorkloadSpec) -> list[dict[str, Any]]:
    intervals = _synthetic_frame(
        [
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 0),
                "To": _utc(2024, 6, 1, 1),
                "SpotPrice": 0.04,
                "SPS": 4,
            },
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 1),
                "To": _utc(2024, 6, 1, 2),
                "SpotPrice": 0.04,
                "SPS": 2,
            },
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 2),
                "To": _utc(2024, 6, 1, 3),
                "SpotPrice": 0.06,
                "SPS": 4,
            },
        ]
    )
    intersection = q3_i_intersection_windows(intervals, SYNTHETIC_PK_COLUMNS, "SpotPrice", 0.05, "lt", "SPS", 3, "ge")
    difference = q3_d_difference_windows(intervals, SYNTHETIC_PK_COLUMNS, "SpotPrice", 0.05, "lt", "SPS", 3, "ge")
    expected_i = intervals.head(1).select([*SYNTHETIC_PK_COLUMNS, "From", "To"])
    expected_d = intervals.slice(1, 1).select([*SYNTHETIC_PK_COLUMNS, "From", "To"])
    return [
        _synthetic_check("q3_i_same_base_boolean", _intervals_equal(intersection, expected_i, [*SYNTHETIC_PK_COLUMNS, "From", "To"])),
        _synthetic_check("q3_d_same_base_difference", _intervals_equal(difference, expected_d, [*SYNTHETIC_PK_COLUMNS, "From", "To"])),
    ]


def _run_synthetic_fallback_union(_workload: WorkloadSpec) -> list[dict[str, Any]]:
    intervals = _synthetic_frame(
        [
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 0),
                "To": _utc(2024, 6, 1, 1),
                "SpotPrice": 0.04,
                "SPS": 2,
            },
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 1),
                "To": _utc(2024, 6, 1, 2),
                "SpotPrice": 0.07,
                "SPS": 4,
            },
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 2),
                "To": _utc(2024, 6, 1, 3),
                "SpotPrice": 0.07,
                "SPS": 2,
            },
        ]
    )
    actual = q3_u_union_windows(intervals, SYNTHETIC_PK_COLUMNS, "SpotPrice", 0.05, "lt", "SPS", 3, "ge")
    expected = _synthetic_frame(
        [
            {
                "InstanceType": "m5.large",
                "Region": "us-east-1",
                "AZ": "use1-az1",
                "From": _utc(2024, 6, 1, 0),
                "To": _utc(2024, 6, 1, 2),
            }
        ]
    )
    return [
        _synthetic_check(
            "q3_u_adjacent_union_coalesces",
            _intervals_equal(actual, expected, [*SYNTHETIC_PK_COLUMNS, "From", "To"]),
        )
    ]


def _run_synthetic_market_depth(_workload: WorkloadSpec) -> list[dict[str, Any]]:
    intervals = _synthetic_frame(
        [
            {"InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 3), "SpotPrice": 0.04},
            {"InstanceType": "b", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 1), "To": _utc(2024, 6, 1, 2), "SpotPrice": 0.03},
            {"InstanceType": "c", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 2), "To": _utc(2024, 6, 1, 4), "SpotPrice": 0.02},
        ]
    )
    actual = q4_count_timeline(intervals, SYNTHETIC_PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt", count_threshold=1)
    expected = pl.DataFrame(
        {
            "Region": ["us-east-1"],
            "From": [_utc(2024, 6, 1, 1)],
            "To": [_utc(2024, 6, 1, 3)],
            "count": [2],
        }
    )
    return [
        _synthetic_check(
            "q4_market_depth_threshold",
            _intervals_equal(actual, expected, ["Region", "From", "To", "count"]),
        )
    ]


def _run_synthetic_month_boundary(_workload: WorkloadSpec) -> list[dict[str, Any]]:
    intervals = _synthetic_frame(
        [
            {"InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 15), "To": _utc(2024, 7, 15), "SpotPrice": 0.04},
            {"InstanceType": "b", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 7, 1), "To": _utc(2024, 8, 1), "SpotPrice": 0.03},
            {"InstanceType": "c", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1), "To": _utc(2024, 8, 1), "SpotPrice": 0.08},
        ]
    )
    full_q1 = coalesce_interval_results(
        q1_predicate_windows(intervals, "SpotPrice", 0.05, "lt"),
        SYNTHETIC_PK_COLUMNS,
    )
    full_q4 = q4_count_timeline(intervals, SYNTHETIC_PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt", count_threshold=1)

    chunk_windows = [(_utc(2024, 6, 1), _utc(2024, 7, 1)), (_utc(2024, 7, 1), _utc(2024, 8, 1))]
    chunk_q1 = []
    chunk_q4 = []
    for start, end in chunk_windows:
        chunk = _clip_intervals(intervals, start=start, end=end)
        chunk_q1.append(q1_predicate_windows(chunk, "SpotPrice", 0.05, "lt"))
        chunk_q4.append(q4_count_timeline(chunk, SYNTHETIC_PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt", count_threshold=1))

    merged_q1 = coalesce_interval_results(pl.concat(chunk_q1), SYNTHETIC_PK_COLUMNS)
    merged_q4 = canonicalize_q4_threshold_intervals(pl.concat(chunk_q4), "Region")
    return [
        _synthetic_check(
            "q1_month_boundary_coalescing",
            _intervals_equal(merged_q1, full_q1, [*SYNTHETIC_PK_COLUMNS, "From", "To"]),
        ),
        _synthetic_check(
            "q4_month_boundary_count_merge",
            _intervals_equal(merged_q4, full_q4, ["Region", "From", "To", "count"]),
            details={"chunk_q4_rows": sum(frame.height for frame in chunk_q4)},
        ),
    ]


def _run_synthetic_cohort_winner(_workload: WorkloadSpec) -> list[dict[str, Any]]:
    candidate_keys = [
        {"InstanceType": "a", "Region": "us-east-1", "AZ": "z1"},
        {"InstanceType": "b", "Region": "us-east-1", "AZ": "z1"},
        {"InstanceType": "c", "Region": "us-east-1", "AZ": "z1"},
        {"InstanceType": "d", "Region": "us-east-1", "AZ": "z1"},
    ]
    values = {
        "a": [0.05, 0.03],
        "b": [0.04, 0.04],
        "c": [0.06, 0.02],
        "d": [0.07, 0.05],
    }
    histories = []
    for key in candidate_keys:
        name = str(key["InstanceType"])
        histories.append(
            _synthetic_frame(
                [
                    {**key, "From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 1), "SpotPrice": values[name][0]},
                    {**key, "From": _utc(2024, 6, 1, 1), "To": _utc(2024, 6, 1, 2), "SpotPrice": values[name][1]},
                ]
            )
        )
    top_k = top_k_timeline_intervals(
        histories,
        pk_columns=SYNTHETIC_PK_COLUMNS,
        candidate_keys=candidate_keys,
        value_column="SpotPrice",
        comparator="lt",
        k=2,
    )
    winner = winner_timeline_from_top_k(top_k, pk_columns=SYNTHETIC_PK_COLUMNS)
    expected_winner = _synthetic_frame(
        [
            {"From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 1), "InstanceType": "b", "Region": "us-east-1", "AZ": "z1", "winner_value": 0.04},
            {"From": _utc(2024, 6, 1, 1), "To": _utc(2024, 6, 1, 2), "InstanceType": "c", "Region": "us-east-1", "AZ": "z1", "winner_value": 0.02},
        ]
    )
    expected_top_k = _synthetic_frame(
        [
            {"From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 1), "rank": 1, "InstanceType": "b", "Region": "us-east-1", "AZ": "z1", "selected_value": 0.04},
            {"From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 1), "rank": 2, "InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "selected_value": 0.05},
            {"From": _utc(2024, 6, 1, 1), "To": _utc(2024, 6, 1, 2), "rank": 1, "InstanceType": "c", "Region": "us-east-1", "AZ": "z1", "selected_value": 0.02},
            {"From": _utc(2024, 6, 1, 1), "To": _utc(2024, 6, 1, 2), "rank": 2, "InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "selected_value": 0.03},
        ]
    )
    return [
        _synthetic_check("aq_winner_small_cohort", _intervals_equal(winner, expected_winner, ["From", "To", *SYNTHETIC_PK_COLUMNS, "winner_value"])),
        _synthetic_check("aq_topk_small_cohort", _intervals_equal(top_k, expected_top_k, ["From", "To", "rank", *SYNTHETIC_PK_COLUMNS, "selected_value"])),
    ]


def _run_synthetic_ceased_reentry(_workload: WorkloadSpec) -> list[dict[str, Any]]:
    intervals = _synthetic_frame(
        [
            {"InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 1), "SpotPrice": 0.04, "Ceased": False},
            {"InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 1), "To": _utc(2024, 6, 1, 2), "SpotPrice": None, "Ceased": True},
            {"InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 2), "To": _utc(2024, 6, 1, 3), "SpotPrice": 0.03, "Ceased": False},
            {"InstanceType": "b", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 3), "SpotPrice": 0.02, "Ceased": False},
        ]
    )
    q1 = q1_predicate_windows(intervals, "SpotPrice", 0.05, "lt")
    expected_q1 = _synthetic_frame(
        [
            {"InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 1)},
            {"InstanceType": "a", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 2), "To": _utc(2024, 6, 1, 3)},
            {"InstanceType": "b", "Region": "us-east-1", "AZ": "z1", "From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 3)},
        ]
    )
    q4 = q4_count_timeline(intervals, SYNTHETIC_PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt", count_threshold=1)
    expected_q4 = _synthetic_frame(
        [
            {"Region": "us-east-1", "From": _utc(2024, 6, 1, 0), "To": _utc(2024, 6, 1, 1), "count": 2},
            {"Region": "us-east-1", "From": _utc(2024, 6, 1, 2), "To": _utc(2024, 6, 1, 3), "count": 2},
        ]
    )
    return [
        _synthetic_check("q1_ceased_reentry_windows", _intervals_equal(q1, expected_q1, [*SYNTHETIC_PK_COLUMNS, "From", "To"])),
        _synthetic_check("q4_ceased_reentry_depth", _intervals_equal(q4, expected_q4, ["Region", "From", "To", "count"])),
    ]


SYNTHETIC_WORKLOADS = {
    "carry_in_boundary": _run_synthetic_carry_in_boundary,
    "duration_weighted": _run_synthetic_duration_weighted,
    "safe_cheap": _run_synthetic_safe_cheap,
    "fallback_union": _run_synthetic_fallback_union,
    "market_depth": _run_synthetic_market_depth,
    "month_boundary": _run_synthetic_month_boundary,
    "cohort_winner": _run_synthetic_cohort_winner,
    "ceased_reentry": _run_synthetic_ceased_reentry,
}


def _run_synthetic_workload(workload: WorkloadSpec) -> dict[str, Any]:
    started = perf_counter()
    synthetic_id = workload.dataset.split(":", 1)[1]
    runner = SYNTHETIC_WORKLOADS.get(synthetic_id)
    if runner is None:
        return _skip_result(workload, f"synthetic workload adapter is not registered: {synthetic_id}")
    try:
        checks = runner(workload)
    except Exception as exc:
        return {
            "id": workload.id,
            "suite": workload.suite_id,
            "target": workload.execution.target,
            "status": "error",
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "elapsed_s": perf_counter() - started,
        }
    all_exact = all(check["equivalent"] for check in checks)
    return {
        "id": workload.id,
        "suite": workload.suite_id,
        "target": workload.execution.target,
        "status": "ok" if all_exact else "mismatch",
        "all_queries_exact": all_exact,
        "check_count": len(checks),
        "checks": checks,
        "elapsed_s": perf_counter() - started,
    }


def _contract_files_for_workload(workload: WorkloadSpec) -> list[str]:
    if workload.window is None:
        raise ValueError("contract_validation workloads require a window")
    dataset_spec = resolve_dataset_spec(workload.dataset)
    anchor_file, carry_in_cp, in_range_cps = get_required_files(
        workload.window.start,
        workload.window.end,
        dataset_spec.dedup_data_path,
    )
    in_range_aps = get_in_range_anchor_files(
        workload.window.start,
        workload.window.end,
        dataset_spec.dedup_data_path,
    )
    return sorted(set(filter_existing_paths([anchor_file, carry_in_cp, *in_range_cps, *in_range_aps])))


def _run_contract_validation(workload: WorkloadSpec) -> dict[str, Any]:
    started = perf_counter()
    dataset_spec = resolve_dataset_spec(workload.dataset)
    pk_time_columns = [*dataset_spec.pk_columns, dataset_spec.time_column]
    expected_violation = bool(workload.execution.options.get("expect_violation", False))
    sample_limit = int(workload.execution.options.get("sample_limit", 5))

    files = _contract_files_for_workload(workload)
    file_summaries: list[dict[str, Any]] = []
    total_rows = 0
    total_duplicate_groups = 0
    total_extra_rows = 0
    total_conflict_groups = 0
    total_conflict_extra_rows = 0
    max_multiplicity = 0
    samples: list[dict[str, Any]] = []

    for file_path in files:
        lf = pl.scan_parquet(file_path)
        schema = lf.collect_schema()
        missing = [column for column in pk_time_columns if column not in schema.names()]
        if missing:
            raise ValueError(f"{file_path}: missing contract columns {missing}")

        total = lf.select(pl.len()).collect().item()
        payload_columns = [column for column in schema.names() if column not in pk_time_columns]
        duplicates = (
            lf
            .group_by(pk_time_columns)
            .len()
            .filter(pl.col("len") > 1)
        )
        summary = duplicates.select(
            pl.len().alias("duplicate_groups"),
            (pl.col("len").sum() - pl.len()).alias("extra_rows"),
            pl.col("len").max().alias("max_multiplicity"),
        ).collect().to_dicts()[0]
        duplicate_groups = int(summary["duplicate_groups"] or 0)
        extra_rows = int(summary["extra_rows"] or 0)
        file_max = int(summary["max_multiplicity"] or 0)
        conflict_groups = 0
        conflict_extra_rows = 0
        conflict_max = 0
        if duplicate_groups and payload_columns:
            conflicts = (
                lf
                .group_by(pk_time_columns)
                .agg(
                    pl.len().alias("len"),
                    pl.struct(payload_columns).n_unique().alias("payload_versions"),
                )
                .filter((pl.col("len") > 1) & (pl.col("payload_versions") > 1))
            )
            conflict_summary = conflicts.select(
                pl.len().alias("conflict_groups"),
                (pl.col("len").sum() - pl.len()).alias("conflict_extra_rows"),
                pl.col("len").max().alias("conflict_max_multiplicity"),
            ).collect().to_dicts()[0]
            conflict_groups = int(conflict_summary["conflict_groups"] or 0)
            conflict_extra_rows = int(conflict_summary["conflict_extra_rows"] or 0)
            conflict_max = int(conflict_summary["conflict_max_multiplicity"] or 0)
            if conflict_groups and len(samples) < sample_limit:
                remaining = sample_limit - len(samples)
                samples.extend(
                    conflicts
                    .sort(pk_time_columns)
                    .head(remaining)
                    .collect()
                    .to_dicts()
                )
        total_rows += int(total)
        total_duplicate_groups += duplicate_groups
        total_extra_rows += extra_rows
        total_conflict_groups += conflict_groups
        total_conflict_extra_rows += conflict_extra_rows
        max_multiplicity = max(max_multiplicity, file_max, conflict_max)
        file_summaries.append(
            {
                "file": file_path,
                "rows": int(total),
                "duplicate_groups": duplicate_groups,
                "extra_rows": extra_rows,
                "conflict_groups": conflict_groups,
                "conflict_extra_rows": conflict_extra_rows,
                "max_multiplicity": file_max or None,
            }
        )

    contract_pass = total_conflict_groups == 0
    status = "ok" if contract_pass or expected_violation else "contract_violation"
    if expected_violation and contract_pass:
        status = "unexpected_pass"

    return {
        "id": workload.id,
        "suite": workload.suite_id,
        "target": workload.execution.target,
        "status": status,
        "contract": "pk_time_unique",
        "contract_pass": contract_pass,
        "expected_violation": expected_violation,
        "dataset": workload.dataset,
        "window": workload.window,
        "files_checked": len(files),
        "rows_checked": total_rows,
        "duplicate_groups": total_duplicate_groups,
        "extra_rows": total_extra_rows,
        "exact_duplicate_groups": total_duplicate_groups - total_conflict_groups,
        "conflict_groups": total_conflict_groups,
        "conflict_extra_rows": total_conflict_extra_rows,
        "max_multiplicity": max_multiplicity or None,
        "samples": samples,
        "file_summaries": file_summaries,
        "elapsed_s": perf_counter() - started,
    }


def _run_planner_plan_only(workload: WorkloadSpec, *, spill_root: Path) -> dict[str, Any]:
    started = perf_counter()
    try:
        with _temporary_env(_env_for_workload(workload)):
            plan = build_runtime_plan(_request_for_workload(workload, spill_root=spill_root))
    except Exception as exc:
        credential_blocked = (
            workload.execution.data_mode == "s3"
            and type(exc).__name__ in {"NoCredentialsError", "PartialCredentialsError", "NoAuthTokenError"}
        )
        return {
            "id": workload.id,
            "suite": workload.suite_id,
            "target": workload.execution.target,
            "status": "environment_unavailable" if credential_blocked else "error",
            "environment_dependency": "aws_credentials" if credential_blocked else None,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "elapsed_s": perf_counter() - started,
        }

    decision = plan.planner_decision or {}
    certificate = decision.get("exactness_certificate") if isinstance(decision.get("exactness_certificate"), dict) else None
    return {
        "id": workload.id,
        "suite": workload.suite_id,
        "target": workload.execution.target,
        "status": "ok",
        "dataset": workload.dataset,
        "queries": list(workload.queries),
        "window": workload.window,
        "planner_selection_mode": decision.get("planner_selection_mode"),
        "model_selection_applied": decision.get("model_selection_applied"),
        "current_m7_candidate_id": decision.get("current_m7_candidate_id"),
        "model_selected_candidate_id": decision.get("model_selected_candidate_id"),
        "selected_m7_candidate_id": decision.get("selected_m7_candidate_id"),
        "worker_count": len(plan.worker_tasks),
        "merge_count": len(plan.merge_tasks),
        "worker_memory_mb": sorted({task.memory_mb for task in plan.worker_tasks}),
        "pk_shard_counts": sorted({task.boundary.pk_shard_count or 1 for task in plan.worker_tasks}),
        "candidate_count": decision.get("candidate_count"),
        "prediction_status": decision.get("prediction_status"),
        "exactness_legality_source": decision.get("exactness_legality_source"),
        "exactness_certified": None if certificate is None else certificate.get("certified"),
        "exactness_output_count": None if certificate is None else len(certificate.get("outputs") or []),
        "distributed_fanout_certified": decision.get("distributed_fanout_certified"),
        "uncertified_execution_policy": decision.get("uncertified_execution_policy"),
        "elapsed_s": perf_counter() - started,
    }


def _matrix_case_for_workload(workload: WorkloadSpec) -> MatrixCase:
    if workload.window is None:
        raise ValueError("remote_coordinator workloads require a window")
    return MatrixCase(
        case_id=workload.id,
        dataset=workload.dataset,
        start=workload.window.start,
        end=workload.window.end,
        queries=workload.queries,
        chunking_strategy=workload.execution.chunking_strategy or "monthly",
        max_workers=int(workload.execution.max_workers or 1),
        memory_mb=int(workload.execution.memory_mb or 3072),
        compare_reference=workload.execution.compare_reference,
        query_options=workload.query_options,
        logical_plan=workload.logical_plan,
        cold_tier_form=str(workload.execution.options.get("cold_tier_form", "cdc")),
    )


def _run_remote_coordinator_workload(workload: WorkloadSpec) -> dict[str, Any]:
    started = perf_counter()
    options = workload.execution.options
    repeats = max(1, int(options.get("repeats", 1)))
    base_case = _matrix_case_for_workload(workload)
    cases = _expand_cases_for_query_execution_mode([base_case], query_execution_mode="independent")
    expected_invokes = repeats * len(cases)
    if workload.guards.max_invokes is not None and expected_invokes > int(workload.guards.max_invokes):
        return {
            "id": workload.id,
            "suite": workload.suite_id,
            "target": workload.execution.target,
            "status": "guard_violation",
            "reason": f"expected_invokes={expected_invokes} exceeds max_invokes={workload.guards.max_invokes}",
            "elapsed_s": perf_counter() - started,
        }

    artifact_root = Path(str(options.get("artifact_root", SERVERLESS_OLAP_ACTIVE_RUNTIME_ROOT)))
    stamp = str(
        options.get(
            "artifact_stamp",
            f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{workload.id}",
        )
    )
    function_name = str(options.get("function_name", "vivace-dev-olap-lambda-exec-coordinator"))
    bucket = str(options.get("bucket", "vivace-spotlake-data"))
    exchange_prefix = str(options.get("exchange_prefix", "serverless_olap/dev"))
    client_read_timeout = int(options.get("client_read_timeout", 900))
    reference_cold_root = options.get("reference_cold_root", os.environ.get("VIVACE_SHARED_COLD_ROOT"))
    case_concurrency = max(1, int(options.get("case_concurrency", 1)))

    _validate_reference_policy(
        cases,
        reference_cold_root=None if reference_cold_root is None else str(reference_cold_root),
        allow_s3_reference=workload.guards.allow_s3_reference,
    )

    results: list[dict[str, Any]] = []
    raw_path, table_path = _artifact_paths(artifact_root, stamp)

    def _write_artifacts() -> None:
        raw_payload = {
            "stamp": stamp,
            "workload_id": workload.id,
            "suite": workload.suite_id,
            "function_name": function_name,
            "bucket": bucket,
            "exchange_prefix": exchange_prefix,
            "query_execution_mode": "independent",
            "case_expansion": "independent_per_query",
            "repeats": repeats,
            "case_concurrency": case_concurrency,
            "results": results,
        }
        raw_path.write_text(json.dumps(raw_payload, indent=2, sort_keys=True, default=str) + "\n")
        rows = [_summary_row(result) for result in results]
        with table_path.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()) if rows else ["case_id"])
            writer.writeheader()
            writer.writerows(rows)

    with _temporary_env(_env_for_workload(workload)):
        for repeat_index in range(1, repeats + 1):
            repeated_cases = [replace(case, case_id=f"{case.case_id}_r{repeat_index:02d}") for case in cases]
            if case_concurrency == 1:
                for repeated_case in repeated_cases:
                    results.append(
                        _run_case(
                            repeated_case,
                            function_name=function_name,
                            bucket=bucket,
                            exchange_prefix=exchange_prefix,
                            stamp=stamp,
                            client_read_timeout=client_read_timeout,
                            reference_cold_root=None if reference_cold_root is None else str(reference_cold_root),
                        )
                    )
                    _write_artifacts()
            else:
                with ThreadPoolExecutor(max_workers=case_concurrency) as executor:
                    futures = [
                        executor.submit(
                            _run_case,
                            repeated_case,
                            function_name=function_name,
                            bucket=bucket,
                            exchange_prefix=exchange_prefix,
                            stamp=stamp,
                            client_read_timeout=client_read_timeout,
                            reference_cold_root=None if reference_cold_root is None else str(reference_cold_root),
                        )
                        for repeated_case in repeated_cases
                    ]
                    results.extend(future.result() for future in futures)
                _write_artifacts()

    ok_results = [result for result in results if result.get("status") == "ok"]
    if workload.execution.compare_reference:
        exact_results = [
            result
            for result in ok_results
            if (result.get("reference") or {}).get("all_equivalent") is True
        ]
        exact_runs: int | None = len(exact_results)
        status = "ok" if exact_runs == len(results) else "incomplete"
    else:
        exact_runs = None
        status = "ok" if len(ok_results) == len(results) else "incomplete"
    return {
        "id": workload.id,
        "suite": workload.suite_id,
        "target": workload.execution.target,
        "status": status,
        "runs": len(results),
        "ok_runs": len(ok_results),
        "reference_checked": workload.execution.compare_reference,
        "exact_runs": exact_runs,
        "raw_path": str(raw_path),
        "table_path": str(table_path),
        "elapsed_s": perf_counter() - started,
    }


def _run_one(workload: WorkloadSpec, *, spill_root: Path, run_disabled: bool = False) -> dict[str, Any]:
    if not workload.enabled and not run_disabled:
        return _skip_result(workload, "workload is disabled")
    if workload.execution.target == "contract_validation":
        return _run_contract_validation(workload)
    if workload.dataset.startswith("synthetic:"):
        return _run_synthetic_workload(workload)
    if workload.execution.target == "planner_plan_only":
        return _run_planner_plan_only(workload, spill_root=spill_root)
    if workload.execution.target == "remote_coordinator":
        return _run_remote_coordinator_workload(workload)
    if workload.execution.target != "coordinator_local":
        return _skip_result(workload, f"runner supports coordinator_local only, got {workload.execution.target}")

    started = perf_counter()
    try:
        artifact, rows = run_coordinator_local(
            _request_for_workload(workload, spill_root=spill_root),
            compare_reference=workload.execution.compare_reference,
            worker_env=_env_for_workload(workload),
        )
    except Exception as exc:
        return {
            "id": workload.id,
            "suite": workload.suite_id,
            "target": workload.execution.target,
            "status": "error",
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "elapsed_s": perf_counter() - started,
        }

    summary = artifact.get("summary", {})
    return {
        "id": workload.id,
        "suite": workload.suite_id,
        "target": workload.execution.target,
        "status": summary.get("status", "unknown"),
        "all_queries_exact": summary.get("all_queries_exact"),
        "worker_count": summary.get("worker_count"),
        "merge_count": summary.get("merge_count"),
        "end_to_end_s": summary.get("end_to_end_s"),
        "reference_time_s": summary.get("reference_time_s"),
        "elapsed_s": perf_counter() - started,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local workload manifests")
    parser.add_argument("--workload", default=None)
    parser.add_argument("--suite", default=None)
    parser.add_argument("--trigger", default=None)
    parser.add_argument("--include-disabled", action="store_true")
    parser.add_argument("--run-disabled", action="store_true", help="Execute disabled workloads selected with --include-disabled.")
    parser.add_argument("--spill-root", default="/tmp/vivace_olap_workloads")
    args = parser.parse_args()

    workloads = _selected_workloads(args)
    spill_root = Path(args.spill_root)
    results = [_run_one(workload, spill_root=spill_root, run_disabled=args.run_disabled) for workload in workloads]
    print(json.dumps({"results": results}, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
