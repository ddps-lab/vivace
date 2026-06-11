"""Local oracle helpers for custom logical-plan Lambda requests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from vivace_olap.core.comparison import dataframes_equal_exact, difference_diagnostics
from vivace_olap.core.config import DatasetSpec, QuerySpec, resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.core.interval import (
    build_intervals_with_stats,
    read_duration_encoded_intervals,
    read_duration_encoded_scd2_intervals,
    read_interval_partitioned,
    read_materialized_intervals,
    read_open_intervals_with_ap_stitch,
    read_scd2_intervals,
)
from vivace_olap.ir import LogicalNode, LogicalPlan, contracts_for_plan, logical_plan_from_dict, logical_plan_to_dict
from vivace_olap.lambda_exec.io import read_final_dataframe
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.planner import PhysicalPlannerOptions, execute_same_base_stage, physical_plan_to_dict


@dataclass(frozen=True)
class CustomLogicalPlanReference:
    dataset_spec: DatasetSpec
    query_spec: QuerySpec
    logical_plan: LogicalPlan
    outputs: dict[str, pl.DataFrame]
    metrics: dict[str, Any]


def compare_custom_logical_plan_outputs(
    actual: dict[str, pl.DataFrame],
    reference: CustomLogicalPlanReference,
) -> dict[str, Any]:
    """Compare custom logical-plan outputs against a local reference oracle."""
    output_ids = tuple(reference.logical_plan.outputs)
    comparison: dict[str, Any] = {}
    for output_id in output_ids:
        expected_frame = reference.outputs.get(output_id)
        actual_frame = actual.get(output_id)
        if expected_frame is None:
            comparison[output_id] = {
                "equivalent": False,
                "reason": "reference_output_missing",
                "actual_rows": actual_frame.height if actual_frame is not None else None,
                "reference_rows": None,
            }
            continue
        if actual_frame is None:
            comparison[output_id] = {
                "equivalent": False,
                "reason": "actual_output_missing",
                "actual_rows": None,
                "reference_rows": expected_frame.height,
            }
            continue
        output_node = reference.logical_plan.node(output_id)
        comparison[output_id] = _compare_custom_output_frame(
            actual_frame,
            expected_frame,
            output_node,
        )

    extra_actual = sorted(set(actual) - set(output_ids))
    return {
        "all_equivalent": all(item.get("equivalent") for item in comparison.values()) and not extra_actual,
        "comparison": comparison,
        "extra_actual_outputs": extra_actual,
        "reference_metrics": reference.metrics,
    }


def compare_custom_logical_plan_final_results(
    request: ExecutionRequest,
    final_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Read remote final-result handles and compare them with the local oracle."""
    reference = compute_custom_logical_plan_reference(request)
    actual = {
        output_id: read_final_dataframe(final_results[output_id])
        for output_id in reference.logical_plan.outputs
        if output_id in final_results
    }
    comparison = compare_custom_logical_plan_outputs(actual, reference)
    comparison["final_result_outputs"] = sorted(final_results)
    return comparison


def execute_custom_logical_plan_request(
    request: ExecutionRequest,
    *,
    execution_mode: str,
) -> CustomLogicalPlanReference:
    """Execute a schema-validated custom logical-plan request over an interval basis.

    This is the shared implementation for the local oracle and the restricted
    Lambda single-worker route. It does not provide cross-worker merge laws for
    arbitrary logical-plan outputs.
    """
    if request.logical_plan is None:
        raise ValueError("custom logical-plan execution requires request.logical_plan")

    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    logical_plan = logical_plan_from_dict(request.logical_plan)
    planner_options = custom_logical_plan_physical_options(request)
    required_columns = custom_logical_plan_required_columns(logical_plan)
    pk_shard = (
        request.task.boundary.pk_shard
        if request.task is not None and request.task.boundary.pk_shard is not None
        else None
    )
    pk_shard_count = (
        request.task.boundary.pk_shard_count
        if request.task is not None and request.task.boundary.pk_shard_count is not None
        else None
    )
    intervals, build_stats = _load_custom_plan_interval_basis(
        request=request,
        dataset_spec=dataset_spec,
        required_columns=required_columns,
        pk_shard=pk_shard,
        pk_shard_count=pk_shard_count,
    )
    execution = execute_same_base_stage(
        intervals,
        logical_plan,
        pk_columns=list(dataset_spec.pk_columns),
        options=planner_options,
    )
    metrics = {
        "execution_mode": execution_mode,
        "logical_plan": logical_plan_to_dict(logical_plan),
        "physical_plan": physical_plan_to_dict(execution.physical_plan),
        "required_columns": required_columns,
        "build_intervals": build_stats,
        "materialized_node_ids": list(execution.materialized_node_ids),
        "result_rows": {output_id: frame.height for output_id, frame in execution.outputs.items()},
    }
    return CustomLogicalPlanReference(
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        logical_plan=logical_plan,
        outputs=execution.outputs,
        metrics=metrics,
    )


def _load_custom_plan_interval_basis(
    *,
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
    required_columns: list[str],
    pk_shard: int | None,
    pk_shard_count: int | None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    form = request.cold_tier_form
    common = {
        "dataset": dataset_spec,
        "start": request.execution_start,
        "end": request.execution_end,
        "instance_types": request.normalized_instance_types,
        "regions": request.normalized_regions,
        "required_columns": required_columns,
        "pk_shard": pk_shard,
        "pk_shard_count": pk_shard_count,
    }
    if form == "interval":
        intervals, stats = read_materialized_intervals(**common)
    elif form == "scd2":
        intervals, stats = read_scd2_intervals(**common)
    elif form == "scd2_duration":
        intervals, stats = read_duration_encoded_scd2_intervals(**common)
    elif form == "interval_duration":
        intervals, stats = read_duration_encoded_intervals(**common)
    elif form == "interval_open":
        intervals, stats = read_open_intervals_with_ap_stitch(**common)
    elif form == "interval_partitioned":
        intervals, stats = read_interval_partitioned(**common)
    else:
        intervals, stats = build_intervals_with_stats(
            **common,
            use_anchor_points=request.use_anchor_points,
        )
    stats["cold_tier_form"] = form
    return intervals, stats


def custom_logical_plan_physical_options(request: ExecutionRequest) -> PhysicalPlannerOptions:
    """Parse physical-planner ablation knobs for a custom logical-plan request."""
    options = request.query_options or {}
    logical_options = options.get("logical_plan") if isinstance(options.get("logical_plan"), dict) else {}
    materialize_node_ids = logical_options.get("materialize_node_ids", ())
    if materialize_node_ids is None:
        materialize_node_ids = ()
    if not isinstance(materialize_node_ids, (list, tuple)):
        raise ValueError("query_options.logical_plan.materialize_node_ids must be a list")
    return PhysicalPlannerOptions(
        materialize_windows=bool(logical_options.get("materialize_windows", False)),
        materialize_step_timeline=bool(logical_options.get("materialize_step_timeline", False)),
        materialize_node_ids=frozenset(str(node_id) for node_id in materialize_node_ids),
    )


def _common_ordered_columns(left: pl.DataFrame, right: pl.DataFrame) -> list[str]:
    return [column for column in right.columns if column in left.columns]


def _compare_custom_output_frame(
    actual: pl.DataFrame,
    expected: pl.DataFrame,
    output_node: LogicalNode,
) -> dict[str, Any]:
    if output_node.operator == "duration_aggregate":
        return _compare_duration_aggregate_partials(actual, expected, output_node)

    columns = _common_ordered_columns(actual, expected)
    equivalent = dataframes_equal_exact(actual, expected, columns) if columns else actual.height == expected.height
    return {
        "equivalent": equivalent,
        "actual_rows": actual.height,
        "reference_rows": expected.height,
        "columns": columns,
        "comparator": "dataframes_equal_exact",
        "diagnostics": None
        if equivalent
        else difference_diagnostics(actual, expected, columns)
        if columns
        else {"reason": "no_common_columns"},
    }


def _compare_duration_aggregate_partials(
    actual: pl.DataFrame,
    expected: pl.DataFrame,
    output_node: LogicalNode,
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compare additive duration partials while tolerating floating reduction order.

    The key set and all non-floating columns still use exact equality. Only the
    floating partials allow a tiny tolerance because local and Lambda merge paths
    can sum the same terms in a different order.
    """
    columns = _common_ordered_columns(actual, expected)
    missing_actual = [column for column in expected.columns if column not in actual.columns]
    missing_reference = [column for column in actual.columns if column not in expected.columns]
    key_columns = list(output_node.group_columns)
    diagnostics: dict[str, Any] = {}

    if missing_actual or missing_reference:
        diagnostics["missing_actual_columns"] = missing_actual
        diagnostics["extra_actual_columns"] = missing_reference

    if not columns:
        return {
            "equivalent": actual.height == expected.height == 0 and not missing_actual and not missing_reference,
            "actual_rows": actual.height,
            "reference_rows": expected.height,
            "columns": columns,
            "comparator": "duration_aggregate_partials_tolerant",
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "diagnostics": diagnostics or {"reason": "no_common_columns"},
        }

    actual_cmp = actual.select(columns)
    expected_cmp = expected.select(columns)
    if not key_columns:
        actual_cmp = actual_cmp.with_columns(pl.lit(0).alias("_scalar_group"))
        expected_cmp = expected_cmp.with_columns(pl.lit(0).alias("_scalar_group"))
        key_columns = ["_scalar_group"]

    rows_equal = actual.height == expected.height
    group_set_equal = (
        actual_cmp.select(key_columns).sort(key_columns).equals(
            expected_cmp.select(key_columns).sort(key_columns)
        )
        if rows_equal
        else False
    )
    if not rows_equal:
        diagnostics["row_count_mismatch"] = {
            "actual_rows": actual.height,
            "reference_rows": expected.height,
        }
    if not group_set_equal:
        diagnostics["group_mismatch"] = difference_diagnostics(
            actual_cmp.select(key_columns),
            expected_cmp.select(key_columns),
            key_columns,
            key_columns=key_columns,
        )

    compare_columns = [column for column in columns if column not in key_columns]
    float_columns = [
        column
        for column in compare_columns
        if actual.schema.get(column) in (pl.Float32, pl.Float64)
        or expected.schema.get(column) in (pl.Float32, pl.Float64)
    ]
    exact_columns = [*key_columns, *[column for column in compare_columns if column not in float_columns]]
    exact_equal = dataframes_equal_exact(actual_cmp, expected_cmp, exact_columns) if exact_columns else rows_equal
    if not exact_equal:
        diagnostics["exact_column_mismatch"] = difference_diagnostics(
            actual_cmp,
            expected_cmp,
            exact_columns,
            key_columns=key_columns,
        )

    float_diagnostics: dict[str, Any] = {}
    floats_equal = True
    aligned = actual_cmp.join(expected_cmp, on=key_columns, how="inner", suffix="_rhs")
    if aligned.height != expected.height:
        floats_equal = False
        float_diagnostics["aligned_rows"] = aligned.height

    for column in float_columns:
        rhs = f"{column}_rhs"
        if column not in aligned.columns or rhs not in aligned.columns:
            floats_equal = False
            float_diagnostics[column] = {"reason": "missing_aligned_column"}
            continue
        diff = (pl.col(column) - pl.col(rhs)).abs()
        denom = pl.max_horizontal(pl.col(column).abs(), pl.col(rhs).abs(), pl.lit(abs_tol))
        stats = aligned.select(
            diff.max().alias("max_abs_diff"),
            (diff / denom).max().alias("max_rel_diff"),
        ).row(0, named=True)
        max_abs_diff = float(stats["max_abs_diff"] or 0.0)
        max_rel_diff = float(stats["max_rel_diff"] or 0.0)
        column_equal = max_abs_diff <= abs_tol or max_rel_diff <= rel_tol
        floats_equal = floats_equal and column_equal
        float_diagnostics[column] = {
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
            "equivalent": column_equal,
        }
    if float_diagnostics:
        diagnostics["float_columns"] = float_diagnostics

    equivalent = (
        not missing_actual
        and not missing_reference
        and rows_equal
        and group_set_equal
        and exact_equal
        and floats_equal
    )
    return {
        "equivalent": equivalent,
        "actual_rows": actual.height,
        "reference_rows": expected.height,
        "columns": columns,
        "comparator": "duration_aggregate_partials_tolerant",
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
        "diagnostics": None if equivalent else diagnostics,
    }


def custom_logical_plan_required_columns(plan: LogicalPlan) -> list[str]:
    columns: set[str] = set()
    for contract in contracts_for_plan(plan):
        columns.update(contract.required_columns)
    return sorted(columns)


def compute_custom_logical_plan_reference(request: ExecutionRequest) -> CustomLogicalPlanReference:
    """Evaluate a schema-validated custom logical-plan request as a local oracle.

    This helper is not the Lambda execution route. It builds the ordinary exact
    interval basis locally, then runs the same narrow same-base physical planner
    used by local composition benchmarks. Remote benchmark runners can compare
    Lambda AP-seeded outputs against this reference once custom execution
    exists.
    """
    reference = execute_custom_logical_plan_request(
        request,
        execution_mode="local_interval_materialization_oracle",
    )
    return CustomLogicalPlanReference(
        dataset_spec=reference.dataset_spec,
        query_spec=reference.query_spec,
        logical_plan=reference.logical_plan,
        outputs=reference.outputs,
        metrics={
            **reference.metrics,
            "reference_mode": "local_interval_materialization_oracle",
        },
    )
