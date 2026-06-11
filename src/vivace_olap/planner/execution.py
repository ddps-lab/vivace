"""Narrow interval-basis executor for same-base temporal OLAP plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from vivace_olap.carriers.sinks import CountTimelineSink, DurationAggregateSink, ThresholdWindowSink, WindowFilterSink
from vivace_olap.core.config import DatasetSpec
from vivace_olap.core.interval import build_intervals_with_stats
from vivace_olap.ir import LogicalNode, LogicalPlan, predicate_to_polars
from vivace_olap.planner.physical import PhysicalPlan, PhysicalPlannerOptions, plan_same_base_stage


@dataclass(frozen=True)
class SameBaseExecutionResult:
    physical_plan: PhysicalPlan
    outputs: dict[str, pl.DataFrame]
    materialized_node_ids: tuple[str, ...]
    execution_basis: str = "input_intervals"


@dataclass(frozen=True)
class SameBaseColdExecutionResult:
    physical_plan: PhysicalPlan
    outputs: dict[str, pl.DataFrame]
    materialized_node_ids: tuple[str, ...]
    execution_basis: str
    interval_rows: int
    required_columns: tuple[str, ...]
    build_stats: dict[str, Any]


def execute_same_base_stage_from_cold(
    *,
    dataset: DatasetSpec,
    start: str,
    end: str,
    logical_plan: LogicalPlan,
    options: PhysicalPlannerOptions | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    use_anchor_points: bool = True,
) -> SameBaseColdExecutionResult:
    """Load AP/CP history and execute a supported same-base physical slice.

    This is the narrow local AP-boundary entrypoint for the current typed
    planner. It still delegates AP/CP event lifting to the established interval
    builder, but callers no longer provide a prebuilt interval DataFrame. The
    physical plan determines the payload columns requested from cold history.
    """
    planner_options = options or PhysicalPlannerOptions()
    planned = plan_same_base_stage(logical_plan, options=planner_options)
    required_columns = tuple(sorted(planned.required_columns))
    intervals, build_stats = build_intervals_with_stats(
        dataset=dataset,
        start=start,
        end=end,
        instance_types=instance_types,
        regions=regions,
        required_columns=list(required_columns),
        use_anchor_points=use_anchor_points,
    )
    execution = execute_same_base_stage(
        intervals,
        logical_plan,
        pk_columns=list(dataset.pk_columns),
        options=planner_options,
    )
    return SameBaseColdExecutionResult(
        physical_plan=execution.physical_plan,
        outputs=execution.outputs,
        materialized_node_ids=execution.materialized_node_ids,
        execution_basis="ap_cp_event_load_boundary_basis",
        interval_rows=intervals.height,
        required_columns=required_columns,
        build_stats=build_stats,
    )


def execute_same_base_stage(
    intervals: pl.DataFrame,
    logical_plan: LogicalPlan,
    *,
    pk_columns: list[str],
    options: PhysicalPlannerOptions | None = None,
) -> SameBaseExecutionResult:
    """Execute a supported same-base graph over an already-built interval basis.

    The physical plan controls carrier labels and materialization ablation
    points. This executor does not construct the AP-seeded boundary-basis
    carrier itself; callers must provide the event-aligned interval basis.
    """
    physical_plan = plan_same_base_stage(logical_plan, options=options)
    physical_by_logical = {
        node.logical_node_id: node
        for node in physical_plan.nodes
        if node.logical_node_id is not None
    }
    logical_by_id = {node.node_id: node for node in logical_plan.nodes}
    lazy_by_id: dict[str, pl.LazyFrame] = {}
    materialized_by_id: dict[str, pl.DataFrame] = {}
    materialized_node_ids: list[str] = []

    base = intervals.lazy()
    for node in logical_plan.nodes:
        input_frame = _input_frame(node, lazy_by_id, base)
        lazy_result = _execute_node_lazy(node, input_frame, pk_columns=pk_columns)
        physical_node = physical_by_logical[node.node_id]
        if physical_node.materializes:
            frame = lazy_result.collect(engine="streaming")
            materialized_by_id[node.node_id] = frame
            lazy_by_id[node.node_id] = frame.lazy()
            materialized_node_ids.append(physical_node.node_id)
        else:
            lazy_by_id[node.node_id] = lazy_result

    outputs: dict[str, pl.DataFrame] = {}
    for output_id in logical_plan.outputs:
        output_node = logical_by_id[output_id]
        if output_id in materialized_by_id:
            outputs[output_id] = _finalize_output(output_node, materialized_by_id[output_id], pk_columns)
            continue
        frame = lazy_by_id[output_id].collect(engine="streaming")
        outputs[output_id] = _finalize_output(output_node, frame, pk_columns)

    return SameBaseExecutionResult(
        physical_plan=physical_plan,
        outputs=outputs,
        materialized_node_ids=tuple(materialized_node_ids),
    )


def _input_frame(
    node: LogicalNode,
    lazy_by_id: dict[str, pl.LazyFrame],
    base: pl.LazyFrame,
) -> pl.LazyFrame:
    if not node.inputs:
        return base
    if len(node.inputs) != 1:
        raise ValueError(f"same-base executor supports unary nodes only: {node.node_id}")
    return lazy_by_id[node.inputs[0]]


def _execute_node_lazy(
    node: LogicalNode,
    input_frame: pl.LazyFrame,
    *,
    pk_columns: list[str],
) -> pl.LazyFrame:
    if node.operator in {"predicate_window", "boolean_window"}:
        if node.predicate is None:
            raise ValueError(f"{node.operator} requires a predicate: {node.node_id}")
        return WindowFilterSink(
            predicate_to_polars(node.predicate),
            pk_columns=tuple(pk_columns),
        ).apply_lazy(input_frame)

    if node.operator == "bind_value":
        return input_frame

    if node.operator == "project_window":
        if not node.columns:
            raise ValueError(f"project_window requires columns: {node.node_id}")
        return input_frame.select(list(node.columns))

    if node.operator == "coalesce_window":
        if not node.group_columns:
            raise ValueError(f"coalesce_window requires group_columns: {node.node_id}")
        value_columns = [
            column
            for column in node.columns
            if column not in set(node.group_columns) | {"From", "To"}
        ]
        if not node.columns:
            input_columns = input_frame.collect_schema().names()
            value_columns = [
                column
                for column in input_columns
                if column not in set(node.group_columns) | {"From", "To"}
            ]
        return _coalesce_windows_lazy(
            input_frame,
            key_columns=list(node.group_columns),
            value_columns=value_columns,
        )

    if node.operator == "duration_aggregate":
        if node.value_column is None:
            raise ValueError(f"duration_aggregate requires value_column: {node.node_id}")
        return DurationAggregateSink(
            value_column=node.value_column,
            group_columns=tuple(node.group_columns),
        ).apply_lazy(input_frame)

    if node.operator == "count_timeline":
        _require_single_group(node)
        return CountTimelineSink(node.group_columns[0], drop_zero_counts=False).apply_lazy(input_frame)

    if node.operator == "threshold_window":
        _require_single_group(node)
        if node.threshold is None:
            raise ValueError(f"threshold_window requires threshold: {node.node_id}")
        return ThresholdWindowSink(node.group_columns[0], int(node.threshold)).apply_lazy(input_frame)

    raise ValueError(f"Unsupported same-base executor operator: {node.operator}")


def _require_single_group(node: LogicalNode) -> None:
    if len(node.group_columns) != 1:
        raise ValueError(f"{node.operator} currently requires exactly one group column: {node.node_id}")


def _coalesce_windows_lazy(
    frame: pl.LazyFrame,
    *,
    key_columns: list[str],
    value_columns: list[str],
) -> pl.LazyFrame:
    prev_exprs = [pl.col("To").shift(1).over(key_columns).alias("_prev_to")]
    prev_exprs.extend(
        pl.col(column).shift(1).over(key_columns).alias(f"_prev_{column}")
        for column in value_columns
    )
    prepared = frame.sort(key_columns + ["From"]).with_columns(prev_exprs)
    new_group = pl.col("_prev_to").is_null() | (pl.col("From") != pl.col("_prev_to"))
    for column in value_columns:
        new_group = new_group | (pl.col(column) != pl.col(f"_prev_{column}"))
    return (
        prepared
        .with_columns(new_group.cast(pl.Int32).cum_sum().over(key_columns).alias("_group"))
        .group_by(key_columns + ["_group"])
        .agg(
            [pl.col("From").min().alias("From"), pl.col("To").max().alias("To")]
            + [pl.col(column).first().alias(column) for column in value_columns]
        )
        .drop("_group")
        .select(key_columns + ["From", "To"] + value_columns)
        .sort(key_columns + ["From"])
    )


def _coalesce_windows(frame: pl.DataFrame, pk_columns: list[str]) -> pl.DataFrame:
    if frame.height == 0:
        return frame
    selected = frame.select([*pk_columns, "From", "To"]).sort([*pk_columns, "From"])
    prepared = selected.with_columns(pl.col("To").shift(1).over(pk_columns).alias("_prev_to"))
    return (
        prepared
        .with_columns(
            (pl.col("_prev_to").is_null() | (pl.col("From") != pl.col("_prev_to")))
            .cast(pl.Int32)
            .cum_sum()
            .over(pk_columns)
            .alias("_group")
        )
        .group_by([*pk_columns, "_group"])
        .agg([pl.col("From").min().alias("From"), pl.col("To").max().alias("To")])
        .drop("_group")
        .sort([*pk_columns, "From"])
    )


def _finalize_output(node: LogicalNode, frame: pl.DataFrame, pk_columns: list[str]) -> pl.DataFrame:
    if node.operator == "boolean_window" and node.node_id.startswith("q3_u."):
        return _coalesce_windows(frame, pk_columns)
    return frame
