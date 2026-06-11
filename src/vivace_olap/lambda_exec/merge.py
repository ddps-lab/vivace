"""Exact merge helpers for worker outputs."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import polars as pl

from vivace_olap.core.aligned import (
    coalesce_aligned_timeline,
    empty_top_k_timeline,
    empty_winner_timeline,
    merge_top_k_timelines,
    winner_timeline_from_top_k,
)
from vivace_olap.core.comparison import (
    coalesce_interval_results,
    compare_q2_aggregates,
    compare_q4_threshold_results,
    dataframes_equal_exact,
    difference_diagnostics,
)
from vivace_olap.core.config import DatasetSpec, QuerySpec
from vivace_olap.core.q2_partials import finalize_interval_q2_partials
from vivace_olap.core.queries import threshold_count_timeline
from vivace_olap.ir import LogicalNode, LogicalPlan, logical_plan_from_dict
from vivace_olap.lambda_exec.io import load_transport_dataframe
from vivace_olap.lambda_exec.protocol import ExecutionRequest, ExecutionResponse
from vivace_olap.lambda_exec.key_domain_gate import (
    finalize_key_domain_gate,
    key_domain_gate_output_name,
    key_domain_gate_requested,
)


def _concat_frames(frames: list[pl.DataFrame]) -> pl.DataFrame:
    if not frames:
        return pl.DataFrame()
    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames, how="vertical")


def _coalesce_interval_frames(
    frames: list[pl.DataFrame],
    key_columns: list[str],
    *,
    value_columns: list[str] | None = None,
) -> pl.DataFrame:
    concatenated = _concat_frames(frames)
    if concatenated.height == 0:
        return concatenated
    return coalesce_interval_results(
        concatenated,
        key_columns,
        value_columns=value_columns,
    )


def _coalesce_partitioned_interval_frames(
    frames: list[pl.DataFrame],
    key_columns: list[str],
    *,
    value_columns: list[str] | None = None,
) -> pl.DataFrame:
    """Coalesce AP-partitioned interval carriers by touching only boundaries.

    Worker and lower-level merge outputs are already coalesced within their own
    time/key partition. When merging those partitions, only rows that touch an
    input frame boundary can become newly adjacent to rows from another frame.
    This keeps large Q3 union outputs from paying a full-frame sort/group cost
    at every merge level.
    """
    non_empty = [frame for frame in frames if frame.height > 0]
    if not non_empty:
        return _concat_frames(frames)
    if len(non_empty) == 1:
        return non_empty[0]

    inner_frames: list[pl.DataFrame] = []
    boundary_frames: list[pl.DataFrame] = []
    for frame in non_empty:
        limits = frame.select(
            pl.col("From").min().alias("_min_from"),
            pl.col("To").max().alias("_max_to"),
        ).row(0, named=True)
        boundary_mask = (pl.col("From") == limits["_min_from"]) | (pl.col("To") == limits["_max_to"])
        boundary = frame.filter(boundary_mask)
        inner = frame.filter(~boundary_mask)
        if inner.height:
            inner_frames.append(inner)
        if boundary.height:
            boundary_frames.append(boundary)

    boundary_merged = coalesce_interval_results(
        _concat_frames(boundary_frames),
        key_columns,
        value_columns=value_columns,
    )
    return _concat_frames(inner_frames + [boundary_merged]).sort(key_columns + ["From"])


def _additive_step_merge(
    frame: pl.DataFrame,
    *,
    key_columns: list[str],
    value_column: str,
    keep_zero_segments: bool = False,
) -> pl.DataFrame:
    if frame.height == 0:
        return frame
    events = pl.concat(
        [
            frame.select(
                key_columns
                + [
                    pl.col("From").alias("Time"),
                    pl.col(value_column).alias("_delta"),
                    pl.lit(1).alias("_active_delta"),
                ]
            ),
            frame.select(
                key_columns
                + [
                    pl.col("To").alias("Time"),
                    (-pl.col(value_column)).alias("_delta"),
                    pl.lit(-1).alias("_active_delta"),
                ]
            ),
        ],
        how="vertical",
    )
    grouped = (
        events
        .group_by(key_columns + ["Time"])
        .agg(
            pl.col("_delta").sum().alias("_delta"),
            pl.col("_active_delta").sum().alias("_active_delta"),
        )
        .sort(key_columns + ["Time"])
    )
    cumulative = pl.col("_delta").cum_sum().over(key_columns) if key_columns else pl.col("_delta").cum_sum()
    active_count = (
        pl.col("_active_delta").cum_sum().over(key_columns)
        if key_columns
        else pl.col("_active_delta").cum_sum()
    )
    next_time = pl.col("Time").shift(-1).over(key_columns) if key_columns else pl.col("Time").shift(-1)
    keep_expr = pl.col("_active_count") > 0 if keep_zero_segments else pl.col(value_column) != 0
    timeline = (
        grouped
        .with_columns(cumulative.alias(value_column), active_count.alias("_active_count"))
        .with_columns(next_time.alias("To"))
        .rename({"Time": "From"})
        .filter(pl.col("To").is_not_null() & (pl.col("From") < pl.col("To")) & keep_expr)
        .select(key_columns + ["From", "To", value_column])
    )
    if key_columns:
        return coalesce_interval_results(timeline, key_columns, value_columns=[value_column])
    return coalesce_aligned_timeline(timeline, value_columns=[value_column])


def _q2_merge_options(
    request: ExecutionRequest | None,
    *,
    query_spec: QuerySpec,
) -> tuple[str, list[str]]:
    q2_options = {}
    if request is not None and isinstance(request.query_options, dict):
        q2_options = request.query_options.get("q2") if isinstance(request.query_options.get("q2"), dict) else {}

    value_column = str(q2_options.get("value_column", query_spec.aggregation_value_column))
    requested_groups = q2_options.get("group_columns")
    if requested_groups:
        group_columns = [str(column) for column in requested_groups]
    else:
        group_columns = [query_spec.group_column]

    if q2_options.get("bucket_by") == "hour_of_week":
        group_columns = group_columns + ["dow", "hour"]
    return value_column, group_columns


def _q4_group_column(
    request: ExecutionRequest | None,
    *,
    query_spec: QuerySpec,
) -> str:
    q4_options = {}
    if request is not None and isinstance(request.query_options, dict):
        q4_options = request.query_options.get("q4") if isinstance(request.query_options.get("q4"), dict) else {}
    return str(q4_options.get("group_column", query_spec.group_column))


def _q4_count_threshold(
    request: ExecutionRequest | None,
    *,
    query_spec: QuerySpec,
) -> int | None:
    q4_options = {}
    if request is not None and isinstance(request.query_options, dict):
        q4_options = request.query_options.get("q4") if isinstance(request.query_options.get("q4"), dict) else {}
    raw_threshold = q4_options.get("count_threshold", query_spec.count_threshold)
    return int(raw_threshold) if raw_threshold is not None else None


def _merge_q2_partials(
    partials: pl.DataFrame,
    *,
    value_column: str,
    group_columns: list[str],
) -> pl.DataFrame:
    min_column = f"min_{value_column}"
    max_column = f"max_{value_column}"
    if partials.height == 0:
        return partials
    if not group_columns:
        return pl.DataFrame(
            {
                "_weighted_sum": [partials["_weighted_sum"].sum()],
                "total_duration_s": [partials["total_duration_s"].sum()],
                "slot_count": [partials["slot_count"].sum()],
                min_column: [partials[min_column].min()],
                max_column: [partials[max_column].max()],
            }
        )
    return (
        partials
        .group_by(group_columns)
        .agg(
            [
                pl.col("_weighted_sum").sum().alias("_weighted_sum"),
                pl.col("total_duration_s").sum().alias("total_duration_s"),
                pl.col("slot_count").sum().alias("slot_count"),
                pl.col(min_column).min().alias(min_column),
                pl.col(max_column).max().alias(max_column),
            ]
        )
        .sort(group_columns)
    )


def _custom_logical_plan_output_nodes(request: ExecutionRequest | None) -> dict[str, LogicalNode]:
    if request is None or request.logical_plan is None:
        return {}
    plan: LogicalPlan = logical_plan_from_dict(request.logical_plan)
    return {node.node_id: node for node in plan.output_nodes}


def _merge_custom_logical_plan_outputs(
    frames_by_output: dict[str, list[pl.DataFrame]],
    *,
    output_nodes: dict[str, LogicalNode],
    pk_columns: list[str],
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    merged: dict[str, pl.DataFrame] = {}
    metrics: dict[str, Any] = {"queries": {}}
    for output_id, frames in frames_by_output.items():
        if output_id not in output_nodes:
            raise ValueError(f"Custom logical-plan merge output '{output_id}' is not a plan output")
        node = output_nodes[output_id]
        merge_start = perf_counter()
        if node.operator in {"predicate_window", "boolean_window", "bind_value", "project_window"}:
            merged_frame = _coalesce_interval_frames(frames, pk_columns)
            merge_law = "interval_union"
        elif node.operator == "coalesce_window":
            merged_frame = _coalesce_interval_frames(frames, list(node.group_columns))
            merge_law = "interval_union"
        elif node.operator == "duration_aggregate":
            if node.value_column is None:
                raise ValueError(f"duration_aggregate output '{output_id}' is missing value_column")
            merged_frame = _merge_q2_partials(
                _concat_frames(frames),
                value_column=node.value_column,
                group_columns=list(node.group_columns),
            )
            merge_law = "additive_duration_partials"
        elif node.operator == "count_timeline":
            merged_frame = _additive_step_merge(
                _concat_frames(frames),
                key_columns=list(node.group_columns),
                value_column="count",
            )
            merge_law = "count_deltas"
        elif node.operator == "threshold_window":
            value_columns = ["count"] if any("count" in frame.columns for frame in frames if frame.height > 0) else None
            merged_frame = coalesce_interval_results(
                _concat_frames(frames),
                list(node.group_columns),
                value_columns=value_columns,
            )
            merge_law = "interval_union"
        else:
            raise ValueError(f"Unsupported custom logical-plan merge operator '{node.operator}' for output '{output_id}'")
        merged[output_id] = merged_frame
        metrics["queries"][output_id] = {
            "operator": node.operator,
            "merge_law": merge_law,
            "input_frames": len(frames),
            "input_rows": sum(frame.height for frame in frames),
            "rows": merged_frame.height,
            "seconds": perf_counter() - merge_start,
        }
    return merged, metrics


def _aligned_topk_merge_options(
    request: ExecutionRequest | None,
    *,
    query_name: str,
) -> tuple[int, str]:
    options = request.query_options if request is not None and isinstance(request.query_options, dict) else {}
    query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
    return int(query_options.get("k", 1)), str(query_options.get("comparator", "lt"))


def merge_worker_responses(
    responses: list[ExecutionResponse],
    *,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
    queries: tuple[str, ...],
    request: ExecutionRequest | None = None,
    finalize_q2: bool = True,
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    pk_columns = list(dataset_spec.pk_columns)
    custom_output_nodes = _custom_logical_plan_output_nodes(request)
    group_column = _q4_group_column(request, query_spec=query_spec)
    q4_count_threshold = _q4_count_threshold(request, query_spec=query_spec)
    q2_value_column, q2_group_columns = _q2_merge_options(request, query_spec=query_spec)

    load_names = list(queries)
    for query_name in queries:
        if not key_domain_gate_requested(request, query_name):
            continue
        gate_name = key_domain_gate_output_name(query_name)
        if gate_name not in load_names:
            load_names.append(gate_name)
    frames_by_query: dict[str, list[pl.DataFrame]] = {query_name: [] for query_name in load_names}
    load_metrics: dict[str, Any] = {query_name: {"frames": 0, "rows": 0, "seconds": 0.0} for query_name in load_names}
    for response in responses:
        for query_name in load_names:
            if query_name in response.results:
                load_start = perf_counter()
                frame = load_transport_dataframe(response.results[query_name])
                load_elapsed = perf_counter() - load_start
                frames_by_query[query_name].append(frame)
                load_metrics[query_name]["frames"] += 1
                load_metrics[query_name]["rows"] += frame.height
                load_metrics[query_name]["seconds"] += load_elapsed

    if custom_output_nodes:
        merged, custom_metrics = _merge_custom_logical_plan_outputs(
            frames_by_query,
            output_nodes=custom_output_nodes,
            pk_columns=pk_columns,
        )
        return merged, {"load": load_metrics, **custom_metrics}

    merged: dict[str, pl.DataFrame] = {}
    merge_metrics: dict[str, Any] = {"load": load_metrics, "queries": {}}
    for query_name in queries:
        frames = frames_by_query[query_name]
        merge_start = perf_counter()
        merged_frame: pl.DataFrame
        if query_name in {"q1", "q3_i", "q3_d", "q5"}:
            merged_frame = _coalesce_interval_frames(frames, pk_columns)
            if key_domain_gate_requested(request, query_name):
                gate_name = key_domain_gate_output_name(query_name)
                gate = _coalesce_interval_frames(frames_by_query[gate_name], pk_columns)
                if finalize_q2:
                    merged_frame = finalize_key_domain_gate(
                        merged_frame,
                        gate,
                        pk_columns=pk_columns,
                    )
                else:
                    merged[gate_name] = gate
                    merge_metrics["queries"][gate_name] = {
                        "input_frames": len(frames_by_query[gate_name]),
                        "input_rows": sum(frame.height for frame in frames_by_query[gate_name]),
                        "rows": gate.height,
                        "seconds": 0.0,
                        "auxiliary_for": query_name,
                    }
        elif query_name == "q3_u":
            merged_frame = _coalesce_partitioned_interval_frames(frames, pk_columns)
            if key_domain_gate_requested(request, query_name):
                gate_name = key_domain_gate_output_name(query_name)
                gate = _coalesce_interval_frames(frames_by_query[gate_name], pk_columns)
                if finalize_q2:
                    merged_frame = finalize_key_domain_gate(
                        merged_frame,
                        gate,
                        pk_columns=pk_columns,
                    )
                else:
                    merged[gate_name] = gate
                    merge_metrics["queries"][gate_name] = {
                        "input_frames": len(frames_by_query[gate_name]),
                        "input_rows": sum(frame.height for frame in frames_by_query[gate_name]),
                        "rows": gate.height,
                        "seconds": 0.0,
                        "auxiliary_for": query_name,
                    }
        elif query_name == "aq_compare":
            merged_frame = coalesce_aligned_timeline(_concat_frames(frames), value_columns=[])
        elif query_name == "aq_winner":
            _, comparator = _aligned_topk_merge_options(request, query_name="aq_winner")
            top_k_inputs = [
                frame
                .with_columns(pl.lit(1).alias("rank"))
                .rename({"winner_value": "selected_value"})
                .select(["From", "To", "rank", *pk_columns, "selected_value"])
                for frame in frames
                if frame.height > 0
            ]
            merged_top_k = merge_top_k_timelines(
                top_k_inputs,
                pk_columns=pk_columns,
                k=1,
                comparator=comparator,
            )
            merged_frame = winner_timeline_from_top_k(merged_top_k, pk_columns=pk_columns)
        elif query_name == "aq_topk":
            k, comparator = _aligned_topk_merge_options(request, query_name="aq_topk")
            merged_frame = merge_top_k_timelines(
                frames,
                pk_columns=pk_columns,
                k=k,
                comparator=comparator,
            )
        elif query_name == "q2":
            partials = _merge_q2_partials(
                _concat_frames(frames),
                value_column=q2_value_column,
                group_columns=q2_group_columns,
            )
            merged_frame = (
                finalize_interval_q2_partials(
                    partials,
                    q2_value_column,
                    q2_group_columns,
                )
                if finalize_q2
                else partials
            )
        elif query_name == "q4":
            merged_frame = _additive_step_merge(
                _concat_frames(frames),
                key_columns=[group_column],
                value_column="count",
            )
            if finalize_q2 and q4_count_threshold is not None:
                merged_frame = threshold_count_timeline(
                    merged_frame,
                    q4_count_threshold,
                    group_column,
                )
        elif query_name == "aq_count":
            merged_frame = _additive_step_merge(
                _concat_frames(frames),
                key_columns=[],
                value_column="count",
                keep_zero_segments=True,
            )
        else:
            raise ValueError(f"Unsupported query '{query_name}'")
        merged[query_name] = merged_frame
        merge_metrics["queries"][query_name] = {
            "input_frames": len(frames),
            "input_rows": sum(frame.height for frame in frames),
            "rows": merged_frame.height,
            "seconds": perf_counter() - merge_start,
        }
    return merged, merge_metrics


def compare_result_sets(
    actual: dict[str, pl.DataFrame],
    reference: dict[str, pl.DataFrame],
    *,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
    queries: tuple[str, ...],
    request: ExecutionRequest | None = None,
) -> dict[str, Any]:
    pk_columns = list(dataset_spec.pk_columns)
    q4_group_column = _q4_group_column(request, query_spec=query_spec)
    q2_value_column, q2_group_columns = _q2_merge_options(request, query_spec=query_spec)
    comparisons: dict[str, Any] = {}
    for query_name in queries:
        actual_frame = actual[query_name]
        reference_frame = reference[query_name]
        if query_name in {"q1", "q3_i", "q3_u", "q3_d", "q5"}:
            actual_cmp = coalesce_interval_results(actual_frame, pk_columns)
            reference_cmp = coalesce_interval_results(reference_frame, pk_columns)
            columns = pk_columns + ["From", "To"]
            equivalent = dataframes_equal_exact(actual_cmp, reference_cmp, columns)
            comparison: dict[str, Any] = {"equivalent": equivalent}
            if not equivalent:
                comparison["diagnostics"] = difference_diagnostics(
                    actual_cmp,
                    reference_cmp,
                    columns,
                    key_columns=pk_columns,
                )
        elif query_name == "aq_compare":
            actual_cmp = coalesce_aligned_timeline(actual_frame, value_columns=[])
            reference_cmp = coalesce_aligned_timeline(reference_frame, value_columns=[])
            columns = ["From", "To"]
            equivalent = dataframes_equal_exact(actual_cmp, reference_cmp, columns)
            comparison = {"equivalent": equivalent}
            if not equivalent:
                comparison["diagnostics"] = difference_diagnostics(
                    actual_cmp,
                    reference_cmp,
                    columns,
                )
        elif query_name == "aq_winner":
            actual_cmp = coalesce_aligned_timeline(
                actual_frame,
                value_columns=[*pk_columns, "winner_value"],
                empty=empty_winner_timeline(pk_columns),
            )
            reference_cmp = coalesce_aligned_timeline(
                reference_frame,
                value_columns=[*pk_columns, "winner_value"],
                empty=empty_winner_timeline(pk_columns),
            )
            columns = [*pk_columns, "From", "To", "winner_value"]
            equivalent = dataframes_equal_exact(actual_cmp, reference_cmp, columns)
            comparison = {"equivalent": equivalent}
            if not equivalent:
                comparison["diagnostics"] = difference_diagnostics(
                    actual_cmp,
                    reference_cmp,
                    columns,
                    key_columns=pk_columns,
                )
        elif query_name == "aq_topk":
            actual_cmp = coalesce_aligned_timeline(
                actual_frame,
                key_columns=["rank"],
                value_columns=[*pk_columns, "selected_value"],
                empty=empty_top_k_timeline(pk_columns),
            )
            reference_cmp = coalesce_aligned_timeline(
                reference_frame,
                key_columns=["rank"],
                value_columns=[*pk_columns, "selected_value"],
                empty=empty_top_k_timeline(pk_columns),
            )
            columns = ["rank", *pk_columns, "From", "To", "selected_value"]
            equivalent = dataframes_equal_exact(actual_cmp, reference_cmp, columns)
            comparison = {"equivalent": equivalent}
            if not equivalent:
                comparison["diagnostics"] = difference_diagnostics(
                    actual_cmp,
                    reference_cmp,
                    columns,
                    key_columns=["rank", *pk_columns],
                )
        elif query_name == "q2":
            comparison = compare_q2_aggregates(
                actual_frame,
                reference_frame,
                group_columns=q2_group_columns,
                value_column=q2_value_column,
            )
        elif query_name == "q4":
            q4_comparison = compare_q4_threshold_results(
                actual_frame,
                reference_frame,
                group_column=q4_group_column,
            )
            comparison = {
                "equivalent": q4_comparison["equivalent"],
                "left_rows": q4_comparison["left"].height,
                "right_rows": q4_comparison["right"].height,
                "diagnostics": q4_comparison["diagnostics"],
            }
        elif query_name == "aq_count":
            actual_cmp = coalesce_aligned_timeline(actual_frame, value_columns=["count"])
            reference_cmp = coalesce_aligned_timeline(reference_frame, value_columns=["count"])
            columns = ["From", "To", "count"]
            equivalent = dataframes_equal_exact(actual_cmp, reference_cmp, columns)
            comparison = {"equivalent": equivalent}
            if not equivalent:
                comparison["diagnostics"] = difference_diagnostics(
                    actual_cmp,
                    reference_cmp,
                    columns,
                )
        else:
            raise ValueError(f"Unsupported query '{query_name}'")
        comparisons[query_name] = comparison
    return comparisons
