"""Replay abstractions for AP-seeded temporal operators."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import reduce
from operator import or_
from time import perf_counter
from typing import Any, Iterator

import polars as pl

from vivace_olap.carriers.boundary_basis import boundary_basis_lazy
from vivace_olap.carriers.invariants import assert_key_time_sorted_non_overlapping
from vivace_olap.carriers.sinks import CountTimelineSink, DurationAggregateSink
from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.core.file_utils import get_required_file_groups, get_required_files
from vivace_olap.core.interval import (
    _filter_sentinel_values,
    _load_carry_in,
    _load_in_range,
)
from vivace_olap.core.storage import filter_existing_paths
from vivace_olap.core.comparison import (
    canonicalize_q4_threshold_intervals,
    coalesce_interval_results,
)
from vivace_olap.core.q2_partials import interval_q2_bucketed_partials, interval_q2_bucketed_partials_lazy
from vivace_olap.core.queries import threshold_count_timeline
from vivace_olap.lambda_exec.engine import (
    _boolean_request_options,
    _q1_request_options,
    _q2_request_options,
    compute_query_results,
    get_required_interval_columns,
)
from vivace_olap.lambda_exec.basis_replay import (
    BasisReplayEvaluator,
    basis_evaluator_key_for_strategy as _basis_evaluator_key_for_strategy,
)
from vivace_olap.lambda_exec.observers import (
    observer_bridge_summary_for_request as _observer_bridge_summary_for_request,
    predicate_mask as _mask,
    q4_can_reuse_q1 as _q4_can_reuse_q1,
    q4_request_options as _q4_request_options,
    transition_observer_spec as _transition_observer_spec,
    transition_required_value_columns as _transition_required_value_columns,
)
from vivace_olap.lambda_exec.logical_plan import plan_shadow_summary_for_request
from vivace_olap.lambda_exec.protocol import OlapQueryRequest
from vivace_olap.lambda_exec.key_domain_gate import (
    is_key_domain_gate_output_name,
    key_domain_gate_options,
    key_domain_gate_output_name,
    key_domain_gate_requested,
    key_domain_gate_source_query,
    q5_request_options,
)
from vivace_olap.lambda_exec.replay_plan import (
    ReplayPlan,
    boundary_family_canonical_default as _boundary_family_canonical_default,
    build_replay_plan,
    carrier_replay_enabled as _carrier_replay_enabled,
    transition_replay_enabled as _transition_replay_enabled,
    transition_replay_policy as _transition_replay_policy,
)
from vivace_olap.planner.physical import basis_replay_physical_visit


@dataclass(frozen=True)
class ReplayCarrierSet:
    dataset_id: str
    query_spec_id: str
    carriers: dict[str, pl.DataFrame]
    metrics: dict[str, Any]


def _iter_parquet_rows_for_streaming(file_path: str, stream_columns: list[str]) -> Iterator[dict[str, Any]]:
    scan = pl.scan_parquet(file_path)
    available_columns = [column for column in stream_columns if column in scan.collect_schema().names()]
    if not available_columns:
        return iter(())
    return scan.select(available_columns).collect().iter_rows(named=True)


def _with_replay_plan(
    carriers: ReplayCarrierSet,
    replay_plan: ReplayPlan,
    *,
    request: OlapQueryRequest | None = None,
    dataset_spec: Any | None = None,
    query_spec: Any | None = None,
) -> ReplayCarrierSet:
    metrics = {**carriers.metrics, "replay_plan": replay_plan.to_dict()}
    if request is not None and dataset_spec is not None and query_spec is not None:
        typed_plan_shadow = plan_shadow_summary_for_request(
            request,
            dataset_spec,
            query_spec,
        )
        pk_columns = list(dataset_spec.pk_columns)
        typed_plan_shadow["lambda_observer_bridge"] = _observer_bridge_summary_for_request(
            request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            pk_columns=pk_columns,
        )
        route_validation = _validate_typed_plan_route(
            typed_plan_shadow,
            replay_plan=replay_plan,
            request=request,
        )
        typed_plan_shadow["route_validation"] = route_validation
        execution_binding = _typed_plan_execution_binding(
            typed_plan_shadow,
            replay_plan=replay_plan,
            request=request,
        )
        typed_plan_shadow["execution_binding"] = execution_binding
        if route_validation["status"] == "validated":
            typed_plan_shadow["execution_status"] = "route_validated"
            metrics = _attach_typed_route_metrics(metrics, execution_binding)
        metrics["typed_plan_shadow"] = typed_plan_shadow
    return ReplayCarrierSet(
        dataset_id=carriers.dataset_id,
        query_spec_id=carriers.query_spec_id,
        carriers=carriers.carriers,
        metrics=metrics,
    )


def _validate_typed_plan_route(
    typed_plan: dict[str, Any],
    *,
    replay_plan: ReplayPlan,
    request: OlapQueryRequest,
) -> dict[str, Any]:
    if replay_plan.policy not in {"boundary_basis", "boundary"}:
        return {
            "status": "not_applicable",
            "policy": replay_plan.policy,
            "reason": "typed route guard currently applies to boundary-basis replay",
        }

    physical = typed_plan.get("physical") if isinstance(typed_plan.get("physical"), dict) else {}
    observer_bridge = (
        typed_plan.get("lambda_observer_bridge")
        if isinstance(typed_plan.get("lambda_observer_bridge"), dict)
        else {}
    )
    node_ids = [
        node.get("node_id")
        for node in physical.get("nodes", [])
        if isinstance(node, dict)
    ]
    missing: list[str] = []
    if typed_plan.get("physical_status") != "planned":
        missing.append("physical_status=planned")
    if physical.get("basis_node_id") != "stage.boundary_basis":
        missing.append("basis_node_id=stage.boundary_basis")
    if observer_bridge.get("missing_ir_required_columns") not in ([], None):
        missing.append("missing_ir_required_columns=[]")
    for query_name, strategy in replay_plan.query_strategies.items():
        if strategy == "unsupported_by_boundary_basis":
            missing.append(f"{query_name}.supported_by_boundary_basis")
    if "q4" in request.queries and "q4.count_timeline.count_delta" not in node_ids:
        missing.append("q4.count_timeline.count_delta")

    validation = {
        "status": "validated" if not missing else "mismatch",
        "policy": replay_plan.policy,
        "expected_basis_node_id": "stage.boundary_basis",
        "actual_basis_node_id": physical.get("basis_node_id"),
        "required_node_ids": ["q4.count_timeline.count_delta"] if "q4" in request.queries else [],
        "present_node_ids": node_ids,
        "missing": missing,
    }
    if missing:
        raise ValueError(f"Typed physical plan does not match boundary-basis replay route: {missing}")
    return validation


def _typed_plan_execution_binding(
    typed_plan: dict[str, Any],
    *,
    replay_plan: ReplayPlan,
    request: OlapQueryRequest,
) -> dict[str, Any]:
    physical = typed_plan.get("physical") if isinstance(typed_plan.get("physical"), dict) else {}
    physical_nodes = [
        node
        for node in physical.get("nodes", [])
        if isinstance(node, dict)
    ]
    nodes_by_logical: dict[str, list[dict[str, Any]]] = {}
    for node in physical_nodes:
        logical_node_id = node.get("logical_node_id")
        if isinstance(logical_node_id, str):
            nodes_by_logical.setdefault(logical_node_id, []).append(node)

    bindings: dict[str, Any] = {}
    for query_name in request.queries:
        logical_prefix = f"{query_name}."
        query_nodes = [
            node
            for logical_id, nodes in nodes_by_logical.items()
            if logical_id.startswith(logical_prefix)
            for node in nodes
        ]
        bindings[query_name] = {
            "strategy": replay_plan.query_strategies.get(query_name),
            "physical_node_ids": [str(node.get("node_id")) for node in query_nodes],
            "logical_node_ids": [str(node.get("logical_node_id")) for node in query_nodes],
            "carrier_sequence": [str(node.get("carrier")) for node in query_nodes],
            "coalesce_strategy": replay_plan.coalesce_strategies.get(query_name),
            "required_observers": list(replay_plan.required_observers.get(query_name, ())),
            "exactness_contracts": list(replay_plan.exactness_contracts.get(query_name, ())),
        }

    return {
        "status": "bound" if bindings else "empty",
        "basis_node_id": physical.get("basis_node_id"),
        "policy": replay_plan.policy,
        "materialization_points": list(replay_plan.materialization_points),
        "queries": bindings,
    }


def _attach_typed_route_metrics(
    metrics: dict[str, Any],
    execution_binding: dict[str, Any],
) -> dict[str, Any]:
    query_bindings = execution_binding.get("queries")
    if not isinstance(query_bindings, dict):
        return metrics
    queries = metrics.get("queries")
    if not isinstance(queries, dict):
        return metrics
    metrics = {**metrics}
    metrics["queries"] = {
        query_name: (
            {**query_metrics, "typed_route": query_bindings[query_name]}
            if isinstance(query_metrics, dict) and query_name in query_bindings
            else query_metrics
        )
        for query_name, query_metrics in queries.items()
    }
    return metrics


def _nested_metric_time(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key)
    if not isinstance(value, dict):
        return 0.0
    try:
        return float(value.get("time", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _shared_prefix_time_s(load_metrics: dict[str, Any], *, collect_time_s: float) -> float:
    """Time each standalone query would pay before query-specific work starts."""
    load_inputs = load_metrics.get("load_replay_inputs")
    if isinstance(load_inputs, dict):
        try:
            load_time_s = float(load_inputs.get("time", 0.0) or 0.0)
        except (TypeError, ValueError):
            load_time_s = 0.0
    else:
        load_time_s = (
            _nested_metric_time(load_metrics, "carry_in")
            + _nested_metric_time(load_metrics, "in_range")
        )
    return (
        load_time_s
        + _nested_metric_time(load_metrics, "build_carrier_plan")
        + float(collect_time_s)
    )


def _add_shared_prefix_to_query_metrics(
    query_metrics: dict[str, Any],
    *,
    shared_prefix_s: float,
) -> dict[str, Any]:
    adjusted: dict[str, Any] = {}
    for query_name, metrics in query_metrics.items():
        query_only_time = float(metrics.get("time_s", 0.0) or 0.0)
        adjusted[query_name] = {
            **metrics,
            "query_only_time_s": query_only_time,
            "shared_prefix_time_s": shared_prefix_s,
            "time_s": shared_prefix_s + query_only_time,
        }
    return adjusted


def _unmaterialized_full_timeline_metrics() -> dict[str, Any]:
    return {
        "materialized": False,
        "rows": 0,
        "memory_mb": 0.0,
        "collect_time_s": 0.0,
    }


def _materialization_summary(
    *,
    basis_metrics: dict[str, Any] | None = None,
    full_timeline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    basis_metrics = basis_metrics or {}
    full_timeline_metrics = full_timeline_metrics or {}
    return {
        "materialized_carriers": [
            "transition_basis"
        ] if basis_metrics.get("materialized") is True else [],
        "unmaterialized_carriers": [
            "full_timeline"
        ] if full_timeline_metrics.get("materialized") is False else [],
        "basis_materialized": basis_metrics.get("materialized") is True,
        "basis_policy": basis_metrics.get("policy"),
        "basis_rows": int(basis_metrics.get("rows", 0) or 0),
        "full_timeline_materialized": full_timeline_metrics.get("materialized") is True,
        "full_timeline_rows": int(full_timeline_metrics.get("rows", 0) or 0),
        "semantic_note": (
            "transition_basis is the physical observer quotient carrier; "
            "full_timeline remains unmaterialized"
        ),
    }


def _parse_day(value: str) -> datetime:
    parsed = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return parsed


def _parallel_replay_load_default(request: OlapQueryRequest) -> bool:
    return tuple(request.queries) == ("q4",)


def _load_replay_inputs(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    start_dt: datetime,
    end_dt: datetime,
    required_columns: set[str],
    sentinel_payload: set[str] | None,
) -> tuple[pl.DataFrame | None, pl.LazyFrame | None, dict[str, Any]]:
    options = request.query_options or {}
    boundary = request.task.boundary if request.task is not None else None
    pk_shard = boundary.pk_shard if boundary is not None else None
    pk_shard_count = boundary.pk_shard_count if boundary is not None else None
    if "parallel_replay_load" in options:
        parallel_load = options.get("parallel_replay_load") is True
        parallel_load_source = "explicit"
    else:
        parallel_load = _parallel_replay_load_default(request)
        parallel_load_source = "q4_default" if parallel_load else "default_false"
    collect_engine = options.get("carry_in_collect_engine", "streaming")

    def _load_carry() -> tuple[pl.DataFrame | None, float]:
        carry_t0 = perf_counter()
        frame = _load_carry_in(
            dataset_spec,
            request.execution_start,
            start_dt,
            request.normalized_instance_types,
            request.normalized_regions,
            requested_payload=required_columns,
            include_ceased=False,
            use_anchor_points=request.use_anchor_points,
            pk_shard=pk_shard,
            pk_shard_count=pk_shard_count,
            sentinel_payload=sentinel_payload,
            collect_engine=collect_engine,
        )
        return frame, perf_counter() - carry_t0

    def _load_events() -> tuple[pl.LazyFrame | None, float]:
        in_range_t0 = perf_counter()
        frame = _load_in_range(
            dataset_spec,
            request.execution_start,
            request.execution_end,
            start_dt,
            end_dt,
            request.normalized_instance_types,
            request.normalized_regions,
            requested_payload=required_columns,
            include_ceased=False,
            pk_shard=pk_shard,
            pk_shard_count=pk_shard_count,
            use_anchor_points=request.use_anchor_points,
            sentinel_payload=sentinel_payload,
        )
        return frame, perf_counter() - in_range_t0

    load_t0 = perf_counter()
    if parallel_load:
        with ThreadPoolExecutor(max_workers=2) as executor:
            carry_future = executor.submit(_load_carry)
            in_range_future = executor.submit(_load_events)
            carry_in, carry_time = carry_future.result()
            in_range, in_range_time = in_range_future.result()
    else:
        carry_in, carry_time = _load_carry()
        in_range, in_range_time = _load_events()
    load_wall_time = perf_counter() - load_t0
    return carry_in, in_range, {
        "carry_in": {"time": carry_time, "rows": 0 if carry_in is None else carry_in.height},
        "in_range": {"time": in_range_time},
        "load_replay_inputs": {
            "time": load_wall_time,
            "parallel": parallel_load,
            "parallel_source": parallel_load_source,
            "carry_in_collect_engine": "default" if collect_engine is None else str(collect_engine),
        },
    }


def _load_replay_timeline(request: OlapQueryRequest) -> tuple[Any, Any, pl.LazyFrame, dict[str, Any]]:
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    start_dt = _parse_day(request.execution_start)
    end_dt = _parse_day(request.execution_end)
    required_columns = set(get_required_interval_columns(request, query_spec, request.queries))
    options = request.query_options or {}
    sentinel_payload = required_columns if options.get("filter_only_required_sentinels") is True else None
    pk_columns = list(dataset_spec.pk_columns)
    boundary = request.task.boundary if request.task is not None else None
    pk_shard = boundary.pk_shard if boundary is not None else None
    pk_shard_count = boundary.pk_shard_count if boundary is not None else None

    carry_in, in_range, load_metrics = _load_replay_inputs(
        request,
        dataset_spec=dataset_spec,
        start_dt=start_dt,
        end_dt=end_dt,
        required_columns=required_columns,
        sentinel_payload=sentinel_payload,
    )

    frames: list[pl.LazyFrame] = []
    if carry_in is not None and carry_in.height > 0:
        frames.append(carry_in.lazy())
    if in_range is not None:
        frames.append(in_range)
    if not frames:
        empty = pl.DataFrame(schema={column: pl.String for column in pk_columns}).lazy()
        return dataset_spec, query_spec, empty, load_metrics

    time_column = dataset_spec.time_column
    build_t0 = perf_counter()
    assume_pk_time_ordered = options.get("assume_pk_time_ordered", False) is True
    timeline = pl.concat(frames, how="diagonal")
    timeline_schema = timeline.collect_schema()
    if not assume_pk_time_ordered:
        sort_columns = pk_columns + [time_column]
        if "_vivace_source_priority" in timeline_schema.names():
            sort_columns.append("_vivace_source_priority")
        timeline = timeline.sort(sort_columns)
    timeline = timeline.with_columns(pl.col(time_column).shift(-1).over(pk_columns).alias("To"))
    timeline = timeline.with_columns(
        pl.when(pl.col("To").is_null())
        .then(pl.lit(end_dt))
        .otherwise(pl.col("To"))
        .alias("To")
    )
    timeline = timeline.rename({time_column: "From"}).filter(pl.col("From") < pl.col("To"))
    if "Ceased" in timeline_schema.names():
        timeline = timeline.filter(pl.col("Ceased").is_null() | ~pl.col("Ceased"))
    timeline = _filter_sentinel_values(timeline, dataset_spec.sentinel_columns)
    build_setup_time = perf_counter() - build_t0
    return dataset_spec, query_spec, timeline, {
        **load_metrics,
        "build_carrier_plan": {
            "time": build_setup_time,
            "pk_shard": pk_shard,
            "pk_shard_count": pk_shard_count,
            "assume_pk_time_ordered": assume_pk_time_ordered,
        },
    }


def _load_transition_events(request: OlapQueryRequest) -> tuple[Any, Any, pl.LazyFrame, dict[str, Any]]:
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    start_dt = _parse_day(request.execution_start)
    end_dt = _parse_day(request.execution_end)
    required_columns = set(get_required_interval_columns(request, query_spec, request.queries))
    options = request.query_options or {}
    sentinel_payload = required_columns if options.get("filter_only_required_sentinels") is True else None
    pk_columns = list(dataset_spec.pk_columns)

    boundary = request.task.boundary if request.task is not None else None
    pk_shard = boundary.pk_shard if boundary is not None else None
    pk_shard_count = boundary.pk_shard_count if boundary is not None else None
    carry_in, in_range, load_metrics = _load_replay_inputs(
        request,
        dataset_spec=dataset_spec,
        start_dt=start_dt,
        end_dt=end_dt,
        required_columns=required_columns,
        sentinel_payload=sentinel_payload,
    )

    frames: list[pl.LazyFrame] = []
    if carry_in is not None and carry_in.height > 0:
        frames.append(carry_in.lazy())
    if in_range is not None:
        frames.append(in_range)
    if not frames:
        empty = pl.DataFrame(schema={column: pl.String for column in pk_columns}).lazy()
        return dataset_spec, query_spec, empty, load_metrics

    build_t0 = perf_counter()
    assume_pk_time_ordered = options.get("assume_pk_time_ordered", False) is True
    events = pl.concat(frames, how="diagonal")
    events_schema = events.collect_schema()
    if not assume_pk_time_ordered:
        sort_columns = pk_columns + [dataset_spec.time_column]
        if "_vivace_source_priority" in events_schema.names():
            sort_columns.append("_vivace_source_priority")
        events = events.sort(sort_columns)
    build_setup_time = perf_counter() - build_t0
    return dataset_spec, query_spec, events, {
        **load_metrics,
        "build_transition_plan": {
            "time": build_setup_time,
            "pk_shard": pk_shard,
            "pk_shard_count": pk_shard_count,
            "assume_pk_time_ordered": assume_pk_time_ordered,
        },
    }


def _valid_state_expr(schema: pl.Schema, sentinel_columns: tuple[str, ...]) -> pl.Expr:
    valid = pl.lit(True)
    schema_names = set(schema.names())
    for column in sentinel_columns:
        if column not in schema_names:
            continue
        dtype = schema[column]
        if dtype in (pl.Float64, pl.Float32):
            valid = valid & (pl.col(column) != -1.0)
        elif dtype in (pl.Int64, pl.Int32):
            valid = valid & (pl.col(column) != -1)
    if "Ceased" in schema_names:
        valid = valid & (pl.col("Ceased").is_null() | ~pl.col("Ceased"))
    return valid


def _transition_intervals_lazy(
    events: pl.LazyFrame,
    *,
    dataset_spec: Any,
    value_columns: list[str],
    end_dt: datetime,
) -> pl.LazyFrame:
    pk_columns = list(dataset_spec.pk_columns)
    time_column = dataset_spec.time_column
    schema = events.collect_schema()
    keep = set(pk_columns + [time_column, *value_columns])
    keep.update(column for column in dataset_spec.sentinel_columns if column in schema.names())
    if "Ceased" in schema.names():
        keep.add("Ceased")
    selected = [column for column in schema.names() if column in keep]
    intervals = events.select(selected)
    intervals = intervals.with_columns(pl.col(time_column).shift(-1).over(pk_columns).alias("To"))
    intervals = intervals.with_columns(
        pl.when(pl.col("To").is_null())
        .then(pl.lit(end_dt))
        .otherwise(pl.col("To"))
        .alias("To")
    )
    intervals = intervals.rename({time_column: "From"}).filter(pl.col("From") < pl.col("To"))
    interval_schema = intervals.collect_schema()
    intervals = intervals.filter(_valid_state_expr(interval_schema, dataset_spec.sentinel_columns))
    return intervals


def _q2_partials_lazy(
    intervals: pl.LazyFrame,
    *,
    value_column: str,
    group_columns: list[str],
) -> pl.LazyFrame:
    return DurationAggregateSink(
        value_column=value_column,
        group_columns=tuple(group_columns),
    ).apply_lazy(intervals)


def _count_step_lazy(
    intervals: pl.LazyFrame,
    *,
    group_column: str,
    count_threshold: int | None = None,
) -> pl.LazyFrame:
    return CountTimelineSink(
        group_column=group_column,
        count_threshold=count_threshold,
        drop_zero_counts=True,
    ).apply_lazy(intervals)


def _collect_carrier(frame: pl.LazyFrame) -> pl.DataFrame:
    return frame.collect(engine="streaming")


def _observable_quotient_frame(
    frame: pl.DataFrame,
    *,
    pk_columns: list[str],
    observer_exprs: list[pl.Expr],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Coarsen a sorted timeline to rows where the query-visible state changes."""
    t0 = perf_counter()
    if frame.height == 0 or not observer_exprs:
        return frame, {
            "rows_before": frame.height,
            "rows_after": frame.height,
            "reduction_ratio": 1.0,
            "time_s": perf_counter() - t0,
        }

    original_columns = list(frame.columns)
    observer_columns = [f"_oq_obs_{idx}" for idx in range(len(observer_exprs))]
    previous_observer_columns = [f"_oq_prev_obs_{idx}" for idx in range(len(observer_exprs))]
    helper_columns = [
        "_oq_prev_to",
        "_oq_new_run",
        "_oq_run",
        "_oq_segment_count",
        *observer_columns,
        *previous_observer_columns,
    ]

    prepared = frame.with_columns(
        [expr.alias(name) for expr, name in zip(observer_exprs, observer_columns)]
    )
    prepared = prepared.with_columns(
        [pl.col("To").shift(1).over(pk_columns).alias("_oq_prev_to")]
        + [
            pl.col(name).shift(1).over(pk_columns).alias(prev_name)
            for name, prev_name in zip(observer_columns, previous_observer_columns)
        ]
    )

    first_row = pl.col("_oq_prev_to").is_null()
    gap = pl.col("_oq_prev_to").is_not_null() & (pl.col("From") != pl.col("_oq_prev_to"))
    observer_changed = reduce(
        or_,
        [
            pl.col(name).ne_missing(pl.col(prev_name))
            for name, prev_name in zip(observer_columns, previous_observer_columns)
        ],
    )
    prepared = prepared.with_columns(
        (first_row | gap | observer_changed).alias("_oq_new_run")
    ).with_columns(
        pl.col("_oq_new_run").cast(pl.Int64).cum_sum().over(pk_columns).alias("_oq_run")
    )

    value_columns = [
        column
        for column in prepared.columns
        if column not in set(pk_columns + ["From", "To"] + helper_columns)
    ]
    grouped = (
        prepared
        .group_by(pk_columns + ["_oq_run"], maintain_order=True)
        .agg(
            [
                pl.col("From").first().alias("From"),
                pl.col("To").last().alias("To"),
                pl.len().alias("_oq_segment_count"),
                *[pl.col(column).first().alias(column) for column in value_columns],
            ]
        )
        .drop("_oq_run")
    )
    result = grouped.select([column for column in original_columns if column in grouped.columns])
    rows_after = result.height
    return result, {
        "rows_before": frame.height,
        "rows_after": rows_after,
        "reduction_ratio": (rows_after / frame.height) if frame.height else 1.0,
        "time_s": perf_counter() - t0,
    }


def _predicate_windows_frame(
    frame: pl.DataFrame,
    *,
    pk_columns: list[str],
    predicate: pl.Expr,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Return maximal true windows for a predicate without preserving payload."""
    t0 = perf_counter()
    output_schema = {
        **{column: frame.schema[column] for column in pk_columns if column in frame.schema},
        "From": frame.schema.get("From", pl.Datetime("us", "UTC")),
        "To": frame.schema.get("To", pl.Datetime("us", "UTC")),
    }
    if frame.height == 0:
        result = pl.DataFrame(schema=output_schema)
        return result, {
            "rows_before": 0,
            "rows_after": 0,
            "reduction_ratio": 1.0,
            "time_s": perf_counter() - t0,
            "mode": "predicate_windows",
        }

    prepared = (
        frame
        .with_columns(predicate.fill_null(False).alias("_oq_predicate"))
        .select(pk_columns + ["From", "To", "_oq_predicate"])
        .with_columns(
            [
                pl.col("To").shift(1).over(pk_columns).alias("_oq_prev_to"),
                pl.col("_oq_predicate").shift(1).over(pk_columns).alias("_oq_prev_predicate"),
            ]
        )
    )
    new_run = (
        pl.col("_oq_prev_to").is_null()
        | (pl.col("_oq_prev_to").is_not_null() & (pl.col("From") != pl.col("_oq_prev_to")))
        | pl.col("_oq_predicate").ne_missing(pl.col("_oq_prev_predicate"))
    )
    prepared = prepared.with_columns(
        new_run.cast(pl.Int64).cum_sum().over(pk_columns).alias("_oq_run")
    )
    result = (
        prepared
        .filter(pl.col("_oq_predicate"))
        .group_by(pk_columns + ["_oq_run"], maintain_order=True)
        .agg(
            [
                pl.col("From").first().alias("From"),
                pl.col("To").last().alias("To"),
            ]
        )
        .drop("_oq_run")
        .select(pk_columns + ["From", "To"])
    )
    rows_after = result.height
    return result, {
        "rows_before": frame.height,
        "rows_after": rows_after,
        "reduction_ratio": (rows_after / frame.height) if frame.height else 1.0,
        "time_s": perf_counter() - t0,
        "mode": "predicate_windows",
    }


def _coalesce_presorted_interval_results_fast(
    intervals: pl.DataFrame,
    key_columns: list[str],
) -> pl.DataFrame:
    """Coalesce adjacent key intervals when input is already key/time ordered."""
    if intervals.height == 0:
        return intervals

    prepared = intervals.with_columns(pl.col("To").shift(1).over(key_columns).alias("_prev_to"))
    _assert_presorted_interval_invariants(
        prepared,
        key_columns,
        source="_coalesce_presorted_interval_results_fast",
    )
    grouped = (
        prepared
        .with_columns(
            (pl.col("_prev_to").is_null() | (pl.col("From") != pl.col("_prev_to")))
            .cast(pl.Int32)
            .cum_sum()
            .over(key_columns)
            .alias("_group")
        )
        .group_by(key_columns + ["_group"], maintain_order=True)
        .agg(
            [
                pl.col("From").first().alias("From"),
                pl.col("To").last().alias("To"),
            ]
        )
        .drop("_group")
    )
    return grouped


def _assert_presorted_interval_invariants(
    prepared: pl.DataFrame,
    key_columns: list[str],
    *,
    source: str,
) -> None:
    assert_key_time_sorted_non_overlapping(
        prepared,
        key_columns,
        source=source,
        prev_to_column="_prev_to",
    )


def _coalesce_presorted_interval_results_pairing(
    intervals: pl.DataFrame,
    key_columns: list[str],
) -> pl.DataFrame:
    """Coalesce adjacent intervals by pairing run starts and ends."""
    if intervals.height == 0:
        return intervals
    prepared = intervals.with_columns(
        [
            pl.col("To").shift(1).over(key_columns).alias("_prev_to"),
            pl.col("From").shift(-1).over(key_columns).alias("_next_from"),
        ]
    )
    _assert_presorted_interval_invariants(
        prepared,
        key_columns,
        source="_coalesce_presorted_interval_results_pairing",
    )
    starts = (
        prepared
        .filter(pl.col("_prev_to").is_null() | (pl.col("From") != pl.col("_prev_to")))
        .select(key_columns + [pl.col("From")])
        .with_columns(pl.int_range(pl.len()).over(key_columns).alias("_idx"))
    )
    ends = (
        prepared
        .filter(pl.col("_next_from").is_null() | (pl.col("To") != pl.col("_next_from")))
        .select(key_columns + [pl.col("To")])
        .with_columns(pl.int_range(pl.len()).over(key_columns).alias("_idx"))
    )
    return (
        starts
        .join(ends, on=key_columns + ["_idx"], how="inner")
        .drop("_idx")
        .select(key_columns + ["From", "To"])
    )


def _q4_count_threshold(request: OlapQueryRequest, query_spec: Any) -> int | None:
    request_options = request.query_options or {}
    q4_options = request_options.get("q4") if isinstance(request_options.get("q4"), dict) else {}
    threshold = q4_options.get("count_threshold", query_spec.count_threshold)
    return None if threshold is None else int(threshold)


def _q4_threshold_pushdown_enabled(request: OlapQueryRequest, query_spec: Any) -> bool:
    request_options = request.query_options or {}
    q4_options = request_options.get("q4") if isinstance(request_options.get("q4"), dict) else {}
    if q4_options.get("threshold_pushdown") is False:
        return False
    if _q4_count_threshold(request, query_spec) is None:
        return False
    boundary = request.task.boundary if request.task is not None else None
    if boundary is not None:
        if boundary.pk_shard_count is not None and int(boundary.pk_shard_count) > 1:
            return False
        if boundary.cohort_shard_count is not None and int(boundary.cohort_shard_count) > 1:
            return False
    if int(request_options.get("pk_shard_count", 1) or 1) > 1:
        return False
    if int(request_options.get("cohort_shard_count", 1) or 1) > 1:
        return False
    return True


def _q4_lazy_count_threshold(request: OlapQueryRequest, query_spec: Any) -> int | None:
    request_options = request.query_options or {}
    q4_options = request_options.get("q4") if isinstance(request_options.get("q4"), dict) else {}
    if q4_options.get("lazy_threshold_pushdown") is False:
        return None
    count_threshold = _q4_count_threshold(request, query_spec)
    if count_threshold is None or not _q4_threshold_pushdown_enabled(request, query_spec):
        return None
    return count_threshold


def _finalize_q4_count_frame(
    frame: pl.DataFrame,
    *,
    group_column: str,
    count_threshold: int | None,
    threshold_pushdown: bool,
    prethresholded: bool = False,
) -> tuple[pl.DataFrame, float, dict[str, Any]]:
    t0 = perf_counter()
    rows_before = frame.height
    if threshold_pushdown and count_threshold is not None:
        finalized = (
            canonicalize_q4_threshold_intervals(frame, group_column)
            if prethresholded
            else threshold_count_timeline(frame, count_threshold, group_column)
        )
        mode = "lazy_threshold_pushdown" if prethresholded else "threshold_pushdown"
    else:
        finalized = canonicalize_q4_threshold_intervals(frame, group_column)
        mode = "full_count_timeline"
    return finalized, perf_counter() - t0, {
        "q4_finalize_mode": mode,
        "threshold_pushdown": bool(threshold_pushdown and count_threshold is not None),
        "lazy_threshold_pushdown": bool(prethresholded),
        "count_threshold": count_threshold,
        "rows_before_finalize": rows_before,
    }


def _compute_q4_from_q1_frame(
    q1_frame: pl.DataFrame,
    *,
    group_column: str,
    count_threshold: int | None = None,
    threshold_pushdown: bool = False,
    lazy_count_threshold: int | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    t0 = perf_counter()
    collect_t0 = perf_counter()
    frame = _collect_carrier(
        _count_step_lazy(q1_frame.lazy(), group_column=group_column, count_threshold=lazy_count_threshold)
    )
    collect_time = perf_counter() - collect_t0
    before_rows = frame.height
    frame, coalesce_time, finalize_metrics = _finalize_q4_count_frame(
        frame,
        group_column=group_column,
        count_threshold=count_threshold,
        threshold_pushdown=threshold_pushdown,
        prethresholded=lazy_count_threshold is not None,
    )
    return frame, {
        "time_s": perf_counter() - t0,
        "collect_time_s": collect_time,
        "coalesce_time_s": coalesce_time,
        "rows": frame.height,
        "partial": True,
        "carrier_replay": True,
        "transition_replay": True,
        "coalesced": frame.height != before_rows,
        "observable_quotient": None,
        "reused_from": "q1",
        **finalize_metrics,
    }


def _q2_basis_partials_lazy(
    intervals: pl.LazyFrame,
    *,
    value_column: str,
    group_columns: list[str],
) -> pl.LazyFrame:
    return DurationAggregateSink(
        value_column=value_column,
        group_columns=tuple(group_columns),
        segment_count_column="_tr_segment_count",
    ).apply_lazy(intervals)


def _transition_observable_basis_frame(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    query_spec: Any,
    events: pl.LazyFrame,
    end_dt: datetime,
    pk_columns: list[str],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    t0 = perf_counter()
    schema = events.collect_schema()
    valid_expr = _valid_state_expr(schema, dataset_spec.sentinel_columns)
    observer_spec = _transition_observer_spec(
        request,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        pk_columns=pk_columns,
    )
    observer_exprs = list(observer_spec.observer_exprs)
    observer_columns = list(observer_spec.observer_columns)
    carry_columns = set(observer_spec.carry_columns)
    q2_options = observer_spec.q2_options

    prepared = events.with_columns(
        [
            pl.col(dataset_spec.time_column).shift(-1).over(pk_columns).alias("_tr_raw_to"),
            valid_expr.alias("_tr_valid"),
        ]
    )
    raw_to = (
        pl.when(pl.col("_tr_raw_to").is_null())
        .then(pl.lit(end_dt))
        .otherwise(pl.col("_tr_raw_to"))
    )
    prepared = prepared.with_columns(
        (pl.col("_tr_valid") & (pl.col(dataset_spec.time_column) < raw_to))
        .cast(pl.Int64)
        .alias("_tr_positive_segment")
    )
    if observer_exprs:
        prepared = prepared.with_columns(observer_exprs)
    previous_columns = [f"_tr_prev_{column}" for column in observer_columns]
    prepared = prepared.with_columns(
        [
            pl.col(column).shift(1).over(pk_columns).alias(previous)
            for column, previous in zip(observer_columns, previous_columns)
        ]
    )
    first_row = pl.col(previous_columns[0]).is_null() if previous_columns else pl.lit(True)
    observer_changed = reduce(
        or_,
        [
            pl.col(column).ne_missing(pl.col(previous))
            for column, previous in zip(observer_columns, previous_columns)
        ],
    ) if observer_columns else pl.lit(True)
    prepared = prepared.with_columns(
        (first_row | observer_changed).alias("_tr_new_run")
    ).with_columns(
        pl.col("_tr_new_run").cast(pl.Int64).cum_sum().over(pk_columns).alias("_tr_run")
    )

    carry_columns.update(column for column in observer_columns if not column.startswith("_tr_prev_"))
    carry_columns.add("_tr_segment_count")
    aggregations = [
        pl.col(dataset_spec.time_column).first().alias("From"),
        pl.col("_tr_positive_segment").sum().alias("_tr_segment_count"),
        *[
            pl.col(column).first().alias(column)
            for column in carry_columns
            if column not in set(pk_columns + [dataset_spec.time_column, "_tr_segment_count"])
            and column in prepared.collect_schema().names()
        ],
    ]
    basis = (
        prepared
        .group_by(pk_columns + ["_tr_run"], maintain_order=True)
        .agg(aggregations)
        .drop("_tr_run")
        .with_columns(pl.col("From").shift(-1).over(pk_columns).alias("To"))
        .with_columns(
            pl.when(pl.col("To").is_null())
            .then(pl.lit(end_dt))
            .otherwise(pl.col("To"))
            .alias("To")
        )
        .filter((pl.col("From") < pl.col("To")) & pl.col("_tr_valid"))
    )
    basis_frame = _collect_carrier(basis)
    return basis_frame, {
        "rows": basis_frame.height,
        "memory_mb": basis_frame.estimated_size("mb"),
        "collect_time_s": perf_counter() - t0,
        "materialized": True,
        "policy": "observable_basis",
        "observer_columns": observer_columns,
    }


def _transition_boundary_basis_frame(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    query_spec: Any,
    events: pl.LazyFrame,
    end_dt: datetime,
    pk_columns: list[str],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build query-visible transition intervals from observer-change boundaries.

    This is the vectorized version of the transition-replay idea: compute only
    observer changes on the AP-seeded event stream, then pair each boundary with
    the next boundary for the same PK. It avoids materializing the full interval
    table and also avoids the full-row group-by used by observable_basis.
    """
    t0 = perf_counter()
    schema = events.collect_schema()
    valid_expr = _valid_state_expr(schema, dataset_spec.sentinel_columns)
    observer_spec = _transition_observer_spec(
        request,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        pk_columns=pk_columns,
    )
    observer_exprs = list(observer_spec.observer_exprs)
    observer_columns = list(observer_spec.observer_columns)
    carry_columns = set(observer_spec.carry_columns)
    q2_options = observer_spec.q2_options
    basis = boundary_basis_lazy(
        events,
        pk_columns=pk_columns,
        time_column=dataset_spec.time_column,
        end_dt=end_dt,
        valid_expr=valid_expr,
        observer_exprs=observer_exprs,
        observer_columns=observer_columns,
        carry_columns=carry_columns,
        include_segment_count=q2_options is not None,
    )
    basis_frame = _collect_carrier(basis)
    return basis_frame, {
        "rows": basis_frame.height,
        "memory_mb": basis_frame.estimated_size("mb"),
        "collect_time_s": perf_counter() - t0,
        "materialized": True,
        "policy": "boundary_basis",
        "observer_columns": observer_columns,
    }


def _replay_request_to_carriers_transition_basis(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    query_spec: Any,
    events: pl.LazyFrame,
    load_metrics: dict[str, Any],
    basis_policy: str = "observable_basis",
    replay_plan: ReplayPlan | None = None,
) -> ReplayCarrierSet:
    total_t0 = perf_counter()
    replay_plan = replay_plan or build_replay_plan(request)
    pk_columns = list(dataset_spec.pk_columns)
    end_dt = _parse_day(request.execution_end)
    request_options = request.query_options or {}
    typed_physical_dispatch_required = request_options.get("typed_physical_dispatch_required") is True
    if basis_policy == "boundary_basis":
        basis_frame, basis_metrics = _transition_boundary_basis_frame(
            request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            events=events,
            end_dt=end_dt,
            pk_columns=pk_columns,
        )
    elif basis_policy == "observable_basis":
        basis_frame, basis_metrics = _transition_observable_basis_frame(
            request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            events=events,
            end_dt=end_dt,
            pk_columns=pk_columns,
        )
    else:
        raise ValueError(f"Unknown transition basis policy '{basis_policy}'")
    basis = basis_frame.lazy()
    carriers: dict[str, pl.DataFrame] = {}
    query_metrics: dict[str, Any] = {}
    full_timeline_metrics = _unmaterialized_full_timeline_metrics()

    def _coalesce_window_frame(query_name: str, frame: pl.DataFrame) -> tuple[pl.DataFrame, float, str]:
        coalesce_t0 = perf_counter()
        pair_threshold = int(request_options.get("q3u_pairing_row_threshold", 5_000_000))
        q3u_presorted = request_options.get("q3u_presorted_coalesce")
        q3u_presorted_default = _boundary_family_canonical_default(request) and q3u_presorted is not False
        if query_name == "q3_u" and (q3u_presorted_default or q3u_presorted is True):
            default_strategy = "auto"
            raw_strategy = str(request_options.get("q3u_coalesce_strategy", default_strategy))
            if raw_strategy == "pair" or (raw_strategy == "auto" and frame.height >= pair_threshold):
                frame = _coalesce_presorted_interval_results_pairing(frame, pk_columns)
                strategy = "pair"
            else:
                frame = _coalesce_presorted_interval_results_fast(frame, pk_columns)
                strategy = "group"
        else:
            presorted_default = (
                _boundary_family_canonical_default(request)
                and query_name in {"q1", "q3_i", "q3_d"}
                and request_options.get("presorted_coalesce") is not False
            )
            if presorted_default or request_options.get("presorted_coalesce", False) is True:
                frame = _coalesce_presorted_interval_results_fast(frame, pk_columns)
                strategy = "presorted_group"
            else:
                frame = coalesce_interval_results(frame, pk_columns)
                strategy = "group"
        return frame, perf_counter() - coalesce_t0, strategy

    q4_group_column, _, _, _ = _q4_request_options(request, query_spec)
    q4_count_threshold = _q4_count_threshold(request, query_spec)
    q4_lazy_count_threshold = _q4_lazy_count_threshold(request, query_spec)
    basis_evaluator = BasisReplayEvaluator(
        basis=basis,
        pk_columns=pk_columns,
        q2_options=_q2_request_options(request, dataset_spec, query_spec),
        q4_group_column=q4_group_column,
        q4_count_threshold=q4_count_threshold,
        q4_threshold_pushdown=_q4_threshold_pushdown_enabled(request, query_spec),
        q4_lazy_count_threshold=q4_lazy_count_threshold,
        q4_can_reuse_q1=_q4_can_reuse_q1(request, query_spec, pk_columns),
        carriers=carriers,
        collect_carrier=_collect_carrier,
        coalesce_window_frame=_coalesce_window_frame,
        q2_basis_partials_lazy=_q2_basis_partials_lazy,
        count_step_lazy=_count_step_lazy,
        compute_q4_from_q1_frame=_compute_q4_from_q1_frame,
        finalize_q4_count_frame=_finalize_q4_count_frame,
    )
    typed_dispatch_plan = plan_shadow_summary_for_request(request, dataset_spec, query_spec)
    typed_dispatch_binding = _typed_plan_execution_binding(
        typed_dispatch_plan,
        replay_plan=replay_plan,
        request=request,
    )
    typed_dispatch_queries = (
        typed_dispatch_binding.get("queries")
        if isinstance(typed_dispatch_binding.get("queries"), dict)
        else {}
    )
    typed_dispatch_physical = (
        typed_dispatch_plan.get("physical")
        if isinstance(typed_dispatch_plan.get("physical"), dict)
        else {}
    )

    def _visit_typed_physical_binding(query_name: str) -> dict[str, Any]:
        binding = typed_dispatch_queries.get(query_name)
        if not isinstance(binding, dict):
            return {
                "status": "missing_binding",
                "source": "typed_plan_execution_binding",
                "evaluator_key": None,
                "physical_node_ids": [],
                "reason": "no typed physical binding for query",
            }
        visit = basis_replay_physical_visit(typed_dispatch_physical, query_name)
        return {
            **visit,
            "binding_physical_node_ids": list(binding.get("physical_node_ids", [])),
            "binding_carrier_sequence": list(binding.get("carrier_sequence", [])),
            "binding_logical_node_ids": list(binding.get("logical_node_ids", [])),
        }

    execution_query_names = list(request.queries)
    if _q4_can_reuse_q1(request, query_spec, pk_columns) and "q4" in execution_query_names:
        execution_query_names = ["q1", *[name for name in execution_query_names if name != "q1"]]

    for query_name in execution_query_names:
        query_strategy = replay_plan.query_strategies.get(query_name)
        physical_visit = _visit_typed_physical_binding(query_name)
        physical_evaluator_key = physical_visit.get("evaluator_key")
        strategy_evaluator_key = _basis_evaluator_key_for_strategy(query_name, query_strategy)
        if typed_physical_dispatch_required and physical_evaluator_key is None:
            raise ValueError(
                f"typed_physical_dispatch_required=true but query '{query_name}' "
                f"does not have a typed physical evaluator: {physical_visit}"
            )
        evaluator_key = physical_evaluator_key or strategy_evaluator_key
        if evaluator_key is None:
            raise ValueError(
                f"Transition replay policy '{replay_plan.policy}' does not support "
                f"query '{query_name}' strategy '{query_strategy}'"
            )
        if physical_evaluator_key is not None:
            frame, metrics = basis_evaluator.evaluate_physical_visit(query_name, physical_visit)
            dispatch_source = "typed_physical_binding"
        else:
            frame, metrics = basis_evaluator.evaluate(query_name, str(evaluator_key))
            dispatch_source = "replay_plan.query_strategies"
        metrics["dispatch_source"] = dispatch_source
        metrics["query_strategy"] = query_strategy
        metrics["evaluator_key"] = evaluator_key
        metrics["strategy_evaluator_key"] = strategy_evaluator_key
        metrics["physical_evaluator_key"] = physical_evaluator_key
        metrics["physical_visit"] = physical_visit
        metrics["typed_physical_dispatch_required"] = typed_physical_dispatch_required
        metrics["fallback_used"] = physical_evaluator_key is None and strategy_evaluator_key is not None
        carriers[query_name] = frame
        query_metrics[query_name] = metrics

    return ReplayCarrierSet(
        dataset_id=dataset_spec.id,
        query_spec_id=query_spec.id,
        carriers=carriers,
        metrics={
            **load_metrics,
            "transition_events": {
                "materialized": False,
            },
            "observer_basis": basis_metrics,
            "transition_basis": basis_metrics,
            "full_timeline": full_timeline_metrics,
            "timeline": full_timeline_metrics,
            "materialization_summary": _materialization_summary(
                basis_metrics=basis_metrics,
                full_timeline_metrics=full_timeline_metrics,
            ),
            "queries": query_metrics,
            "peak_interval_mb": 0.0,
            "peak_result_rows": max((frame.height for frame in carriers.values()), default=0),
            "end_to_end_s": perf_counter() - total_t0,
            "replay_mode": "ap_seeded_transition_replay",
            "parallel_query_carriers": False,
            "observable_quotient": {
                "enabled": False,
                "policy": None,
                "queries": {},
            },
        },
    )


def _predicate_value(value: Any, threshold: float, op: str) -> bool:
    if value is None:
        return False
    if op == "lt":
        return value < threshold
    if op == "gt":
        return value > threshold
    if op == "le":
        return value <= threshold
    if op == "ge":
        return value >= threshold
    if op == "eq":
        return value == threshold
    raise ValueError(f"Unknown op: {op}")


def _state_is_valid(state: dict[str, Any], sentinel_columns: tuple[str, ...]) -> bool:
    if state.get("Ceased") is True:
        return False
    for column in sentinel_columns:
        if column not in state:
            continue
        value = state.get(column)
        if value is None or value == -1 or value == -1.0:
            return False
    return True


def _replay_request_to_carriers_transition_streaming_python(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    query_spec: Any,
    load_metrics: dict[str, Any],
) -> ReplayCarrierSet:
    total_t0 = perf_counter()
    start_dt = _parse_day(request.execution_start)
    end_dt = _parse_day(request.execution_end)
    end_inclusive = end_dt - timedelta(microseconds=1)
    if (start_dt.year, start_dt.month) != (end_inclusive.year, end_inclusive.month):
        raise ValueError("streaming_python transition replay currently supports windows within one calendar month")
    pk_columns = list(dataset_spec.pk_columns)
    request_options = request.query_options or {}
    replay_plan = build_replay_plan(request)
    boundary = request.task.boundary if request.task is not None else None
    if boundary is not None and (boundary.pk_shard is not None or boundary.pk_shard_count is not None):
        raise ValueError("streaming_python transition replay does not support pk_shard yet")

    required_columns = set(get_required_interval_columns(request, query_spec, request.queries))
    sentinel_payload = required_columns if request_options.get("filter_only_required_sentinels") is True else None
    carry_in = _load_carry_in(
        dataset_spec,
        request.execution_start,
        start_dt,
        request.normalized_instance_types,
        request.normalized_regions,
        requested_payload=required_columns,
        include_ceased=False,
        use_anchor_points=request.use_anchor_points,
        sentinel_payload=sentinel_payload,
    )

    q1_options = _q1_request_options(request, query_spec) if "q1" in request.queries or "q4" in request.queries else None
    q3_options = {
        query_name: _boolean_request_options(request, query_spec, query_name)
        for query_name in ("q3_i", "q3_u", "q3_d")
        if query_name in request.queries
    }
    q2_options = _q2_request_options(request, dataset_spec, query_spec) if "q2" in request.queries else None
    q4_options = _q4_request_options(request, query_spec) if "q4" in request.queries else None

    payload_columns = set(required_columns)
    payload_columns.update(dataset_spec.sentinel_columns)
    stream_columns = [*pk_columns, dataset_spec.time_column, *[c for c in payload_columns if c not in pk_columns and c != dataset_spec.time_column]]

    states: dict[tuple[Any, ...], dict[str, Any]] = {}
    state_times: dict[tuple[Any, ...], datetime] = {}
    if carry_in is not None and carry_in.height > 0:
        for row in carry_in.iter_rows(named=True):
            key = tuple(row[column] for column in pk_columns)
            states[key] = row
            state_times[key] = start_dt

    window_rows: dict[str, list[tuple[Any, ...]]] = {
        query_name: []
        for query_name in request.queries
        if query_name in {"q1", "q3_i", "q3_u", "q3_d"}
    }
    q2_acc: dict[tuple[Any, ...], dict[str, Any]] = {}
    q4_events: dict[Any, dict[datetime, int]] = {}
    processed_events = 0
    emitted_intervals = 0

    def _append_window(query_name: str, key: tuple[Any, ...], start: datetime, end: datetime) -> None:
        window_rows[query_name].append((*key, start, end))

    def _add_q4_delta(group: Any, instant: datetime, delta: int) -> None:
        group_events = q4_events.setdefault(group, {})
        group_events[instant] = group_events.get(instant, 0) + delta

    def _emit_interval(key: tuple[Any, ...], state: dict[str, Any], start: datetime, end: datetime) -> None:
        nonlocal emitted_intervals
        if start >= end or not _state_is_valid(state, dataset_spec.sentinel_columns):
            return
        emitted_intervals += 1
        if "q1" in window_rows and q1_options is not None:
            if _predicate_value(state.get(q1_options[0]), q1_options[1], q1_options[2]):
                _append_window("q1", key, start, end)
        for query_name, (left, right) in q3_options.items():
            left_value = _predicate_value(state.get(left[0]), left[1], left[2])
            right_value = _predicate_value(state.get(right[0]), right[1], right[2])
            if (
                (query_name == "q3_i" and left_value and right_value)
                or (query_name == "q3_u" and (left_value or right_value))
                or (query_name == "q3_d" and left_value and not right_value)
            ):
                _append_window(query_name, key, start, end)
        if q2_options is not None:
            if q2_options["where"] is None or _predicate_value(
                state.get(q2_options["where"][0]),
                q2_options["where"][1],
                q2_options["where"][2],
            ):
                value = state.get(q2_options["value_column"])
                if value is not None:
                    duration = (end - start).total_seconds()
                    if duration > 0:
                        group_key = tuple(state.get(column) for column in q2_options["group_columns"])
                        acc = q2_acc.setdefault(
                            group_key,
                            {
                                "_weighted_sum": 0.0,
                                "total_duration_s": 0.0,
                                "slot_count": 0,
                                "min": value,
                                "max": value,
                            },
                        )
                        acc["_weighted_sum"] += float(value) * duration
                        acc["total_duration_s"] += duration
                        acc["slot_count"] += 1
                        acc["min"] = min(acc["min"], value)
                        acc["max"] = max(acc["max"], value)
        if q4_options is not None:
            group_column, value_column, value_threshold, value_op = q4_options
            if _predicate_value(state.get(value_column), value_threshold, value_op):
                _add_q4_delta(state.get(group_column), start, 1)
                _add_q4_delta(state.get(group_column), end, -1)

    def _apply_event(row: dict[str, Any]) -> None:
        nonlocal processed_events
        event_time = row[dataset_spec.time_column]
        if event_time is None or not (start_dt < event_time <= end_dt):
            return
        if request.normalized_instance_types and row.get(dataset_spec.instance_type_column) not in request.normalized_instance_types:
            return
        if request.normalized_regions and row.get(dataset_spec.region_column) not in request.normalized_regions:
            return
        processed_events += 1
        key = tuple(row[column] for column in pk_columns)
        previous = states.get(key)
        previous_time = state_times.get(key)
        if previous is not None and previous_time is not None:
            _emit_interval(key, previous, previous_time, event_time)
        states[key] = row
        state_times[key] = event_time

    _, _, in_range_cps = get_required_file_groups(
        request.execution_start,
        request.execution_end,
        dataset_spec.dedup_data_path,
    )
    for file_path in filter_existing_paths(in_range_cps):
        for row in _iter_parquet_rows_for_streaming(file_path, stream_columns):
            _apply_event(row)

    for key, state in list(states.items()):
        state_time = state_times.get(key)
        if state_time is not None:
            _emit_interval(key, state, state_time, end_dt)

    carriers: dict[str, pl.DataFrame] = {}
    query_metrics: dict[str, Any] = {}
    for query_name, rows in window_rows.items():
        t0 = perf_counter()
        frame = pl.DataFrame(rows, schema=[*pk_columns, "From", "To"], orient="row")
        before_rows = frame.height
        frame = coalesce_interval_results(frame, pk_columns) if frame.height else frame
        carriers[query_name] = frame
        query_metrics[query_name] = {
            "time_s": perf_counter() - t0,
            "collect_time_s": 0.0,
            "coalesce_time_s": 0.0,
            "rows": frame.height,
            "partial": False,
            "carrier_replay": True,
            "transition_replay": True,
            "streaming_python": True,
            "coalesced": frame.height != before_rows,
        }

    if q2_options is not None:
        t0 = perf_counter()
        rows = []
        value_column = q2_options["value_column"]
        for group_key, acc in q2_acc.items():
            rows.append(
                {
                    **{column: value for column, value in zip(q2_options["group_columns"], group_key)},
                    "_weighted_sum": acc["_weighted_sum"],
                    "total_duration_s": acc["total_duration_s"],
                    "slot_count": acc["slot_count"],
                    f"min_{value_column}": acc["min"],
                    f"max_{value_column}": acc["max"],
                }
            )
        carriers["q2"] = pl.DataFrame(rows).sort(q2_options["group_columns"]) if rows else pl.DataFrame()
        query_metrics["q2"] = {
            "time_s": perf_counter() - t0,
            "collect_time_s": 0.0,
            "coalesce_time_s": 0.0,
            "rows": carriers["q2"].height,
            "partial": True,
            "carrier_replay": True,
            "transition_replay": True,
            "streaming_python": True,
            "query_strategy": replay_plan.query_strategies.get("q2"),
            "capability_rules": list(replay_plan.capability_rules.get("q2", ())),
            "direct_accumulator": True,
            "q2_direct_accumulator": True,
            "accumulator_fields": [
                "_weighted_sum",
                "total_duration_s",
                "slot_count",
                f"min_{value_column}",
                f"max_{value_column}",
            ],
            "coalesced": False,
        }

    if q4_options is not None:
        t0 = perf_counter()
        group_column = q4_options[0]
        count_threshold = _q4_count_threshold(request, query_spec)
        threshold_pushdown = _q4_threshold_pushdown_enabled(request, query_spec)
        rows = []
        for group, events_by_time in q4_events.items():
            ordered = sorted((time, delta) for time, delta in events_by_time.items() if delta != 0)
            count = 0
            for idx, (instant, delta) in enumerate(ordered):
                count += delta
                if idx + 1 >= len(ordered):
                    continue
                next_time = ordered[idx + 1][0]
                if instant < next_time and count != 0:
                    rows.append({group_column: group, "From": instant, "To": next_time, "count": count})
        frame = pl.DataFrame(rows) if rows else pl.DataFrame(schema={group_column: pl.String, "From": pl.Datetime("us", "UTC"), "To": pl.Datetime("us", "UTC"), "count": pl.Int64})
        before_rows = frame.height
        carriers["q4"], coalesce_time, finalize_metrics = _finalize_q4_count_frame(
            frame,
            group_column=group_column,
            count_threshold=count_threshold,
            threshold_pushdown=threshold_pushdown,
        )
        query_metrics["q4"] = {
            "time_s": perf_counter() - t0,
            "collect_time_s": 0.0,
            "coalesce_time_s": coalesce_time,
            "rows": carriers["q4"].height,
            "partial": True,
            "carrier_replay": True,
            "transition_replay": True,
            "streaming_python": True,
            "coalesced": carriers["q4"].height != before_rows,
            **finalize_metrics,
        }

    return ReplayCarrierSet(
        dataset_id=dataset_spec.id,
        query_spec_id=query_spec.id,
        carriers={query_name: carriers[query_name] for query_name in request.queries if query_name in carriers},
        metrics={
            **load_metrics,
            "transition_events": {
                "materialized": False,
                "processed_rows": processed_events,
                "active_states": len(states),
                "emitted_valid_intervals": emitted_intervals,
                "policy": "streaming_python",
            },
            "full_timeline": _unmaterialized_full_timeline_metrics(),
            "timeline": _unmaterialized_full_timeline_metrics(),
            "queries": query_metrics,
            "peak_interval_mb": 0.0,
            "peak_result_rows": max((frame.height for frame in carriers.values()), default=0),
            "end_to_end_s": perf_counter() - total_t0,
            "replay_mode": "ap_seeded_transition_replay",
            "parallel_query_carriers": False,
            "observable_quotient": {
                "enabled": False,
                "policy": None,
                "queries": {},
            },
        },
    )


def _replay_request_to_carriers_transition_multi_sink(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    query_spec: Any,
    events: pl.LazyFrame,
    load_metrics: dict[str, Any],
    policy: str = "multi_sink",
) -> ReplayCarrierSet:
    total_t0 = perf_counter()
    pk_columns = list(dataset_spec.pk_columns)
    end_dt = _parse_day(request.execution_end)
    request_options = request.query_options or {}
    value_columns = list(
        _transition_required_value_columns(
            request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            pk_columns=pk_columns,
        )
    )
    q4_reuses_q1 = _q4_can_reuse_q1(request, query_spec, pk_columns)

    intervals = _transition_intervals_lazy(
        events,
        dataset_spec=dataset_spec,
        value_columns=value_columns,
        end_dt=end_dt,
    )
    lazy_carriers: dict[str, pl.LazyFrame] = {}
    bucketed_q2_inputs: set[str] = set()
    lazy_bucketed_q2_partials: set[str] = set()
    query_metrics: dict[str, Any] = {}
    build_query_times: dict[str, float] = {}
    intermediate_interval_mb: dict[str, float] = {}

    def _boolean_predicate(query_name: str) -> pl.Expr:
        left, right = _boolean_request_options(request, query_spec, query_name)
        left_mask = _mask(left[0], left[1], left[2])
        right_mask = _mask(right[0], right[1], right[2])
        if query_name == "q3_i":
            return left_mask & right_mask
        if query_name == "q3_u":
            return left_mask | right_mask
        return left_mask & ~right_mask

    execution_query_names = [
        query_name
        for query_name in request.queries
        if not (query_name == "q4" and q4_reuses_q1)
    ]
    if q4_reuses_q1 and "q1" not in execution_query_names:
        execution_query_names.insert(0, "q1")

    for query_name in execution_query_names:
        build_t0 = perf_counter()
        if query_name == "q1":
            column, threshold, op = _q1_request_options(request, query_spec)
            lazy_carriers[query_name] = intervals.filter(_mask(column, threshold, op)).select(pk_columns + ["From", "To"])
        elif query_name in {"q3_i", "q3_u", "q3_d"}:
            lazy_carriers[query_name] = intervals.filter(_boolean_predicate(query_name)).select(pk_columns + ["From", "To"])
        elif query_name == "q2":
            q2_options = _q2_request_options(request, dataset_spec, query_spec)
            q2_input = intervals
            if q2_options["where"] is not None:
                where = q2_options["where"]
                q2_input = q2_input.filter(_mask(where[0], where[1], where[2]))
            if q2_options["bucket_by"] is not None:
                if q2_options["bucket_by"] != "hour_of_week":
                    raise NotImplementedError("Transition Q2 replay supports only bucket_by='hour_of_week'")
                q2_request_options = request_options.get("q2") if isinstance(request_options.get("q2"), dict) else {}
                lazy_bucket_split = (
                    q2_request_options.get("lazy_bucket_split") is True
                    and (q2_options["timezone"] is not None or q2_options["region_column"] is None)
                )
                if lazy_bucket_split:
                    lazy_carriers[query_name] = interval_q2_bucketed_partials_lazy(
                        q2_input,
                        value_column=q2_options["value_column"],
                        group_columns=q2_options["group_columns"],
                        timezone=q2_options["timezone"],
                    )
                    lazy_bucketed_q2_partials.add(query_name)
                else:
                    lazy_carriers[query_name] = q2_input
                    bucketed_q2_inputs.add(query_name)
            else:
                lazy_carriers[query_name] = _q2_partials_lazy(
                    q2_input,
                    value_column=q2_options["value_column"],
                    group_columns=q2_options["group_columns"],
                )
        elif query_name == "q4":
            group_column, value_column, value_threshold, value_op = _q4_request_options(request, query_spec)
            lazy_threshold = _q4_lazy_count_threshold(request, query_spec)
            lazy_carriers[query_name] = _count_step_lazy(
                intervals.filter(_mask(value_column, value_threshold, value_op)),
                group_column=group_column,
                count_threshold=lazy_threshold,
            )
        else:
            raise ValueError(f"Transition replay does not support query '{query_name}'")
        build_query_times[query_name] = perf_counter() - build_t0

    collect_t0 = perf_counter()
    collected = pl.collect_all(list(lazy_carriers.values()), engine="streaming")
    collect_time = perf_counter() - collect_t0
    carriers: dict[str, pl.DataFrame] = dict(zip(lazy_carriers.keys(), collected))

    def _coalesce_window_frame(query_name: str, frame: pl.DataFrame) -> tuple[pl.DataFrame, float, str]:
        coalesce_t0 = perf_counter()
        pair_threshold = int(request_options.get("q3u_pairing_row_threshold", 5_000_000))
        if query_name == "q3_u" and request_options.get("q3u_presorted_coalesce", False) is True:
            raw_strategy = str(request_options.get("q3u_coalesce_strategy", "auto"))
            if raw_strategy == "pair" or (raw_strategy == "auto" and frame.height >= pair_threshold):
                frame = _coalesce_presorted_interval_results_pairing(frame, pk_columns)
                strategy = "pair"
            else:
                frame = _coalesce_presorted_interval_results_fast(frame, pk_columns)
                strategy = "group"
        else:
            if request_options.get("presorted_coalesce", False) is True:
                frame = _coalesce_presorted_interval_results_fast(frame, pk_columns)
                strategy = "presorted_group"
            else:
                frame = coalesce_interval_results(frame, pk_columns)
                strategy = "group"
        return frame, perf_counter() - coalesce_t0, strategy

    for query_name in execution_query_names:
        frame = carriers[query_name]
        before_rows = frame.height
        coalesce_time = 0.0
        coalesce_strategy: str | None = None
        finalize_metrics: dict[str, Any] = {}
        if query_name in {"q1", "q3_i", "q3_u", "q3_d"}:
            frame, coalesce_time, coalesce_strategy = _coalesce_window_frame(query_name, frame)
            carriers[query_name] = frame
        elif query_name == "q2" and query_name in bucketed_q2_inputs:
            q2_options = _q2_request_options(request, dataset_spec, query_spec)
            bucket_t0 = perf_counter()
            input_interval_rows = frame.height
            input_interval_mb = frame.estimated_size("mb")
            intermediate_interval_mb[query_name] = input_interval_mb
            frame = interval_q2_bucketed_partials(
                frame,
                value_column=q2_options["value_column"],
                group_columns=q2_options["group_columns"],
                region_column=q2_options["region_column"],
                provider=dataset_spec.id,
                timezone=q2_options["timezone"],
            )
            coalesce_time = perf_counter() - bucket_t0
            finalize_metrics = {
                "q2_bucketed_transition_replay": True,
                "bucket_by": q2_options["bucket_by"],
                "lazy_bucket_split": False,
                "bucket_split_time_s": coalesce_time,
                "input_interval_rows": input_interval_rows,
                "input_interval_mb": input_interval_mb,
            }
            carriers[query_name] = frame
        elif query_name == "q2" and query_name in lazy_bucketed_q2_partials:
            q2_options = _q2_request_options(request, dataset_spec, query_spec)
            finalize_metrics = {
                "q2_bucketed_transition_replay": True,
                "bucket_by": q2_options["bucket_by"],
                "lazy_bucket_split": True,
            }
        elif query_name == "q4":
            group_column, _, _, _ = _q4_request_options(request, query_spec)
            lazy_threshold = _q4_lazy_count_threshold(request, query_spec)
            frame, coalesce_time, finalize_metrics = _finalize_q4_count_frame(
                frame,
                group_column=group_column,
                count_threshold=_q4_count_threshold(request, query_spec),
                threshold_pushdown=_q4_threshold_pushdown_enabled(request, query_spec),
                prethresholded=lazy_threshold is not None,
            )
            carriers[query_name] = frame
        query_metrics[query_name] = {
            "time_s": build_query_times.get(query_name, 0.0) + collect_time + coalesce_time,
            "collect_time_s": collect_time,
            "coalesce_time_s": coalesce_time,
            "rows": frame.height,
            "partial": query_name in {"q2", "q4"},
            "carrier_replay": True,
            "transition_replay": True,
            "multi_sink": policy == "multi_sink",
            "collect_all": policy == "collect_all",
            **({"q2_bucketed_transition_replay": False} if query_name == "q2" else {}),
            "coalesced": frame.height != before_rows,
            **({"coalesce_strategy": coalesce_strategy} if coalesce_strategy is not None else {}),
            **finalize_metrics,
        }

    if "q4" in request.queries and q4_reuses_q1:
        group_column, _, _, _ = _q4_request_options(request, query_spec)
        frame, metrics = _compute_q4_from_q1_frame(
            carriers["q1"],
            group_column=group_column,
            count_threshold=_q4_count_threshold(request, query_spec),
            threshold_pushdown=_q4_threshold_pushdown_enabled(request, query_spec),
            lazy_count_threshold=_q4_lazy_count_threshold(request, query_spec),
        )
        metrics["multi_sink"] = True
        carriers["q4"] = frame
        query_metrics["q4"] = metrics

    requested_carriers = {
        query_name: carriers[query_name]
        for query_name in request.queries
        if query_name in carriers
    }
    return ReplayCarrierSet(
        dataset_id=dataset_spec.id,
        query_spec_id=query_spec.id,
        carriers=requested_carriers,
        metrics={
            **load_metrics,
            "transition_events": {
                "materialized": False,
                "policy": policy,
                "value_columns": value_columns,
                "collect_time_s": collect_time,
            },
            "full_timeline": _unmaterialized_full_timeline_metrics(),
            "timeline": _unmaterialized_full_timeline_metrics(),
            "queries": query_metrics,
            "peak_interval_mb": max(intermediate_interval_mb.values(), default=0.0),
            "peak_intermediate_interval_mb": max(intermediate_interval_mb.values(), default=0.0),
            "peak_result_rows": max((frame.height for frame in requested_carriers.values()), default=0),
            "end_to_end_s": perf_counter() - total_t0,
            "replay_mode": "ap_seeded_transition_replay",
            "parallel_query_carriers": False,
            "observable_quotient": {
                "enabled": False,
                "policy": None,
                "queries": {},
            },
        },
    )


def _replay_request_to_carriers_transition(request: OlapQueryRequest) -> ReplayCarrierSet:
    total_t0 = perf_counter()
    dataset_spec, query_spec, events, load_metrics = _load_transition_events(request)
    request_options = request.query_options or {}
    replay_plan = build_replay_plan(request)
    transition_policy = replay_plan.policy
    if transition_policy == "streaming_python":
        return _with_replay_plan(
            _replay_request_to_carriers_transition_streaming_python(
                request,
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                load_metrics=load_metrics,
            ),
            replay_plan,
            request=request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
        )
    if transition_policy in {"multi_sink", "collect_all"}:
        return _with_replay_plan(
            _replay_request_to_carriers_transition_multi_sink(
                request,
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                events=events,
                load_metrics=load_metrics,
                policy=transition_policy,
            ),
            replay_plan,
            request=request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
        )
    if transition_policy in {"observable_basis", "basis"}:
        return _with_replay_plan(
            _replay_request_to_carriers_transition_basis(
                request,
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                events=events,
                load_metrics=load_metrics,
                basis_policy="observable_basis",
                replay_plan=replay_plan,
            ),
            replay_plan,
            request=request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
        )
    if transition_policy in {"boundary_basis", "boundary"}:
        return _with_replay_plan(
            _replay_request_to_carriers_transition_basis(
                request,
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                events=events,
                load_metrics=load_metrics,
                basis_policy="boundary_basis",
                replay_plan=replay_plan,
            ),
            replay_plan,
            request=request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
        )
    if transition_policy != "direct":
        raise ValueError(f"Unknown transition replay policy '{transition_policy}'")
    pk_columns = list(dataset_spec.pk_columns)
    end_dt = _parse_day(request.execution_end)
    carriers: dict[str, pl.DataFrame] = {}
    query_metrics: dict[str, Any] = {}

    def _boolean_predicate(query_name: str) -> pl.Expr:
        left, right = _boolean_request_options(request, query_spec, query_name)
        left_mask = _mask(left[0], left[1], left[2])
        right_mask = _mask(right[0], right[1], right[2])
        if query_name == "q3_i":
            return left_mask & right_mask
        if query_name == "q3_u":
            return left_mask | right_mask
        return left_mask & ~right_mask

    def _coalesce_window_frame(query_name: str, frame: pl.DataFrame) -> tuple[pl.DataFrame, float, str]:
        coalesce_t0 = perf_counter()
        pair_threshold = int(request_options.get("q3u_pairing_row_threshold", 5_000_000))
        q3u_presorted = request_options.get("q3u_presorted_coalesce")
        if query_name == "q3_u" and q3u_presorted is not False:
            raw_strategy = str(request_options.get("q3u_coalesce_strategy", "pair"))
            if raw_strategy == "pair" or (raw_strategy == "auto" and frame.height >= pair_threshold):
                frame = _coalesce_presorted_interval_results_pairing(frame, pk_columns)
                strategy = "pair"
            else:
                frame = _coalesce_presorted_interval_results_fast(frame, pk_columns)
                strategy = "group"
        else:
            if request_options.get("presorted_coalesce", False) is True:
                frame = _coalesce_presorted_interval_results_fast(frame, pk_columns)
                strategy = "presorted_group"
            else:
                frame = coalesce_interval_results(frame, pk_columns)
                strategy = "group"
        return frame, perf_counter() - coalesce_t0, strategy

    def _compute_window_query(query_name: str, predicate: pl.Expr, value_columns: list[str]) -> tuple[pl.DataFrame, dict[str, Any]]:
        t0 = perf_counter()
        intervals = _transition_intervals_lazy(
            events,
            dataset_spec=dataset_spec,
            value_columns=value_columns,
            end_dt=end_dt,
        )
        lazy = intervals.filter(predicate).select(pk_columns + ["From", "To"])
        collect_t0 = perf_counter()
        frame = _collect_carrier(lazy)
        collect_time = perf_counter() - collect_t0
        before_rows = frame.height
        frame, coalesce_time, strategy = _coalesce_window_frame(query_name, frame)
        return frame, {
            "time_s": perf_counter() - t0,
            "collect_time_s": collect_time,
            "coalesce_time_s": coalesce_time,
            "rows": frame.height,
            "partial": False,
            "carrier_replay": True,
            "transition_replay": True,
            "coalesced": frame.height != before_rows,
            "coalesce_strategy": strategy,
        }

    def _compute_q2() -> tuple[pl.DataFrame, dict[str, Any]]:
        t0 = perf_counter()
        q2_options = _q2_request_options(request, dataset_spec, query_spec)
        value_columns = [q2_options["value_column"], *q2_options["group_columns"]]
        if q2_options["where"] is not None:
            where = q2_options["where"]
            value_columns.append(where[0])
        intervals = _transition_intervals_lazy(
            events,
            dataset_spec=dataset_spec,
            value_columns=list(dict.fromkeys(value_columns)),
            end_dt=end_dt,
        )
        if q2_options["where"] is not None:
            where = q2_options["where"]
            intervals = intervals.filter(_mask(where[0], where[1], where[2]))
        lazy = _q2_partials_lazy(
            intervals,
            value_column=q2_options["value_column"],
            group_columns=q2_options["group_columns"],
        )
        collect_t0 = perf_counter()
        frame = _collect_carrier(lazy)
        collect_time = perf_counter() - collect_t0
        return frame, {
            "time_s": perf_counter() - t0,
            "collect_time_s": collect_time,
            "coalesce_time_s": 0.0,
            "rows": frame.height,
            "partial": True,
            "carrier_replay": True,
            "transition_replay": True,
            "coalesced": False,
        }

    def _compute_q4() -> tuple[pl.DataFrame, dict[str, Any]]:
        group_column, value_column, value_threshold, value_op = _q4_request_options(request, query_spec)
        count_threshold = _q4_count_threshold(request, query_spec)
        threshold_pushdown = _q4_threshold_pushdown_enabled(request, query_spec)
        lazy_threshold = _q4_lazy_count_threshold(request, query_spec)
        if "q1" in carriers and _q4_can_reuse_q1(request, query_spec, pk_columns):
            return _compute_q4_from_q1_frame(
                carriers["q1"],
                group_column=group_column,
                count_threshold=count_threshold,
                threshold_pushdown=threshold_pushdown,
                lazy_count_threshold=lazy_threshold,
            )
        t0 = perf_counter()
        predicate = _mask(value_column, value_threshold, value_op)
        intervals = _transition_intervals_lazy(
            events,
            dataset_spec=dataset_spec,
            value_columns=[group_column, value_column],
            end_dt=end_dt,
        )
        lazy = _count_step_lazy(
            intervals.filter(predicate),
            group_column=group_column,
            count_threshold=lazy_threshold,
        )
        collect_t0 = perf_counter()
        frame = _collect_carrier(lazy)
        collect_time = perf_counter() - collect_t0
        before_rows = frame.height
        frame, coalesce_time, finalize_metrics = _finalize_q4_count_frame(
            frame,
            group_column=group_column,
            count_threshold=count_threshold,
            threshold_pushdown=threshold_pushdown,
            prethresholded=lazy_threshold is not None,
        )
        return frame, {
            "time_s": perf_counter() - t0,
            "collect_time_s": collect_time,
            "coalesce_time_s": coalesce_time,
            "rows": frame.height,
            "partial": True,
            "carrier_replay": True,
            "transition_replay": True,
            "coalesced": frame.height != before_rows,
            **finalize_metrics,
        }

    def _compute_query_carrier(query_name: str) -> tuple[str, pl.DataFrame, dict[str, Any]]:
        if query_name == "q1":
            column, threshold, op = _q1_request_options(request, query_spec)
            frame, metrics = _compute_window_query(query_name, _mask(column, threshold, op), [column])
        elif query_name in {"q3_i", "q3_u", "q3_d"}:
            left, right = _boolean_request_options(request, query_spec, query_name)
            frame, metrics = _compute_window_query(
                query_name,
                _boolean_predicate(query_name),
                [left[0], right[0]],
            )
        elif query_name == "q2":
            frame, metrics = _compute_q2()
        elif query_name == "q4":
            frame, metrics = _compute_q4()
        else:
            raise ValueError(f"Transition replay does not support query '{query_name}'")
        return query_name, frame, metrics

    query_names = list(request.queries)
    q4_reuse_enabled = _q4_can_reuse_q1(request, query_spec, pk_columns) and "q4" in query_names
    parallel_transition_carriers = request_options.get(
        "parallel_transition_carriers",
        request_options.get("parallel_query_carriers", False),
    ) is True
    if parallel_transition_carriers and len(query_names) > 1:
        execution_query_names = [
            query_name for query_name in query_names if not (query_name == "q4" and q4_reuse_enabled)
        ]
        if q4_reuse_enabled and "q1" not in execution_query_names:
            execution_query_names.insert(0, "q1")
        with ThreadPoolExecutor(max_workers=min(4, len(execution_query_names))) as executor:
            computed = list(executor.map(_compute_query_carrier, execution_query_names))
        for query_name, frame, metrics in computed:
            carriers[query_name] = frame
            query_metrics[query_name] = metrics
        if q4_reuse_enabled:
            group_column, _, _, _ = _q4_request_options(request, query_spec)
            frame, metrics = _compute_q4_from_q1_frame(
                carriers["q1"],
                group_column=group_column,
                count_threshold=_q4_count_threshold(request, query_spec),
                threshold_pushdown=_q4_threshold_pushdown_enabled(request, query_spec),
                lazy_count_threshold=_q4_lazy_count_threshold(request, query_spec),
            )
            carriers["q4"] = frame
            query_metrics["q4"] = metrics
    else:
        execution_query_names = list(query_names)
        if q4_reuse_enabled:
            execution_query_names = ["q1", *[name for name in execution_query_names if name != "q1"]]

        for query_name in execution_query_names:
            if query_name == "q4" and q4_reuse_enabled and "q1" in carriers:
                group_column, _, _, _ = _q4_request_options(request, query_spec)
                frame, metrics = _compute_q4_from_q1_frame(
                    carriers["q1"],
                    group_column=group_column,
                    count_threshold=_q4_count_threshold(request, query_spec),
                    threshold_pushdown=_q4_threshold_pushdown_enabled(request, query_spec),
                    lazy_count_threshold=_q4_lazy_count_threshold(request, query_spec),
                )
            else:
                _, frame, metrics = _compute_query_carrier(query_name)
            carriers[query_name] = frame
            query_metrics[query_name] = metrics

    return _with_replay_plan(
        ReplayCarrierSet(
            dataset_id=dataset_spec.id,
            query_spec_id=query_spec.id,
            carriers=carriers,
            metrics={
                **load_metrics,
                "transition_events": {
                    "materialized": False,
                },
                "full_timeline": _unmaterialized_full_timeline_metrics(),
                "timeline": _unmaterialized_full_timeline_metrics(),
                "queries": query_metrics,
                "peak_interval_mb": 0.0,
                "peak_result_rows": max((frame.height for frame in carriers.values()), default=0),
                "end_to_end_s": perf_counter() - total_t0,
                "replay_mode": "ap_seeded_transition_replay",
                "parallel_query_carriers": parallel_transition_carriers,
                "observable_quotient": {
                    "enabled": False,
                    "policy": None,
                    "queries": {},
                },
            },
        ),
        replay_plan,
        request=request,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
    )


def _replay_request_to_carriers_direct(request: OlapQueryRequest) -> ReplayCarrierSet:
    total_t0 = perf_counter()
    dataset_spec, query_spec, timeline, load_metrics = _load_replay_timeline(request)
    pk_columns = list(dataset_spec.pk_columns)
    carriers: dict[str, pl.DataFrame] = {}
    query_metrics: dict[str, Any] = {}
    timeline_t0 = perf_counter()
    timeline_frame = _collect_carrier(timeline)
    timeline_collect_time = perf_counter() - timeline_t0
    timeline = timeline_frame.lazy()
    request_options = request.query_options or {}
    observable_quotient_enabled = request_options.get("observable_quotient", False) is True
    observable_quotient_policy = str(request_options.get("observable_quotient_policy", "auto"))
    full_observable_quotient = observable_quotient_enabled and observable_quotient_policy == "full"
    predicate_windows_observable_quotient = (
        observable_quotient_enabled and observable_quotient_policy == "predicate_windows"
    )
    adaptive_observable_quotient = observable_quotient_enabled and observable_quotient_policy == "auto"
    quotient_cache: dict[tuple[Any, ...], tuple[pl.DataFrame, dict[str, Any]]] = {}

    def _predicate_key(column: str, threshold: float, op: str) -> tuple[Any, ...]:
        return ("predicate", column, float(threshold), op)

    def _query_timeline(
        observer_key: tuple[Any, ...],
        observer_exprs: list[pl.Expr],
    ) -> tuple[pl.LazyFrame, dict[str, Any] | None]:
        if not observable_quotient_enabled:
            return timeline, None
        cached = quotient_cache.get(observer_key)
        if cached is not None:
            quotient_frame, cached_metrics = cached
            return quotient_frame.lazy(), {
                **cached_metrics,
                "cache_key": repr(observer_key),
                "cache_hit": True,
                "time_s": 0.0,
                "shared_time_s": cached_metrics["time_s"],
            }
        quotient_frame, quotient_metrics = _observable_quotient_frame(
            timeline_frame,
            pk_columns=pk_columns,
            observer_exprs=observer_exprs,
        )
        quotient_cache[observer_key] = (quotient_frame, quotient_metrics)
        return quotient_frame.lazy(), {
            **quotient_metrics,
            "cache_key": repr(observer_key),
            "cache_hit": False,
        }

    def _q4_options() -> tuple[str, str, float, str]:
        q4_options = request_options.get("q4") if isinstance(request_options.get("q4"), dict) else {}
        return (
            str(q4_options.get("group_column", query_spec.group_column)),
            str(q4_options.get("value_column", query_spec.aggregation_value_column)),
            float(q4_options.get("value_threshold", query_spec.aggregation_value_threshold)),
            str(q4_options.get("value_op", query_spec.aggregation_value_op)),
        )

    def _q4_can_reuse_q1() -> bool:
        if "q1" not in request.queries or "q4" not in request.queries:
            return False
        group_column, value_column, value_threshold, value_op = _q4_options()
        if group_column not in pk_columns:
            return False
        q1_column, q1_threshold, q1_op = _q1_request_options(request, query_spec)
        return (
            value_column == q1_column
            and value_threshold == float(q1_threshold)
            and value_op == q1_op
        )

    def _compute_q4_from_q1(q1_frame: pl.DataFrame) -> tuple[str, pl.DataFrame, dict[str, Any]]:
        t0 = perf_counter()
        group_column, _, _, _ = _q4_options()
        count_threshold = _q4_count_threshold(request, query_spec)
        threshold_pushdown = _q4_threshold_pushdown_enabled(request, query_spec)
        lazy_threshold = _q4_lazy_count_threshold(request, query_spec)
        collect_t0 = perf_counter()
        frame = _collect_carrier(
            _count_step_lazy(q1_frame.lazy(), group_column=group_column, count_threshold=lazy_threshold)
        )
        collect_time = perf_counter() - collect_t0
        before_rows = frame.height
        frame, coalesce_time, finalize_metrics = _finalize_q4_count_frame(
            frame,
            group_column=group_column,
            count_threshold=count_threshold,
            threshold_pushdown=threshold_pushdown,
            prethresholded=lazy_threshold is not None,
        )
        return "q4", frame, {
            "time_s": perf_counter() - t0,
            "collect_time_s": collect_time,
            "coalesce_time_s": coalesce_time,
            "rows": frame.height,
            "partial": True,
            "carrier_replay": True,
            "coalesced": frame.height != before_rows,
            "observable_quotient": None,
            "reused_from": "q1",
            **finalize_metrics,
        }

    def _compute_query_carrier(query_name: str) -> tuple[str, pl.DataFrame, dict[str, Any]]:
        t0 = perf_counter()
        frame: pl.DataFrame | None = None
        lazy: pl.LazyFrame | None = None
        coalesced = False
        collect_time = 0.0
        coalesce_time = 0.0
        coalesce_strategy: str | None = None
        quotient_metrics: dict[str, Any] | None = None
        extra_metrics: dict[str, Any] = {}
        if query_name == "q1":
            column, threshold, op = _q1_request_options(request, query_spec)
            predicate = _mask(column, threshold, op)
            query_timeline, quotient_metrics = (
                _query_timeline(_predicate_key(column, threshold, op), [predicate])
                if full_observable_quotient
                else (timeline, None)
            )
            lazy = query_timeline.filter(predicate).select(pk_columns + ["From", "To"])
        elif query_name in {"q3_i", "q3_u", "q3_d", "q5"}:
            if query_name == "q5":
                left, right, _ = q5_request_options(request, query_spec)
            else:
                left, right = _boolean_request_options(request, query_spec, query_name)
            left_mask = _mask(left[0], left[1], left[2])
            right_mask = _mask(right[0], right[1], right[2])
            if query_name == "q3_i":
                predicate = left_mask & right_mask
            elif query_name == "q3_u":
                predicate = left_mask | right_mask
            else:
                predicate = left_mask & ~right_mask
            if query_name == "q3_u" and predicate_windows_observable_quotient:
                frame, quotient_metrics = _predicate_windows_frame(
                    timeline_frame,
                    pk_columns=pk_columns,
                    predicate=predicate,
                )
                coalesced = True
            else:
                query_timeline, quotient_metrics = (
                    _query_timeline(("boolean_pair", left, right), [left_mask, right_mask])
                    if full_observable_quotient
                    else (timeline, None)
                )
                lazy = query_timeline.filter(predicate).select(pk_columns + ["From", "To"])
        elif is_key_domain_gate_output_name(query_name):
            source_query = key_domain_gate_source_query(query_name)
            if source_query is None:
                raise ValueError(f"Unknown key-domain gate carrier '{query_name}'")
            gate = key_domain_gate_options(request, query_spec, source_query)
            if gate is None:
                raise ValueError(f"Query '{source_query}' has no key-domain gate options")
            predicate = _mask(gate[0], gate[1], gate[2])
            query_timeline, quotient_metrics = (
                _query_timeline(("key_domain_gate", source_query, gate), [predicate])
                if full_observable_quotient
                else (timeline, None)
            )
            lazy = query_timeline.filter(predicate).select(pk_columns + ["From", "To"])
        elif query_name == "q2":
            q2_options = _q2_request_options(request, dataset_spec, query_spec)
            q2_input = timeline
            if q2_options["where"] is not None:
                where = q2_options["where"]
                q2_input = q2_input.filter(_mask(where[0], where[1], where[2]))
            lazy = _q2_partials_lazy(
                q2_input,
                value_column=q2_options["value_column"],
                group_columns=q2_options["group_columns"],
            )
        elif query_name == "q4":
            group_column, value_column, value_threshold, value_op = _q4_options()
            predicate = _mask(value_column, value_threshold, value_op)
            if full_observable_quotient:
                if group_column in pk_columns:
                    observer_key = _predicate_key(value_column, value_threshold, value_op)
                    observer_exprs = [predicate]
                else:
                    observer_key = ("group_predicate", group_column, value_column, value_threshold, value_op)
                    observer_exprs = [pl.col(group_column), predicate]
                query_timeline, quotient_metrics = _query_timeline(observer_key, observer_exprs)
            else:
                query_timeline = timeline
            lazy = _count_step_lazy(
                query_timeline.filter(predicate),
                group_column=group_column,
                count_threshold=_q4_lazy_count_threshold(request, query_spec),
            )
        else:
            raise ValueError(f"Carrier replay does not support query '{query_name}'")

        if frame is None:
            if lazy is None:
                raise ValueError(f"Carrier replay did not build query '{query_name}'")
            collect_t0 = perf_counter()
            frame = _collect_carrier(lazy)
            collect_time = perf_counter() - collect_t0
        if (query_name in {"q1", "q3_i", "q3_u", "q3_d", "q5"} or is_key_domain_gate_output_name(query_name)) and not (
            query_name == "q3_u" and predicate_windows_observable_quotient
        ):
            before_rows = frame.height
            coalesce_t0 = perf_counter()
            pair_threshold = int(request_options.get("q3u_pairing_row_threshold", 5_000_000))
            q3u_presorted = request_options.get("q3u_presorted_coalesce")
            if query_name == "q3_u" and q3u_presorted is not False:
                raw_strategy = request_options.get("q3u_coalesce_strategy")
                if raw_strategy is None:
                    raw_strategy = "auto" if adaptive_observable_quotient else "pair"
                coalesce_strategy = str(raw_strategy)
                if coalesce_strategy == "pair" or (
                    coalesce_strategy == "auto" and frame.height >= pair_threshold
                ):
                    frame = _coalesce_presorted_interval_results_pairing(frame, pk_columns)
                    coalesce_strategy = "pair"
                else:
                    frame = _coalesce_presorted_interval_results_fast(frame, pk_columns)
                    coalesce_strategy = "group"
            else:
                if request_options.get("presorted_coalesce", False) is True:
                    coalesce_strategy = "presorted_group"
                    frame = _coalesce_presorted_interval_results_fast(frame, pk_columns)
                else:
                    coalesce_strategy = "group"
                    frame = coalesce_interval_results(frame, pk_columns)
            coalesce_time = perf_counter() - coalesce_t0
            coalesced = frame.height != before_rows
            if query_name == "q3_u" and adaptive_observable_quotient:
                quotient_metrics = {
                    "mode": "adaptive_q3u_coalesce",
                    "strategy": coalesce_strategy,
                    "rows_before": before_rows,
                    "rows_after": frame.height,
                    "reduction_ratio": (frame.height / before_rows) if before_rows else 1.0,
                    "time_s": coalesce_time,
                    "pairing_row_threshold": pair_threshold,
                }
        elif query_name == "q4":
            q4_options = request_options.get("q4") if isinstance(request_options.get("q4"), dict) else {}
            group_column = str(q4_options.get("group_column", query_spec.group_column))
            before_rows = frame.height
            frame, coalesce_time, finalize_metrics = _finalize_q4_count_frame(
                frame,
                group_column=group_column,
                count_threshold=_q4_count_threshold(request, query_spec),
                threshold_pushdown=_q4_threshold_pushdown_enabled(request, query_spec),
                prethresholded=_q4_lazy_count_threshold(request, query_spec) is not None,
            )
            coalesced = frame.height != before_rows
            extra_metrics.update(finalize_metrics)
        return query_name, frame, {
            "time_s": perf_counter() - t0,
            "collect_time_s": collect_time,
            "coalesce_time_s": coalesce_time,
            "rows": frame.height,
            "partial": query_name in {"q2", "q4"} or key_domain_gate_requested(request, query_name) or is_key_domain_gate_output_name(query_name),
            "carrier_replay": True,
            "coalesced": coalesced,
            "observable_quotient": quotient_metrics,
            "coalesce_strategy": coalesce_strategy,
            **extra_metrics,
        }

    query_names = list(request.queries)
    for requested_query in request.queries:
        if not key_domain_gate_requested(request, requested_query):
            continue
        gate_name = key_domain_gate_output_name(requested_query)
        if gate_name not in query_names:
            query_names.append(gate_name)
    parallel_query_carriers = request_options.get("parallel_query_carriers", False) is True
    if parallel_query_carriers and len(query_names) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(query_names))) as executor:
            computed = list(executor.map(_compute_query_carrier, query_names))
    else:
        q4_reuse_enabled = _q4_can_reuse_q1()
        execution_query_names = (
            ["q1", *[query_name for query_name in query_names if query_name != "q1"]]
            if q4_reuse_enabled
            else query_names
        )
        computed = []
        computed_by_name: dict[str, tuple[str, pl.DataFrame, dict[str, Any]]] = {}
        for query_name in execution_query_names:
            if query_name == "q4" and q4_reuse_enabled and "q1" in computed_by_name:
                item = _compute_q4_from_q1(computed_by_name["q1"][1])
            else:
                item = _compute_query_carrier(query_name)
            computed_by_name[item[0]] = item
            computed.append(item)

    for query_name, frame, metrics in computed:
        carriers[query_name] = frame
        query_metrics[query_name] = metrics
    shared_prefix_s = _shared_prefix_time_s(load_metrics, collect_time_s=timeline_collect_time)
    query_metrics = _add_shared_prefix_to_query_metrics(
        query_metrics,
        shared_prefix_s=shared_prefix_s,
    )

    return ReplayCarrierSet(
        dataset_id=dataset_spec.id,
        query_spec_id=query_spec.id,
        carriers=carriers,
        metrics={
            **load_metrics,
            "timeline": {
                "rows": timeline_frame.height,
                "memory_mb": timeline_frame.estimated_size("mb"),
                "collect_time_s": timeline_collect_time,
                "shared_prefix_time_s": shared_prefix_s,
            },
            "queries": query_metrics,
            "peak_interval_mb": 0.0,
            "peak_result_rows": max((frame.height for frame in carriers.values()), default=0),
            "end_to_end_s": perf_counter() - total_t0,
            "replay_mode": (
                "ap_seeded_observable_quotient_replay"
                if observable_quotient_enabled
                else "ap_seeded_carrier_replay"
            ),
            "parallel_query_carriers": parallel_query_carriers,
            "observable_quotient": {
                "enabled": observable_quotient_enabled,
                "policy": observable_quotient_policy if observable_quotient_enabled else None,
                "queries": {
                    query_name: metrics.get("observable_quotient")
                    for query_name, metrics in query_metrics.items()
                    if metrics.get("observable_quotient") is not None
                },
            },
        },
    )


def replay_request_to_carriers(request: OlapQueryRequest, *, partial_mode: bool = True) -> ReplayCarrierSet:
    # INTERVAL / INTERVAL_DURATION / INTERVAL_OPEN cold tiers don't go through CDC carrier-replay;
    # they fall through to compute_query_results which honors cold_tier_form
    # in _compute_interval_results (engine.py).
    cdc = (getattr(request, "cold_tier_form", "cdc") == "cdc")

    if cdc and partial_mode and _transition_replay_enabled(request):
        return _replay_request_to_carriers_transition(request)

    if cdc and partial_mode and _carrier_replay_enabled(request):
        return _replay_request_to_carriers_direct(request)

    dataset_spec, query_spec, intervals, build_stats, results, query_metrics = compute_query_results(
        request,
        partial_mode=partial_mode,
    )
    return ReplayCarrierSet(
        dataset_id=dataset_spec.id,
        query_spec_id=query_spec.id,
        carriers=results,
        metrics={
            "carry_in": build_stats.get("carry_in"),
            "in_range": build_stats.get("in_range"),
            "build_intervals": build_stats.get("build_intervals"),
            "queries": query_metrics,
            "peak_interval_mb": intervals.estimated_size("mb"),
            "replay_mode": "ap_seeded_interval_replay",
        },
    )
