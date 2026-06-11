"""Shared compute engine for single-Lambda and worker execution."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import polars as pl

from vivace_olap.core.config import (
    DatasetSpec,
    QuerySpec,
    resolve_dataset_spec_with_override,
    resolve_query_spec,
)
from vivace_olap.core.aligned import (
    count_better_than_intervals,
    filter_explicit_cohort_intervals,
    empty_top_k_timeline,
    empty_winner_timeline,
    merge_top_k_timelines,
    normalize_entity_keys,
    pairwise_compare_intervals,
    select_entity_intervals,
    top_k_timeline_intervals,
    winner_timeline_from_top_k,
    winner_timeline_intervals,
)
from vivace_olap.core.interval import (
    build_intervals_with_stats,
    read_duration_encoded_intervals,
    read_duration_encoded_scd2_intervals,
    read_interval_partitioned,
    read_materialized_intervals,
    read_open_intervals_with_ap_stitch,
    read_scd2_intervals,
)
from vivace_olap.core.q2_partials import interval_q2_bucketed_partials, interval_q2_partials
from vivace_olap.core.queries import (
    q1_predicate_windows,
    q2_bucketed_duration_weighted_aggregation,
    q2_duration_weighted_aggregation,
    q4_full_count_timeline,
    q3_i_intersection_windows,
    q3_u_union_windows,
    q3_d_difference_windows,
    q4_count_timeline,
)
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.lambda_exec.key_domain_gate import (
    finalize_key_domain_gate,
    key_domain_gate_carrier,
    key_domain_gate_options,
    key_domain_gate_output_name,
    key_domain_gate_required_columns,
    key_domain_gate_requested,
    q5_request_options,
    q5_required_columns,
)


ALIGNED_QUERY_NAMES = frozenset({"aq_compare", "aq_count", "aq_winner", "aq_topk"})


def _q1_request_options(request: ExecutionRequest, query_spec: QuerySpec) -> tuple[str, float, str]:
    options = request.query_options or {}
    q1_options = options.get("q1") if isinstance(options.get("q1"), dict) else None
    if q1_options is None:
        return (
            query_spec.selection_column,
            query_spec.selection_threshold,
            query_spec.selection_op,
        )
    return (
        str(q1_options.get("column", query_spec.selection_column)),
        float(q1_options.get("threshold", query_spec.selection_threshold)),
        str(q1_options.get("op", query_spec.selection_op)),
    )


def _q2_request_options(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    options = request.query_options or {}
    q2_options = options.get("q2") if isinstance(options.get("q2"), dict) else {}
    value_column = str(q2_options.get("value_column", query_spec.aggregation_value_column))

    requested_groups = q2_options.get("group_columns")
    if requested_groups:
        group_columns = [str(column) for column in requested_groups]
    else:
        group_columns = [query_spec.group_column]

    bucket_by = q2_options.get("bucket_by")
    timezone = q2_options.get("timezone")
    if timezone is not None:
        timezone = str(timezone)

    where_payload = q2_options.get("where")
    where_options: tuple[str, float, str] | None = None
    if isinstance(where_payload, dict):
        where_options = (
            str(where_payload["column"]),
            float(where_payload["threshold"]),
            str(where_payload.get("op", "lt")),
        )

    region_column = dataset_spec.region_column if dataset_spec.region_column in group_columns else None
    return {
        "value_column": value_column,
        "group_columns": group_columns,
        "bucket_by": str(bucket_by) if bucket_by is not None else None,
        "timezone": timezone,
        "where": where_options,
        "region_column": region_column,
    }


def _boolean_request_options(
    request: ExecutionRequest,
    query_spec: QuerySpec,
    query_name: str,
) -> tuple[tuple[str, float, str], tuple[str, float, str]]:
    options = request.query_options or {}
    query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
    left = query_options.get("left") if isinstance(query_options.get("left"), dict) else {}
    right = query_options.get("right") if isinstance(query_options.get("right"), dict) else {}
    return (
        (
            str(left.get("column", query_spec.selection_column)),
            float(left.get("threshold", query_spec.selection_threshold)),
            str(left.get("op", query_spec.selection_op)),
        ),
        (
            str(right.get("column", query_spec.secondary_condition_column)),
            float(right.get("threshold", query_spec.secondary_condition_threshold)),
            str(right.get("op", query_spec.secondary_condition_op)),
        ),
    )


def _aligned_compare_request_options(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
) -> dict[str, Any]:
    options = request.query_options or {}
    query_options = options.get("aq_compare") if isinstance(options.get("aq_compare"), dict) else {}
    left_key = query_options.get("left_key") if isinstance(query_options.get("left_key"), dict) else None
    right_key = query_options.get("right_key") if isinstance(query_options.get("right_key"), dict) else None
    if left_key is None or right_key is None:
        raise ValueError("aq_compare requires explicit left_key and right_key query options")
    cohort = normalize_entity_keys([left_key, right_key], dataset_spec.pk_columns)
    return {
        "left_key": cohort[0],
        "right_key": cohort[1],
        "cohort": cohort,
        "value_column": str(query_options["value_column"]),
        "comparator": str(query_options.get("comparator", "lt")),
    }


def _aligned_count_request_options(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
) -> dict[str, Any]:
    options = request.query_options or {}
    query_options = options.get("aq_count") if isinstance(options.get("aq_count"), dict) else {}
    reference_key = query_options.get("reference_key") if isinstance(query_options.get("reference_key"), dict) else None
    raw_candidates = query_options.get("candidate_keys")
    if reference_key is None or not isinstance(raw_candidates, list):
        raise ValueError("aq_count requires explicit reference_key and candidate_keys query options")
    normalized_reference = normalize_entity_keys([reference_key], dataset_spec.pk_columns)[0]
    reference_tuple = tuple(normalized_reference[column] for column in dataset_spec.pk_columns)
    normalized_candidates = [
        candidate
        for candidate in normalize_entity_keys(raw_candidates, dataset_spec.pk_columns)
        if tuple(candidate[column] for column in dataset_spec.pk_columns) != reference_tuple
    ]
    normalized_candidates = _apply_cohort_shard(request, normalized_candidates)
    cohort = normalize_entity_keys([normalized_reference, *normalized_candidates], dataset_spec.pk_columns)
    return {
        "reference_key": normalized_reference,
        "candidate_keys": normalized_candidates,
        "cohort": cohort,
        "value_column": str(query_options["value_column"]),
        "comparator": str(query_options.get("comparator", "lt")),
    }


def _aligned_winner_request_options(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
) -> dict[str, Any]:
    options = request.query_options or {}
    query_options = options.get("aq_winner") if isinstance(options.get("aq_winner"), dict) else {}
    raw_candidates = query_options.get("candidate_keys")
    if not isinstance(raw_candidates, list):
        raise ValueError("aq_winner requires explicit candidate_keys query options")
    normalized_candidates = _apply_cohort_shard(
        request,
        normalize_entity_keys(raw_candidates, dataset_spec.pk_columns),
    )
    return {
        "candidate_keys": normalized_candidates,
        "cohort": normalized_candidates,
        "value_column": str(query_options["value_column"]),
        "comparator": str(query_options.get("comparator", "lt")),
    }


def _aligned_top_k_request_options(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
) -> dict[str, Any]:
    options = request.query_options or {}
    query_options = options.get("aq_topk") if isinstance(options.get("aq_topk"), dict) else {}
    raw_candidates = query_options.get("candidate_keys")
    if not isinstance(raw_candidates, list):
        raise ValueError("aq_topk requires explicit candidate_keys query options")
    normalized_candidates = _apply_cohort_shard(
        request,
        normalize_entity_keys(raw_candidates, dataset_spec.pk_columns),
    )
    return {
        "candidate_keys": normalized_candidates,
        "cohort": normalized_candidates,
        "value_column": str(query_options["value_column"]),
        "comparator": str(query_options.get("comparator", "lt")),
        "k": int(query_options.get("k", 1)),
    }


def _apply_cohort_shard(
    request: ExecutionRequest,
    candidates: list[dict[str, object]],
) -> list[dict[str, object]]:
    if request.task is None:
        return candidates
    boundary = request.task.boundary
    if boundary.cohort_shard is None or boundary.cohort_shard_count is None:
        return candidates
    shard_count = max(1, int(boundary.cohort_shard_count))
    shard = int(boundary.cohort_shard)
    if shard_count <= 1:
        return candidates
    return [candidate for idx, candidate in enumerate(candidates) if idx % shard_count == shard]


def _aligned_reader_entity_keys(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
    *,
    aligned_compare_options: dict[str, Any] | None,
    aligned_count_options: dict[str, Any] | None,
    aligned_winner_options: dict[str, Any] | None,
    aligned_top_k_options: dict[str, Any] | None,
) -> list[dict[str, Any]] | None:
    """Return a reader-level cohort filter when the worker runs only aligned queries."""
    if not request.queries or any(query_name not in ALIGNED_QUERY_NAMES for query_name in request.queries):
        return None

    keys: list[dict[str, Any]] = []
    for options in (
        aligned_compare_options,
        aligned_count_options,
        aligned_winner_options,
        aligned_top_k_options,
    ):
        if options is None:
            continue
        keys.extend(options["cohort"])

    if not keys:
        return []

    normalized = normalize_entity_keys(keys, dataset_spec.pk_columns)
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for key in normalized:
        key_tuple = tuple(key[column] for column in dataset_spec.pk_columns)
        if key_tuple in seen:
            continue
        deduped.append(key)
        seen.add(key_tuple)
    return deduped


def get_required_interval_columns(
    request: ExecutionRequest,
    query_spec: QuerySpec,
    queries: tuple[str, ...],
) -> list[str]:
    columns: set[str] = set()
    if "q1" in queries:
        q1_column, _, _ = _q1_request_options(request, query_spec)
        columns.add(q1_column)
    for query_name in ("q3_i", "q3_u", "q3_d"):
        if query_name not in queries:
            continue
        left, right = _boolean_request_options(request, query_spec, query_name)
        columns.add(left[0])
        columns.add(right[0])
    if "q5" in queries:
        columns.update(q5_required_columns(request, query_spec))
    for query_name in queries:
        columns.update(key_domain_gate_required_columns(request, query_spec, query_name))
    if "q2" in queries or "q4" in queries:
        columns.add(query_spec.aggregation_value_column)
    if "q2" in queries or "q4" in queries:
        columns.add(query_spec.group_column)
    if "aq_compare" in queries:
        aligned = _aligned_compare_request_options(request, resolve_dataset_spec_with_override(request.dataset, dedup_data_path=request.cold_root_override))
        columns.add(aligned["value_column"])
    if "aq_count" in queries:
        aligned = _aligned_count_request_options(request, resolve_dataset_spec_with_override(request.dataset, dedup_data_path=request.cold_root_override))
        columns.add(aligned["value_column"])
    if "aq_winner" in queries:
        aligned = _aligned_winner_request_options(request, resolve_dataset_spec_with_override(request.dataset, dedup_data_path=request.cold_root_override))
        columns.add(aligned["value_column"])
    if "aq_topk" in queries:
        aligned = _aligned_top_k_request_options(request, resolve_dataset_spec_with_override(request.dataset, dedup_data_path=request.cold_root_override))
        columns.add(aligned["value_column"])
    return sorted(columns)


def _select_interval_window(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    existing = [column for column in columns if column in df.columns]
    return df.select(existing)


def _compute_interval_results(
    request: ExecutionRequest,
    *,
    partial_mode: bool,
) -> tuple[DatasetSpec, QuerySpec, pl.DataFrame, dict[str, Any], dict[str, pl.DataFrame], dict[str, Any]]:
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    pk_columns = list(dataset_spec.pk_columns)
    required_columns = set(get_required_interval_columns(request, query_spec, request.queries))
    aligned_compare_options = _aligned_compare_request_options(request, dataset_spec) if "aq_compare" in request.queries else None
    aligned_count_options = _aligned_count_request_options(request, dataset_spec) if "aq_count" in request.queries else None
    aligned_winner_options = _aligned_winner_request_options(request, dataset_spec) if "aq_winner" in request.queries else None
    aligned_top_k_options = _aligned_top_k_request_options(request, dataset_spec) if "aq_topk" in request.queries else None

    for query_name, operation in (
        ("q3_i", "q3_i same-base intersection"),
        ("q3_u", "q3_u same-base union"),
        ("q3_d", "q3_d same-base difference"),
    ):
        if query_name not in request.queries:
            continue
        left, right = _boolean_request_options(request, query_spec, query_name)
        dataset_spec.require_interval_stable_columns(
            [left[0], right[0]],
            operation=operation,
        )
    if "q5" in request.queries:
        dataset_spec.require_interval_stable_columns(
            q5_required_columns(request, query_spec),
            operation="q5 key-domain restricted same-base difference",
        )
    for query_name in request.queries:
        if not key_domain_gate_requested(request, query_name):
            continue
        dataset_spec.require_interval_stable_columns(
            key_domain_gate_required_columns(request, query_spec, query_name),
            operation=f"{query_name} key-domain finalizer",
        )

    q1_column, _, _ = _q1_request_options(request, query_spec)
    required_columns.add(q1_column)
    q2_options = _q2_request_options(request, dataset_spec, query_spec)
    required_columns.add(str(q2_options["value_column"]))
    for column in q2_options["group_columns"]:
        required_columns.add(column)
    if q2_options["where"] is not None:
        required_columns.add(q2_options["where"][0])

    form = request.cold_tier_form
    pk_shard_arg = (
        request.task.boundary.pk_shard
        if request.task is not None and request.task.boundary.pk_shard is not None
        else None
    )
    pk_shard_count_arg = (
        request.task.boundary.pk_shard_count
        if request.task is not None and request.task.boundary.pk_shard_count is not None
        else None
    )
    has_aligned_query = any(query_name in ALIGNED_QUERY_NAMES for query_name in request.queries)
    if has_aligned_query and pk_shard_count_arg not in (None, 1):
        raise ValueError("aligned queries require cohort_shard, not hash pk_shard, for exact local input")
    aligned_entity_keys = _aligned_reader_entity_keys(
        request,
        dataset_spec,
        aligned_compare_options=aligned_compare_options,
        aligned_count_options=aligned_count_options,
        aligned_winner_options=aligned_winner_options,
        aligned_top_k_options=aligned_top_k_options,
    )
    if form == "interval":
        intervals, build_stats = read_materialized_intervals(
            dataset=dataset_spec,
            start=request.execution_start,
            end=request.execution_end,
            instance_types=request.normalized_instance_types,
            regions=request.normalized_regions,
            required_columns=sorted(required_columns),
            pk_shard=pk_shard_arg,
            pk_shard_count=pk_shard_count_arg,
            entity_keys=aligned_entity_keys,
        )
    elif form == "scd2":
        intervals, build_stats = read_scd2_intervals(
            dataset=dataset_spec,
            start=request.execution_start,
            end=request.execution_end,
            instance_types=request.normalized_instance_types,
            regions=request.normalized_regions,
            required_columns=sorted(required_columns),
            pk_shard=pk_shard_arg,
            pk_shard_count=pk_shard_count_arg,
            entity_keys=aligned_entity_keys,
        )
    elif form == "scd2_duration":
        intervals, build_stats = read_duration_encoded_scd2_intervals(
            dataset=dataset_spec,
            start=request.execution_start,
            end=request.execution_end,
            instance_types=request.normalized_instance_types,
            regions=request.normalized_regions,
            required_columns=sorted(required_columns),
            pk_shard=pk_shard_arg,
            pk_shard_count=pk_shard_count_arg,
            entity_keys=aligned_entity_keys,
        )
    elif form == "interval_duration":
        intervals, build_stats = read_duration_encoded_intervals(
            dataset=dataset_spec,
            start=request.execution_start,
            end=request.execution_end,
            instance_types=request.normalized_instance_types,
            regions=request.normalized_regions,
            required_columns=sorted(required_columns),
            pk_shard=pk_shard_arg,
            pk_shard_count=pk_shard_count_arg,
            entity_keys=aligned_entity_keys,
        )
    elif form == "interval_open":
        intervals, build_stats = read_open_intervals_with_ap_stitch(
            dataset=dataset_spec,
            start=request.execution_start,
            end=request.execution_end,
            instance_types=request.normalized_instance_types,
            regions=request.normalized_regions,
            required_columns=sorted(required_columns),
            pk_shard=pk_shard_arg,
            pk_shard_count=pk_shard_count_arg,
            entity_keys=aligned_entity_keys,
        )
    elif form == "interval_partitioned":
        intervals, build_stats = read_interval_partitioned(
            dataset=dataset_spec,
            start=request.execution_start,
            end=request.execution_end,
            instance_types=request.normalized_instance_types,
            regions=request.normalized_regions,
            required_columns=sorted(required_columns),
            pk_shard=pk_shard_arg,
            pk_shard_count=pk_shard_count_arg,
            entity_keys=aligned_entity_keys,
        )
    else:  # form == "cdc"
        intervals, build_stats = build_intervals_with_stats(
            dataset=dataset_spec,
            start=request.execution_start,
            end=request.execution_end,
            instance_types=request.normalized_instance_types,
            regions=request.normalized_regions,
            required_columns=sorted(required_columns),
            use_anchor_points=request.use_anchor_points,
            pk_shard=pk_shard_arg,
            pk_shard_count=pk_shard_count_arg,
            entity_keys=aligned_entity_keys,
        )
    build_stats["cold_tier_form"] = form

    results: dict[str, pl.DataFrame] = {}
    query_metrics: dict[str, Any] = {}

    for query_name in request.queries:
        t0 = perf_counter()
        if query_name == "q1":
            column, threshold, op = _q1_request_options(request, query_spec)
            frame = q1_predicate_windows(
                intervals,
                column,
                threshold,
                op,
            )
            result = _select_interval_window(frame, pk_columns + ["From", "To"])
        elif query_name == "q2":
            q2_input = intervals
            where_options = q2_options["where"]
            if where_options is not None:
                q2_input = q1_predicate_windows(
                    q2_input,
                    column=where_options[0],
                    threshold=where_options[1],
                    op=where_options[2],
                )

            if q2_options["bucket_by"] is not None:
                if q2_options["bucket_by"] != "hour_of_week":
                    raise NotImplementedError("Lambda q2 public path currently supports only bucket_by='hour_of_week'")
                if partial_mode:
                    result = interval_q2_bucketed_partials(
                        q2_input,
                        value_column=q2_options["value_column"],
                        group_columns=q2_options["group_columns"],
                        region_column=q2_options["region_column"],
                        provider=dataset_spec.id,
                        timezone=q2_options["timezone"],
                    )
                else:
                    result = q2_bucketed_duration_weighted_aggregation(
                        q2_input,
                        value_column=q2_options["value_column"],
                        group_columns=q2_options["group_columns"],
                        region_column=q2_options["region_column"],
                        provider=dataset_spec.id,
                        timezone=q2_options["timezone"],
                    )
            else:
                if partial_mode:
                    result = interval_q2_partials(
                        q2_input,
                        q2_options["value_column"],
                        q2_options["group_columns"],
                    )
                else:
                    result = q2_duration_weighted_aggregation(
                        q2_input,
                        q2_options["value_column"],
                        q2_options["group_columns"],
                    )
        elif query_name == "q3_i":
            left_options, right_options = _boolean_request_options(request, query_spec, "q3_i")
            frame = q3_i_intersection_windows(
                intervals,
                pk_columns,
                left_options[0],
                left_options[1],
                left_options[2],
                right_options[0],
                right_options[1],
                right_options[2],
            )
            result = _select_interval_window(frame, pk_columns + ["From", "To"])
        elif query_name == "q3_u":
            left_options, right_options = _boolean_request_options(request, query_spec, "q3_u")
            frame = q3_u_union_windows(
                intervals,
                pk_columns,
                left_options[0],
                left_options[1],
                left_options[2],
                right_options[0],
                right_options[1],
                right_options[2],
            )
            result = _select_interval_window(frame, pk_columns + ["From", "To"])
        elif query_name == "q3_d":
            left_options, right_options = _boolean_request_options(request, query_spec, "q3_d")
            frame = q3_d_difference_windows(
                intervals,
                pk_columns,
                left_options[0],
                left_options[1],
                left_options[2],
                right_options[0],
                right_options[1],
                right_options[2],
            )
            result = _select_interval_window(frame, pk_columns + ["From", "To"])
        elif query_name == "q5":
            left_options, right_options, _ = q5_request_options(request, query_spec)
            frame = q3_d_difference_windows(
                intervals,
                pk_columns,
                left_options[0],
                left_options[1],
                left_options[2],
                right_options[0],
                right_options[1],
                right_options[2],
            )
            result = _select_interval_window(frame, pk_columns + ["From", "To"])
        elif query_name == "q4":
            q4_options = {}
            if isinstance(request.query_options, dict):
                q4_options = request.query_options.get("q4") if isinstance(request.query_options.get("q4"), dict) else {}

            group_column = str(q4_options.get("group_column", query_spec.group_column))
            group_literal_value = q4_options.get("group_literal_value")
            value_column = str(q4_options.get("value_column", query_spec.aggregation_value_column))
            value_threshold = float(q4_options.get("value_threshold", query_spec.aggregation_value_threshold))
            value_op = str(q4_options.get("value_op", query_spec.aggregation_value_op))
            count_threshold = q4_options.get("count_threshold", query_spec.count_threshold)
            q4_input = (
                intervals.with_columns(pl.lit(group_literal_value).alias(group_column))
                if group_literal_value is not None
                else intervals
            )

            if count_threshold is None or partial_mode:
                result = q4_full_count_timeline(
                    q4_input,
                    pk_columns,
                    group_column,
                    value_column,
                    value_threshold,
                    value_op,
                )
            else:
                result = q4_count_timeline(
                    q4_input,
                    pk_columns,
                    group_column,
                    value_column,
                    value_threshold,
                    value_op,
                    int(count_threshold),
                )
        elif query_name == "aq_compare":
            assert aligned_compare_options is not None
            cohort_intervals = filter_explicit_cohort_intervals(
                intervals,
                pk_columns=pk_columns,
                entity_keys=aligned_compare_options["cohort"],
            )
            left_intervals = select_entity_intervals(
                cohort_intervals,
                pk_columns=pk_columns,
                entity_key=aligned_compare_options["left_key"],
            )
            right_intervals = select_entity_intervals(
                cohort_intervals,
                pk_columns=pk_columns,
                entity_key=aligned_compare_options["right_key"],
            )
            result = pairwise_compare_intervals(
                left_intervals,
                right_intervals,
                value_column=aligned_compare_options["value_column"],
                comparator=aligned_compare_options["comparator"],
            )
        elif query_name == "aq_count":
            assert aligned_count_options is not None
            cohort_intervals = filter_explicit_cohort_intervals(
                intervals,
                pk_columns=pk_columns,
                entity_keys=aligned_count_options["cohort"],
            )
            reference_intervals = select_entity_intervals(
                cohort_intervals,
                pk_columns=pk_columns,
                entity_key=aligned_count_options["reference_key"],
            )
            candidate_intervals = [
                select_entity_intervals(
                    cohort_intervals,
                    pk_columns=pk_columns,
                    entity_key=candidate_key,
                )
                for candidate_key in aligned_count_options["candidate_keys"]
            ]
            result = count_better_than_intervals(
                reference_intervals,
                candidate_intervals,
                value_column=aligned_count_options["value_column"],
                comparator=aligned_count_options["comparator"],
            )
        elif query_name == "aq_winner":
            assert aligned_winner_options is not None
            if not aligned_winner_options["candidate_keys"]:
                result = empty_winner_timeline(pk_columns)
                elapsed = perf_counter() - t0
                results[query_name] = result
                query_metrics[query_name] = {
                    "time_s": elapsed,
                    "rows": result.height,
                    "partial": False,
                }
                continue
            cohort_intervals = filter_explicit_cohort_intervals(
                intervals,
                pk_columns=pk_columns,
                entity_keys=aligned_winner_options["cohort"],
            )
            candidate_intervals = [
                select_entity_intervals(
                    cohort_intervals,
                    pk_columns=pk_columns,
                    entity_key=candidate_key,
                )
                for candidate_key in aligned_winner_options["candidate_keys"]
            ]
            result = winner_timeline_intervals(
                candidate_intervals,
                pk_columns=pk_columns,
                candidate_keys=aligned_winner_options["candidate_keys"],
                value_column=aligned_winner_options["value_column"],
                comparator=aligned_winner_options["comparator"],
            )
        elif query_name == "aq_topk":
            assert aligned_top_k_options is not None
            if not aligned_top_k_options["candidate_keys"]:
                result = empty_top_k_timeline(pk_columns)
                elapsed = perf_counter() - t0
                results[query_name] = result
                query_metrics[query_name] = {
                    "time_s": elapsed,
                    "rows": result.height,
                    "partial": False,
                }
                continue
            cohort_intervals = filter_explicit_cohort_intervals(
                intervals,
                pk_columns=pk_columns,
                entity_keys=aligned_top_k_options["cohort"],
            )
            candidate_intervals = [
                select_entity_intervals(
                    cohort_intervals,
                    pk_columns=pk_columns,
                    entity_key=candidate_key,
                )
                for candidate_key in aligned_top_k_options["candidate_keys"]
            ]
            result = top_k_timeline_intervals(
                candidate_intervals,
                pk_columns=pk_columns,
                candidate_keys=aligned_top_k_options["candidate_keys"],
                value_column=aligned_top_k_options["value_column"],
                comparator=aligned_top_k_options["comparator"],
                k=aligned_top_k_options["k"],
            )
        else:
            raise ValueError(f"Unsupported query '{query_name}'")

        gate_options = key_domain_gate_options(request, query_spec, query_name)
        if gate_options is not None:
            gate_result = _select_interval_window(
                key_domain_gate_carrier(
                    intervals,
                    pk_columns=pk_columns,
                    gate=gate_options,
                ),
                pk_columns + ["From", "To"],
            )
            if partial_mode:
                gate_name = key_domain_gate_output_name(query_name)
                results[gate_name] = gate_result
                query_metrics[gate_name] = {
                    "time_s": 0.0,
                    "rows": gate_result.height,
                    "partial": True,
                    "auxiliary_for": query_name,
                }
            else:
                result = finalize_key_domain_gate(
                    result,
                    gate_result,
                    pk_columns=pk_columns,
                )

        elapsed = perf_counter() - t0
        results[query_name] = result
        query_metrics[query_name] = {
            "time_s": elapsed,
            "rows": result.height,
            "partial": partial_mode and (query_name == "q2" or gate_options is not None),
        }

    return dataset_spec, query_spec, intervals, build_stats, results, query_metrics


def _compute_manual_sql_results(
    request: ExecutionRequest,
) -> tuple[DatasetSpec, QuerySpec, pl.DataFrame, dict[str, Any], dict[str, pl.DataFrame], dict[str, Any]]:
    from vivace_olap.baselines.manual_sql_baseline import (
        SUPPORTED_QUERIES as MANUAL_SQL_SUPPORTED_QUERIES,
        build_manual_sql_context,
        execute_manual_sql_query,
        manual_sql_source_files,
    )

    if request.mode != "single":
        raise ValueError("execution_backend='manual_sql' currently supports only mode='single'")
    unsupported = sorted(set(request.queries) - set(MANUAL_SQL_SUPPORTED_QUERIES))
    if unsupported:
        names = ", ".join(unsupported)
        raise ValueError(f"execution_backend='manual_sql' does not support queries: {names}")

    context = build_manual_sql_context(
        request.dataset if request.cold_root_override is None else resolve_dataset_spec_with_override(
            request.dataset,
            dedup_data_path=request.cold_root_override,
        ),
        start=request.execution_start,
        end=request.execution_end,
        query_spec=request.query_spec,
        instance_types=request.normalized_instance_types,
        regions=request.normalized_regions,
    )
    dataset_spec = context.dataset_spec
    query_spec = context.query_spec
    source_files = manual_sql_source_files(context)

    results: dict[str, pl.DataFrame] = {}
    query_metrics: dict[str, Any] = {}
    for query_name in request.queries:
        t0 = perf_counter()
        result = execute_manual_sql_query(context, query_name)
        elapsed = perf_counter() - t0
        results[query_name] = result
        query_metrics[query_name] = {
            "time_s": elapsed,
            "rows": result.height,
            "partial": False,
            "backend": "manual_sql",
        }

    build_stats = {
        "carry_in": {
            "backend": "manual_sql",
            "anchor_file": context.anchor_file,
            "carry_in_cp_file": context.carry_in_cp_file,
            "files": source_files["carry_in_files"],
        },
        "in_range": {
            "backend": "manual_sql",
            "files": source_files["in_range_files"],
        },
        "build_intervals": {
            "backend": "manual_sql",
            "files": source_files["all_files"],
            "schema_files": source_files["schema_files"],
        },
    }
    return dataset_spec, query_spec, pl.DataFrame(), build_stats, results, query_metrics


def _compute_dense_snapshot_results(
    request: ExecutionRequest,
    *,
    partial_mode: bool,
) -> tuple[DatasetSpec, QuerySpec, pl.DataFrame, dict[str, Any], dict[str, pl.DataFrame], dict[str, Any]]:
    """Dense materialization path: build intervals, explode to snapshots, run queries.

    This backend exists to measure the feasibility boundary of dense
    materialization under Lambda-class memory budgets (L2 experiment).
    The key output is the reconstruction/query time split and peak memory.
    """
    from datetime import datetime, timezone
    from vivace_olap.baselines.benchmark import (
        _build_mask,
        _snapshot_filter,
        _snapshot_q2,
        _snapshot_q4,
        _snapshot_q4_to_intervals,
        _snapshot_reconstruct,
        _snapshot_rows_to_intervals,
    )

    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    pk_columns = list(dataset_spec.pk_columns)

    # Phase 1: Build intervals (same as interval path)
    t0 = perf_counter()
    intervals, build_stats = build_intervals_with_stats(
        dataset=dataset_spec,
        start=request.execution_start,
        end=request.execution_end,
        instance_types=request.normalized_instance_types,
        regions=request.normalized_regions,
        use_anchor_points=request.use_anchor_points,
    )
    interval_build_time = perf_counter() - t0
    interval_mb = intervals.estimated_size("mb")

    # Phase 2: Dense reconstruction (the expensive step)
    start_dt = datetime.fromisoformat(request.execution_start)
    end_dt = datetime.fromisoformat(request.execution_end)
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=timezone.utc)
    if end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=timezone.utc)

    t0 = perf_counter()
    snapshots = _snapshot_reconstruct(
        intervals,
        pk_columns,
        start_dt,
        end_dt,
        slot_minutes=10,
        mode="observed_events",
    )
    reconstruction_time = perf_counter() - t0
    snapshot_mb = snapshots.estimated_size("mb")

    build_stats["dense_reconstruction"] = {
        "interval_build_time_s": interval_build_time,
        "reconstruction_time_s": reconstruction_time,
        "interval_rows": intervals.height,
        "interval_mb": interval_mb,
        "snapshot_rows": snapshots.height,
        "snapshot_mb": snapshot_mb,
        "expansion_ratio": (snapshots.height / intervals.height) if intervals.height > 0 else None,
    }

    # Phase 3: Execute queries on dense snapshots
    results: dict[str, pl.DataFrame] = {}
    query_metrics: dict[str, Any] = {}

    selection_col = query_spec.selection_column
    selection_thr = query_spec.selection_threshold
    selection_op = query_spec.selection_op
    cond_b_col = query_spec.secondary_condition_column
    cond_b_thr = query_spec.secondary_condition_threshold
    cond_b_op = query_spec.secondary_condition_op
    group_col = query_spec.group_column
    agg_value_col = query_spec.aggregation_value_column
    agg_value_thr = query_spec.aggregation_value_threshold
    count_thr = query_spec.count_threshold

    for query_name in request.queries:
        t0 = perf_counter()

        if query_name == "q1":
            result = _snapshot_rows_to_intervals(
                _snapshot_filter(snapshots, selection_col, selection_thr, selection_op),
                pk_columns,
            )
        elif query_name == "q2":
            result = _snapshot_q2(snapshots, agg_value_col, [group_col])
        elif query_name == "q3_i":
            result = _snapshot_rows_to_intervals(
                snapshots.filter(
                    _build_mask(selection_col, selection_thr, selection_op)
                    & _build_mask(cond_b_col, cond_b_thr, cond_b_op)
                ),
                pk_columns,
            )
        elif query_name == "q3_u":
            result = _snapshot_rows_to_intervals(
                snapshots.filter(
                    _build_mask(selection_col, selection_thr, selection_op)
                    | _build_mask(cond_b_col, cond_b_thr, cond_b_op)
                ),
                pk_columns,
            )
        elif query_name == "q3_d":
            result = _snapshot_rows_to_intervals(
                snapshots.filter(
                    _build_mask(selection_col, selection_thr, selection_op)
                    & ~_build_mask(cond_b_col, cond_b_thr, cond_b_op)
                ),
                pk_columns,
            )
        elif query_name == "q4":
            q6_counts = _snapshot_q4(
                snapshots, group_col, agg_value_col, agg_value_thr, count_thr,
            )
            result = _snapshot_q4_to_intervals(q6_counts, group_col)
        else:
            raise ValueError(f"Unsupported query '{query_name}'")

        elapsed = perf_counter() - t0
        results[query_name] = result
        query_metrics[query_name] = {
            "time_s": elapsed,
            "rows": result.height,
            "partial": False,
            "backend": "dense_snapshot",
        }

    return dataset_spec, query_spec, snapshots, build_stats, results, query_metrics


def compute_query_results(
    request: ExecutionRequest,
    *,
    partial_mode: bool,
) -> tuple[DatasetSpec, QuerySpec, pl.DataFrame, dict[str, Any], dict[str, pl.DataFrame], dict[str, Any]]:
    if request.execution_backend == "interval":
        return _compute_interval_results(request, partial_mode=partial_mode)
    if request.execution_backend == "manual_sql":
        return _compute_manual_sql_results(request)
    if request.execution_backend == "dense_snapshot":
        return _compute_dense_snapshot_results(request, partial_mode=partial_mode)
    raise ValueError(f"Unsupported execution_backend '{request.execution_backend}'")
