"""Merge-contract registry for serverless-local experiments."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import Any, Callable

import polars as pl

from vivace_olap.core.aligned import coalesce_aligned_timeline, empty_top_k_timeline, empty_winner_timeline
from vivace_olap.core.comparison import (
    canonicalize_q4_threshold_intervals,
    coalesce_interval_results,
    compare_q2_aggregates,
    compare_q4_threshold_results,
    dataframes_equal_exact,
    difference_diagnostics,
)
from vivace_olap.core.config import DatasetSpec, QuerySpec
from vivace_olap.core.q2_partials import finalize_interval_q2_partials
from vivace_olap.lambda_exec.io import load_transport_dataframe
from vivace_olap.lambda_exec.protocol import ExecutionResponse


MergeFn = Callable[[list[pl.DataFrame], DatasetSpec, QuerySpec], pl.DataFrame]
CompareFn = Callable[[pl.DataFrame, pl.DataFrame, DatasetSpec, QuerySpec], dict[str, Any]]
ColumnsResolver = Callable[[DatasetSpec, QuerySpec], tuple[str, ...]]


def _concat_frames(frames: list[pl.DataFrame]) -> pl.DataFrame:
    if not frames:
        return pl.DataFrame()
    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames, how="vertical")


def _interval_output_columns(dataset_spec: DatasetSpec, query_spec: QuerySpec) -> tuple[str, ...]:
    del query_spec
    return tuple(dataset_spec.pk_columns) + ("From", "To")


def _q2_output_columns(dataset_spec: DatasetSpec, query_spec: QuerySpec) -> tuple[str, ...]:
    del dataset_spec
    value_column = query_spec.aggregation_value_column
    return (
        query_spec.group_column,
        "_weighted_sum",
        "total_duration_s",
        "slot_count",
        f"min_{value_column}",
        f"max_{value_column}",
    )


def _q4_output_columns(dataset_spec: DatasetSpec, query_spec: QuerySpec) -> tuple[str, ...]:
    del dataset_spec
    return (query_spec.group_column, "From", "To", "count")


def _aq_compare_output_columns(dataset_spec: DatasetSpec, query_spec: QuerySpec) -> tuple[str, ...]:
    del dataset_spec, query_spec
    return ("From", "To")


def _aq_count_output_columns(dataset_spec: DatasetSpec, query_spec: QuerySpec) -> tuple[str, ...]:
    del dataset_spec, query_spec
    return ("From", "To", "count")


def _aq_winner_output_columns(dataset_spec: DatasetSpec, query_spec: QuerySpec) -> tuple[str, ...]:
    del query_spec
    return ("From", "To") + tuple(dataset_spec.pk_columns) + ("winner_value",)


def _aq_topk_output_columns(dataset_spec: DatasetSpec, query_spec: QuerySpec) -> tuple[str, ...]:
    del query_spec
    return ("From", "To", "rank") + tuple(dataset_spec.pk_columns) + ("selected_value",)


def _merge_interval_family(
    frames: list[pl.DataFrame],
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> pl.DataFrame:
    del query_spec
    return coalesce_interval_results(_concat_frames(frames), list(dataset_spec.pk_columns))


def _compare_interval_family(
    actual: pl.DataFrame,
    reference: pl.DataFrame,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    del query_spec
    pk_columns = list(dataset_spec.pk_columns)
    columns = pk_columns + ["From", "To"]
    left = coalesce_interval_results(actual, pk_columns)
    right = coalesce_interval_results(reference, pk_columns)
    equivalent = dataframes_equal_exact(left, right, columns)
    comparison: dict[str, Any] = {"equivalent": equivalent}
    if not equivalent:
        comparison["diagnostics"] = difference_diagnostics(
            left,
            right,
            columns,
            key_columns=pk_columns,
        )
    return comparison


def _merge_q2_family(
    frames: list[pl.DataFrame],
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> pl.DataFrame:
    del dataset_spec
    return finalize_interval_q2_partials(
        _concat_frames(frames),
        query_spec.aggregation_value_column,
        [query_spec.group_column],
    )


def _compare_q2_family(
    actual: pl.DataFrame,
    reference: pl.DataFrame,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    del dataset_spec
    return compare_q2_aggregates(
        actual,
        reference,
        group_columns=[query_spec.group_column],
        value_column=query_spec.aggregation_value_column,
    )


def _merge_q4_family(
    frames: list[pl.DataFrame],
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> pl.DataFrame:
    del dataset_spec
    return canonicalize_q4_threshold_intervals(_concat_frames(frames), query_spec.group_column)


def _compare_q4_family(
    actual: pl.DataFrame,
    reference: pl.DataFrame,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    del dataset_spec
    comparison = compare_q4_threshold_results(
        actual,
        reference,
        group_column=query_spec.group_column,
    )
    return {
        "equivalent": comparison["equivalent"],
        "left_rows": comparison["left"].height,
        "right_rows": comparison["right"].height,
        "diagnostics": comparison["diagnostics"],
    }


def _merge_aq_compare_family(
    frames: list[pl.DataFrame],
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> pl.DataFrame:
    del dataset_spec, query_spec
    return coalesce_aligned_timeline(_concat_frames(frames), value_columns=[])


def _compare_aq_compare_family(
    actual: pl.DataFrame,
    reference: pl.DataFrame,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    del dataset_spec, query_spec
    columns = ["From", "To"]
    left = coalesce_aligned_timeline(actual, value_columns=[])
    right = coalesce_aligned_timeline(reference, value_columns=[])
    equivalent = dataframes_equal_exact(left, right, columns)
    comparison: dict[str, Any] = {"equivalent": equivalent}
    if not equivalent:
        comparison["diagnostics"] = difference_diagnostics(left, right, columns)
    return comparison


def _merge_aq_count_family(
    frames: list[pl.DataFrame],
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> pl.DataFrame:
    del dataset_spec, query_spec
    return coalesce_aligned_timeline(_concat_frames(frames), value_columns=["count"])


def _compare_aq_count_family(
    actual: pl.DataFrame,
    reference: pl.DataFrame,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    del dataset_spec, query_spec
    columns = ["From", "To", "count"]
    left = coalesce_aligned_timeline(actual, value_columns=["count"])
    right = coalesce_aligned_timeline(reference, value_columns=["count"])
    equivalent = dataframes_equal_exact(left, right, columns)
    comparison: dict[str, Any] = {"equivalent": equivalent}
    if not equivalent:
        comparison["diagnostics"] = difference_diagnostics(left, right, columns)
    return comparison


def _merge_aq_winner_family(
    frames: list[pl.DataFrame],
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> pl.DataFrame:
    del query_spec
    return coalesce_aligned_timeline(
        _concat_frames(frames),
        value_columns=[*list(dataset_spec.pk_columns), "winner_value"],
        empty=empty_winner_timeline(dataset_spec.pk_columns),
    )


def _merge_aq_topk_family(
    frames: list[pl.DataFrame],
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> pl.DataFrame:
    del query_spec
    return coalesce_aligned_timeline(
        _concat_frames(frames),
        key_columns=["rank"],
        value_columns=[*list(dataset_spec.pk_columns), "selected_value"],
        empty=empty_top_k_timeline(dataset_spec.pk_columns),
    )


def _compare_aq_winner_family(
    actual: pl.DataFrame,
    reference: pl.DataFrame,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    del query_spec
    pk_columns = list(dataset_spec.pk_columns)
    columns = [*pk_columns, "From", "To", "winner_value"]
    left = coalesce_aligned_timeline(
        actual,
        value_columns=[*pk_columns, "winner_value"],
        empty=empty_winner_timeline(pk_columns),
    )
    right = coalesce_aligned_timeline(
        reference,
        value_columns=[*pk_columns, "winner_value"],
        empty=empty_winner_timeline(pk_columns),
    )
    equivalent = dataframes_equal_exact(left, right, columns)
    comparison: dict[str, Any] = {"equivalent": equivalent}
    if not equivalent:
        comparison["diagnostics"] = difference_diagnostics(
            left,
            right,
            columns,
            key_columns=pk_columns,
        )
    return comparison


def _compare_aq_topk_family(
    actual: pl.DataFrame,
    reference: pl.DataFrame,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    del query_spec
    pk_columns = list(dataset_spec.pk_columns)
    columns = ["rank", *pk_columns, "From", "To", "selected_value"]
    left = coalesce_aligned_timeline(
        actual,
        key_columns=["rank"],
        value_columns=[*pk_columns, "selected_value"],
        empty=empty_top_k_timeline(pk_columns),
    )
    right = coalesce_aligned_timeline(
        reference,
        key_columns=["rank"],
        value_columns=[*pk_columns, "selected_value"],
        empty=empty_top_k_timeline(pk_columns),
    )
    equivalent = dataframes_equal_exact(left, right, columns)
    comparison: dict[str, Any] = {"equivalent": equivalent}
    if not equivalent:
        comparison["diagnostics"] = difference_diagnostics(
            left,
            right,
            columns,
            key_columns=["rank", *pk_columns],
        )
    return comparison


@dataclass(frozen=True)
class QueryContract:
    query_name: str
    family: str
    worker_output_description: str
    merge_description: str
    compare_description: str
    transport_heavy: bool
    output_columns_resolver: ColumnsResolver
    merge_frames: MergeFn
    compare_frames: CompareFn

    def output_columns(self, dataset_spec: DatasetSpec, query_spec: QuerySpec) -> tuple[str, ...]:
        return self.output_columns_resolver(dataset_spec, query_spec)

    def summary(self, dataset_spec: DatasetSpec, query_spec: QuerySpec) -> dict[str, Any]:
        return {
            "query_name": self.query_name,
            "family": self.family,
            "worker_output_description": self.worker_output_description,
            "output_columns": list(self.output_columns(dataset_spec, query_spec)),
            "merge_description": self.merge_description,
            "compare_description": self.compare_description,
            "transport_heavy": self.transport_heavy,
        }


QUERY_CONTRACTS: dict[str, QueryContract] = {
    "q1": QueryContract(
        query_name="q1",
        family="boundary_coalescible_intervals",
        worker_output_description="Boolean interval partials keyed by dataset PK columns.",
        merge_description="Concatenate worker outputs, then coalesce adjacent PK-aligned boundaries.",
        compare_description="Canonical PK interval equality after coalescing.",
        transport_heavy=False,
        output_columns_resolver=_interval_output_columns,
        merge_frames=_merge_interval_family,
        compare_frames=_compare_interval_family,
    ),
    "q2": QueryContract(
        query_name="q2",
        family="duration_additive_partials",
        worker_output_description="Per-group weighted sum, duration, count, and value bounds.",
        merge_description="Add weighted sums and durations, then finalize exact TWA once.",
        compare_description="Group equality plus exact duration match and TWA tolerance.",
        transport_heavy=False,
        output_columns_resolver=_q2_output_columns,
        merge_frames=_merge_q2_family,
        compare_frames=_compare_q2_family,
    ),
    "q3_i": QueryContract(
        query_name="q3_i",
        family="boundary_coalescible_intervals",
        worker_output_description="Boolean interval partials keyed by dataset PK columns.",
        merge_description="Concatenate worker outputs, then coalesce adjacent PK-aligned boundaries.",
        compare_description="Canonical PK interval equality after coalescing.",
        transport_heavy=False,
        output_columns_resolver=_interval_output_columns,
        merge_frames=_merge_interval_family,
        compare_frames=_compare_interval_family,
    ),
    "q3_u": QueryContract(
        query_name="q3_u",
        family="boundary_coalescible_intervals",
        worker_output_description="Union interval partials keyed by dataset PK columns.",
        merge_description="Concatenate worker outputs, then fully coalesce adjacent PK intervals.",
        compare_description="Canonical PK interval equality after coalescing.",
        transport_heavy=True,
        output_columns_resolver=_interval_output_columns,
        merge_frames=_merge_interval_family,
        compare_frames=_compare_interval_family,
    ),
    "q3_d": QueryContract(
        query_name="q3_d",
        family="boundary_coalescible_intervals",
        worker_output_description="Difference interval partials keyed by dataset PK columns.",
        merge_description="Concatenate worker outputs, then coalesce adjacent PK-aligned boundaries.",
        compare_description="Canonical PK interval equality after coalescing.",
        transport_heavy=False,
        output_columns_resolver=_interval_output_columns,
        merge_frames=_merge_interval_family,
        compare_frames=_compare_interval_family,
    ),
    "q5": QueryContract(
        query_name="q5",
        family="carrier_tuple_key_domain_intervals",
        worker_output_description=(
            "Runtime emits a difference-window carrier plus an auxiliary key-domain gate carrier."
        ),
        merge_description=(
            "Reducer finalizes the carrier tuple by PK-domain semi-restriction, then coalesces intervals."
        ),
        compare_description="Canonical PK interval equality after finalization and coalescing.",
        transport_heavy=True,
        output_columns_resolver=_interval_output_columns,
        merge_frames=_merge_interval_family,
        compare_frames=_compare_interval_family,
    ),
    "q4": QueryContract(
        query_name="q4",
        family="count_step_intervals",
        worker_output_description="Per-group step intervals with exact count payloads.",
        merge_description="Concatenate worker outputs, sort, and coalesce only when count is unchanged.",
        compare_description="Canonicalized count-step timeline equality.",
        transport_heavy=False,
        output_columns_resolver=_q4_output_columns,
        merge_frames=_merge_q4_family,
        compare_frames=_compare_q4_family,
    ),
    "aq_compare": QueryContract(
        query_name="aq_compare",
        family="aligned_boolean_windows",
        worker_output_description="Chunk-local aligned truth windows over an explicit cohort.",
        merge_description="Concatenate worker outputs, then coalesce adjacent aligned boundaries.",
        compare_description="Canonical aligned truth-window equality after coalescing.",
        transport_heavy=False,
        output_columns_resolver=_aq_compare_output_columns,
        merge_frames=_merge_aq_compare_family,
        compare_frames=_compare_aq_compare_family,
    ),
    "aq_count": QueryContract(
        query_name="aq_count",
        family="aligned_additive_step_timeline",
        worker_output_description="Chunk-local aligned step intervals with exact count payloads.",
        merge_description="Concatenate worker outputs, then coalesce adjacent aligned count steps.",
        compare_description="Canonical aligned count-step timeline equality after coalescing.",
        transport_heavy=False,
        output_columns_resolver=_aq_count_output_columns,
        merge_frames=_merge_aq_count_family,
        compare_frames=_compare_aq_count_family,
    ),
    "aq_winner": QueryContract(
        query_name="aq_winner",
        family="aligned_extremal_step_timeline",
        worker_output_description="Chunk-local aligned winner intervals with exact winning entity and value payloads.",
        merge_description="Concatenate worker outputs, then coalesce adjacent aligned winner steps only when PK and winning value match.",
        compare_description="Canonical aligned winner-step timeline equality after coalescing.",
        transport_heavy=False,
        output_columns_resolver=_aq_winner_output_columns,
        merge_frames=_merge_aq_winner_family,
        compare_frames=_compare_aq_winner_family,
    ),
    "aq_topk": QueryContract(
        query_name="aq_topk",
        family="aligned_ranked_extremal_timeline",
        worker_output_description="Chunk-local aligned top-k intervals as long ranked rows with exact PK and selected value payloads.",
        merge_description="Concatenate worker outputs, then coalesce adjacent aligned top-k rows only when rank, PK, and selected value match.",
        compare_description="Canonical aligned top-k equality after rank-aware coalescing.",
        transport_heavy=True,
        output_columns_resolver=_aq_topk_output_columns,
        merge_frames=_merge_aq_topk_family,
        compare_frames=_compare_aq_topk_family,
    ),
}


def get_query_contract(query_name: str) -> QueryContract:
    normalized = query_name.lower()
    if normalized not in QUERY_CONTRACTS:
        available = ", ".join(sorted(QUERY_CONTRACTS))
        raise ValueError(f"Unknown query contract '{query_name}'. Available: {available}")
    return QUERY_CONTRACTS[normalized]


def contract_summaries(
    queries: tuple[str, ...],
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, dict[str, Any]]:
    return {
        query_name: get_query_contract(query_name).summary(dataset_spec, query_spec)
        for query_name in queries
    }


def merge_query_frames(
    frames_by_query: dict[str, list[pl.DataFrame]],
    *,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
    queries: tuple[str, ...],
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    merged: dict[str, pl.DataFrame] = {}
    metrics: dict[str, Any] = {}
    for query_name in queries:
        contract = get_query_contract(query_name)
        merged_frame = contract.merge_frames(
            frames_by_query.get(query_name, []),
            dataset_spec,
            query_spec,
        )
        merged[query_name] = merged_frame
        metrics[query_name] = {
            "rows": merged_frame.height,
            "family": contract.family,
            "transport_heavy": contract.transport_heavy,
        }
    return merged, metrics


def _single_group_column(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw.lower() in {"", "none", "null", "global"}:
            return None
        return raw
    if isinstance(raw, (list, tuple)) and len(raw) == 1:
        return str(raw[0])
    return None


def _query_spec_for_contract(
    query_spec: QuerySpec,
    *,
    queries: tuple[str, ...],
    query_options: dict[str, Any] | None,
) -> QuerySpec:
    if not isinstance(query_options, dict):
        return query_spec

    updates: dict[str, Any] = {}
    if "q2" in queries:
        q2_options = query_options.get("q2") if isinstance(query_options.get("q2"), dict) else {}
        group_column = _single_group_column(q2_options.get("group_columns", q2_options.get("group_column")))
        if group_column is not None:
            updates["group_column"] = group_column
        if q2_options.get("value_column") is not None:
            updates["aggregation_value_column"] = str(q2_options["value_column"])

    if "q4" in queries:
        q4_options = query_options.get("q4") if isinstance(query_options.get("q4"), dict) else {}
        group_column = _single_group_column(q4_options.get("group_column"))
        if group_column is not None:
            updates["group_column"] = group_column
        if q4_options.get("value_column") is not None:
            updates["aggregation_value_column"] = str(q4_options["value_column"])
        if q4_options.get("value_threshold") is not None:
            updates["aggregation_value_threshold"] = float(q4_options["value_threshold"])
        if q4_options.get("value_op") is not None:
            updates["aggregation_value_op"] = str(q4_options["value_op"])
        if q4_options.get("count_threshold") is not None:
            updates["count_threshold"] = int(q4_options["count_threshold"])

    return replace(query_spec, **updates) if updates else query_spec


def compare_query_frames(
    actual: dict[str, pl.DataFrame],
    reference: dict[str, pl.DataFrame],
    *,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
    queries: tuple[str, ...],
    query_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query_spec = _query_spec_for_contract(query_spec, queries=queries, query_options=query_options)
    return {
        query_name: get_query_contract(query_name).compare_frames(
            actual[query_name],
            reference[query_name],
            dataset_spec,
            query_spec,
        )
        | {"family": get_query_contract(query_name).family}
        for query_name in queries
    }


def merge_worker_responses(
    responses: list[ExecutionResponse],
    *,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
    queries: tuple[str, ...],
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    frames_by_query: dict[str, list[pl.DataFrame]] = {query_name: [] for query_name in queries}
    for response in responses:
        for query_name in queries:
            if query_name in response.results:
                frames_by_query[query_name].append(load_transport_dataframe(response.results[query_name]))
    return merge_query_frames(
        frames_by_query,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        queries=queries,
    )


def compare_result_sets(
    actual: dict[str, pl.DataFrame],
    reference: dict[str, pl.DataFrame],
    *,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
    queries: tuple[str, ...],
    query_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return compare_query_frames(
        actual,
        reference,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        queries=queries,
        query_options=query_options,
    )
