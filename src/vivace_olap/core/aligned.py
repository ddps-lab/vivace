"""Aligned cohort helpers for explicit cross-entity temporal comparisons."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime

import polars as pl
from vivace_olap.core.segment_stream import (
    aligned_value_segment_stream,
    coalesce_segment_timeline,
    project_segment_stream,
    project_segment_stream_many,
    scan_aligned_segments,
)


EntityKey = Mapping[str, object]
AlignedRow = dict[str, object]


def normalize_entity_keys(
    entity_keys: Sequence[EntityKey],
    pk_columns: Sequence[str],
) -> list[dict[str, object]]:
    """Validate and deduplicate explicit cohort keys."""
    normalized: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    pk_set = set(pk_columns)

    for entity_key in entity_keys:
        missing = [column for column in pk_columns if column not in entity_key]
        extra = [column for column in entity_key if column not in pk_set]
        if missing or extra:
            details: list[str] = []
            if missing:
                details.append(f"missing={missing}")
            if extra:
                details.append(f"extra={extra}")
            raise ValueError(
                "Explicit cohort keys must match dataset PK columns exactly: "
                f"pk_columns={list(pk_columns)} ({', '.join(details)})"
            )

        normalized_key = {column: entity_key[column] for column in pk_columns}
        tuple_key = tuple(normalized_key[column] for column in pk_columns)
        if tuple_key in seen:
            continue
        seen.add(tuple_key)
        normalized.append(normalized_key)

    return normalized


def entity_key_tuple(
    entity_key: EntityKey,
    pk_columns: Sequence[str],
) -> tuple[object, ...]:
    return tuple(normalize_entity_keys([entity_key], pk_columns)[0][column] for column in pk_columns)


def filter_explicit_cohort_intervals(
    intervals: pl.DataFrame,
    *,
    pk_columns: Sequence[str],
    entity_keys: Sequence[EntityKey],
) -> pl.DataFrame:
    """Restrict an interval table to an explicit cohort."""
    if intervals.height == 0:
        return intervals

    normalized = normalize_entity_keys(entity_keys, pk_columns)
    if not normalized:
        return intervals.head(0)

    schema = {column: intervals.schema[column] for column in pk_columns}
    cohort = pl.DataFrame(normalized, schema=schema)
    return intervals.join(cohort, on=list(pk_columns), how="semi")


def select_entity_intervals(
    intervals: pl.DataFrame,
    *,
    pk_columns: Sequence[str],
    entity_key: EntityKey,
) -> pl.DataFrame:
    """Return one entity's history, sorted by interval start."""
    filtered = filter_explicit_cohort_intervals(
        intervals,
        pk_columns=pk_columns,
        entity_keys=[entity_key],
    )
    return filtered.sort("From")


def pairwise_compare_intervals(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    value_column: str,
    comparator: str = "lt",
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Compare two histories after boundary alignment."""
    cmp_fn = _build_comparator(comparator)
    stream = aligned_value_segment_stream(
        [left, right],
        value_column=value_column,
        value_labels=["left_value", "right_value"],
        start_bound=start_bound,
        end_bound=end_bound,
    )
    return project_segment_stream(
        stream,
        key_columns=[],
        value_columns=[],
        evaluator=lambda row: (
            {}
            if row["left_value"] is not None
            and row["right_value"] is not None
            and cmp_fn(float(row["left_value"]), float(row["right_value"]))
            else None
        ),
    )


def pairwise_compare_intervals_naive(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    value_column: str,
    comparator: str = "lt",
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Reference pairwise compare via naive overlap enumeration."""
    if left.height == 0 or right.height == 0:
        return _empty_windows()

    cmp_fn = _build_comparator(comparator)
    left_rows = left.select(["From", "To", value_column]).sort("From").to_dicts()
    right_rows = right.select(["From", "To", value_column]).sort("From").to_dicts()

    start_dt = start_bound or min(left_rows[0]["From"], right_rows[0]["From"])
    end_dt = end_bound or max(left_rows[-1]["To"], right_rows[-1]["To"])
    windows: list[dict[str, object]] = []

    for left_row in left_rows:
        left_value = left_row.get(value_column)
        if left_value is None:
            continue
        for right_row in right_rows:
            right_value = right_row.get(value_column)
            if right_value is None:
                continue
            overlap_start = max(left_row["From"], right_row["From"], start_dt)
            overlap_end = min(left_row["To"], right_row["To"], end_dt)
            if overlap_start >= overlap_end:
                continue
            if cmp_fn(float(left_value), float(right_value)):
                windows.append({"From": overlap_start, "To": overlap_end})

    return _coalesce_plain_windows(windows)


def count_better_than_intervals(
    reference: pl.DataFrame,
    candidates: Sequence[pl.DataFrame],
    *,
    value_column: str,
    comparator: str = "lt",
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Return a full step timeline of how many candidates beat the reference."""
    cmp_fn = _build_comparator(comparator)
    labels = ["reference_value", *[f"candidate_{idx}" for idx in range(len(candidates))]]
    stream = aligned_value_segment_stream(
        [reference, *candidates],
        value_column=value_column,
        value_labels=labels,
        start_bound=start_bound,
        end_bound=end_bound,
    )
    return project_segment_stream(
        stream,
        key_columns=[],
        value_columns=["count"],
        output_schema={"count": pl.Int64},
        evaluator=lambda row: _count_payload_from_stream_row(
            row,
            reference_label="reference_value",
            candidate_labels=labels[1:],
            cmp_fn=cmp_fn,
        ),
    )


def sum_count_timelines(
    timelines: Sequence[pl.DataFrame],
    *,
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Pointwise-sum shard-local count step timelines."""
    return scan_aligned_segments(
        timelines,
        value_column="count",
        payload_columns=["count"],
        evaluator=lambda active_rows, _start, _end: _evaluate_sum_counts(active_rows),
        start_bound=start_bound,
        end_bound=end_bound,
        empty=_empty_count_timeline(),
    )


def top_k_timeline_intervals(
    candidates: Sequence[pl.DataFrame],
    *,
    pk_columns: Sequence[str],
    candidate_keys: Sequence[EntityKey],
    value_column: str,
    k: int,
    comparator: str = "lt",
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Return the aligned top-k ranked timeline over an explicit cohort."""
    _validate_top_k(k)
    normalized_keys = normalize_entity_keys(candidate_keys, pk_columns)
    if len(normalized_keys) != len(candidates):
        raise ValueError("top_k_timeline_intervals requires one candidate key per candidate history")

    labels = [f"candidate_{idx}" for idx in range(len(candidates))]
    stream = aligned_value_segment_stream(
        candidates,
        value_column=value_column,
        value_labels=labels,
        start_bound=start_bound,
        end_bound=end_bound,
    )
    return project_segment_stream_many(
        stream,
        key_columns=["rank"],
        value_columns=[*pk_columns, "selected_value"],
        stream_key_columns=[],
        output_schema={
            "rank": pl.Int64,
            **{column: pl.String for column in pk_columns},
            "selected_value": pl.Float64,
        },
        evaluator=lambda row: _top_k_payloads_from_stream_row(
            row,
            candidate_labels=labels,
            candidate_keys=normalized_keys,
            pk_columns=pk_columns,
            comparator=comparator,
            k=k,
        ),
    )


def winner_timeline_intervals(
    candidates: Sequence[pl.DataFrame],
    *,
    pk_columns: Sequence[str],
    candidate_keys: Sequence[EntityKey],
    value_column: str,
    comparator: str = "lt",
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Return the aligned winner timeline over an explicit cohort."""
    top_k = top_k_timeline_intervals(
        candidates,
        pk_columns=pk_columns,
        candidate_keys=candidate_keys,
        value_column=value_column,
        k=1,
        comparator=comparator,
        start_bound=start_bound,
        end_bound=end_bound,
    )
    return winner_timeline_from_top_k(
        top_k,
        pk_columns=pk_columns,
    )


def merge_top_k_timelines(
    timelines: Sequence[pl.DataFrame],
    *,
    pk_columns: Sequence[str],
    k: int,
    comparator: str = "lt",
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Pointwise-merge shard-local top-k timelines into a global top-k timeline."""
    _validate_top_k(k)
    ranked_histories = _split_top_k_timelines_by_rank(
        timelines,
        pk_columns=pk_columns,
        k=k,
    )
    return scan_aligned_segments(
        ranked_histories,
        value_column="selected_value",
        payload_columns=["rank", *pk_columns, "selected_value"],
        result_key_columns=["rank"],
        evaluator=lambda active_rows, _start, _end: _evaluate_merge_top_k_timelines(
            active_rows,
            pk_columns=pk_columns,
            comparator=comparator,
            k=k,
        ),
        history_columns=["rank", *pk_columns],
        start_bound=start_bound,
        end_bound=end_bound,
        empty=empty_top_k_timeline(pk_columns),
    )


def merge_winner_timelines(
    timelines: Sequence[pl.DataFrame],
    *,
    pk_columns: Sequence[str],
    comparator: str = "lt",
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Pointwise-merge shard-local winner timelines into a global winner timeline."""
    top_k = merge_top_k_timelines(
        timelines,
        pk_columns=pk_columns,
        k=1,
        comparator=comparator,
        start_bound=start_bound,
        end_bound=end_bound,
    )
    return winner_timeline_from_top_k(
        top_k,
        pk_columns=pk_columns,
    )


def winner_timeline_from_top_k(
    top_k_timeline: pl.DataFrame,
    *,
    pk_columns: Sequence[str],
) -> pl.DataFrame:
    """Project a canonical top-k timeline into the legacy winner shape."""
    if top_k_timeline.height == 0:
        return empty_winner_timeline(pk_columns)
    return (
        top_k_timeline
        .filter(pl.col("rank") == 1)
        .select(["From", "To", *pk_columns, pl.col("selected_value").alias("winner_value")])
        .sort(["From", *pk_columns])
    )


def runner_up_timeline_from_top_k(
    top_k_timeline: pl.DataFrame,
    *,
    pk_columns: Sequence[str],
) -> pl.DataFrame:
    """Project rank-2 rows from a canonical top-k timeline."""
    if top_k_timeline.height == 0:
        return empty_runner_up_timeline(pk_columns)
    return (
        top_k_timeline
        .filter(pl.col("rank") == 2)
        .select(["From", "To", *pk_columns, pl.col("selected_value").alias("runner_up_value")])
        .sort(["From", *pk_columns])
    )


def top_k_membership_windows(
    top_k_timeline: pl.DataFrame,
    *,
    pk_columns: Sequence[str],
    target_key: EntityKey,
) -> pl.DataFrame:
    """Return coalesced windows where a target candidate appears in the top-k set."""
    normalized_target = normalize_entity_keys([target_key], pk_columns)[0]
    filtered = top_k_timeline
    for column in pk_columns:
        filtered = filtered.filter(pl.col(column) == normalized_target[column])
    return _coalesce_plain_windows(filtered.select(["From", "To"]).to_dicts())


def margin_timeline_from_top_k(
    top_k_timeline: pl.DataFrame,
    *,
    pk_columns: Sequence[str],
    comparator: str = "lt",
) -> pl.DataFrame:
    """Return rank-1/rank-2 margin segments derived from a canonical top-k timeline."""
    if top_k_timeline.height == 0:
        return empty_margin_timeline(pk_columns)
    best_timeline = (
        top_k_timeline
        .filter(pl.col("rank") == 1)
        .select(["From", "To", *pk_columns, "selected_value"])
    )
    runner_up_timeline = (
        top_k_timeline
        .filter(pl.col("rank") == 2)
        .select(["From", "To", *pk_columns, "selected_value"])
    )
    return scan_aligned_segments(
        [best_timeline, runner_up_timeline],
        value_column="selected_value",
        payload_columns=[
            *[f"best_{column}" for column in pk_columns],
            *[f"runner_up_{column}" for column in pk_columns],
            "best_value",
            "runner_up_value",
            "margin",
        ],
        history_columns=pk_columns,
        evaluator=lambda active_rows, _start, _end: _evaluate_margin_rows(
            active_rows,
            pk_columns=pk_columns,
            comparator=comparator,
        ),
        empty=empty_margin_timeline(pk_columns),
    )


def coalesce_aligned_timeline(
    frame: pl.DataFrame,
    *,
    key_columns: Sequence[str] = (),
    value_columns: Sequence[str],
    empty: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Canonicalize a concatenated aligned timeline across time chunks."""
    empty_frame = empty
    if empty_frame is None:
        payload_columns = [*key_columns, *value_columns]
        empty_frame = _empty_like_frame(frame, payload_columns) if frame.columns else _empty_aligned_timeline(payload_columns)
    return coalesce_segment_timeline(
        frame.select(["From", "To", *key_columns, *value_columns]) if frame.height > 0 else frame,
        key_columns=key_columns,
        value_columns=value_columns,
        empty=empty_frame,
    )


def _evaluate_pairwise_compare(
    active_rows: list[AlignedRow | None],
    *,
    value_column: str,
    cmp_fn: Callable[[float, float], bool],
) -> AlignedRow | None:
    left_active, right_active = active_rows
    if left_active is None or right_active is None:
        return None

    left_value = left_active.get(value_column)
    right_value = right_active.get(value_column)
    if left_value is None or right_value is None:
        return None

    return {} if cmp_fn(float(left_value), float(right_value)) else None


def _evaluate_count_better_than(
    active_rows: list[AlignedRow | None],
    *,
    value_column: str,
    cmp_fn: Callable[[float, float], bool],
) -> AlignedRow | None:
    reference_active = active_rows[0]
    if reference_active is None:
        return None

    reference_value = reference_active.get(value_column)
    if reference_value is None:
        return None

    better_count = 0
    for candidate_active in active_rows[1:]:
        if candidate_active is None:
            continue
        candidate_value = candidate_active.get(value_column)
        if candidate_value is None:
            continue
        if cmp_fn(float(candidate_value), float(reference_value)):
            better_count += 1
    return {"count": better_count}


def _count_payload_from_stream_row(
    row: AlignedRow,
    *,
    reference_label: str,
    candidate_labels: Sequence[str],
    cmp_fn: Callable[[float, float], bool],
) -> AlignedRow | None:
    reference_value = row.get(reference_label)
    if reference_value is None:
        return None

    better_count = 0
    for label in candidate_labels:
        candidate_value = row.get(label)
        if candidate_value is None:
            continue
        if cmp_fn(float(candidate_value), float(reference_value)):
            better_count += 1
    return {"count": better_count}


def _evaluate_sum_counts(
    active_rows: list[AlignedRow | None],
) -> AlignedRow | None:
    if not active_rows or all(active_row is None for active_row in active_rows):
        return None
    total = 0
    for active_row in active_rows:
        if active_row is None:
            continue
        value = active_row.get("count")
        if value is None:
            continue
        total += int(value)
    return {"count": total}


def _top_k_payloads_from_stream_row(
    row: AlignedRow,
    *,
    candidate_labels: Sequence[str],
    candidate_keys: Sequence[dict[str, object]],
    pk_columns: Sequence[str],
    comparator: str,
    k: int,
) -> list[AlignedRow]:
    ranked = _rank_candidate_payloads(
        (
            {
                "entity_key": candidate_key,
                "selected_value": float(row[label]),
            }
            for label, candidate_key in zip(candidate_labels, candidate_keys, strict=True)
            if row.get(label) is not None
        ),
        pk_columns=pk_columns,
        comparator=comparator,
        k=k,
    )
    payloads: list[AlignedRow] = []
    for rank, ranked_row in enumerate(ranked, start=1):
        payload: AlignedRow = {"rank": rank, "selected_value": ranked_row["selected_value"]}
        for column in pk_columns:
            payload[column] = ranked_row["entity_key"][column]
        payloads.append(payload)
    return payloads


def _evaluate_merge_top_k_timelines(
    active_rows: list[AlignedRow | None],
    *,
    pk_columns: Sequence[str],
    comparator: str,
    k: int,
    ) -> list[AlignedRow]:
    ranked = _rank_candidate_payloads(
        (
            {
                "entity_key": {column: active_row[column] for column in pk_columns},
                "selected_value": float(active_row["selected_value"]),
            }
            for active_row in active_rows
            if active_row is not None and active_row.get("selected_value") is not None
        ),
        pk_columns=pk_columns,
        comparator=comparator,
        k=k,
    )
    payloads: list[AlignedRow] = []
    for rank, ranked_row in enumerate(ranked, start=1):
        payload: AlignedRow = {"rank": rank, "selected_value": ranked_row["selected_value"]}
        for column in pk_columns:
            payload[column] = ranked_row["entity_key"][column]
        payloads.append(payload)
    return payloads


def _split_top_k_timelines_by_rank(
    timelines: Sequence[pl.DataFrame],
    *,
    pk_columns: Sequence[str],
    k: int,
) -> list[pl.DataFrame]:
    ranked_histories: list[pl.DataFrame] = []
    selected_columns = ["From", "To", "rank", *pk_columns, "selected_value"]
    for timeline in timelines:
        if timeline.height == 0:
            continue
        for rank in range(1, k + 1):
            rank_history = (
                timeline
                .filter(pl.col("rank") == rank)
                .select(selected_columns)
            )
            if rank_history.height == 0:
                continue
            ranked_histories.append(rank_history)
    return ranked_histories


def _rank_candidate_payloads(
    candidate_rows: Iterable[dict[str, object]],
    *,
    pk_columns: Sequence[str],
    comparator: str,
    k: int,
) -> list[dict[str, object]]:
    rows = list(candidate_rows)
    if not rows:
        return []
    direction = _ranking_direction(comparator)
    return sorted(
        rows,
        key=lambda row: _candidate_sort_key(
            float(row["selected_value"]),
            entity_key=row["entity_key"],
            pk_columns=pk_columns,
            direction=direction,
        ),
    )[:k]


def _candidate_sort_key(
    value: float,
    *,
    entity_key: Mapping[str, object],
    pk_columns: Sequence[str],
    direction: str,
) -> tuple[object, ...]:
    pk_key = tuple(str(entity_key[column]) for column in pk_columns)
    if direction == "min":
        return (value, *pk_key)
    return (-value, *pk_key)


def _ranking_direction(op: str) -> str:
    if op in {"lt", "le"}:
        return "min"
    if op in {"gt", "ge"}:
        return "max"
    raise ValueError(f"Extremal ranking does not support comparator '{op}'")


def _extremal_gap(
    best_value: float,
    second_value: float,
    *,
    comparator: str,
) -> float:
    direction = _ranking_direction(comparator)
    if direction == "min":
        return second_value - best_value
    return best_value - second_value


def _validate_top_k(k: int) -> None:
    if int(k) <= 0:
        raise ValueError("top-k extremal queries require k > 0")


def _evaluate_margin_rows(
    active_rows: list[AlignedRow | None],
    *,
    pk_columns: Sequence[str],
    comparator: str,
) -> AlignedRow | None:
    if len(active_rows) < 2 or active_rows[0] is None or active_rows[1] is None:
        return None
    best = active_rows[0]
    runner_up = active_rows[1]
    best_value = best.get("selected_value")
    runner_up_value = runner_up.get("selected_value")
    if best_value is None or runner_up_value is None:
        return None
    payload: AlignedRow = {
        "best_value": float(best_value),
        "runner_up_value": float(runner_up_value),
        "margin": _extremal_gap(float(best_value), float(runner_up_value), comparator=comparator),
    }
    for column in pk_columns:
        payload[f"best_{column}"] = best[column]
        payload[f"runner_up_{column}"] = runner_up[column]
    return payload


def _build_comparator(op: str):
    if op == "lt":
        return lambda left, right: left < right
    if op == "gt":
        return lambda left, right: left > right
    if op == "le":
        return lambda left, right: left <= right
    if op == "ge":
        return lambda left, right: left >= right
    if op == "eq":
        return lambda left, right: left == right
    raise ValueError(f"Unsupported comparator '{op}'")


def _coalesce_plain_windows(rows: list[dict[str, object]]) -> pl.DataFrame:
    if not rows:
        return _empty_windows()
    return coalesce_segment_timeline(
        pl.DataFrame(rows),
        key_columns=[],
        value_columns=[],
        empty=_empty_windows(),
    )


def _empty_windows() -> pl.DataFrame:
    return _empty_aligned_timeline([])


def _empty_count_timeline() -> pl.DataFrame:
    return _empty_aligned_timeline(["count"])


def empty_top_k_timeline(pk_columns: Sequence[str]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "From": pl.Datetime("us", "UTC"),
        "To": pl.Datetime("us", "UTC"),
        "rank": pl.Int64,
    }
    for column in pk_columns:
        schema[column] = pl.String
    schema["selected_value"] = pl.Float64
    return pl.DataFrame(schema=schema)


def empty_winner_timeline(pk_columns: Sequence[str]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "From": pl.Datetime("us", "UTC"),
        "To": pl.Datetime("us", "UTC"),
    }
    for column in pk_columns:
        schema[column] = pl.String
    schema["winner_value"] = pl.Float64
    return pl.DataFrame(schema=schema)


def empty_runner_up_timeline(pk_columns: Sequence[str]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "From": pl.Datetime("us", "UTC"),
        "To": pl.Datetime("us", "UTC"),
    }
    for column in pk_columns:
        schema[column] = pl.String
    schema["runner_up_value"] = pl.Float64
    return pl.DataFrame(schema=schema)


def empty_margin_timeline(pk_columns: Sequence[str]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "From": pl.Datetime("us", "UTC"),
        "To": pl.Datetime("us", "UTC"),
    }
    for column in pk_columns:
        schema[f"best_{column}"] = pl.String
        schema[f"runner_up_{column}"] = pl.String
    schema["best_value"] = pl.Float64
    schema["runner_up_value"] = pl.Float64
    schema["margin"] = pl.Float64
    return pl.DataFrame(schema=schema)


def _empty_aligned_timeline(value_columns: Sequence[str]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "From": pl.Datetime("us", "UTC"),
        "To": pl.Datetime("us", "UTC"),
    }
    for column in value_columns:
        if column == "count":
            schema[column] = pl.Int64
        else:
            schema[column] = pl.Float64
    return pl.DataFrame(schema=schema)


def _empty_like_frame(frame: pl.DataFrame, value_columns: Sequence[str]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "From": frame.schema.get("From", pl.Datetime("us", "UTC")),
        "To": frame.schema.get("To", pl.Datetime("us", "UTC")),
    }
    for column in value_columns:
        schema[column] = frame.schema.get(column, pl.Float64)
    return pl.DataFrame(
        schema=schema
    )
