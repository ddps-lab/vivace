"""Segment-stream constructors and evaluators.

This module hosts the shared constructor/evaluator shape behind the unified
reading:

    CP/AP history -> segment stream -> evaluator -> exact merge

It is intentionally small, but no longer test-only: aligned execution can use
the same constructor exported here, while same-base validation can project over
the same segment-stream abstraction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime

import polars as pl


SegmentRow = dict[str, object]


def same_base_segment_stream(
    intervals: pl.DataFrame,
    *,
    key_columns: Sequence[str],
    value_columns: Sequence[str],
) -> pl.DataFrame:
    """Expose an interval table as a normalized pre-aligned segment stream."""
    selected_columns = ["From", "To", *key_columns, *value_columns]
    seen: set[str] = set()
    normalized_columns: list[str] = []
    for column in selected_columns:
        if column in seen:
            continue
        seen.add(column)
        normalized_columns.append(column)
    return intervals.select(normalized_columns).sort([*key_columns, "From"] if key_columns else ["From"])


def aligned_value_segment_stream(
    histories: Sequence[pl.DataFrame],
    *,
    value_column: str,
    value_labels: Sequence[str],
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
) -> pl.DataFrame:
    """Materialize an explicit-cohort aligned value stream.

    Each output row is a maximal aligned segment with one value column per
    history. Missing histories within a segment are represented as nulls.
    """
    if len(histories) != len(value_labels):
        raise ValueError("aligned_value_segment_stream requires one label per history")

    labels = list(value_labels)
    return scan_aligned_segments(
        histories,
        value_column=value_column,
        payload_columns=labels,
        evaluator=lambda active_rows, _start, _end: _materialize_active_values(
            active_rows,
            value_column=value_column,
            value_labels=labels,
        ),
        start_bound=start_bound,
        end_bound=end_bound,
        empty=_empty_output_frame(labels, {}),
    )


def scan_aligned_segments(
    histories: Sequence[pl.DataFrame],
    *,
    value_column: str,
    payload_columns: Sequence[str],
    result_key_columns: Sequence[str] | None = None,
    evaluator: Callable[[list[SegmentRow | None], datetime, datetime], SegmentRow | Sequence[SegmentRow] | None],
    history_columns: Sequence[str] | None = None,
    start_bound: datetime | None = None,
    end_bound: datetime | None = None,
    empty: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Construct an aligned segment basis once and evaluate each segment locally."""
    empty_frame = empty if empty is not None else _empty_output_frame(payload_columns, {})
    if not histories:
        return empty_frame

    selected_history_columns = ["From", "To", value_column]
    if history_columns is not None:
        for column in history_columns:
            if column not in selected_history_columns:
                selected_history_columns.append(column)
    prepared_histories = [
        history.select(selected_history_columns).sort("From").to_dicts()
        for history in histories
    ]
    boundaries = _collect_boundaries(
        prepared_histories,
        start_bound=start_bound,
        end_bound=end_bound,
    )
    if len(boundaries) < 2:
        return empty_frame

    indices = [0] * len(prepared_histories)
    rows: list[SegmentRow] = []
    for boundary_start, boundary_end in zip(boundaries, boundaries[1:]):
        active_rows: list[SegmentRow | None] = []
        for history_idx, history_rows in enumerate(prepared_histories):
            while indices[history_idx] < len(history_rows) and history_rows[indices[history_idx]]["To"] <= boundary_start:
                indices[history_idx] += 1
            active_rows.append(_active_row(history_rows, indices[history_idx], boundary_start))

        for payload in _normalize_projected_payloads(evaluator(active_rows, boundary_start, boundary_end)):
            rows.append({"From": boundary_start, "To": boundary_end, **payload})

    if not rows:
        return empty_frame
    selected_key_columns = list(result_key_columns or [])
    selected_value_columns = [
        column
        for column in payload_columns
        if column not in set(selected_key_columns)
    ]
    return _coalesce_rows(
        rows,
        key_columns=selected_key_columns,
        value_columns=selected_value_columns,
        empty=empty_frame,
    )


def project_segment_stream(
    stream: pl.DataFrame,
    *,
    key_columns: Sequence[str],
    value_columns: Sequence[str],
    evaluator: Callable[[SegmentRow], SegmentRow | None],
    output_schema: dict[str, pl.DataType] | None = None,
    stream_key_columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Apply a generic segment-local evaluator and exact coalescing."""
    return project_segment_stream_many(
        stream,
        key_columns=key_columns,
        value_columns=value_columns,
        output_schema=output_schema,
        stream_key_columns=stream_key_columns,
        evaluator=lambda row: _normalize_projected_payloads(evaluator(row)),
    )


def project_segment_stream_many(
    stream: pl.DataFrame,
    *,
    key_columns: Sequence[str],
    value_columns: Sequence[str],
    evaluator: Callable[[SegmentRow], Sequence[SegmentRow]],
    output_schema: dict[str, pl.DataType] | None = None,
    stream_key_columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Apply a segment-local evaluator that may emit multiple payload rows."""
    payload_columns = [*key_columns, *value_columns]
    empty_frame = _empty_output_frame(payload_columns, output_schema or {})
    if stream.height == 0:
        return empty_frame

    rows: list[SegmentRow] = []
    selected_stream_keys = list(stream_key_columns) if stream_key_columns is not None else list(key_columns)
    ordered = stream.sort([*selected_stream_keys, "From"] if selected_stream_keys else ["From"]).to_dicts()
    for segment in ordered:
        for payload in evaluator(segment):
            rows.append({"From": segment["From"], "To": segment["To"], **payload})

    return _coalesce_rows(rows, key_columns=key_columns, value_columns=value_columns, empty=empty_frame)


def coalesce_segment_timeline(
    frame: pl.DataFrame,
    *,
    key_columns: Sequence[str],
    value_columns: Sequence[str],
    empty: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Canonicalize a concatenated segment timeline."""
    if frame.height == 0:
        return empty if empty is not None else _empty_output_frame([*key_columns, *value_columns], {})
    return _coalesce_rows(frame.to_dicts(), key_columns=key_columns, value_columns=value_columns, empty=empty)


def _materialize_active_values(
    active_rows: list[SegmentRow | None],
    *,
    value_column: str,
    value_labels: Sequence[str],
) -> SegmentRow | None:
    payload: SegmentRow = {}
    any_value = False
    for label, active_row in zip(value_labels, active_rows):
        value = None if active_row is None else active_row.get(value_column)
        if value is not None:
            any_value = True
        payload[label] = value
    return payload if any_value else None


def _collect_boundaries(
    histories: Sequence[list[dict[str, object]]],
    *,
    start_bound: datetime | None,
    end_bound: datetime | None,
) -> list[datetime]:
    boundaries: set[datetime] = set()
    if start_bound is not None:
        boundaries.add(start_bound)
    if end_bound is not None:
        boundaries.add(end_bound)

    for rows in histories:
        for row in rows:
            boundaries.add(row["From"])
            boundaries.add(row["To"])

    return sorted(boundaries)


def _active_row(
    rows: list[dict[str, object]],
    idx: int,
    boundary_start: datetime,
) -> dict[str, object] | None:
    if idx >= len(rows):
        return None
    row = rows[idx]
    if row["From"] <= boundary_start < row["To"]:
        return row
    return None


def _coalesce_rows(
    rows: Sequence[SegmentRow],
    *,
    key_columns: Sequence[str],
    value_columns: Sequence[str],
    empty: pl.DataFrame | None = None,
) -> pl.DataFrame:
    if not rows:
        return empty if empty is not None else _empty_output_frame([*key_columns, *value_columns], {})

    ordered = sorted(
        rows,
        key=lambda row: tuple(row.get(column) for column in key_columns) + (row["From"],),
    )

    merged: list[SegmentRow] = []
    for row in ordered:
        if not merged:
            merged.append(row.copy())
            continue

        last = merged[-1]
        same_key = all(last.get(column) == row.get(column) for column in key_columns)
        same_value = all(last.get(column) == row.get(column) for column in value_columns)
        if same_key and same_value and row["From"] <= last["To"]:
            if row["To"] > last["To"]:
                last["To"] = row["To"]
            continue
        merged.append(row.copy())

    # Infer across all rows, not just the first `infer_schema_length` (=100).
    # Value columns that are null in early segments and float later (e.g. a
    # candidate that only becomes active partway through, carrying Wikipedia
    # byte sizes) otherwise trip schema inference. Declared output-schema types
    # are pinned via schema_overrides.
    overrides = (
        {name: dtype for name, dtype in empty.schema.items() if dtype != pl.Null}
        if empty is not None
        else None
    )
    return pl.DataFrame(merged, schema_overrides=overrides, infer_schema_length=None)


def _empty_output_frame(
    payload_columns: Sequence[str],
    output_schema: dict[str, pl.DataType],
) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "From": pl.Datetime("us", "UTC"),
        "To": pl.Datetime("us", "UTC"),
    }
    for column in payload_columns:
        schema[column] = output_schema.get(column, pl.Null)
    return pl.DataFrame(schema=schema)


def _normalize_projected_payloads(
    payload: SegmentRow | Sequence[SegmentRow] | None,
) -> list[SegmentRow]:
    if payload is None:
        return []
    if isinstance(payload, dict):
        return [payload]
    return [dict(row) for row in payload]
