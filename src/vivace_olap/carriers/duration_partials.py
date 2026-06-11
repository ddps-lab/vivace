"""Duration-additive partial carrier for exact time-weighted aggregates."""

from __future__ import annotations

import polars as pl


def duration_partials_lazy(
    intervals: pl.LazyFrame,
    *,
    value_column: str,
    group_columns: list[str],
    segment_count_column: str | None = None,
) -> pl.LazyFrame:
    """Build mergeable duration partials from exact value windows."""
    duration = (pl.col("To") - pl.col("From")).dt.total_seconds()
    weighted = (
        intervals
        .with_columns(duration.alias("_duration_s"))
        .filter(pl.col(value_column).is_not_null() & (pl.col("_duration_s") > 0))
        .with_columns((pl.col(value_column) * pl.col("_duration_s")).alias("_weighted"))
    )
    slot_count = (
        pl.col(segment_count_column).sum().alias("slot_count")
        if segment_count_column is not None
        else pl.len().alias("slot_count")
    )
    aggregations = [
        pl.col("_weighted").sum().alias("_weighted_sum"),
        pl.col("_duration_s").sum().alias("total_duration_s"),
        slot_count,
        pl.col(value_column).min().alias(f"min_{value_column}"),
        pl.col(value_column).max().alias(f"max_{value_column}"),
    ]
    if not group_columns:
        return weighted.select(aggregations)
    return weighted.group_by(group_columns).agg(aggregations).sort(group_columns)


def duration_partials_from_intervals(
    intervals: pl.DataFrame,
    *,
    value_column: str,
    group_columns: list[str],
    segment_count_column: str | None = None,
) -> pl.DataFrame:
    """Eager wrapper for ``duration_partials_lazy``."""
    return duration_partials_lazy(
        intervals.lazy(),
        value_column=value_column,
        group_columns=group_columns,
        segment_count_column=segment_count_column,
    ).collect(engine="streaming")
