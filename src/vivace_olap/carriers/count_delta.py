"""Count-delta carrier for exact count step timelines."""

from __future__ import annotations

import polars as pl


def _empty_delta_events(group_column: str) -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            group_column: pl.String,
            "Time": pl.Datetime("us", "UTC"),
            "delta": pl.Int64,
        }
    )


def _empty_count_timeline(group_column: str) -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            group_column: pl.String,
            "From": pl.Datetime("us", "UTC"),
            "To": pl.Datetime("us", "UTC"),
            "count": pl.Int64,
        }
    )


def count_delta_events_lazy(
    intervals: pl.LazyFrame,
    group_column: str = "Region",
) -> pl.LazyFrame:
    """Emit mergeable ``+1/-1`` events from exact input windows."""
    enters = intervals.select(
        [
            pl.col(group_column),
            pl.col("From").alias("Time"),
            pl.lit(1).alias("delta"),
        ]
    )
    exits = intervals.select(
        [
            pl.col(group_column),
            pl.col("To").alias("Time"),
            pl.lit(-1).alias("delta"),
        ]
    )
    return (
        pl.concat([enters, exits], how="vertical")
        .group_by([group_column, "Time"])
        .agg(pl.col("delta").sum())
        .sort([group_column, "Time"])
    )


def count_timeline_from_delta_events_lazy(
    delta_events: pl.LazyFrame,
    group_column: str = "Region",
    *,
    count_threshold: int | None = None,
    drop_zero_counts: bool = False,
) -> pl.LazyFrame:
    """Materialize a count step timeline from count-delta events lazily."""
    grouped = (
        delta_events
        .group_by([group_column, "Time"])
        .agg(pl.col("delta").sum().alias("delta"))
        .sort([group_column, "Time"])
    )
    count_filter = pl.lit(True)
    if count_threshold is not None:
        count_filter = pl.col("count") > int(count_threshold)
    elif drop_zero_counts:
        count_filter = pl.col("count") != 0

    return (
        grouped
        .with_columns(pl.col("delta").cum_sum().over(group_column).alias("count"))
        .with_columns(pl.col("Time").shift(-1).over(group_column).alias("To"))
        .rename({"Time": "From"})
        .filter(pl.col("To").is_not_null() & (pl.col("From") < pl.col("To")) & count_filter)
        .select([group_column, "From", "To", pl.col("count").cast(pl.Int64).alias("count")])
    )


def count_step_timeline_lazy(
    intervals: pl.LazyFrame,
    group_column: str = "Region",
    *,
    count_threshold: int | None = None,
    drop_zero_counts: bool = False,
) -> pl.LazyFrame:
    """Build a count timeline directly from exact input windows."""
    return count_timeline_from_delta_events_lazy(
        count_delta_events_lazy(intervals, group_column),
        group_column,
        count_threshold=count_threshold,
        drop_zero_counts=drop_zero_counts,
    )


def coalesce_step_timeline_lazy(
    timeline: pl.LazyFrame,
    *,
    key_columns: list[str],
    value_columns: list[str],
) -> pl.LazyFrame:
    """Coalesce adjacent step intervals with equal key/value payload."""
    prev_exprs = [pl.col("To").shift(1).over(key_columns).alias("_prev_to")]
    prev_exprs.extend(
        pl.col(column).shift(1).over(key_columns).alias(f"_prev_{column}")
        for column in value_columns
    )
    prepared = timeline.sort(key_columns + ["From"]).with_columns(prev_exprs)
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
        .sort(key_columns + ["From"])
    )


def count_delta_events_from_intervals(
    filtered_intervals: pl.DataFrame,
    group_column: str = "Region",
) -> pl.DataFrame:
    """Build mergeable count-delta events from pre-filtered intervals."""
    if filtered_intervals.height == 0:
        return _empty_delta_events(group_column)
    return count_delta_events_lazy(filtered_intervals.lazy(), group_column).collect(engine="streaming")


def count_timeline_from_delta_events(
    delta_events: pl.DataFrame,
    group_column: str = "Region",
    *,
    count_threshold: int | None = None,
    drop_zero_counts: bool = False,
) -> pl.DataFrame:
    """Materialize a coalesced count timeline from count-delta events."""
    if delta_events.height == 0:
        return _empty_count_timeline(group_column)
    timeline = count_timeline_from_delta_events_lazy(
        delta_events.lazy(),
        group_column,
        count_threshold=count_threshold,
        drop_zero_counts=drop_zero_counts,
    ).collect(engine="streaming")
    if timeline.height == 0:
        return _empty_count_timeline(group_column)
    return _coalesce_count_timeline(timeline, group_column)


def _coalesce_count_timeline(timeline: pl.DataFrame, group_column: str) -> pl.DataFrame:
    sorted_timeline = timeline.sort([group_column, "From"])
    prepared = sorted_timeline.with_columns(
        [
            pl.col("To").shift(1).over(group_column).alias("_prev_to"),
            pl.col("count").shift(1).over(group_column).alias("_prev_count"),
        ]
    ).with_columns(
        (
            pl.col("_prev_to").is_null()
            | (pl.col("From") != pl.col("_prev_to"))
            | (pl.col("count") != pl.col("_prev_count"))
        )
        .cast(pl.Int32)
        .cum_sum()
        .over(group_column)
        .alias("_group")
    )
    return (
        prepared
        .group_by([group_column, "_group"])
        .agg(
            [
                pl.col("From").min(),
                pl.col("To").max(),
                pl.col("count").first(),
            ]
        )
        .drop("_group")
        .sort([group_column, "From"])
    )
