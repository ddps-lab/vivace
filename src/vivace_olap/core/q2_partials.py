"""Lightweight Q2 partial/finalize helpers shared by execution paths."""

from __future__ import annotations

import polars as pl

from vivace_olap.carriers.duration_partials import (
    duration_partials_from_intervals,
    duration_partials_lazy,
)
from vivace_olap.core.temporal_buckets import (
    add_temporal_bucket_columns,
    split_intervals_hourly,
)


def interval_q2_partials(
    intervals: pl.DataFrame,
    value_column: str,
    group_columns: list[str],
) -> pl.DataFrame:
    """Aggregate per-chunk weighted sums for exact cross-chunk interval TWA merge."""
    return duration_partials_from_intervals(
        intervals,
        value_column=value_column,
        group_columns=group_columns,
    )


def finalize_interval_q2_partials(
    partials: pl.DataFrame,
    value_column: str,
    group_columns: list[str],
) -> pl.DataFrame:
    """Finalize exact interval-side TWA after concatenating per-chunk partial aggregates."""
    twa_column = f'twa_{value_column}'
    min_column = f'min_{value_column}'
    max_column = f'max_{value_column}'

    if partials.height == 0:
        if group_columns:
            schema = {column: pl.String for column in group_columns}
            schema[twa_column] = pl.Float64
            schema['total_duration_s'] = pl.Int64
            schema[min_column] = pl.Float64
            schema[max_column] = pl.Float64
            schema['interval_count'] = pl.Int64
            return pl.DataFrame(schema=schema)
        return pl.DataFrame(
            {
                twa_column: [None],
                'total_duration_s': [0],
                min_column: [None],
                max_column: [None],
                'interval_count': [0],
            }
        )

    if not group_columns:
        total_weighted = partials['_weighted_sum'].sum()
        total_duration = partials['total_duration_s'].sum()
        return pl.DataFrame(
            {
                twa_column: [total_weighted / total_duration if total_duration > 0 else None],
                'total_duration_s': [total_duration],
                min_column: [partials[min_column].min()],
                max_column: [partials[max_column].max()],
                'interval_count': [partials['slot_count'].sum()],
            }
        )

    return (
        partials
        .group_by(group_columns)
        .agg(
            [
                pl.col('_weighted_sum').sum().alias('_weighted_sum'),
                pl.col('total_duration_s').sum().alias('total_duration_s'),
                pl.col('slot_count').sum().alias('interval_count'),
                pl.col(min_column).min().alias(min_column),
                pl.col(max_column).max().alias(max_column),
            ]
        )
        .with_columns(
            (pl.col('_weighted_sum') / pl.col('total_duration_s')).alias(twa_column)
        )
        .select(group_columns + [twa_column, 'total_duration_s', min_column, max_column, 'interval_count'])
        .sort(group_columns)
    )


def interval_q2_bucketed_partials(
    intervals: pl.DataFrame,
    value_column: str,
    group_columns: list[str],
    *,
    region_column: str | None = None,
    provider: str = 'aws',
    timezone: str | None = None,
) -> pl.DataFrame:
    """Per-chunk partial aggregates for time-bucketed Q2 (dow × hour).

    Splits intervals at hourly boundaries, assigns (dow, hour) labels,
    then produces partials grouped by [group_columns..., dow, hour].
    Use ``finalize_interval_q2_partials`` with the extended group list
    to merge across chunks.
    """
    from vivace_olap.core.temporal_buckets import PROVIDER_REGION_TZ

    if timezone is not None:
        split = split_intervals_hourly(intervals, timezone=timezone)
        split = add_temporal_bucket_columns(split, timezone=timezone)
    elif region_column is not None:
        tz_map = PROVIDER_REGION_TZ.get(provider, {})
        regions = intervals[region_column].unique().to_list()
        frames = []
        for region in regions:
            region_df = intervals.filter(pl.col(region_column) == region)
            tz = tz_map.get(region)
            split_r = split_intervals_hourly(region_df, timezone=tz)
            split_r = add_temporal_bucket_columns(split_r, timezone=tz)
            frames.append(split_r)
        split = pl.concat(frames, how='diagonal')
    else:
        split = split_intervals_hourly(intervals)
        split = add_temporal_bucket_columns(split)

    bucket_groups = group_columns + ['dow', 'hour']
    return interval_q2_partials(split, value_column, bucket_groups)


def interval_q2_bucketed_partials_lazy(
    intervals: pl.LazyFrame,
    value_column: str,
    group_columns: list[str],
    *,
    timezone: str | None = None,
) -> pl.LazyFrame:
    """Lazy fixed-timezone Q2 bucket partials.

    This intentionally handles only fixed-timezone/UTC bucketing. Region-local
    timezone maps need per-region partitioning and stay on the eager helper.
    """
    split = _split_intervals_hourly_lazy(intervals, timezone=timezone)
    split = _add_temporal_bucket_columns_lazy(split, timezone=timezone)
    return _interval_q2_partials_lazy(split, value_column, group_columns + ['dow', 'hour'])


def _split_intervals_hourly_lazy(
    intervals: pl.LazyFrame,
    *,
    timezone: str | None = None,
) -> pl.LazyFrame:
    if timezone is not None:
        local_from = pl.col('From').dt.convert_time_zone(timezone)
        local_to = pl.col('To').dt.convert_time_zone(timezone)
        same_hour = (
            local_from.dt.truncate('1h')
            == (local_to - pl.duration(microseconds=1)).dt.truncate('1h')
        )
        short = intervals.filter(same_hour)
        long = intervals.filter(~same_hour)
        long = long.with_columns(
            pl.datetime_ranges(
                pl.col('From').dt.convert_time_zone(timezone).dt.truncate('1h'),
                pl.col('To').dt.convert_time_zone(timezone),
                interval='1h',
                eager=False,
            ).alias('_local_hour_starts')
        )
        long = long.rename({'From': '_orig_from', 'To': '_orig_to'})
        long = long.explode('_local_hour_starts')
        long = long.with_columns(
            pl.col('_local_hour_starts').dt.convert_time_zone('UTC').alias('_hour_start_utc'),
            (pl.col('_local_hour_starts') + pl.duration(hours=1)).dt.convert_time_zone('UTC').alias('_hour_end_utc'),
        )
        long = long.with_columns(
            pl.max_horizontal('_orig_from', '_hour_start_utc').alias('From'),
            pl.min_horizontal('_orig_to', '_hour_end_utc').alias('To'),
        )
        long = long.drop('_local_hour_starts', '_hour_start_utc', '_hour_end_utc', '_orig_from', '_orig_to')
        long = long.filter(pl.col('From') < pl.col('To'))
        return pl.concat([short, long], how='diagonal').sort('From')

    same_hour = (
        pl.col('From').dt.truncate('1h')
        == (pl.col('To') - pl.duration(microseconds=1)).dt.truncate('1h')
    )
    short = intervals.filter(same_hour)
    long = intervals.filter(~same_hour)
    long = long.with_columns(
        pl.datetime_ranges(
            pl.col('From').dt.truncate('1h'),
            pl.col('To'),
            interval='1h',
            eager=False,
        ).alias('_hour_starts')
    )
    long = long.rename({'From': '_orig_from', 'To': '_orig_to'})
    long = long.explode('_hour_starts')
    long = long.with_columns(
        pl.max_horizontal('_orig_from', '_hour_starts').alias('From'),
        pl.min_horizontal('_orig_to', pl.col('_hour_starts') + pl.duration(hours=1)).alias('To'),
    )
    long = long.drop('_hour_starts', '_orig_from', '_orig_to')
    long = long.filter(pl.col('From') < pl.col('To'))
    return pl.concat([short, long], how='diagonal').sort('From')


def _add_temporal_bucket_columns_lazy(
    frame: pl.LazyFrame,
    *,
    timezone: str | None = None,
) -> pl.LazyFrame:
    local_from = pl.col('From').dt.convert_time_zone(timezone) if timezone is not None else pl.col('From')
    return frame.with_columns(
        local_from.dt.weekday().cast(pl.Int8).alias('dow'),
        local_from.dt.hour().cast(pl.Int8).alias('hour'),
    )


def _interval_q2_partials_lazy(
    intervals: pl.LazyFrame,
    value_column: str,
    group_columns: list[str],
) -> pl.LazyFrame:
    return duration_partials_lazy(
        intervals,
        value_column=value_column,
        group_columns=group_columns,
    )
