"""Temporal OLAP operators over intervalized state histories.

Canonical workload families:
  Q1: Predicate extraction
  Q2: Duration-aware aggregation
  Q3-I: Boolean composition — intersection
  Q3-U: Boolean composition — union
  Q3-D: Boolean composition — difference
  Q4: Count timeline

Coalescing is used as a normalization primitive after boolean composition
and count-timeline extraction so output intervals remain maximal.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from vivace_olap.carriers.count_delta import (
    coalesce_step_timeline_lazy,
    count_delta_events_from_intervals,
    count_step_timeline_lazy,
    count_timeline_from_delta_events,
)
from vivace_olap.core.interval import (
    build_intervals,
    interval_difference,
    interval_intersection,
    interval_union,
)
from vivace_olap.core.segment_stream import (
    project_segment_stream,
    same_base_segment_stream,
)
from vivace_olap.core.temporal_buckets import (
    add_temporal_bucket_columns,
    split_intervals_hourly,
)


def q1_predicate_windows(
    intervals: pl.DataFrame,
    column: str = 'SpotPrice',
    threshold: float = 0.05,
    op: str = 'lt',
) -> pl.DataFrame:
    """Q1: Predicate extraction over intervalized rows.

    Returns intervals [From, To) where the condition is true.
    """
    if op == 'lt':
        mask = pl.col(column) < threshold
    elif op == 'gt':
        mask = pl.col(column) > threshold
    elif op == 'le':
        mask = pl.col(column) <= threshold
    elif op == 'ge':
        mask = pl.col(column) >= threshold
    elif op == 'eq':
        mask = pl.col(column) == threshold
    else:
        raise ValueError(f"Unknown op: {op}")

    return intervals.filter(mask)


def _same_base_boolean_windows_from_segment_stream(
    intervals: pl.DataFrame,
    *,
    pk_columns: list[str],
    group_column: str,
    value_column: str,
    value_threshold: float,
    value_op: str,
) -> pl.DataFrame:
    """Project boolean windows from the pre-aligned same-base stream.

    This is the first production bridge from the unified segment-stream model
    into the existing same-base operator surface. Q4 only needs entity-preserving
    boolean windows, so it is the safest same-base family to route through the
    shared constructor without changing Q1's richer row-preserving output.
    """
    key_columns = list(dict.fromkeys([*pk_columns, group_column]))
    stream = same_base_segment_stream(
        intervals,
        key_columns=key_columns,
        value_columns=[value_column],
    )
    predicate = _build_row_predicate(value_threshold, value_op)
    output_schema = {column: intervals.schema[column] for column in key_columns}
    return project_segment_stream(
        stream,
        key_columns=key_columns,
        value_columns=[],
        output_schema=output_schema,
        evaluator=lambda row: (
            {column: row[column] for column in key_columns}
            if predicate(row.get(value_column))
            else None
        ),
    )


def q2_duration_weighted_aggregation(
    intervals: pl.DataFrame,
    value_column: str = 'SpotPrice',
    group_columns: list[str] | None = None,
) -> pl.DataFrame:
    """Q2: Duration-aware aggregation via time-weighted average.

    TWA = Σ(value × duration) / Σ(duration)
    """
    # Compute duration in seconds for each interval
    df = intervals.with_columns(
        (pl.col('To') - pl.col('From')).dt.total_seconds().alias('_duration_s')
    )

    # Filter out null values and zero duration
    df = df.filter(
        pl.col(value_column).is_not_null()
        & (pl.col('_duration_s') > 0)
    )

    # Weighted value
    df = df.with_columns(
        (pl.col(value_column) * pl.col('_duration_s')).alias('_weighted')
    )

    if group_columns:
        result = (
            df
            .group_by(group_columns)
            .agg([
                (pl.col('_weighted').sum() / pl.col('_duration_s').sum()).alias(f'twa_{value_column}'),
                pl.col('_duration_s').sum().alias('total_duration_s'),
                pl.col(value_column).min().alias(f'min_{value_column}'),
                pl.col(value_column).max().alias(f'max_{value_column}'),
                pl.len().alias('interval_count'),
            ])
            .sort(group_columns)
        )
    else:
        total_weighted = df['_weighted'].sum()
        total_duration = df['_duration_s'].sum()
        result = pl.DataFrame({
            f'twa_{value_column}': [total_weighted / total_duration if total_duration > 0 else None],
            'total_duration_s': [total_duration],
            f'min_{value_column}': [df[value_column].min()],
            f'max_{value_column}': [df[value_column].max()],
            'interval_count': [df.height],
        })

    return result


def q2_bucketed_duration_weighted_aggregation(
    intervals: pl.DataFrame,
    value_column: str = 'T3',
    group_columns: list[str] | None = None,
    *,
    region_column: str | None = None,
    provider: str = 'aws',
    timezone: str | None = None,
) -> pl.DataFrame:
    """Q2 extension: duration-weighted average bucketed by day-of-week × hour.

    Splits intervals at hourly boundaries, assigns each sub-interval a
    (dow, hour) label (in local time if region/timezone is provided),
    then computes TWA grouped by [group_columns..., dow, hour].

    Args:
        intervals: Interval DataFrame with 'From', 'To', and value columns.
        value_column: Column to aggregate (e.g. 'T3', 'SpotPrice').
        group_columns: Categorical grouping columns (e.g. ['Region']).
        region_column: Column containing cloud region for per-region
            timezone conversion.
        provider: Provider id for timezone lookup ('aws', 'azure').
        timezone: Fixed IANA timezone applied to all rows (overrides
            region-based lookup).

    Returns:
        DataFrame with columns: [group_columns..., dow, hour, twa_{value},
        total_duration_s, min_{value}, max_{value}, interval_count].
        dow: 1=Mon..7=Sun (ISO weekday).
        hour: 0..23 in local time.
    """
    from vivace_olap.core.temporal_buckets import PROVIDER_REGION_TZ

    if timezone is not None:
        # Fixed timezone: split at local boundaries, then label
        split = split_intervals_hourly(intervals, timezone=timezone)
        split = add_temporal_bucket_columns(split, timezone=timezone)
    elif region_column is not None:
        # Per-region: split + label each region at its own local boundaries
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
        # UTC fallback
        split = split_intervals_hourly(intervals)
        split = add_temporal_bucket_columns(split)

    # Standard Q2 TWA with temporal bucket columns added to grouping
    bucket_groups = (group_columns or []) + ['dow', 'hour']
    return q2_duration_weighted_aggregation(split, value_column, bucket_groups)


def q3_i_intersection_windows(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    cond_a_column: str = 'SpotPrice',
    cond_a_threshold: float = 0.05,
    cond_a_op: str = 'lt',
    cond_b_column: str = 'SPS',
    cond_b_threshold: float = 3,
    cond_b_op: str = 'ge',
) -> pl.DataFrame:
    """Q3-I: Same-base conjunction of two temporal predicates.

    Returns intervals where BOTH conditions hold simultaneously.

    Optimization: This is valid only on event-aligned base intervals:
    both predicates must be evaluated on the same [From, To) partition,
    which holds for columns tracked by change detection and emitted as
    full-state CP rows. Under that condition, intersection = AND filter.
    """
    mask_a = _build_mask(cond_a_column, cond_a_threshold, cond_a_op)
    mask_b = _build_mask(cond_b_column, cond_b_threshold, cond_b_op)
    return intervals.filter(mask_a & mask_b)


def q3_u_union_windows(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    cond_a_column: str = 'SpotPrice',
    cond_a_threshold: float = 0.05,
    cond_a_op: str = 'lt',
    cond_b_column: str = 'SPS',
    cond_b_threshold: float = 3,
    cond_b_op: str = 'ge',
) -> pl.DataFrame:
    """Q3-U: Same-base disjunction of two temporal predicates.

    Returns intervals where EITHER condition holds.

    Optimization: This is valid only on event-aligned base intervals:
    both predicates must be evaluated on the same [From, To) partition,
    which holds for columns tracked by change detection and emitted as
    full-state CP rows. Under that condition, union = OR filter, then
    adjacent intervals with the same PK can be coalesced.
    """
    mask_a = _build_mask(cond_a_column, cond_a_threshold, cond_a_op)
    mask_b = _build_mask(cond_b_column, cond_b_threshold, cond_b_op)
    filtered = intervals.filter(mask_a | mask_b)

    # Merge adjacent/overlapping intervals per PK
    return _merge_adjacent(filtered, pk_columns)


def q3_d_difference_windows(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    cond_a_column: str = 'SpotPrice',
    cond_a_threshold: float = 0.05,
    cond_a_op: str = 'lt',
    cond_b_column: str = 'SPS',
    cond_b_threshold: float = 3,
    cond_b_op: str = 'ge',
) -> pl.DataFrame:
    """Q3-D: Same-base difference A minus B.

    Returns intervals where condition A holds but NOT condition B.

    Optimization: This is valid only on event-aligned base intervals:
    both predicates must be evaluated on the same [From, To) partition,
    which holds for columns tracked by change detection and emitted as
    full-state CP rows. Under that condition, difference = A AND NOT B.
    """
    mask_a = _build_mask(cond_a_column, cond_a_threshold, cond_a_op)
    mask_b = _build_mask(cond_b_column, cond_b_threshold, cond_b_op)
    return intervals.filter(mask_a & ~mask_b)


def _build_mask(column: str, threshold: float, op: str) -> pl.Expr:
    """Build a Polars filter expression."""
    if op == 'lt':
        return pl.col(column) < threshold
    elif op == 'gt':
        return pl.col(column) > threshold
    elif op == 'le':
        return pl.col(column) <= threshold
    elif op == 'ge':
        return pl.col(column) >= threshold
    elif op == 'eq':
        return pl.col(column) == threshold
    else:
        raise ValueError(f"Unknown op: {op}")


def _build_row_predicate(threshold: float, op: str):
    if op == 'lt':
        return lambda value: value is not None and value < threshold
    elif op == 'gt':
        return lambda value: value is not None and value > threshold
    elif op == 'le':
        return lambda value: value is not None and value <= threshold
    elif op == 'ge':
        return lambda value: value is not None and value >= threshold
    elif op == 'eq':
        return lambda value: value is not None and value == threshold
    else:
        raise ValueError(f"Unknown op: {op}")


def _merge_adjacent(df: pl.DataFrame, pk_columns: list[str]) -> pl.DataFrame:
    """Coalesce adjacent/overlapping intervals per PK.

    Two intervals are adjacent if one's To equals the next's From.
    Uses gap detection to assign group IDs, then aggregates.
    """
    sorted_df = df.sort(pk_columns + ['From'])

    # Detect gaps: where From != previous To for same PK
    sorted_df = sorted_df.with_columns(
        pl.col('To').shift(1).over(pk_columns).alias('_prev_to')
    )
    sorted_df = sorted_df.with_columns(
        (pl.col('_prev_to').is_null() | (pl.col('From') != pl.col('_prev_to')))
        .cast(pl.Int32)
        .cum_sum()
        .over(pk_columns)
        .alias('_group')
    )

    # Merge: min(From), max(To) per group
    result = (
        sorted_df
        .group_by(pk_columns + ['_group'])
        .agg([
            pl.col('From').min(),
            pl.col('To').max(),
        ])
        .drop('_group')
        .sort(pk_columns + ['From'])
    )

    return result


def _merge_adjacent_with_values(
    df: pl.DataFrame,
    key_columns: list[str],
    value_columns: list[str],
) -> pl.DataFrame:
    """Coalesce adjacent intervals when key and carried values stay identical."""
    sorted_df = df.sort(key_columns + ['From'])
    sorted_df = sorted_df.with_columns(
        pl.col('To').shift(1).over(key_columns).alias('_prev_to')
    )

    same_value_expr = pl.lit(True)
    for column in value_columns:
        same_value_expr = same_value_expr & (pl.col(column) == pl.col(f'_prev_{column}'))
        sorted_df = sorted_df.with_columns(
            pl.col(column).shift(1).over(key_columns).alias(f'_prev_{column}')
        )

    sorted_df = sorted_df.with_columns(
        (
            pl.col('_prev_to').is_null()
            | (pl.col('From') != pl.col('_prev_to'))
            | ~same_value_expr
        )
        .cast(pl.Int32)
        .cum_sum()
        .over(key_columns)
        .alias('_group')
    )

    result = (
        sorted_df
        .group_by(key_columns + ['_group'])
        .agg(
            [pl.col('From').min(), pl.col('To').max()]
            + [pl.col(column).first() for column in value_columns]
        )
        .drop('_group')
        .sort(key_columns + ['From'])
    )

    drop_cols = ['_prev_to'] + [f'_prev_{column}' for column in value_columns]
    existing_drop = [column for column in drop_cols if column in result.columns]
    return result.drop(existing_drop) if existing_drop else result


def count_timeline_from_intervals(
    filtered_intervals: pl.DataFrame,
    group_column: str = 'Region',
) -> pl.DataFrame:
    """Build a piecewise-constant count timeline from pre-filtered intervals.

    This is the sweepline core extracted from Q4 for composable use:
    any set of intervals (from Q1, Q3-I, Q3-U, etc.) can be fed in.

    Args:
        filtered_intervals: DataFrame with at least [group_column, From, To].
            Typically the output of q1_predicate_windows or q3_*_windows.
        group_column: Column to group counts by.

    Returns:
        DataFrame[group_column, From, To, count] — coalesced step function
        where count is the number of simultaneously active intervals per group.
    """
    delta_events = count_delta_events_from_intervals(filtered_intervals, group_column)
    return count_timeline_from_delta_events(delta_events, group_column)


def threshold_count_timeline(
    timeline: pl.DataFrame,
    count_threshold: int,
    group_column: str = 'Region',
) -> pl.DataFrame:
    """Filter a count timeline to segments where count > threshold, then coalesce.

    The output is again a [group, From, To, count] DataFrame, which can be
    fed into q2_duration_weighted_aggregation for TWA-of-count analysis.

    Args:
        timeline: DataFrame[group_column, From, To, count] from count_timeline_from_intervals.
        count_threshold: Keep only segments where count > this value.
        group_column: Grouping column name.

    Returns:
        Coalesced DataFrame[group_column, From, To, count].
    """
    if timeline.height == 0:
        return timeline
    return _merge_adjacent_with_values(
        timeline.filter(pl.col('count') > count_threshold),
        [group_column],
        ['count'],
    )


def q4_full_count_timeline(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    group_column: str = 'Region',
    value_column: str = 'SpotPrice',
    value_threshold: float = 0.05,
    value_op: str = 'lt',
) -> pl.DataFrame:
    """Build the full Q4 step-function count timeline before thresholding.

    Convenience wrapper: applies Q1 predicate filter, then sweepline.
    Equivalent to ``count_timeline_from_intervals(q1_predicate_windows(...), group_column)``.

    Returns coalesced `[group, From, To, count]` step intervals.
    """
    predicate = _build_mask(value_column, value_threshold, value_op)
    timeline = count_step_timeline_lazy(
        intervals.lazy().filter(predicate),
        group_column,
        drop_zero_counts=False,
    )
    return coalesce_step_timeline_lazy(
        timeline,
        key_columns=[group_column],
        value_columns=["count"],
    ).collect(engine="streaming")


def q4_count_timeline(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    group_column: str = 'Region',
    value_column: str = 'SpotPrice',
    value_threshold: float = 0.05,
    value_op: str = 'lt',
    count_threshold: int = 100,
) -> pl.DataFrame:
    """Q4: Count timeline threshold query.

    Convenience wrapper: Q1 filter → sweepline → threshold.
    Equivalent to ``threshold_count_timeline(q4_full_count_timeline(...), count_threshold)``.
    """
    predicate = _build_mask(value_column, value_threshold, value_op)
    timeline = count_step_timeline_lazy(
        intervals.lazy().filter(predicate),
        group_column,
        count_threshold=count_threshold,
        drop_zero_counts=True,
    )
    return coalesce_step_timeline_lazy(
        timeline,
        key_columns=[group_column],
        value_columns=["count"],
    ).collect(engine="streaming")


if __name__ == '__main__':
    import argparse
    import time

    from vivace_olap.core.config import resolve_dataset_spec, resolve_query_spec
    from vivace_olap.core.interval import build_intervals

    parser = argparse.ArgumentParser(description='Run temporal OLAP queries')
    parser.add_argument('query', choices=['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4', 'all'])
    parser.add_argument('--dataset', default='aws')
    parser.add_argument('--provider', help='Deprecated alias for --dataset')
    parser.add_argument('--query-spec', default=None)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--instance-type', nargs='*')
    parser.add_argument('--region', nargs='*')
    args = parser.parse_args()

    dataset_id = args.provider or args.dataset
    dataset_spec = resolve_dataset_spec(dataset_id)
    query_spec = resolve_query_spec(dataset_spec, args.query_spec)
    pk_columns = list(dataset_spec.pk_columns)

    print(f"Building intervals for {dataset_spec.id} [{args.start}, {args.end}]...")
    t0 = time.perf_counter()
    intervals = build_intervals(
        dataset=dataset_spec,
        start=args.start,
        end=args.end,
        instance_types=args.instance_type,
        regions=args.region,
    )
    t_build = time.perf_counter() - t0
    print(f"  → {intervals.height} intervals in {t_build:.2f}s")

    cond_b = {
        'cond_b_column': query_spec.secondary_condition_column,
        'cond_b_threshold': query_spec.secondary_condition_threshold,
        'cond_b_op': query_spec.secondary_condition_op,
    }

    queries_to_run = ['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4'] if args.query == 'all' else [args.query]

    for q in queries_to_run:
        t0 = time.perf_counter()
        if q == 'q1':
            result = q1_predicate_windows(
                intervals,
                query_spec.selection_column,
                query_spec.selection_threshold,
                query_spec.selection_op,
            )
            desc = f"{query_spec.selection_column} {query_spec.selection_op} {query_spec.selection_threshold}"
        elif q == 'q2':
            result = q2_duration_weighted_aggregation(intervals, query_spec.aggregation_value_column, [query_spec.group_column])
            desc = f"TWA {query_spec.aggregation_value_column} by {query_spec.group_column}"
        elif q == 'q3_i':
            result = q3_i_intersection_windows(
                intervals,
                pk_columns,
                query_spec.selection_column,
                query_spec.selection_threshold,
                query_spec.selection_op,
                **cond_b,
            )
            desc = (
                f"{query_spec.selection_column} {query_spec.selection_op} {query_spec.selection_threshold} "
                f"AND {cond_b['cond_b_column']} {cond_b['cond_b_op']} {cond_b['cond_b_threshold']}"
            )
        elif q == 'q3_u':
            result = q3_u_union_windows(
                intervals,
                pk_columns,
                query_spec.selection_column,
                query_spec.selection_threshold,
                query_spec.selection_op,
                **cond_b,
            )
            desc = (
                f"{query_spec.selection_column} {query_spec.selection_op} {query_spec.selection_threshold} "
                f"OR {cond_b['cond_b_column']} {cond_b['cond_b_op']} {cond_b['cond_b_threshold']}"
            )
        elif q == 'q3_d':
            result = q3_d_difference_windows(
                intervals,
                pk_columns,
                query_spec.selection_column,
                query_spec.selection_threshold,
                query_spec.selection_op,
                **cond_b,
            )
            desc = (
                f"{query_spec.selection_column} {query_spec.selection_op} {query_spec.selection_threshold} "
                f"AND NOT ({cond_b['cond_b_column']} {cond_b['cond_b_op']} {cond_b['cond_b_threshold']})"
            )
        elif q == 'q4':
            result = q4_count_timeline(
                intervals,
                pk_columns,
                query_spec.group_column,
                query_spec.aggregation_value_column,
                query_spec.aggregation_value_threshold,
                query_spec.aggregation_value_op,
                query_spec.count_threshold,
            )
            desc = (
                f"{query_spec.group_column} with >{query_spec.count_threshold} rows where "
                f"{query_spec.aggregation_value_column} {query_spec.aggregation_value_op} "
                f"{query_spec.aggregation_value_threshold}"
            )

        elapsed = time.perf_counter() - t0
        print(f"\n{q.upper()} [{desc}]: {result.height} rows in {elapsed:.3f}s")
        print(result.head(5))
