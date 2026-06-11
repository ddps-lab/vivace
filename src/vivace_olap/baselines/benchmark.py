"""Benchmark: VIVACE intervals vs snapshot reconstruction vs full snapshots.

Compares three approaches for temporal OLAP over VIVACE CP/AP data:
  1. Interval-OLAP: CP → intervals → OLAP queries (our approach)
  2. Snapshot-Reconstruct: Expand intervals to slot-grid or observed-event snapshots
  3. DuckDB full snapshots: scan dense raw monthly parquet, then intervalize

The key insight: Interval-OLAP scales with the number of *changes*,
while Snapshot-Reconstruct scales with PK_count × time_slots.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import duckdb
import polars as pl

from vivace_olap.core.comparison import (
    compare_q2_aggregates,
    compare_q4_threshold_results,
    dataframes_equal_exact,
    difference_diagnostics,
    max_abs_diff_by_key,
)
from vivace_olap.core.config import (
    DatasetSpec,
    QuerySpec,
    resolve_dataset_spec,
    resolve_query_spec,
)
from vivace_olap.baselines.full_snapshot_baseline import build_full_snapshot_intervals
from vivace_olap.core.interval import build_intervals
from vivace_olap.baselines.manual_sql_baseline import (
    build_manual_sql_context,
    build_manual_sql_intervals,
    execute_materialized_interval_queries_timed,
    execute_materialized_manual_sql_queries_timed,
    execute_manual_sql_query,
)
from vivace_olap.core.queries import (
    q1_predicate_windows,
    q2_duration_weighted_aggregation,
    q3_i_intersection_windows,
    q3_u_union_windows,
    q3_d_difference_windows,
    q4_count_timeline,
)


def _build_mask(column: str, threshold: float, op: str) -> pl.Expr:
    if op == 'lt':
        return pl.col(column) < threshold
    if op == 'gt':
        return pl.col(column) > threshold
    if op == 'le':
        return pl.col(column) <= threshold
    if op == 'ge':
        return pl.col(column) >= threshold
    if op == 'eq':
        return pl.col(column) == threshold
    raise ValueError(f"Unknown op: {op}")


def _snapshot_reconstruct(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    start_dt: datetime,
    end_dt: datetime,
    slot_minutes: int = 10,
    mode: str = 'slot_grid',
) -> pl.DataFrame:
    """Reconstruct full snapshots from intervals at each time slot.

    For each interval [From, To), generate a row for every time slot
    that falls within it. This simulates the naive approach of storing
    one row per (PK, time_slot).

    Returns a DataFrame with one row per (PK, slot).
    """
    if mode == 'slot_grid':
        return _snapshot_reconstruct_slot_grid(intervals, pk_columns, start_dt, end_dt, slot_minutes)
    if mode == 'observed_events':
        return _snapshot_reconstruct_observed_events(intervals, pk_columns, start_dt, end_dt)
    raise ValueError(f"Unknown snapshot reconstruction mode: {mode}")


def _snapshot_reconstruct_slot_grid(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    start_dt: datetime,
    end_dt: datetime,
    slot_minutes: int = 10,
) -> pl.DataFrame:
    """Reconstruct dense snapshots on a shared fixed-duration slot grid."""
    slot_seconds = slot_minutes * 60

    # Expand each interval onto the global slot grid anchored at start_dt.
    # A slot exists at t = start_dt + k * slot_seconds and is included when
    # From <= t < To. This matches a dense snapshot table sampled on a
    # shared time axis instead of per-interval local stepping.
    result = (
        intervals.lazy()
        .with_columns(
            ((pl.col('From') - pl.lit(start_dt)).dt.total_seconds())
            .cast(pl.Int64)
            .alias('_from_offset_s'),
            ((pl.col('To') - pl.lit(start_dt)).dt.total_seconds())
            .cast(pl.Int64)
            .alias('_to_offset_s'),
        )
        .with_columns(
            ((pl.col('_from_offset_s') + slot_seconds - 1) // slot_seconds)
            .clip(lower_bound=0)
            .alias('_slot_start_idx'),
            ((pl.col('_to_offset_s') + slot_seconds - 1) // slot_seconds)
            .clip(lower_bound=0)
            .alias('_slot_end_idx'),
        )
        .with_columns(
            pl.int_ranges(pl.col('_slot_start_idx'), pl.col('_slot_end_idx')).alias('_slot_idx')
        )
        .explode('_slot_idx')
        .with_columns(
            (pl.lit(start_dt) + pl.duration(seconds=pl.col('_slot_idx') * slot_seconds))
            .alias('_slot'),
        )
        .with_columns(
            pl.when(pl.col('_slot') + pl.duration(seconds=slot_seconds) > pl.lit(end_dt))
            .then(pl.lit(end_dt))
            .otherwise(pl.col('_slot') + pl.duration(seconds=slot_seconds))
            .alias('_next_slot'),
        )
        .filter(pl.col('_slot') < pl.col('To'))
        .with_columns(
            ((pl.col('_next_slot') - pl.col('_slot')).dt.total_seconds())
            .cast(pl.Int64)
            .alias('_duration_s')
        )
        .drop(['_from_offset_s', '_to_offset_s', '_slot_start_idx', '_slot_end_idx', '_slot_idx'])
        .collect(engine='streaming')
    )

    return result


def _snapshot_reconstruct_observed_events(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    start_dt: datetime,
    end_dt: datetime,
) -> pl.DataFrame:
    """Reconstruct snapshots on the observed global event-time grid.

    The slot boundaries are the unique interval boundaries observed in the
    intervalized data itself. This preserves exact event times instead of
    quantizing them onto a fixed slot duration.
    """
    if intervals.height == 0:
        return intervals.head(0).with_columns(
            pl.lit(None, dtype=pl.Datetime('us', 'UTC')).alias('_slot'),
            pl.lit(None, dtype=pl.Datetime('us', 'UTC')).alias('_next_slot'),
            pl.lit(None, dtype=pl.Int64).alias('_duration_s'),
        )

    boundaries = (
        pl.concat(
            [
                intervals.select(pl.col('From').alias('_boundary')),
                intervals.select(pl.col('To').alias('_boundary')),
                pl.DataFrame({'_boundary': [start_dt, end_dt]}),
            ],
            how='vertical',
        )
        .unique()
        .filter((pl.col('_boundary') >= pl.lit(start_dt)) & (pl.col('_boundary') <= pl.lit(end_dt)))
        .sort('_boundary')
        .with_row_index('_boundary_idx')
    )

    slot_boundaries = (
        boundaries
        .with_columns(
            pl.col('_boundary').shift(-1).alias('_next_slot'),
        )
        .filter(pl.col('_next_slot').is_not_null())
        .rename({'_boundary': '_slot'})
        .with_columns(
            ((pl.col('_next_slot') - pl.col('_slot')).dt.total_seconds())
            .cast(pl.Int64)
            .alias('_duration_s')
        )
        .select(['_boundary_idx', '_slot', '_next_slot', '_duration_s'])
    )

    boundary_index = boundaries.select(['_boundary', '_boundary_idx'])

    return (
        intervals.lazy()
        .join(
            boundary_index.lazy().rename({'_boundary': 'From', '_boundary_idx': '_slot_start_idx'}),
            on='From',
            how='left',
        )
        .join(
            boundary_index.lazy().rename({'_boundary': 'To', '_boundary_idx': '_slot_end_idx'}),
            on='To',
            how='left',
        )
        .with_columns(
            pl.int_ranges(pl.col('_slot_start_idx'), pl.col('_slot_end_idx')).alias('_boundary_idx')
        )
        .explode('_boundary_idx')
        .join(slot_boundaries.lazy(), on='_boundary_idx', how='left')
        .drop(['_slot_start_idx', '_slot_end_idx', '_boundary_idx'])
        .collect(engine='streaming')
    )


def _snapshot_q1(snapshots: pl.DataFrame, column: str, threshold: float) -> pl.DataFrame:
    """Q1 on snapshots: simple filter."""
    return snapshots.filter(pl.col(column) < threshold)


def _snapshot_filter(
    snapshots: pl.DataFrame,
    column: str,
    threshold: float,
    op: str,
) -> pl.DataFrame:
    """Generic condition filter on snapshot rows."""
    return snapshots.filter(_build_mask(column, threshold, op))


def _snapshot_q2(
    snapshots: pl.DataFrame,
    value_column: str,
    group_columns: list[str],
) -> pl.DataFrame:
    """Q2 on snapshots: duration-weighted average over reconstructed segments."""
    weighted = (
        snapshots
        .filter(
            pl.col(value_column).is_not_null()
            & (pl.col('_duration_s') > 0)
        )
        .with_columns(
            (pl.col(value_column) * pl.col('_duration_s')).alias('_weighted'),
        )
    )
    min_column = f'min_{value_column}'
    max_column = f'max_{value_column}'

    if group_columns:
        return (
            weighted
            .group_by(group_columns)
            .agg([
                (pl.col('_weighted').sum() / pl.col('_duration_s').sum()).alias(f'twa_{value_column}'),
                pl.col('_duration_s').sum().alias('total_duration_s'),
                pl.col(value_column).min().alias(min_column),
                pl.col(value_column).max().alias(max_column),
                pl.len().alias('slot_count'),
            ])
            .sort(group_columns)
        )
    else:
        return pl.DataFrame({
            f'twa_{value_column}': [weighted['_weighted'].sum() / weighted['_duration_s'].sum() if weighted.height > 0 else None],
            'total_duration_s': [weighted['_duration_s'].sum() if weighted.height > 0 else 0],
            min_column: [weighted[value_column].min() if weighted.height > 0 else None],
            max_column: [weighted[value_column].max() if weighted.height > 0 else None],
            'slot_count': [weighted.height],
        })


def _snapshot_rows_to_intervals(
    snapshots: pl.DataFrame,
    pk_columns: list[str],
    end_dt: datetime | None = None,
    slot_minutes: int | None = None,
) -> pl.DataFrame:
    """Collapse slot rows back into coalesced [From, To) intervals per PK."""
    if snapshots.height == 0:
        schema = {col: snapshots.schema[col] for col in pk_columns if col in snapshots.columns}
        schema['From'] = pl.Datetime('us', 'UTC')
        schema['To'] = pl.Datetime('us', 'UTC')
        return pl.DataFrame(schema=schema)

    if '_next_slot' in snapshots.columns:
        to_expr = pl.col('_next_slot')
    else:
        if end_dt is None or slot_minutes is None:
            raise ValueError("end_dt and slot_minutes are required when snapshots lack _next_slot")
        slot_duration = timedelta(minutes=slot_minutes)
        to_expr = (
            pl.when(pl.col('_slot') + slot_duration > pl.lit(end_dt))
            .then(pl.lit(end_dt))
            .otherwise(pl.col('_slot') + slot_duration)
        )

    with_bounds = snapshots.select(
        pk_columns
        + [
            pl.col('_slot').alias('From'),
            to_expr.alias('To'),
        ]
    )

    sorted_df = with_bounds.sort(pk_columns + ['From'])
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

    return (
        sorted_df
        .group_by(pk_columns + ['_group'])
        .agg([
            pl.col('From').min(),
            pl.col('To').max(),
        ])
        .drop('_group')
        .sort(pk_columns + ['From'])
    )


def _snapshot_q4(
    snapshots: pl.DataFrame,
    group_column: str,
    value_column: str,
    value_threshold: float,
    count_threshold: int,
) -> pl.DataFrame:
    """Q4 on snapshots: count PKs per group per slot, filter by threshold."""
    filtered = snapshots.filter(pl.col(value_column) < value_threshold)
    counts = (
        filtered
        .group_by([group_column, '_slot', '_next_slot'])
        .agg(pl.len().alias('count'))
        .filter(pl.col('count') > count_threshold)
        .sort([group_column, '_slot', '_next_slot'])
    )
    return counts


def _snapshot_q4_to_intervals(
    counts: pl.DataFrame,
    group_column: str,
    end_dt: datetime | None = None,
    slot_minutes: int | None = None,
) -> pl.DataFrame:
    """Collapse per-slot threshold counts into [From, To) intervals."""
    if counts.height == 0:
        return pl.DataFrame(
            schema={
                group_column: pl.String,
                'From': pl.Datetime('us', 'UTC'),
                'To': pl.Datetime('us', 'UTC'),
                'count': pl.Int64,
            }
        )

    if '_next_slot' in counts.columns:
        to_expr = pl.col('_next_slot')
    else:
        if end_dt is None or slot_minutes is None:
            raise ValueError("end_dt and slot_minutes are required when counts lack _next_slot")
        slot_duration = timedelta(minutes=slot_minutes)
        to_expr = (
            pl.when(pl.col('_slot') + slot_duration > pl.lit(end_dt))
            .then(pl.lit(end_dt))
            .otherwise(pl.col('_slot') + slot_duration)
        )

    with_bounds = counts.select(
        [
            pl.col(group_column),
            pl.col('_slot').alias('From'),
            to_expr.alias('To'),
            pl.col('count'),
        ]
    )

    sorted_df = with_bounds.sort([group_column, 'From'])
    sorted_df = sorted_df.with_columns(
        pl.col('To').shift(1).over(group_column).alias('_prev_to'),
        pl.col('count').shift(1).over(group_column).alias('_prev_count'),
    )
    sorted_df = sorted_df.with_columns(
        (
            pl.col('_prev_to').is_null()
            | (pl.col('From') != pl.col('_prev_to'))
            | (pl.col('count') != pl.col('_prev_count'))
        )
        .cast(pl.Int32)
        .cum_sum()
        .over(group_column)
        .alias('_group')
    )

    return (
        sorted_df
        .group_by([group_column, '_group'])
        .agg([
            pl.col('From').min(),
            pl.col('To').max(),
            pl.col('count').first(),
        ])
        .drop('_group')
        .sort([group_column, 'From'])
    )


def _iter_time_chunks(
    start_dt: datetime,
    end_dt: datetime,
    *,
    chunk_days: int,
):
    """Yield contiguous [start, end) windows covering the query range."""
    if chunk_days <= 0:
        raise ValueError("chunk_days must be > 0")

    current = start_dt
    step = timedelta(days=chunk_days)
    while current < end_dt:
        chunk_end = min(end_dt, current + step)
        yield current, chunk_end
        current = chunk_end


def _slice_intervals_for_window(
    intervals: pl.DataFrame,
    window_start: datetime,
    window_end: datetime,
) -> pl.DataFrame:
    """Return intervals overlapping a window, trimmed to window bounds."""
    return (
        intervals
        .filter((pl.col('From') < pl.lit(window_end)) & (pl.col('To') > pl.lit(window_start)))
        .with_columns(
            pl.when(pl.col('From') < pl.lit(window_start))
            .then(pl.lit(window_start))
            .otherwise(pl.col('From'))
            .alias('From'),
            pl.when(pl.col('To') > pl.lit(window_end))
            .then(pl.lit(window_end))
            .otherwise(pl.col('To'))
            .alias('To'),
        )
        .filter(pl.col('From') < pl.col('To'))
    )


def _coalesce_interval_results(
    intervals: pl.DataFrame,
    key_columns: list[str],
    *,
    value_columns: list[str] | None = None,
) -> pl.DataFrame:
    """Merge adjacent intervals, optionally requiring equal payload values."""
    value_columns = value_columns or []
    if intervals.height == 0:
        schema = {column: intervals.schema[column] for column in key_columns if column in intervals.columns}
        schema['From'] = pl.Datetime('us', 'UTC')
        schema['To'] = pl.Datetime('us', 'UTC')
        for column in value_columns:
            if column in intervals.columns:
                schema[column] = intervals.schema[column]
        return pl.DataFrame(schema=schema)

    sorted_df = intervals.sort(key_columns + ['From'])
    exprs: list[pl.Expr] = [pl.col('To').shift(1).over(key_columns).alias('_prev_to')]
    for column in value_columns:
        exprs.append(pl.col(column).shift(1).over(key_columns).alias(f'_prev_{column}'))
    sorted_df = sorted_df.with_columns(exprs)

    new_group = pl.col('_prev_to').is_null() | (pl.col('From') != pl.col('_prev_to'))
    for column in value_columns:
        new_group = new_group | (pl.col(column) != pl.col(f'_prev_{column}'))

    sorted_df = sorted_df.with_columns(
        new_group.cast(pl.Int32).cum_sum().over(key_columns).alias('_group')
    )

    return (
        sorted_df
        .group_by(key_columns + ['_group'])
        .agg(
            [pl.col('From').min(), pl.col('To').max()]
            + [pl.col(column).first() for column in value_columns]
        )
        .drop('_group')
        .sort(key_columns + ['From'])
    )


def _snapshot_q2_partials(
    snapshots: pl.DataFrame,
    value_column: str,
    group_columns: list[str],
) -> pl.DataFrame:
    """Aggregate per-chunk weighted sums for exact cross-chunk TWA merge."""
    weighted = (
        snapshots
        .filter(
            pl.col(value_column).is_not_null()
            & (pl.col('_duration_s') > 0)
        )
        .with_columns(
            (pl.col(value_column) * pl.col('_duration_s')).alias('_weighted')
        )
    )

    if not group_columns:
        return pl.DataFrame(
            {
                '_weighted_sum': [weighted['_weighted'].sum() if weighted.height > 0 else 0.0],
                'total_duration_s': [weighted['_duration_s'].sum() if weighted.height > 0 else 0],
                f'min_{value_column}': [weighted[value_column].min() if weighted.height > 0 else None],
                f'max_{value_column}': [weighted[value_column].max() if weighted.height > 0 else None],
                'slot_count': [weighted.height],
            }
        )

    return (
        weighted
        .group_by(group_columns)
        .agg(
            [
                pl.col('_weighted').sum().alias('_weighted_sum'),
                pl.col('_duration_s').sum().alias('total_duration_s'),
                pl.col(value_column).min().alias(f'min_{value_column}'),
                pl.col(value_column).max().alias(f'max_{value_column}'),
                pl.len().alias('slot_count'),
            ]
        )
        .sort(group_columns)
    )


def _finalize_snapshot_q2_partials(
    partials: pl.DataFrame,
    value_column: str,
    group_columns: list[str],
) -> pl.DataFrame:
    """Finalize exact TWA after concatenating per-chunk partial aggregates."""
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
            schema['slot_count'] = pl.Int64
            return pl.DataFrame(schema=schema)
        return pl.DataFrame(
            {
                twa_column: [None],
                'total_duration_s': [0],
                min_column: [None],
                max_column: [None],
                'slot_count': [0],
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
                'slot_count': [partials['slot_count'].sum()],
            }
        )

    return (
        partials
        .group_by(group_columns)
        .agg(
            [
                pl.col('_weighted_sum').sum().alias('_weighted_sum'),
                pl.col('total_duration_s').sum().alias('total_duration_s'),
                pl.col(min_column).min().alias(min_column),
                pl.col(max_column).max().alias(max_column),
                pl.col('slot_count').sum().alias('slot_count'),
            ]
        )
        .with_columns(
            (pl.col('_weighted_sum') / pl.col('total_duration_s')).alias(twa_column)
        )
        .select(group_columns + [twa_column, 'total_duration_s', min_column, max_column, 'slot_count'])
        .sort(group_columns)
    )


def _interval_q2_partials(
    intervals: pl.DataFrame,
    value_column: str,
    group_columns: list[str],
) -> pl.DataFrame:
    """Aggregate per-chunk weighted sums for exact cross-chunk interval TWA merge."""
    weighted = (
        intervals
        .with_columns(
            (pl.col('To') - pl.col('From')).dt.total_seconds().alias('_duration_s')
        )
        .filter(
            pl.col(value_column).is_not_null()
            & (pl.col('_duration_s') > 0)
        )
        .with_columns(
            (pl.col(value_column) * pl.col('_duration_s')).alias('_weighted')
        )
    )

    if not group_columns:
        return pl.DataFrame(
            {
                '_weighted_sum': [weighted['_weighted'].sum() if weighted.height > 0 else 0.0],
                'total_duration_s': [weighted['_duration_s'].sum() if weighted.height > 0 else 0],
                'slot_count': [weighted.height],
                f'min_{value_column}': [weighted[value_column].min() if weighted.height > 0 else None],
                f'max_{value_column}': [weighted[value_column].max() if weighted.height > 0 else None],
            }
        )

    return (
        weighted
        .group_by(group_columns)
        .agg(
            [
                pl.col('_weighted').sum().alias('_weighted_sum'),
                pl.col('_duration_s').sum().alias('total_duration_s'),
                pl.len().alias('slot_count'),
                pl.col(value_column).min().alias(f'min_{value_column}'),
                pl.col(value_column).max().alias(f'max_{value_column}'),
            ]
        )
        .sort(group_columns)
    )


def _finalize_interval_q2_partials(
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


def run_chunked_interval_only(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    query_spec: str | QuerySpec | None = None,
    chunk_days: int = 31,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
) -> dict:
    """Run the VIVACE interval path in bounded-memory chunks and merge exact results."""
    dataset_spec = resolve_dataset_spec(dataset or provider)
    resolved_query_spec = resolve_query_spec(dataset_spec, query_spec)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    pk_columns = list(dataset_spec.pk_columns)
    start_dt = datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end, '%Y-%m-%d').replace(tzinfo=timezone.utc)

    selection_col = resolved_query_spec.selection_column
    selection_thr = resolved_query_spec.selection_threshold
    selection_op = resolved_query_spec.selection_op
    cond_b_col = resolved_query_spec.secondary_condition_column
    cond_b_thr = resolved_query_spec.secondary_condition_threshold
    cond_b_op = resolved_query_spec.secondary_condition_op
    group_col = resolved_query_spec.group_column
    agg_value_col = resolved_query_spec.aggregation_value_column
    agg_value_thr = resolved_query_spec.aggregation_value_threshold
    agg_value_op = resolved_query_spec.aggregation_value_op
    count_thr = resolved_query_spec.count_threshold
    required_interval_columns = sorted(
        {
            selection_col,
            cond_b_col,
            group_col,
            agg_value_col,
        }
    )

    q1_parts: list[pl.DataFrame] = []
    q2_parts: list[pl.DataFrame] = []
    q3_parts: list[pl.DataFrame] = []
    q4_parts: list[pl.DataFrame] = []
    q5_parts: list[pl.DataFrame] = []
    q6_parts: list[pl.DataFrame] = []

    build_time = 0.0
    query_times = {query: 0.0 for query in ['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4']}
    total_interval_rows = 0
    peak_chunk_rows = 0
    peak_chunk_mb = 0.0
    chunk_count = 0

    for chunk_start, chunk_end in _iter_time_chunks(start_dt, end_dt, chunk_days=chunk_days):
        chunk_count += 1
        chunk_start_str = chunk_start.strftime('%Y-%m-%d')
        chunk_end_str = chunk_end.strftime('%Y-%m-%d')

        t0 = time.perf_counter()
        chunk_intervals = build_intervals(
            dataset=dataset_spec,
            start=chunk_start_str,
            end=chunk_end_str,
            instance_types=instance_types,
            regions=regions,
            required_columns=required_interval_columns,
        )
        build_time += time.perf_counter() - t0
        total_interval_rows += chunk_intervals.height
        peak_chunk_rows = max(peak_chunk_rows, chunk_intervals.height)
        peak_chunk_mb = max(peak_chunk_mb, chunk_intervals.estimated_size('mb'))

        t0 = time.perf_counter()
        q1_parts.append(
            q1_predicate_windows(chunk_intervals, selection_col, selection_thr, selection_op)
            .select(pk_columns + ['From', 'To'])
        )
        query_times['q1'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q2_parts.append(_interval_q2_partials(chunk_intervals, agg_value_col, [group_col]))
        query_times['q2'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q3_parts.append(
            q3_i_intersection_windows(
                chunk_intervals,
                pk_columns,
                selection_col,
                selection_thr,
                selection_op,
                cond_b_col,
                cond_b_thr,
                cond_b_op,
            ).select(pk_columns + ['From', 'To'])
        )
        query_times['q3_i'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q4_parts.append(
            q3_u_union_windows(
                chunk_intervals,
                pk_columns,
                selection_col,
                selection_thr,
                selection_op,
                cond_b_col,
                cond_b_thr,
                cond_b_op,
            )
        )
        query_times['q3_u'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q5_parts.append(
            q3_d_difference_windows(
                chunk_intervals,
                pk_columns,
                selection_col,
                selection_thr,
                selection_op,
                cond_b_col,
                cond_b_thr,
                cond_b_op,
            ).select(pk_columns + ['From', 'To'])
        )
        query_times['q3_d'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q6_parts.append(
            q4_count_timeline(
                chunk_intervals,
                pk_columns,
                group_col,
                agg_value_col,
                agg_value_thr,
                agg_value_op,
                count_thr,
            )
        )
        query_times['q4'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q1_result = _coalesce_interval_results(pl.concat(q1_parts, how='vertical'), pk_columns)
    query_times['q1'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q2_result = _finalize_interval_q2_partials(pl.concat(q2_parts, how='vertical'), agg_value_col, [group_col])
    query_times['q2'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_i_result = _coalesce_interval_results(pl.concat(q3_parts, how='vertical'), pk_columns)
    query_times['q3_i'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_u_result = _coalesce_interval_results(pl.concat(q4_parts, how='vertical'), pk_columns)
    query_times['q3_u'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_d_result = _coalesce_interval_results(pl.concat(q5_parts, how='vertical'), pk_columns)
    query_times['q3_d'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q4_result = _coalesce_interval_results(
        pl.concat(q6_parts, how='vertical'),
        [group_col],
        value_columns=['count'],
    )
    query_times['q4'] += time.perf_counter() - t0

    return {
        'dataset_id': dataset_spec.id,
        'query_spec_id': resolved_query_spec.id,
        'interval_execution': 'chunked',
        'build_intervals': {
            'time': build_time,
            'rows': total_interval_rows,
            'chunks': chunk_count,
            'peak_chunk_rows': peak_chunk_rows,
            'peak_chunk_mb': peak_chunk_mb,
        },
        'q1': {'time': query_times['q1'], 'rows': q1_result.height, 'result': q1_result},
        'q2': {'time': query_times['q2'], 'rows': q2_result.height, 'result': q2_result},
        'q3_i': {'time': query_times['q3_i'], 'rows': q3_i_result.height, 'result': q3_i_result},
        'q3_u': {'time': query_times['q3_u'], 'rows': q3_u_result.height, 'result': q3_u_result},
        'q3_d': {'time': query_times['q3_d'], 'rows': q3_d_result.height, 'result': q3_d_result},
        'q4': {'time': query_times['q4'], 'rows': q4_result.height, 'result': q4_result},
        'end_to_end': build_time + sum(query_times.values()),
    }


def run_chunked_snapshot_only(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    query_spec: str | QuerySpec | None = None,
    snapshot_mode: str = 'auto',
    slot_minutes: int = 10,
    chunk_days: int = 31,
    max_snapshot_memory_gb: float | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
) -> dict:
    """Run the snapshot baseline in bounded-memory chunks without building a monolithic interval frame."""
    dataset_spec = resolve_dataset_spec(dataset or provider)
    resolved_query_spec = resolve_query_spec(dataset_spec, query_spec)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    resolved_snapshot_mode = (
        dataset_spec.default_snapshot_mode if snapshot_mode == 'auto' else snapshot_mode
    )

    pk_columns = list(dataset_spec.pk_columns)
    start_dt = datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end, '%Y-%m-%d').replace(tzinfo=timezone.utc)

    selection_col = resolved_query_spec.selection_column
    selection_thr = resolved_query_spec.selection_threshold
    selection_op = resolved_query_spec.selection_op
    cond_b_col = resolved_query_spec.secondary_condition_column
    cond_b_thr = resolved_query_spec.secondary_condition_threshold
    cond_b_op = resolved_query_spec.secondary_condition_op
    group_col = resolved_query_spec.group_column
    agg_value_col = resolved_query_spec.aggregation_value_column
    agg_value_thr = resolved_query_spec.aggregation_value_threshold
    agg_value_op = resolved_query_spec.aggregation_value_op
    count_thr = resolved_query_spec.count_threshold
    required_interval_columns = sorted(
        {
            selection_col,
            cond_b_col,
            group_col,
            agg_value_col,
        }
    )

    q1_parts: list[pl.DataFrame] = []
    q2_partials: list[pl.DataFrame] = []
    q3_parts: list[pl.DataFrame] = []
    q4_parts: list[pl.DataFrame] = []
    q5_parts: list[pl.DataFrame] = []
    q6_parts: list[pl.DataFrame] = []

    build_time = 0.0
    reconstruct_time = 0.0
    query_times = {query: 0.0 for query in ['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4']}
    total_interval_rows = 0
    peak_interval_chunk_rows = 0
    peak_interval_chunk_mb = 0.0
    snapshot_rows_total = 0
    peak_snapshot_chunk_rows = 0
    peak_snapshot_chunk_mb = 0.0
    chunk_count = 0

    mask_a = _build_mask(selection_col, selection_thr, selection_op)
    mask_b = _build_mask(cond_b_col, cond_b_thr, cond_b_op)

    for chunk_start, chunk_end in _iter_time_chunks(start_dt, end_dt, chunk_days=chunk_days):
        chunk_count += 1
        chunk_start_str = chunk_start.strftime('%Y-%m-%d')
        chunk_end_str = chunk_end.strftime('%Y-%m-%d')

        t0 = time.perf_counter()
        chunk_intervals = build_intervals(
            dataset=dataset_spec,
            start=chunk_start_str,
            end=chunk_end_str,
            instance_types=instance_types,
            regions=regions,
            required_columns=required_interval_columns,
        )
        build_time += time.perf_counter() - t0
        total_interval_rows += chunk_intervals.height
        peak_interval_chunk_rows = max(peak_interval_chunk_rows, chunk_intervals.height)
        peak_interval_chunk_mb = max(peak_interval_chunk_mb, chunk_intervals.estimated_size('mb'))

        chunk_unique_pks = chunk_intervals.select(pk_columns).n_unique() if chunk_intervals.height > 0 else 0
        if resolved_snapshot_mode == 'slot_grid':
            chunk_slots = int((chunk_end - chunk_start).total_seconds() / (slot_minutes * 60))
        elif resolved_snapshot_mode == 'observed_events':
            chunk_boundary_count = (
                pl.concat(
                    [
                        chunk_intervals.select(pl.col('From').alias('_boundary')),
                        chunk_intervals.select(pl.col('To').alias('_boundary')),
                        pl.DataFrame({'_boundary': [chunk_start, chunk_end]}),
                    ],
                    how='vertical',
                )
                .unique()
                .height
            ) if chunk_intervals.height > 0 else 2
            chunk_slots = max(chunk_boundary_count - 1, 0)
        else:
            raise ValueError(f"Unknown snapshot mode: {resolved_snapshot_mode}")
        chunk_theoretical_rows = chunk_unique_pks * chunk_slots
        chunk_estimate = _estimate_snapshot_memory_bytes(chunk_intervals, chunk_theoretical_rows)
        chunk_peak_gib = _format_gib(chunk_estimate['peak_bytes'])
        if max_snapshot_memory_gb is not None and chunk_peak_gib > max_snapshot_memory_gb:
            raise MemoryError(
                "Projected chunked snapshot peak "
                f"{chunk_peak_gib:.1f} GiB exceeds limit {max_snapshot_memory_gb:.1f} GiB "
                f"for chunk [{chunk_start.isoformat()}, {chunk_end.isoformat()}]"
            )

        t0 = time.perf_counter()
        snapshots = _snapshot_reconstruct(
            chunk_intervals,
            pk_columns,
            start_dt if resolved_snapshot_mode == 'slot_grid' else chunk_start,
            chunk_end,
            slot_minutes,
            mode=resolved_snapshot_mode,
        )
        reconstruct_time += time.perf_counter() - t0
        snapshot_rows_total += snapshots.height
        peak_snapshot_chunk_rows = max(peak_snapshot_chunk_rows, snapshots.height)
        peak_snapshot_chunk_mb = max(peak_snapshot_chunk_mb, snapshots.estimated_size('mb'))

        t0 = time.perf_counter()
        q1_parts.append(
            _snapshot_rows_to_intervals(
                _snapshot_filter(snapshots, selection_col, selection_thr, selection_op),
                pk_columns,
            )
        )
        query_times['q1'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q2_partials.append(_snapshot_q2_partials(snapshots, agg_value_col, [group_col]))
        query_times['q2'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q3_parts.append(
            _snapshot_rows_to_intervals(
                snapshots.filter(mask_a & mask_b),
                pk_columns,
            )
        )
        query_times['q3_i'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q4_parts.append(_snapshot_rows_to_intervals(snapshots.filter(mask_a | mask_b), pk_columns))
        query_times['q3_u'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q5_parts.append(
            _snapshot_rows_to_intervals(
                snapshots.filter(mask_a & ~mask_b),
                pk_columns,
            )
        )
        query_times['q3_d'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q6_counts = _snapshot_q4(snapshots, group_col, agg_value_col, agg_value_thr, count_thr)
        q6_parts.append(_snapshot_q4_to_intervals(q6_counts, group_col))
        query_times['q4'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q1_result = _coalesce_interval_results(pl.concat(q1_parts, how='vertical'), pk_columns)
    query_times['q1'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q2_result = _finalize_snapshot_q2_partials(pl.concat(q2_partials, how='vertical'), agg_value_col, [group_col])
    query_times['q2'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_i_result = _coalesce_interval_results(pl.concat(q3_parts, how='vertical'), pk_columns)
    query_times['q3_i'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_u_result = _coalesce_interval_results(pl.concat(q4_parts, how='vertical'), pk_columns)
    query_times['q3_u'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_d_result = _coalesce_interval_results(pl.concat(q5_parts, how='vertical'), pk_columns)
    query_times['q3_d'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q4_result = _coalesce_interval_results(
        pl.concat(q6_parts, how='vertical'),
        [group_col],
        value_columns=['count'],
    )
    query_times['q4'] += time.perf_counter() - t0

    return {
        'dataset_id': dataset_spec.id,
        'query_spec_id': resolved_query_spec.id,
        'snapshot_mode': resolved_snapshot_mode,
        'snapshot_execution': 'chunked',
        'build_intervals': {
            'time': build_time,
            'rows': total_interval_rows,
            'chunks': chunk_count,
            'peak_chunk_rows': peak_interval_chunk_rows,
            'peak_chunk_mb': peak_interval_chunk_mb,
        },
        'snapshot_reconstruct': {
            'time': reconstruct_time,
            'rows': snapshot_rows_total,
            'chunks': chunk_count,
            'peak_chunk_rows': peak_snapshot_chunk_rows,
            'peak_chunk_mb': peak_snapshot_chunk_mb,
        },
        'q1': {'time': query_times['q1'], 'rows': q1_result.height, 'result': q1_result},
        'q2': {'time': query_times['q2'], 'rows': q2_result.height, 'result': q2_result},
        'q3_i': {'time': query_times['q3_i'], 'rows': q3_i_result.height, 'result': q3_i_result},
        'q3_u': {'time': query_times['q3_u'], 'rows': q3_u_result.height, 'result': q3_u_result},
        'q3_d': {'time': query_times['q3_d'], 'rows': q3_d_result.height, 'result': q3_d_result},
        'q4': {'time': query_times['q4'], 'rows': q4_result.height, 'result': q4_result},
        'end_to_end': build_time + reconstruct_time + sum(query_times.values()),
    }


def _run_chunked_snapshot_benchmark(
    intervals: pl.DataFrame,
    pk_columns: list[str],
    start_dt: datetime,
    end_dt: datetime,
    *,
    snapshot_mode: str,
    slot_minutes: int,
    chunk_days: int,
    selection_col: str,
    selection_thr: float,
    selection_op: str,
    cond_b_col: str,
    cond_b_thr: float,
    cond_b_op: str,
    group_col: str,
    agg_value_col: str,
    agg_value_thr: float,
    agg_value_op: str,
    count_thr: int,
    memory_budget_gib: float | None = None,
) -> dict:
    """Run the snapshot baseline without materializing the full snapshot table."""
    q1_parts: list[pl.DataFrame] = []
    q2_partials: list[pl.DataFrame] = []
    q3_parts: list[pl.DataFrame] = []
    q4_parts: list[pl.DataFrame] = []
    q5_parts: list[pl.DataFrame] = []
    q6_parts: list[pl.DataFrame] = []

    query_times = {query: 0.0 for query in ['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4']}
    reconstruct_time = 0.0
    snapshot_rows_total = 0
    peak_chunk_rows = 0
    peak_chunk_mb = 0.0
    chunk_count = 0

    mask_a = _build_mask(selection_col, selection_thr, selection_op)
    mask_b = _build_mask(cond_b_col, cond_b_thr, cond_b_op)

    for chunk_start, chunk_end in _iter_time_chunks(start_dt, end_dt, chunk_days=chunk_days):
        chunk_count += 1
        chunk_intervals = _slice_intervals_for_window(intervals, chunk_start, chunk_end)

        chunk_unique_pks = chunk_intervals.select(pk_columns).n_unique() if chunk_intervals.height > 0 else 0
        if snapshot_mode == 'slot_grid':
            chunk_slots = int((chunk_end - chunk_start).total_seconds() / (slot_minutes * 60))
        elif snapshot_mode == 'observed_events':
            chunk_boundary_count = (
                pl.concat(
                    [
                        chunk_intervals.select(pl.col('From').alias('_boundary')),
                        chunk_intervals.select(pl.col('To').alias('_boundary')),
                        pl.DataFrame({'_boundary': [chunk_start, chunk_end]}),
                    ],
                    how='vertical',
                )
                .unique()
                .height
            ) if chunk_intervals.height > 0 else 2
            chunk_slots = max(chunk_boundary_count - 1, 0)
        else:
            raise ValueError(f"Unknown snapshot mode: {snapshot_mode}")
        chunk_theoretical_rows = chunk_unique_pks * chunk_slots
        chunk_estimate = _estimate_snapshot_memory_bytes(chunk_intervals, chunk_theoretical_rows)
        chunk_peak_gib = _format_gib(chunk_estimate['peak_bytes'])
        if memory_budget_gib is not None and chunk_peak_gib > memory_budget_gib:
            raise MemoryError(
                "Projected chunked snapshot peak "
                f"{chunk_peak_gib:.1f} GiB exceeds limit {memory_budget_gib:.1f} GiB "
                f"for chunk [{chunk_start.isoformat()}, {chunk_end.isoformat()}]"
            )

        t0 = time.perf_counter()
        snapshots = _snapshot_reconstruct(
            chunk_intervals,
            pk_columns,
            start_dt if snapshot_mode == 'slot_grid' else chunk_start,
            chunk_end,
            slot_minutes,
            mode=snapshot_mode,
        )
        reconstruct_time += time.perf_counter() - t0
        snapshot_rows_total += snapshots.height
        peak_chunk_rows = max(peak_chunk_rows, snapshots.height)
        peak_chunk_mb = max(peak_chunk_mb, snapshots.estimated_size('mb'))

        t0 = time.perf_counter()
        q1_parts.append(
            _snapshot_rows_to_intervals(
                _snapshot_filter(snapshots, selection_col, selection_thr, selection_op),
                pk_columns,
            )
        )
        query_times['q1'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q2_partials.append(_snapshot_q2_partials(snapshots, agg_value_col, [group_col]))
        query_times['q2'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q3_parts.append(
            _snapshot_rows_to_intervals(
                snapshots.filter(mask_a & mask_b),
                pk_columns,
            )
        )
        query_times['q3_i'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q4_parts.append(_snapshot_rows_to_intervals(snapshots.filter(mask_a | mask_b), pk_columns))
        query_times['q3_u'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q5_parts.append(
            _snapshot_rows_to_intervals(
                snapshots.filter(mask_a & ~mask_b),
                pk_columns,
            )
        )
        query_times['q3_d'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        q6_counts = _snapshot_q4(snapshots, group_col, agg_value_col, agg_value_thr, count_thr)
        q6_parts.append(_snapshot_q4_to_intervals(q6_counts, group_col))
        query_times['q4'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q1_result = _coalesce_interval_results(pl.concat(q1_parts, how='vertical'), pk_columns)
    query_times['q1'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q2_result = _finalize_snapshot_q2_partials(pl.concat(q2_partials, how='vertical'), agg_value_col, [group_col])
    query_times['q2'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_i_result = _coalesce_interval_results(pl.concat(q3_parts, how='vertical'), pk_columns)
    query_times['q3_i'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_u_result = _coalesce_interval_results(pl.concat(q4_parts, how='vertical'), pk_columns)
    query_times['q3_u'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q3_d_result = _coalesce_interval_results(pl.concat(q5_parts, how='vertical'), pk_columns)
    query_times['q3_d'] += time.perf_counter() - t0

    t0 = time.perf_counter()
    q4_result = _coalesce_interval_results(
        pl.concat(q6_parts, how='vertical'),
        [group_col],
        value_columns=['count'],
    )
    query_times['q4'] += time.perf_counter() - t0

    return {
        'reconstruct': {
            'time': reconstruct_time,
            'rows': snapshot_rows_total,
            'chunks': chunk_count,
            'peak_chunk_rows': peak_chunk_rows,
            'peak_chunk_mb': peak_chunk_mb,
        },
        'q1': {'time': query_times['q1'], 'rows': q1_result.height, 'result': q1_result},
        'q2': {'time': query_times['q2'], 'rows': q2_result.height, 'result': q2_result},
        'q3_i': {'time': query_times['q3_i'], 'rows': q3_i_result.height, 'result': q3_i_result},
        'q3_u': {'time': query_times['q3_u'], 'rows': q3_u_result.height, 'result': q3_u_result},
        'q3_d': {'time': query_times['q3_d'], 'rows': q3_d_result.height, 'result': q3_d_result},
        'q4': {'time': query_times['q4'], 'rows': q4_result.height, 'result': q4_result},
    }


def _max_abs_diff_by_key(*args, **kwargs):
    return max_abs_diff_by_key(*args, **kwargs)


def _dataframes_equal_exact(*args, **kwargs):
    return dataframes_equal_exact(*args, **kwargs)


def _difference_diagnostics(*args, **kwargs):
    return difference_diagnostics(*args, **kwargs)


def _estimate_snapshot_memory_bytes(
    intervals: pl.DataFrame,
    theoretical_snapshot_rows: int,
    *,
    snapshot_peak_factor: float = 2.5,
) -> dict[str, float]:
    """Estimate snapshot dataframe size and peak memory during reconstruction.

    The reconstructed snapshot rows retain the interval columns and add
    `_slot`, `_next_slot`, and `_duration_s`. We use the interval row
    footprint as the base and add fixed-width storage for those extra
    columns, then apply a conservative peak factor because Polars
    reconstruction can materialize multiple snapshot-sized intermediates.
    The default is intentionally calibrated above the final dataframe size
    based on the observed AWS 6-month run exceeding 200 GiB peak RSS.
    """
    interval_rows = max(intervals.height, 1)
    interval_bytes = float(intervals.estimated_size('b'))
    interval_row_bytes = interval_bytes / interval_rows

    # Snapshot rows keep the interval columns and add two datetimes plus one int64.
    snapshot_row_bytes = max(interval_row_bytes + 24.0, interval_row_bytes * 1.15)
    snapshot_bytes = theoretical_snapshot_rows * snapshot_row_bytes
    peak_bytes = interval_bytes + (snapshot_bytes * snapshot_peak_factor)

    return {
        'interval_bytes': interval_bytes,
        'interval_row_bytes': interval_row_bytes,
        'snapshot_row_bytes': snapshot_row_bytes,
        'snapshot_bytes': snapshot_bytes,
        'peak_bytes': peak_bytes,
        'snapshot_peak_factor': snapshot_peak_factor,
    }


def _format_gib(byte_count: float) -> float:
    return byte_count / (1024 ** 3)


def run_benchmark(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    query_spec: str | QuerySpec | None = None,
    slot_minutes: int = 10,
    snapshot_mode: str = 'auto',
    snapshot_execution: str = 'auto',
    snapshot_chunk_days: int = 31,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    run_full_snapshot_baseline: bool = True,
    run_manual_sql_baseline: bool = False,
    max_snapshot_memory_gb: float | None = None,
) -> dict:
    """Run the full benchmark comparing Interval-OLAP vs Snapshot-Reconstruct.

    Returns a dict with timing results for each approach and query.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    resolved_query_spec = resolve_query_spec(dataset_spec, query_spec)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    pk_columns = list(dataset_spec.pk_columns)
    exactness_scope_columns = set(pk_columns) | set(dataset_spec.interval_stable_columns)

    start_dt = datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end, '%Y-%m-%d').replace(tzinfo=timezone.utc)

    selection_col = resolved_query_spec.selection_column
    selection_thr = resolved_query_spec.selection_threshold
    selection_op = resolved_query_spec.selection_op
    cond_b_col = resolved_query_spec.secondary_condition_column
    cond_b_thr = resolved_query_spec.secondary_condition_threshold
    cond_b_op = resolved_query_spec.secondary_condition_op
    group_col = resolved_query_spec.group_column
    agg_value_col = resolved_query_spec.aggregation_value_column
    agg_value_thr = resolved_query_spec.aggregation_value_threshold
    agg_value_op = resolved_query_spec.aggregation_value_op
    count_thr = resolved_query_spec.count_threshold
    required_interval_columns = sorted(
        {
            selection_col,
            cond_b_col,
            group_col,
            agg_value_col,
        }
    )

    results = {
        'dataset_id': dataset_spec.id,
        'query_spec_id': resolved_query_spec.id,
    }

    resolved_snapshot_mode = (
        dataset_spec.default_snapshot_mode if snapshot_mode == 'auto' else snapshot_mode
    )
    results['snapshot_mode'] = resolved_snapshot_mode

    # --- Phase 1: Build intervals ---
    print(f"Building intervals for {dataset_spec.id} [{start}, {end}]...")
    t0 = time.perf_counter()
    intervals = build_intervals(
        dataset=dataset_spec,
        start=start,
        end=end,
        instance_types=instance_types,
        regions=regions,
        required_columns=required_interval_columns,
    )
    t_build = time.perf_counter() - t0
    results['build_intervals'] = {
        'time': t_build,
        'rows': intervals.height,
        'cols': intervals.width,
    }
    print(f"  Intervals: {intervals.height:,} rows in {t_build:.3f}s")

    # --- Phase 2: Snapshot reconstruction ---
    unique_pks = intervals.select(pk_columns).n_unique()
    print(f"\n  Unique PKs: {unique_pks:,}")
    if resolved_snapshot_mode == 'slot_grid':
        total_slots = int((end_dt - start_dt).total_seconds() / (slot_minutes * 60))
        theoretical_snapshot_rows = unique_pks * total_slots
        print(f"  Snapshot mode:         slot_grid ({slot_minutes}min)")
        print(f"  Time slots ({slot_minutes}min): {total_slots:,}")
        print(f"  Theoretical snapshot rows: {theoretical_snapshot_rows:,}")
        print(f"  Interval compression ratio: {theoretical_snapshot_rows / max(intervals.height, 1):.1f}x")
    elif resolved_snapshot_mode == 'observed_events':
        boundary_count = (
            pl.concat(
                [
                    intervals.select(pl.col('From').alias('_boundary')),
                    intervals.select(pl.col('To').alias('_boundary')),
                ],
                how='vertical',
            )
            .unique()
            .height
        )
        observed_slots = max(boundary_count - 1, 0)
        theoretical_snapshot_rows = unique_pks * observed_slots
        print("  Snapshot mode:         observed_events")
        print(f"  Observed event slots:  {observed_slots:,}")
        print(f"  Theoretical snapshot rows: {theoretical_snapshot_rows:,}")
        print(f"  Interval compression ratio: {theoretical_snapshot_rows / max(intervals.height, 1):.1f}x")
    else:
        raise ValueError(f"Unknown snapshot mode: {resolved_snapshot_mode}")

    snapshot_estimate = _estimate_snapshot_memory_bytes(intervals, theoretical_snapshot_rows)
    results['snapshot_estimate'] = {
        'theoretical_rows': theoretical_snapshot_rows,
        'snapshot_df_gib': _format_gib(snapshot_estimate['snapshot_bytes']),
        'projected_peak_gib': _format_gib(snapshot_estimate['peak_bytes']),
        'interval_df_gib': _format_gib(snapshot_estimate['interval_bytes']),
        'snapshot_row_bytes': snapshot_estimate['snapshot_row_bytes'],
        'snapshot_peak_factor': snapshot_estimate['snapshot_peak_factor'],
    }
    print(f"  Estimated snapshot DF: {_format_gib(snapshot_estimate['snapshot_bytes']):.1f} GiB")
    print(
        "  Projected peak memory: "
        f"{_format_gib(snapshot_estimate['peak_bytes']):.1f} GiB "
        f"(factor={snapshot_estimate['snapshot_peak_factor']:.1f})"
    )

    if max_snapshot_memory_gb is not None:
        results['snapshot_estimate']['memory_budget_gib'] = max_snapshot_memory_gb

    if snapshot_execution not in {'auto', 'monolithic', 'chunked'}:
        raise ValueError("snapshot_execution must be one of: auto, monolithic, chunked")

    if snapshot_execution == 'auto':
        if (
            max_snapshot_memory_gb is not None
            and (
                results['snapshot_estimate']['projected_peak_gib'] > max_snapshot_memory_gb
                or resolved_snapshot_mode == 'observed_events'
            )
        ):
            resolved_snapshot_execution = 'chunked'
        else:
            resolved_snapshot_execution = 'monolithic'
    else:
        resolved_snapshot_execution = snapshot_execution

    if (
        resolved_snapshot_execution == 'monolithic'
        and max_snapshot_memory_gb is not None
        and results['snapshot_estimate']['projected_peak_gib'] > max_snapshot_memory_gb
    ):
        raise MemoryError(
            "Projected snapshot reconstruction peak "
            f"{results['snapshot_estimate']['projected_peak_gib']:.1f} GiB "
            f"exceeds limit {max_snapshot_memory_gb:.1f} GiB for "
            f"dataset={dataset_spec.id} [{start}, {end}]"
        )

    results['snapshot_execution'] = resolved_snapshot_execution
    if resolved_snapshot_execution == 'chunked':
        print(f"  Snapshot execution:    chunked ({snapshot_chunk_days}-day windows)")
    else:
        print("  Snapshot execution:    monolithic")

    # --- Phase 3: Query comparison ---
    print(f"\n{'='*70}")
    print(f"{'Query':<8} {'Description':<35} {'Interval':>10} {'Snapshot':>10} {'Speedup':>8}")
    print(f"{'='*70}")

    exactness_warnings = []
    for column in [selection_col, cond_b_col, group_col, agg_value_col]:
        if column not in exactness_scope_columns:
            exactness_warnings.append(
                f"{column} is outside the dataset's interval-stable exactness scope"
            )

    if exactness_warnings:
        warning_text = "; ".join(sorted(set(exactness_warnings)))
        print(f"\nExactness scope warning: {warning_text}")
        results['exactness_scope_warning'] = warning_text

    # Q1: Temporal Selection
    t0 = time.perf_counter()
    q1_interval = _coalesce_interval_results(
        q1_predicate_windows(intervals, selection_col, selection_thr, selection_op).select(pk_columns + ['From', 'To']),
        pk_columns,
    )
    q1_interval_time = time.perf_counter() - t0

    # Q2: Time-Weighted Average
    t0 = time.perf_counter()
    q2_interval = q2_duration_weighted_aggregation(intervals, agg_value_col, [group_col])
    q2_interval_time = time.perf_counter() - t0

    # Q3: Temporal Join
    t0 = time.perf_counter()
    q3_interval = _coalesce_interval_results(
        q3_i_intersection_windows(intervals, pk_columns, selection_col, selection_thr, selection_op, cond_b_col, cond_b_thr, cond_b_op)
        .select(pk_columns + ['From', 'To']),
        pk_columns,
    )
    q3_interval_time = time.perf_counter() - t0

    # Q4: Temporal Union
    t0 = time.perf_counter()
    q4_interval = q3_u_union_windows(intervals, pk_columns, selection_col, selection_thr, selection_op, cond_b_col, cond_b_thr, cond_b_op)
    q4_interval_time = time.perf_counter() - t0

    # Q5: Temporal Difference
    t0 = time.perf_counter()
    q5_interval = _coalesce_interval_results(
        q3_d_difference_windows(intervals, pk_columns, selection_col, selection_thr, selection_op, cond_b_col, cond_b_thr, cond_b_op)
        .select(pk_columns + ['From', 'To']),
        pk_columns,
    )
    q5_interval_time = time.perf_counter() - t0

    # Q4: Count Timeline
    t0 = time.perf_counter()
    q6_interval = q4_count_timeline(intervals, pk_columns, group_col, agg_value_col, agg_value_thr, agg_value_op, count_thr)
    q6_interval_time = time.perf_counter() - t0

    snapshot_peak_mb: float
    snapshot_memory_label: str
    if resolved_snapshot_execution == 'monolithic':
        print(f"\nReconstructing snapshots (this may take a while)...")
        t0 = time.perf_counter()
        snapshots = _snapshot_reconstruct(
            intervals,
            pk_columns,
            start_dt,
            end_dt,
            slot_minutes,
            mode=resolved_snapshot_mode,
        )
        t_reconstruct = time.perf_counter() - t0
        results['snapshot_reconstruct'] = {
            'time': t_reconstruct,
            'rows': snapshots.height,
        }
        print(f"  Snapshots: {snapshots.height:,} rows in {t_reconstruct:.3f}s")

        t0 = time.perf_counter()
        q1_snapshot = _snapshot_rows_to_intervals(
            _snapshot_filter(snapshots, selection_col, selection_thr, selection_op),
            pk_columns,
        )
        q1_snapshot_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        q2_snapshot = _snapshot_q2(snapshots, agg_value_col, [group_col])
        q2_snapshot_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        q3_snapshot = _snapshot_rows_to_intervals(
            snapshots.filter(_build_mask(selection_col, selection_thr, selection_op) & _build_mask(cond_b_col, cond_b_thr, cond_b_op)),
            pk_columns,
        )
        q3_snapshot_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        q4_snapshot = _snapshot_rows_to_intervals(
            snapshots.filter(_build_mask(selection_col, selection_thr, selection_op) | _build_mask(cond_b_col, cond_b_thr, cond_b_op)),
            pk_columns,
        )
        q4_snapshot_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        q5_snapshot = _snapshot_rows_to_intervals(
            snapshots.filter(_build_mask(selection_col, selection_thr, selection_op) & ~_build_mask(cond_b_col, cond_b_thr, cond_b_op)),
            pk_columns,
        )
        q5_snapshot_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        q6_snapshot_counts = _snapshot_q4(snapshots, group_col, agg_value_col, agg_value_thr, count_thr)
        q6_snapshot = _snapshot_q4_to_intervals(q6_snapshot_counts, group_col)
        q6_snapshot_time = time.perf_counter() - t0

        snapshot_peak_mb = snapshots.estimated_size('mb')
        snapshot_memory_label = 'In-memory size (snapshots)'
    else:
        print(f"\nRunning chunked snapshot baseline (this may take a while)...")
        chunked = _run_chunked_snapshot_benchmark(
            intervals,
            pk_columns,
            start_dt,
            end_dt,
            snapshot_mode=resolved_snapshot_mode,
            slot_minutes=slot_minutes,
            chunk_days=snapshot_chunk_days,
            selection_col=selection_col,
            selection_thr=selection_thr,
            selection_op=selection_op,
            cond_b_col=cond_b_col,
            cond_b_thr=cond_b_thr,
            cond_b_op=cond_b_op,
            group_col=group_col,
            agg_value_col=agg_value_col,
            agg_value_thr=agg_value_thr,
            agg_value_op=agg_value_op,
            count_thr=count_thr,
            memory_budget_gib=max_snapshot_memory_gb,
        )
        results['snapshot_reconstruct'] = chunked['reconstruct']
        print(
            "  Snapshot chunks:"
            f" {chunked['reconstruct']['chunks']} | total rows {chunked['reconstruct']['rows']:,}"
            f" | peak chunk {chunked['reconstruct']['peak_chunk_rows']:,} rows"
            f" / {chunked['reconstruct']['peak_chunk_mb']:.1f} MB"
        )

        q1_snapshot = chunked['q1']['result']
        q1_snapshot_time = chunked['q1']['time']

        q2_snapshot = chunked['q2']['result']
        q2_snapshot_time = chunked['q2']['time']

        q3_snapshot = chunked['q3_i']['result']
        q3_snapshot_time = chunked['q3_i']['time']

        q4_snapshot = chunked['q3_u']['result']
        q4_snapshot_time = chunked['q3_u']['time']

        q5_snapshot = chunked['q3_d']['result']
        q5_snapshot_time = chunked['q3_d']['time']

        q6_snapshot = chunked['q4']['result']
        q6_snapshot_time = chunked['q4']['time']

        snapshot_peak_mb = chunked['reconstruct']['peak_chunk_mb']
        snapshot_memory_label = 'Peak in-memory size (snapshot chunks)'

    q3_desc = f'{selection_col}{selection_op}{selection_thr} AND {cond_b_col}{cond_b_op}{cond_b_thr}'
    q4_desc = f'{selection_col}{selection_op}{selection_thr} OR {cond_b_col}{cond_b_op}{cond_b_thr}'
    q5_desc = f'{selection_col}{selection_op}{selection_thr} AND NOT {cond_b_col}{cond_b_op}{cond_b_thr}'

    speedup = q1_snapshot_time / q1_interval_time if q1_interval_time > 0 else float('inf')
    print(f"{'Q1':<8} {f'{selection_col} {selection_op} {selection_thr}':<35} {q1_interval_time:>9.3f}s {q1_snapshot_time:>9.3f}s {speedup:>7.1f}x")
    results['q1'] = {
        'interval': q1_interval_time,
        'snapshot': q1_snapshot_time,
        'speedup': speedup,
        'interval_rows': q1_interval.height,
        'snapshot_rows': q1_snapshot.height,
    }
    results['q1_result'] = q1_interval
    q1_equal = _dataframes_equal_exact(q1_interval, q1_snapshot, pk_columns + ['From', 'To'])
    results['q1']['equivalent'] = q1_equal
    print(f"         Interval vs snapshot intervals: {'PASS' if q1_equal else 'FAIL'}")
    if not q1_equal:
        results['q1']['diagnostics'] = _difference_diagnostics(
            q1_interval,
            q1_snapshot,
            pk_columns + ['From', 'To'],
            key_columns=pk_columns,
        )

    speedup = q2_snapshot_time / q2_interval_time if q2_interval_time > 0 else float('inf')
    print(f"{'Q2':<8} {f'TWA {agg_value_col} by {group_col}':<35} {q2_interval_time:>9.3f}s {q2_snapshot_time:>9.3f}s {speedup:>7.1f}x")
    results['q2'] = {
        'interval': q2_interval_time,
        'snapshot': q2_snapshot_time,
        'speedup': speedup,
        'interval_rows': q2_interval.height,
        'snapshot_rows': q2_snapshot.height,
    }
    results['q2_result'] = q2_interval
    q2_comparison = compare_q2_aggregates(
        q2_interval,
        q2_snapshot,
        group_columns=[group_col],
        value_column=agg_value_col,
    )
    results['q2']['equivalent'] = q2_comparison['equivalent']
    results['q2']['max_diff'] = q2_comparison['max_abs_diff']
    results['q2']['max_rel_diff'] = q2_comparison['max_rel_diff']
    results['q2']['group_set_equal'] = q2_comparison['group_set_equal']
    results['q2']['duration_equal'] = q2_comparison['duration_equal']
    if q2_comparison['max_abs_diff'] is not None:
        print(f"         Interval vs snapshot TWA max diff: {q2_comparison['max_abs_diff']:.6f}")
    print(f"         Duration equality: {'PASS' if q2_comparison['duration_equal'] else 'FAIL'}")
    print(f"         Equivalence: {'PASS' if q2_comparison['equivalent'] else 'FAIL'}")
    if q2_comparison['diagnostics']:
        results['q2']['diagnostics'] = q2_comparison['diagnostics']

    speedup = q3_snapshot_time / q3_interval_time if q3_interval_time > 0 else float('inf')
    print(f"{'Q3':<8} {q3_desc:<35} {q3_interval_time:>9.3f}s {q3_snapshot_time:>9.3f}s {speedup:>7.1f}x")
    results['q3_i'] = {
        'interval': q3_interval_time,
        'snapshot': q3_snapshot_time,
        'speedup': speedup,
        'interval_rows': q3_interval.height,
        'snapshot_rows': q3_snapshot.height,
    }
    results['q3_i_result'] = q3_interval
    q3_i_equal = _dataframes_equal_exact(q3_interval, q3_snapshot, pk_columns + ['From', 'To'])
    results['q3_i']['equivalent'] = q3_i_equal
    print(f"         Interval vs snapshot intervals: {'PASS' if q3_i_equal else 'FAIL'}")
    if not q3_i_equal:
        results['q3_i']['diagnostics'] = _difference_diagnostics(
            q3_interval,
            q3_snapshot,
            pk_columns + ['From', 'To'],
            key_columns=pk_columns,
        )

    speedup = q4_snapshot_time / q4_interval_time if q4_interval_time > 0 else float('inf')
    print(f"{'Q3-U':<8} {q4_desc:<35} {q4_interval_time:>9.3f}s {q4_snapshot_time:>9.3f}s {speedup:>7.1f}x")
    results['q3_u'] = {
        'interval': q4_interval_time,
        'snapshot': q4_snapshot_time,
        'speedup': speedup,
        'interval_rows': q4_interval.height,
        'snapshot_rows': q4_snapshot.height,
    }
    results['q3_u_result'] = q4_interval
    q3_u_equal = _dataframes_equal_exact(q4_interval, q4_snapshot, pk_columns + ['From', 'To'])
    results['q3_u']['equivalent'] = q3_u_equal
    print(f"         Interval vs snapshot intervals: {'PASS' if q3_u_equal else 'FAIL'}")
    if not q3_u_equal:
        results['q3_u']['diagnostics'] = _difference_diagnostics(
            q4_interval,
            q4_snapshot,
            pk_columns + ['From', 'To'],
            key_columns=pk_columns,
        )

    speedup = q5_snapshot_time / q5_interval_time if q5_interval_time > 0 else float('inf')
    print(f"{'Q3-D':<8} {q5_desc:<35} {q5_interval_time:>9.3f}s {q5_snapshot_time:>9.3f}s {speedup:>7.1f}x")
    results['q3_d'] = {
        'interval': q5_interval_time,
        'snapshot': q5_snapshot_time,
        'speedup': speedup,
        'interval_rows': q5_interval.height,
        'snapshot_rows': q5_snapshot.height,
    }
    results['q3_d_result'] = q5_interval
    q3_d_equal = _dataframes_equal_exact(q5_interval, q5_snapshot, pk_columns + ['From', 'To'])
    results['q3_d']['equivalent'] = q3_d_equal
    print(f"         Interval vs snapshot intervals: {'PASS' if q3_d_equal else 'FAIL'}")
    if not q3_d_equal:
        results['q3_d']['diagnostics'] = _difference_diagnostics(
            q5_interval,
            q5_snapshot,
            pk_columns + ['From', 'To'],
            key_columns=pk_columns,
        )

    speedup = q6_snapshot_time / q6_interval_time if q6_interval_time > 0 else float('inf')
    print(f"{'Q4':<8} {f'{group_col}>{count_thr} where {agg_value_col}{agg_value_op}{agg_value_thr}':<35} {q6_interval_time:>9.3f}s {q6_snapshot_time:>9.3f}s {speedup:>7.1f}x")
    results['q4'] = {
        'interval': q6_interval_time,
        'snapshot': q6_snapshot_time,
        'speedup': speedup,
        'interval_rows': q6_interval.height,
        'snapshot_rows': q6_snapshot.height,
    }
    results['q4_result'] = q6_interval
    q4_comparison = compare_q4_threshold_results(
        q6_interval,
        q6_snapshot,
        group_column=group_col,
    )
    results['q4']['equivalent'] = q4_comparison['equivalent']
    print(f"         Interval vs snapshot count intervals: {'PASS' if q4_comparison['equivalent'] else 'FAIL'}")
    if q4_comparison['diagnostics'] is not None:
        results['q4']['diagnostics'] = q4_comparison['diagnostics']

    # --- Phase 4: DuckDB full-snapshot baseline ---
    duckdb_results: dict | None = None
    if run_full_snapshot_baseline:
        if not dataset_spec.raw_rows_are_full_snapshots:
            note = dataset_spec.full_snapshot_baseline_note or (
                f"dataset={dataset_spec.id} does not support an exact raw full-snapshot baseline"
            )
            duckdb_results = {'skipped': note}
            print(f"\nDuckDB full-snapshot baseline skipped: {note}")
        else:
            try:
                print(f"\n{'='*70}")
                print("DuckDB full-snapshot baseline (raw monthly parquet)")
                t0 = time.perf_counter()
                duckdb_intervals = build_full_snapshot_intervals(
                    dataset=dataset_spec,
                    start=start,
                    end=end,
                    instance_types=instance_types,
                    regions=regions,
                )
                t_build_duck = time.perf_counter() - t0
                duckdb_results = {
                    'build_intervals': {
                        'time': t_build_duck,
                        'rows': duckdb_intervals.height,
                        'cols': duckdb_intervals.width,
                    }
                }
                print(f"  Full-snapshot intervals: {duckdb_intervals.height:,} rows in {t_build_duck:.3f}s")

                t0 = time.perf_counter()
                d_q1 = q1_predicate_windows(
                    duckdb_intervals,
                    selection_col,
                    selection_thr,
                    selection_op,
                )
                duckdb_results['q1'] = {'time': time.perf_counter() - t0, 'rows': d_q1.height}

                t0 = time.perf_counter()
                d_q2 = q2_duration_weighted_aggregation(duckdb_intervals, agg_value_col, [group_col])
                duckdb_results['q2'] = {'time': time.perf_counter() - t0, 'rows': d_q2.height}
                q2_duck_comparison = compare_q2_aggregates(
                    q2_duration_weighted_aggregation(intervals, agg_value_col, [group_col]),
                    d_q2,
                    group_columns=[group_col],
                    value_column=agg_value_col,
                )
                duckdb_results['q2']['max_diff'] = q2_duck_comparison['max_abs_diff']
                duckdb_results['q2']['max_rel_diff'] = q2_duck_comparison['max_rel_diff']
                duckdb_results['q2']['group_set_equal'] = q2_duck_comparison['group_set_equal']
                duckdb_results['q2']['duration_equal'] = q2_duck_comparison['duration_equal']
                duckdb_results['q2']['equivalent'] = q2_duck_comparison['equivalent']
                if q2_duck_comparison['diagnostics']:
                    duckdb_results['q2']['diagnostics'] = q2_duck_comparison['diagnostics']

                t0 = time.perf_counter()
                d_q3 = q3_i_intersection_windows(
                    duckdb_intervals,
                    pk_columns,
                    selection_col,
                    selection_thr,
                    selection_op,
                    cond_b_col,
                    cond_b_thr,
                    cond_b_op,
                )
                duckdb_results['q3_i'] = {'time': time.perf_counter() - t0, 'rows': d_q3.height}

                t0 = time.perf_counter()
                d_q4 = q3_u_union_windows(
                    duckdb_intervals,
                    pk_columns,
                    selection_col,
                    selection_thr,
                    selection_op,
                    cond_b_col,
                    cond_b_thr,
                    cond_b_op,
                )
                duckdb_results['q3_u'] = {'time': time.perf_counter() - t0, 'rows': d_q4.height}
                duckdb_results['q3_u']['equivalent'] = _dataframes_equal_exact(
                    q3_u_union_windows(
                        intervals,
                        pk_columns,
                        selection_col,
                        selection_thr,
                        selection_op,
                        cond_b_col,
                        cond_b_thr,
                        cond_b_op,
                    ),
                    d_q4,
                    pk_columns + ['From', 'To'],
                )
                if not duckdb_results['q3_u']['equivalent']:
                    duckdb_results['q3_u']['diagnostics'] = _difference_diagnostics(
                        q3_u_union_windows(
                            intervals,
                            pk_columns,
                            selection_col,
                            selection_thr,
                            selection_op,
                            cond_b_col,
                            cond_b_thr,
                            cond_b_op,
                        ),
                        d_q4,
                        pk_columns + ['From', 'To'],
                        key_columns=pk_columns,
                    )

                t0 = time.perf_counter()
                d_q5 = q3_d_difference_windows(
                    duckdb_intervals,
                    pk_columns,
                    selection_col,
                    selection_thr,
                    selection_op,
                    cond_b_col,
                    cond_b_thr,
                    cond_b_op,
                )
                duckdb_results['q3_d'] = {'time': time.perf_counter() - t0, 'rows': d_q5.height}

                t0 = time.perf_counter()
                d_q6 = q4_count_timeline(
                    duckdb_intervals,
                    pk_columns,
                    group_col,
                    agg_value_col,
                    agg_value_thr,
                    agg_value_op,
                    count_thr,
                )
                duckdb_results['q4'] = {'time': time.perf_counter() - t0, 'rows': d_q6.height}
                q6_duck_comparison = compare_q4_threshold_results(
                    q4_count_timeline(
                        intervals,
                        pk_columns,
                        group_col,
                        agg_value_col,
                        agg_value_thr,
                        agg_value_op,
                        count_thr,
                    ),
                    d_q6,
                    group_column=group_col,
                )
                duckdb_results['q4']['equivalent'] = q6_duck_comparison['equivalent']
                if not duckdb_results['q4']['equivalent']:
                    duckdb_results['q4']['diagnostics'] = q6_duck_comparison['diagnostics']

                print(f"  Q1 full snapshots: {duckdb_results['q1']['time']:.3f}s")
                print(f"  Q2 full snapshots: {duckdb_results['q2']['time']:.3f}s | Equivalence: {'PASS' if duckdb_results['q2']['equivalent'] else 'FAIL'}")
                if duckdb_results['q2']['max_diff'] is not None:
                    print(f"     Max diff: {duckdb_results['q2']['max_diff']:.6f}")
                print(f"  Q3 full snapshots: {duckdb_results['q3_i']['time']:.3f}s")
                print(f"  Q3-U full snapshots: {duckdb_results['q3_u']['time']:.3f}s | Equivalence: {'PASS' if duckdb_results['q3_u']['equivalent'] else 'FAIL'}")
                if not duckdb_results['q3_u']['equivalent']:
                    diag = duckdb_results['q3_u']['diagnostics']
                    print(
                        "     Diff rows:"
                        f" interval_only={diag['left_only_rows']},"
                        f" full_only={diag['right_only_rows']},"
                        f" interval_keys={diag['left_only_key_count']},"
                        f" full_keys={diag['right_only_key_count']}"
                    )
                    if diag['left_only_keys']:
                        print(f"     Interval-only key sample: {diag['left_only_keys']}")
                    if diag['right_only_keys']:
                        print(f"     Full-only key sample: {diag['right_only_keys']}")
                print(f"  Q5 full snapshots: {duckdb_results['q3_d']['time']:.3f}s")
                print(f"  Q4 full snapshots: {duckdb_results['q4']['time']:.3f}s | Equivalence: {'PASS' if duckdb_results['q4']['equivalent'] else 'FAIL'}")

                duck_total = sum(duckdb_results[q]['time'] for q in ['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4'])
                duckdb_results['total_query_time'] = duck_total
                duckdb_results['end_to_end'] = duckdb_results['build_intervals']['time'] + duck_total
                print(f"  End-to-end full snapshots: {duckdb_results['end_to_end']:.3f}s")
            except (FileNotFoundError, ValueError) as exc:
                duckdb_results = {'skipped': str(exc)}
                print(f"\nDuckDB full-snapshot baseline skipped: {exc}")
    else:
        duckdb_results = {'skipped': 'disabled'}

    results['duckdb_full_snapshot'] = duckdb_results

    # --- Phase 5: DuckDB manual CP/AP SQL baseline ---
    manual_sql_results: dict | None = None
    materialized_sql_results: dict | None = None
    materialized_manual_sql_results: dict | None = None
    if run_manual_sql_baseline:
        try:
            print(f"\n{'='*70}")
            print("DuckDB manual CP/AP SQL baseline")
            manual_context = build_manual_sql_context(
                dataset=dataset_spec,
                start=start,
                end=end,
                query_spec=resolved_query_spec,
                instance_types=instance_types,
                regions=regions,
            )

            t0 = time.perf_counter()
            manual_intervals = build_manual_sql_intervals(manual_context)
            t_build_manual = time.perf_counter() - t0
            manual_sql_results = {
                'build_intervals': {
                    'time': t_build_manual,
                    'rows': manual_intervals.height,
                    'cols': manual_intervals.width,
                    'equivalent': _dataframes_equal_exact(
                        intervals,
                        manual_intervals,
                        pk_columns + ['From', 'To'],
                    ),
                }
            }
            print(f"  Manual SQL intervals: {manual_intervals.height:,} rows in {t_build_manual:.3f}s")
            print(
                "  Interval reconstruction equivalence:"
                f" {'PASS' if manual_sql_results['build_intervals']['equivalent'] else 'FAIL'}"
            )
            if not manual_sql_results['build_intervals']['equivalent']:
                manual_sql_results['build_intervals']['diagnostics'] = _difference_diagnostics(
                    intervals,
                    manual_intervals,
                    pk_columns + ['From', 'To'],
                    key_columns=pk_columns,
                )

            t0 = time.perf_counter()
            m_q1 = _coalesce_interval_results(
                execute_manual_sql_query(manual_context, 'q1'),
                pk_columns,
            )
            manual_sql_results['q1'] = {'time': time.perf_counter() - t0, 'rows': m_q1.height}
            manual_sql_results['q1']['equivalent'] = _dataframes_equal_exact(
                q1_interval,
                m_q1,
                pk_columns + ['From', 'To'],
            )
            if not manual_sql_results['q1']['equivalent']:
                manual_sql_results['q1']['diagnostics'] = _difference_diagnostics(
                    q1_interval,
                    m_q1,
                    pk_columns + ['From', 'To'],
                    key_columns=pk_columns,
                )

            t0 = time.perf_counter()
            m_q2 = execute_manual_sql_query(manual_context, 'q2')
            manual_sql_results['q2'] = {'time': time.perf_counter() - t0, 'rows': m_q2.height}
            q2_manual_comparison = compare_q2_aggregates(
                q2_interval,
                m_q2,
                group_columns=[group_col],
                value_column=agg_value_col,
            )
            manual_sql_results['q2']['equivalent'] = q2_manual_comparison['equivalent']
            manual_sql_results['q2']['max_diff'] = q2_manual_comparison['max_abs_diff']
            manual_sql_results['q2']['max_rel_diff'] = q2_manual_comparison['max_rel_diff']
            manual_sql_results['q2']['group_set_equal'] = q2_manual_comparison['group_set_equal']
            manual_sql_results['q2']['duration_equal'] = q2_manual_comparison['duration_equal']
            if q2_manual_comparison['diagnostics']:
                manual_sql_results['q2']['diagnostics'] = q2_manual_comparison['diagnostics']

            t0 = time.perf_counter()
            m_q4 = execute_manual_sql_query(manual_context, 'q3_u')
            manual_sql_results['q3_u'] = {'time': time.perf_counter() - t0, 'rows': m_q4.height}
            manual_sql_results['q3_u']['equivalent'] = _dataframes_equal_exact(
                q4_interval,
                m_q4,
                pk_columns + ['From', 'To'],
            )
            if not manual_sql_results['q3_u']['equivalent']:
                manual_sql_results['q3_u']['diagnostics'] = _difference_diagnostics(
                    q4_interval,
                    m_q4,
                    pk_columns + ['From', 'To'],
                    key_columns=pk_columns,
                )

            t0 = time.perf_counter()
            m_q6 = execute_manual_sql_query(manual_context, 'q4')
            manual_sql_results['q4'] = {'time': time.perf_counter() - t0, 'rows': m_q6.height}
            q6_manual_comparison = compare_q4_threshold_results(
                q6_interval,
                m_q6,
                group_column=group_col,
            )
            manual_sql_results['q4']['equivalent'] = q6_manual_comparison['equivalent']
            if q6_manual_comparison['diagnostics'] is not None:
                manual_sql_results['q4']['diagnostics'] = q6_manual_comparison['diagnostics']

            print(
                f"  Q1 manual SQL: {manual_sql_results['q1']['time']:.3f}s | "
                f"Equivalence: {'PASS' if manual_sql_results['q1']['equivalent'] else 'FAIL'}"
            )
            print(
                f"  Q2 manual SQL: {manual_sql_results['q2']['time']:.3f}s | "
                f"Equivalence: {'PASS' if manual_sql_results['q2']['equivalent'] else 'FAIL'}"
            )
            if manual_sql_results['q2']['max_diff'] is not None:
                print(f"     Max diff: {manual_sql_results['q2']['max_diff']:.6f}")
            print(
                f"  Q3-U manual SQL: {manual_sql_results['q3_u']['time']:.3f}s | "
                f"Equivalence: {'PASS' if manual_sql_results['q3_u']['equivalent'] else 'FAIL'}"
            )
            print(
                f"  Q4 manual SQL: {manual_sql_results['q4']['time']:.3f}s | "
                f"Equivalence: {'PASS' if manual_sql_results['q4']['equivalent'] else 'FAIL'}"
            )

            manual_total = sum(
                manual_sql_results[q]['time'] for q in ['q1', 'q2', 'q3_u', 'q4']
            )
            manual_sql_results['total_query_time'] = manual_total
            manual_sql_results['end_to_end'] = manual_sql_results['build_intervals']['time'] + manual_total
            print(f"  End-to-end manual SQL: {manual_sql_results['end_to_end']:.3f}s")

            print(f"\n{'='*70}")
            print("DuckDB materialized-interval SQL baseline")
            materialized_sql_results = {
                'build_intervals': dict(manual_sql_results['build_intervals']),
                'reuses_materialized_intervals': True,
                'shared_connection': True,
            }

            (
                materialized_query_results,
                materialized_query_times,
                materialized_setup_time,
            ) = execute_materialized_interval_queries_timed(
                manual_context,
                manual_intervals,
                ['q1', 'q2', 'q3_u', 'q4'],
            )
            materialized_sql_results['setup_time'] = materialized_setup_time

            mi_q1 = _coalesce_interval_results(materialized_query_results['q1'], pk_columns)
            materialized_sql_results['q1'] = {'time': materialized_query_times['q1'], 'rows': mi_q1.height}
            materialized_sql_results['q1']['equivalent'] = _dataframes_equal_exact(
                q1_interval,
                mi_q1,
                pk_columns + ['From', 'To'],
            )
            if not materialized_sql_results['q1']['equivalent']:
                materialized_sql_results['q1']['diagnostics'] = _difference_diagnostics(
                    q1_interval,
                    mi_q1,
                    pk_columns + ['From', 'To'],
                    key_columns=pk_columns,
                )

            mi_q2 = materialized_query_results['q2']
            materialized_sql_results['q2'] = {'time': materialized_query_times['q2'], 'rows': mi_q2.height}
            q2_materialized_comparison = compare_q2_aggregates(
                q2_interval,
                mi_q2,
                group_columns=[group_col],
                value_column=agg_value_col,
            )
            materialized_sql_results['q2']['equivalent'] = q2_materialized_comparison['equivalent']
            materialized_sql_results['q2']['max_diff'] = q2_materialized_comparison['max_abs_diff']
            materialized_sql_results['q2']['max_rel_diff'] = q2_materialized_comparison['max_rel_diff']
            materialized_sql_results['q2']['group_set_equal'] = q2_materialized_comparison['group_set_equal']
            materialized_sql_results['q2']['duration_equal'] = q2_materialized_comparison['duration_equal']
            if q2_materialized_comparison['diagnostics']:
                materialized_sql_results['q2']['diagnostics'] = q2_materialized_comparison['diagnostics']

            mi_q4 = materialized_query_results['q3_u']
            materialized_sql_results['q3_u'] = {'time': materialized_query_times['q3_u'], 'rows': mi_q4.height}
            materialized_sql_results['q3_u']['equivalent'] = _dataframes_equal_exact(
                q4_interval,
                mi_q4,
                pk_columns + ['From', 'To'],
            )
            if not materialized_sql_results['q3_u']['equivalent']:
                materialized_sql_results['q3_u']['diagnostics'] = _difference_diagnostics(
                    q4_interval,
                    mi_q4,
                    pk_columns + ['From', 'To'],
                    key_columns=pk_columns,
                )

            mi_q6 = materialized_query_results['q4']
            materialized_sql_results['q4'] = {'time': materialized_query_times['q4'], 'rows': mi_q6.height}
            q6_materialized_comparison = compare_q4_threshold_results(
                q6_interval,
                mi_q6,
                group_column=group_col,
            )
            materialized_sql_results['q4']['equivalent'] = q6_materialized_comparison['equivalent']
            if q6_materialized_comparison['diagnostics'] is not None:
                materialized_sql_results['q4']['diagnostics'] = q6_materialized_comparison['diagnostics']

            print(
                f"  Q1 materialized SQL: {materialized_sql_results['q1']['time']:.3f}s | "
                f"Equivalence: {'PASS' if materialized_sql_results['q1']['equivalent'] else 'FAIL'}"
            )
            print(
                f"  Q2 materialized SQL: {materialized_sql_results['q2']['time']:.3f}s | "
                f"Equivalence: {'PASS' if materialized_sql_results['q2']['equivalent'] else 'FAIL'}"
            )
            if materialized_sql_results['q2']['max_diff'] is not None:
                print(f"     Max diff: {materialized_sql_results['q2']['max_diff']:.6f}")
            print(
                f"  Q3-U materialized SQL: {materialized_sql_results['q3_u']['time']:.3f}s | "
                f"Equivalence: {'PASS' if materialized_sql_results['q3_u']['equivalent'] else 'FAIL'}"
            )
            print(
                f"  Q4 materialized SQL: {materialized_sql_results['q4']['time']:.3f}s | "
                f"Equivalence: {'PASS' if materialized_sql_results['q4']['equivalent'] else 'FAIL'}"
            )

            materialized_total = sum(
                materialized_sql_results[q]['time'] for q in ['q1', 'q2', 'q3_u', 'q4']
            )
            materialized_sql_results['total_query_time'] = materialized_total
            materialized_sql_results['end_to_end'] = (
                materialized_sql_results['build_intervals']['time']
                + materialized_sql_results['setup_time']
                + materialized_total
            )
            print(f"  Materialized setup: {materialized_sql_results['setup_time']:.3f}s")
            print(f"  End-to-end materialized SQL: {materialized_sql_results['end_to_end']:.3f}s")

            print(f"\n{'='*70}")
            print("DuckDB materialized-manual SQL baseline")
            (
                materialized_manual_query_results,
                materialized_manual_query_times,
                materialized_manual_build_time,
            ) = execute_materialized_manual_sql_queries_timed(
                manual_context,
                ['q1', 'q2', 'q3_u', 'q4'],
            )
            materialized_manual_sql_results = {
                'build_intervals': {
                    'time': materialized_manual_build_time,
                    'rows': manual_intervals.height,
                    'cols': manual_intervals.width,
                    'equivalent': manual_sql_results['build_intervals']['equivalent'],
                },
                'reuses_materialized_intervals': True,
                'shared_connection': True,
                'same_engine_materialization': True,
                'materialization_mode': 'duckdb_temp_table',
                'setup_time': materialized_manual_build_time,
            }

            mm_q1 = _coalesce_interval_results(
                materialized_manual_query_results['q1'],
                pk_columns,
            )
            materialized_manual_sql_results['q1'] = {
                'time': materialized_manual_query_times['q1'],
                'rows': mm_q1.height,
            }
            materialized_manual_sql_results['q1']['equivalent'] = _dataframes_equal_exact(
                q1_interval,
                mm_q1,
                pk_columns + ['From', 'To'],
            )
            if not materialized_manual_sql_results['q1']['equivalent']:
                materialized_manual_sql_results['q1']['diagnostics'] = _difference_diagnostics(
                    q1_interval,
                    mm_q1,
                    pk_columns + ['From', 'To'],
                    key_columns=pk_columns,
                )

            mm_q2 = materialized_manual_query_results['q2']
            materialized_manual_sql_results['q2'] = {
                'time': materialized_manual_query_times['q2'],
                'rows': mm_q2.height,
            }
            q2_materialized_manual_comparison = compare_q2_aggregates(
                q2_interval,
                mm_q2,
                group_columns=[group_col],
                value_column=agg_value_col,
            )
            materialized_manual_sql_results['q2']['equivalent'] = (
                q2_materialized_manual_comparison['equivalent']
            )
            materialized_manual_sql_results['q2']['max_diff'] = (
                q2_materialized_manual_comparison['max_abs_diff']
            )
            materialized_manual_sql_results['q2']['max_rel_diff'] = (
                q2_materialized_manual_comparison['max_rel_diff']
            )
            materialized_manual_sql_results['q2']['group_set_equal'] = (
                q2_materialized_manual_comparison['group_set_equal']
            )
            materialized_manual_sql_results['q2']['duration_equal'] = (
                q2_materialized_manual_comparison['duration_equal']
            )
            if q2_materialized_manual_comparison['diagnostics']:
                materialized_manual_sql_results['q2']['diagnostics'] = (
                    q2_materialized_manual_comparison['diagnostics']
                )

            mm_q4 = materialized_manual_query_results['q3_u']
            materialized_manual_sql_results['q3_u'] = {
                'time': materialized_manual_query_times['q3_u'],
                'rows': mm_q4.height,
            }
            materialized_manual_sql_results['q3_u']['equivalent'] = _dataframes_equal_exact(
                q4_interval,
                mm_q4,
                pk_columns + ['From', 'To'],
            )
            if not materialized_manual_sql_results['q3_u']['equivalent']:
                materialized_manual_sql_results['q3_u']['diagnostics'] = _difference_diagnostics(
                    q4_interval,
                    mm_q4,
                    pk_columns + ['From', 'To'],
                    key_columns=pk_columns,
                )

            mm_q6 = materialized_manual_query_results['q4']
            materialized_manual_sql_results['q4'] = {
                'time': materialized_manual_query_times['q4'],
                'rows': mm_q6.height,
            }
            q6_materialized_manual_comparison = compare_q4_threshold_results(
                q6_interval,
                mm_q6,
                group_column=group_col,
            )
            materialized_manual_sql_results['q4']['equivalent'] = (
                q6_materialized_manual_comparison['equivalent']
            )
            if q6_materialized_manual_comparison['diagnostics'] is not None:
                materialized_manual_sql_results['q4']['diagnostics'] = (
                    q6_materialized_manual_comparison['diagnostics']
                )

            print(
                f"  Q1 materialized manual SQL: {materialized_manual_sql_results['q1']['time']:.3f}s | "
                f"Equivalence: {'PASS' if materialized_manual_sql_results['q1']['equivalent'] else 'FAIL'}"
            )
            print(
                f"  Q2 materialized manual SQL: {materialized_manual_sql_results['q2']['time']:.3f}s | "
                f"Equivalence: {'PASS' if materialized_manual_sql_results['q2']['equivalent'] else 'FAIL'}"
            )
            if materialized_manual_sql_results['q2']['max_diff'] is not None:
                print(f"     Max diff: {materialized_manual_sql_results['q2']['max_diff']:.6f}")
            print(
                f"  Q3-U materialized manual SQL: {materialized_manual_sql_results['q3_u']['time']:.3f}s | "
                f"Equivalence: {'PASS' if materialized_manual_sql_results['q3_u']['equivalent'] else 'FAIL'}"
            )
            print(
                f"  Q4 materialized manual SQL: {materialized_manual_sql_results['q4']['time']:.3f}s | "
                f"Equivalence: {'PASS' if materialized_manual_sql_results['q4']['equivalent'] else 'FAIL'}"
            )

            materialized_manual_total = sum(
                materialized_manual_sql_results[q]['time'] for q in ['q1', 'q2', 'q3_u', 'q4']
            )
            materialized_manual_sql_results['total_query_time'] = materialized_manual_total
            materialized_manual_sql_results['end_to_end'] = (
                materialized_manual_sql_results['build_intervals']['time']
                + materialized_manual_total
            )
            print(f"  Temp-table materialization: {materialized_manual_sql_results['setup_time']:.3f}s")
            print(
                f"  End-to-end materialized manual SQL: "
                f"{materialized_manual_sql_results['end_to_end']:.3f}s"
            )
        except (FileNotFoundError, ValueError, duckdb.Error) as exc:
            manual_sql_results = {'skipped': str(exc)}
            materialized_sql_results = {'skipped': str(exc)}
            materialized_manual_sql_results = {'skipped': str(exc)}
            print(f"\nDuckDB manual CP/AP SQL baseline skipped: {exc}")
    else:
        manual_sql_results = {'skipped': 'disabled'}
        materialized_sql_results = {'skipped': 'disabled'}
        materialized_manual_sql_results = {'skipped': 'disabled'}

    results['manual_sql_baseline'] = manual_sql_results
    results['materialized_interval_sql_baseline'] = materialized_sql_results
    results['materialized_manual_sql_baseline'] = materialized_manual_sql_results

    # --- Summary ---
    print(f"\n{'='*70}")
    print(f"Summary:")
    print(f"  Build intervals:       {results['build_intervals']['time']:.3f}s")
    print(f"  Snapshot reconstruct:  {results['snapshot_reconstruct']['time']:.3f}s")
    print(f"  Interval rows:         {results['build_intervals']['rows']:,}")
    print(f"  Snapshot rows:         {results['snapshot_reconstruct']['rows']:,}")
    print(f"  Data reduction:        {results['snapshot_reconstruct']['rows'] / max(results['build_intervals']['rows'], 1):.1f}x")

    # Storage perspective
    interval_mb = intervals.estimated_size('mb')
    snapshot_mb = snapshot_peak_mb
    print(f"\n  In-memory size (intervals): {interval_mb:.1f} MB")
    print(f"  {snapshot_memory_label}: {snapshot_mb:.1f} MB")
    if resolved_snapshot_execution == 'chunked':
        print(f"  Logical snapshot DF estimate: {results['snapshot_estimate']['snapshot_df_gib']:.1f} GiB")
    print(f"  Memory reduction:           {snapshot_mb / max(interval_mb, 0.1):.1f}x")

    total_interval = sum(results[q]['interval'] for q in ['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4'])
    total_snapshot = sum(results[q]['snapshot'] for q in ['q1', 'q2', 'q3_i', 'q3_u', 'q3_d', 'q4'])
    print(f"\n  Total query time (interval): {total_interval:.3f}s")
    print(f"  Total query time (snapshot): {total_snapshot:.3f}s")
    print(f"  Overall query speedup:       {total_snapshot / total_interval if total_interval > 0 else 0:.1f}x")

    # Include build overhead for fair comparison
    fair_interval = results['build_intervals']['time'] + total_interval
    fair_snapshot = results['snapshot_reconstruct']['time'] + total_snapshot
    print(f"\n  End-to-end (interval):  {fair_interval:.3f}s (build + queries)")
    print(f"  End-to-end (snapshot):  {fair_snapshot:.3f}s (reconstruct + queries)")
    print(f"  End-to-end speedup:     {fair_snapshot / fair_interval if fair_interval > 0 else 0:.1f}x")
    if duckdb_results and 'end_to_end' in duckdb_results:
        print(f"  End-to-end (DuckDB full snapshots): {duckdb_results['end_to_end']:.3f}s")
        print(f"  VIVACE vs DuckDB speedup:           {duckdb_results['end_to_end'] / fair_interval if fair_interval > 0 else 0:.1f}x")
    if manual_sql_results and 'end_to_end' in manual_sql_results:
        print(f"  End-to-end (manual SQL):            {manual_sql_results['end_to_end']:.3f}s")
        print(f"  VIVACE vs manual SQL speedup:       {manual_sql_results['end_to_end'] / fair_interval if fair_interval > 0 else 0:.1f}x")
    if materialized_sql_results and 'end_to_end' in materialized_sql_results:
        print(f"  End-to-end (materialized SQL):      {materialized_sql_results['end_to_end']:.3f}s")
        print(f"  VIVACE vs materialized SQL speedup: {materialized_sql_results['end_to_end'] / fair_interval if fair_interval > 0 else 0:.1f}x")
    if materialized_manual_sql_results and 'end_to_end' in materialized_manual_sql_results:
        print(
            f"  End-to-end (materialized manual SQL): "
            f"{materialized_manual_sql_results['end_to_end']:.3f}s"
        )
        print(
            "  VIVACE vs materialized manual SQL speedup: "
            f"{materialized_manual_sql_results['end_to_end'] / fair_interval if fair_interval > 0 else 0:.1f}x"
        )

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Benchmark VIVACE interval OLAP baselines')
    parser.add_argument('--dataset', default='aws')
    parser.add_argument('--provider', help='Deprecated alias for --dataset')
    parser.add_argument('--query-spec', default=None)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--slot-minutes', type=int, default=10)
    parser.add_argument('--snapshot-mode', choices=['auto', 'slot_grid', 'observed_events'], default='auto')
    parser.add_argument('--snapshot-execution', choices=['auto', 'monolithic', 'chunked'], default='auto')
    parser.add_argument('--snapshot-chunk-days', type=int, default=31)
    parser.add_argument('--instance-type', nargs='*')
    parser.add_argument('--region', nargs='*')
    parser.add_argument('--skip-full-baseline', action='store_true')
    parser.add_argument('--run-manual-sql-baseline', action='store_true')
    parser.add_argument('--max-snapshot-memory-gb', type=float, default=None)
    args = parser.parse_args()

    dataset_id = args.provider or args.dataset

    run_benchmark(
        dataset=dataset_id,
        start=args.start,
        end=args.end,
        query_spec=args.query_spec,
        slot_minutes=args.slot_minutes,
        snapshot_mode=args.snapshot_mode,
        snapshot_execution=args.snapshot_execution,
        snapshot_chunk_days=args.snapshot_chunk_days,
        instance_types=args.instance_type,
        regions=args.region,
        run_full_snapshot_baseline=not args.skip_full_baseline,
        run_manual_sql_baseline=args.run_manual_sql_baseline,
        max_snapshot_memory_gb=args.max_snapshot_memory_gb,
    )
