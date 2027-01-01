"""Shared comparison and canonicalization helpers for Vivace results."""

from __future__ import annotations

from datetime import datetime

import polars as pl

from vivace.core.interval import interval_difference, interval_intersection, interval_union


def dataframes_equal_exact(
    left: pl.DataFrame,
    right: pl.DataFrame,
    columns: list[str],
) -> bool:
    """Compare two result sets for exact equality after sorting."""
    if left.height != right.height:
        return False

    left_norm = left.select(columns).sort(columns)
    right_norm = right.select(columns).sort(columns)
    return left_norm.equals(right_norm)


def difference_diagnostics(
    left: pl.DataFrame,
    right: pl.DataFrame,
    columns: list[str],
    key_columns: list[str] | None = None,
    sample_size: int = 5,
) -> dict:
    """Summarize symmetric differences for exact-equality checks."""
    left_only = left.select(columns).join(right.select(columns), on=columns, how='anti')
    right_only = right.select(columns).join(left.select(columns), on=columns, how='anti')

    diagnostics = {
        'left_only_rows': left_only.height,
        'right_only_rows': right_only.height,
        'left_only_sample': left_only.head(sample_size).to_dicts(),
        'right_only_sample': right_only.head(sample_size).to_dicts(),
    }

    if key_columns:
        diagnostics['left_only_keys'] = left_only.select(key_columns).unique().head(sample_size).to_dicts()
        diagnostics['right_only_keys'] = right_only.select(key_columns).unique().head(sample_size).to_dicts()
        diagnostics['left_only_key_count'] = left_only.select(key_columns).n_unique()
        diagnostics['right_only_key_count'] = right_only.select(key_columns).n_unique()

    return diagnostics


def max_abs_diff_by_key(
    left: pl.DataFrame,
    right: pl.DataFrame,
    key_columns: list[str],
    left_value: str,
    right_value: str,
) -> float | None:
    """Return the maximum absolute difference between aligned numeric results."""
    if left.height == 0 or right.height == 0:
        return None

    joined = (
        left.join(right, on=key_columns, how='inner', suffix='_cmp')
        .select(
            (pl.col(left_value) - pl.col(right_value)).abs().max().alias('max_diff')
        )
    )
    if joined.height == 0:
        return None
    return joined.item()


def canonicalize_step_timeline(
    df: pl.DataFrame,
    key_columns: list[str],
    value_columns: list[str],
    *,
    from_column: str = 'From',
    to_column: str = 'To',
) -> pl.DataFrame:
    """Coalesce adjacent intervals when the payload values remain unchanged."""
    if df.height == 0:
        schema = {column: df.schema[column] for column in key_columns if column in df.columns}
        schema[from_column] = pl.Datetime('us', 'UTC')
        schema[to_column] = pl.Datetime('us', 'UTC')
        for column in value_columns:
            if column in df.columns:
                schema[column] = df.schema[column]
        return pl.DataFrame(schema=schema)

    sorted_df = df.sort(key_columns + [from_column])
    exprs: list[pl.Expr] = [
        pl.col(to_column).shift(1).over(key_columns).alias('_prev_to')
    ]
    for column in value_columns:
        exprs.append(pl.col(column).shift(1).over(key_columns).alias(f'_prev_{column}'))
    sorted_df = sorted_df.with_columns(exprs)

    new_group = pl.col('_prev_to').is_null() | (pl.col(from_column) != pl.col('_prev_to'))
    for column in value_columns:
        new_group = new_group | pl.col(column).ne_missing(pl.col(f'_prev_{column}'))

    sorted_df = sorted_df.with_columns(
        new_group.cast(pl.Int32).cum_sum().over(key_columns).alias('_group')
    )

    return (
        sorted_df
        .group_by(key_columns + ['_group'])
        .agg(
            [pl.col(from_column).min().alias(from_column), pl.col(to_column).max().alias(to_column)]
            + [pl.col(column).first() for column in value_columns]
        )
        .drop('_group')
        .sort(key_columns + [from_column])
    )


def coalesce_interval_results(
    intervals: pl.DataFrame,
    key_columns: list[str],
    *,
    value_columns: list[str] | None = None,
) -> pl.DataFrame:
    """Coalesce adjacent `[From, To)` intervals sharing the same key/payload."""
    return canonicalize_step_timeline(
        intervals,
        key_columns,
        value_columns or [],
    )


def canonicalize_q4_threshold_intervals(
    df: pl.DataFrame,
    group_column: str,
) -> pl.DataFrame:
    """Canonicalize Q4 threshold output to coalesced `[group, From, To, count]` rows."""
    expected = [group_column, 'From', 'To', 'count']
    existing = [column for column in expected if column in df.columns]
    return canonicalize_step_timeline(
        df.select(existing),
        [group_column],
        ['count'],
    ).select(expected) if df.height > 0 else pl.DataFrame(
        schema={
            group_column: pl.String,
            'From': pl.Datetime('us', 'UTC'),
            'To': pl.Datetime('us', 'UTC'),
            'count': pl.Int64,
        }
    )


def canonicalize_q4_full_count_timeline(
    df: pl.DataFrame,
    group_column: str,
) -> pl.DataFrame:
    """Canonicalize a full Q4 count timeline represented as step intervals."""
    return canonicalize_q4_threshold_intervals(df, group_column)


def compare_q2_aggregates(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    group_columns: list[str],
    value_column: str,
    duration_column: str = 'total_duration_s',
    abs_tol: float = 1e-9,
    rel_tol: float = 1e-9,
) -> dict:
    """Compare grouped Q2 outputs using the user-facing aggregate contract."""
    twa_column = f'twa_{value_column}'
    weighted_sum_column = '_weighted_sum'
    min_column = f'min_{value_column}'
    max_column = f'max_{value_column}'

    if left.height == 0 and right.height == 0:
        return {
            'equivalent': True,
            'group_set_equal': True,
            'duration_equal': True,
            'weighted_sum_equal': True,
            'bounds_equal': True,
            'max_abs_diff': 0.0,
            'max_rel_diff': 0.0,
            'diagnostics': {},
        }

    left_groups = left.select(group_columns).sort(group_columns) if group_columns else pl.DataFrame({'_scalar': [0]})
    right_groups = right.select(group_columns).sort(group_columns) if group_columns else pl.DataFrame({'_scalar': [0]})
    group_set_equal = left_groups.equals(right_groups) and left.height == right.height

    join_keys = group_columns if group_columns else ['_scalar']
    left_cmp = left if group_columns else left.with_columns(pl.lit(0).alias('_scalar'))
    right_cmp = right if group_columns else right.with_columns(pl.lit(0).alias('_scalar'))

    joined = left_cmp.join(right_cmp, on=join_keys, how='full', suffix='_rhs')
    diagnostics = {}
    if not group_set_equal:
        diagnostics['group_mismatch'] = difference_diagnostics(
            left_groups,
            right_groups,
            left_groups.columns,
            key_columns=group_columns or None,
        )

    # NULL-valued groups still carry duration and bounds. Keep them in every
    # comparison, and compare the NULL masks before numeric tolerances.
    aligned = joined
    twa_nulls_equal = aligned.select(
        (pl.col(twa_column).is_null() == pl.col(f'{twa_column}_rhs').is_null()).all()
    ).item()

    def _same_column_presence(column: str) -> bool:
        left_has = column in left.columns
        right_has = column in right.columns
        if left_has != right_has:
            diagnostics.setdefault('schema_mismatch', {})[column] = {
                'left': left_has,
                'right': right_has,
            }
            return False
        return True

    duration_equal = False
    weighted_sum_equal = True
    bounds_equal = all(_same_column_presence(column) for column in (min_column, max_column))
    max_abs_diff: float | None = None
    max_rel_diff: float | None = None
    if aligned.height > 0:
        duration_diff = aligned.select(
            (pl.col(duration_column) - pl.col(f'{duration_column}_rhs')).abs().max().alias('duration_diff')
        ).item()
        duration_equal = bool(aligned.select(
            pl.col(duration_column).eq_missing(pl.col(f'{duration_column}_rhs')).all()
        ).item())
        if not duration_equal:
            diagnostics['max_duration_diff'] = duration_diff

        if weighted_sum_column in left.columns and weighted_sum_column in right.columns:
            weighted_sum_diff = aligned.select(
                (
                    pl.col(weighted_sum_column) - pl.col(f'{weighted_sum_column}_rhs')
                ).abs().max().alias('weighted_sum_diff')
            ).item()
            weighted_sum_equal = bool(aligned.select(
                ((pl.col(weighted_sum_column).is_null() == pl.col(f'{weighted_sum_column}_rhs').is_null())
                 & ((pl.col(weighted_sum_column)-pl.col(f'{weighted_sum_column}_rhs')).abs()<=abs_tol).fill_null(True)).all()
            ).item())
            if not weighted_sum_equal:
                diagnostics['max_weighted_sum_diff'] = weighted_sum_diff

        bound_equalities: list[bool] = []
        for column in (min_column, max_column):
            if column in left.columns and column in right.columns:
                equal = aligned.select(
                    pl.col(column).eq_missing(pl.col(f'{column}_rhs')).all().alias('equal')
                ).item()
                bound_equalities.append(bool(equal))
                if not equal:
                    diagnostics[f'{column}_mismatch'] = True
        if bound_equalities:
            bounds_equal = bounds_equal and all(bound_equalities)

        max_abs_diff = aligned.select(
            (pl.col(twa_column) - pl.col(f'{twa_column}_rhs')).abs().max().alias('max_abs_diff')
        ).item()

        rel_expr = (
            (pl.col(twa_column) - pl.col(f'{twa_column}_rhs')).abs()
            / pl.max_horizontal(pl.col(twa_column).abs(), pl.col(f'{twa_column}_rhs').abs(), pl.lit(abs_tol))
        )
        max_rel_diff = aligned.select(rel_expr.max().alias('max_rel_diff')).item()

        if twa_nulls_equal and max_abs_diff is None:
            max_abs_diff = max_rel_diff = 0.0

    twa_equal = (
        twa_nulls_equal
        and max_abs_diff is not None
        and max_rel_diff is not None
        and (max_abs_diff <= abs_tol or max_rel_diff <= rel_tol)
    )

    equivalent = group_set_equal and duration_equal and weighted_sum_equal and bounds_equal and twa_equal
    return {
        'equivalent': equivalent,
        'group_set_equal': group_set_equal,
        'duration_equal': duration_equal,
        'weighted_sum_equal': weighted_sum_equal,
        'bounds_equal': bounds_equal,
        'max_abs_diff': max_abs_diff,
        'max_rel_diff': max_rel_diff,
        'diagnostics': diagnostics,
    }


def compare_q4_threshold_results(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    group_column: str,
) -> dict:
    """Compare Q4 threshold outputs after canonical step-timeline normalization."""
    left_canonical = canonicalize_q4_threshold_intervals(left, group_column)
    right_canonical = canonicalize_q4_threshold_intervals(right, group_column)
    equivalent = dataframes_equal_exact(
        left_canonical,
        right_canonical,
        [group_column, 'From', 'To', 'count'],
    )
    diagnostics = None
    if not equivalent:
        diagnostics = difference_diagnostics(
            left_canonical,
            right_canonical,
            [group_column, 'From', 'To', 'count'],
            key_columns=[group_column],
        )
    return {
        'equivalent': equivalent,
        'left': left_canonical,
        'right': right_canonical,
        'diagnostics': diagnostics,
    }


def interval_total_duration_seconds(df: pl.DataFrame) -> float:
    """Return the summed interval duration in seconds."""
    if df.height == 0:
        return 0.0
    return float(
        df.select(((pl.col('To') - pl.col('From')).dt.total_seconds()).sum().alias('duration_s')).item()
    )


def symmetric_difference_duration_seconds(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    key_columns: list[str],
) -> float:
    """Return the total duration covered by the symmetric difference."""
    left_base = left.select(key_columns + ['From', 'To']) if left.height > 0 else left
    right_base = right.select(key_columns + ['From', 'To']) if right.height > 0 else right
    left_only = interval_difference(left_base, right_base, key_columns)
    right_only = interval_difference(right_base, left_base, key_columns)
    return interval_total_duration_seconds(left_only) + interval_total_duration_seconds(right_only)


def interval_coverage_jaccard(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    key_columns: list[str],
) -> float:
    """Return Jaccard similarity over interval coverage, ignoring payload columns."""
    left_base = left.select(key_columns + ['From', 'To']) if left.height > 0 else left
    right_base = right.select(key_columns + ['From', 'To']) if right.height > 0 else right

    if left_base.height == 0 and right_base.height == 0:
        return 1.0

    left_norm = _normalize_interval_coverage(left_base, key_columns)
    right_norm = _normalize_interval_coverage(right_base, key_columns)

    intersection = interval_intersection(left_norm, right_norm, key_columns)
    union = interval_union(left_norm, right_norm, key_columns)
    union_duration = interval_total_duration_seconds(union)
    if union_duration == 0:
        return 1.0
    return interval_total_duration_seconds(intersection) / union_duration


def interval_count_delta(
    left: pl.DataFrame,
    right: pl.DataFrame,
) -> int:
    """Return the signed difference in interval counts."""
    return int(left.height - right.height)


def count_timeline_mae(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    group_column: str,
) -> float:
    """Return duration-weighted MAE between two count step functions."""
    left_canonical = canonicalize_q4_full_count_timeline(left, group_column)
    right_canonical = canonicalize_q4_full_count_timeline(right, group_column)

    groups = sorted(
        set(left_canonical.get_column(group_column).to_list() if left_canonical.height > 0 else [])
        | set(right_canonical.get_column(group_column).to_list() if right_canonical.height > 0 else [])
    )
    if not groups:
        return 0.0

    total_weighted_error = 0.0
    total_duration = 0.0

    for group in groups:
        left_rows = left_canonical.filter(pl.col(group_column) == group).sort('From').to_dicts()
        right_rows = right_canonical.filter(pl.col(group_column) == group).sort('From').to_dicts()
        boundaries: list[datetime] = sorted(
            {
                *(row['From'] for row in left_rows),
                *(row['To'] for row in left_rows),
                *(row['From'] for row in right_rows),
                *(row['To'] for row in right_rows),
            }
        )
        for start, end in zip(boundaries, boundaries[1:]):
            duration = (end - start).total_seconds()
            if duration <= 0:
                continue
            left_count = _count_at(left_rows, start)
            right_count = _count_at(right_rows, start)
            total_weighted_error += abs(left_count - right_count) * duration
            total_duration += duration

    if total_duration == 0:
        return 0.0
    return total_weighted_error / total_duration


def _count_at(rows: list[dict], instant: datetime) -> int:
    for row in rows:
        if row['From'] <= instant < row['To']:
            return int(row['count'])
    return 0


def _normalize_interval_coverage(df: pl.DataFrame, key_columns: list[str]) -> pl.DataFrame:
    if df.height == 0:
        return df
    empty = df.head(0).select(key_columns + ['From', 'To'])
    return interval_union(df.select(key_columns + ['From', 'To']), empty, key_columns)
