"""Duration-additive partial carrier for exact time-weighted aggregates."""

from __future__ import annotations

import polars as pl


def weighted_moments_lazy(
    intervals: pl.LazyFrame,
    *,
    value_column: str,
    weight: pl.Expr,
    group_columns: list[str],
    moments: tuple[str, ...],
    extra_aggregations: tuple[pl.Expr, ...] = (),
    output_names: dict[str, str] | None = None,
    arithmetic_dtype: pl.DataType | None = None,
    sum_dtype: pl.DataType | None = None,
) -> pl.LazyFrame:
    """Build requested additive moments without changing the input group domain.

    The caller supplies positive, non-null weights and an arithmetic type whose
    bounds cover all products and sums. `n` weights known values; `rows` weights
    every input row. Thus an all-NULL group remains present with n=0. Input
    projection and grouping can execute together in the streaming engine.
    """
    value = pl.col(value_column)
    numeric = value.cast(arithmetic_dtype) if arithmetic_dtype is not None else value
    weight = weight.cast(arithmetic_dtype) if arithmetic_dtype is not None else weight
    known = value.is_not_null()
    # Products may be formed in a narrower exact type than their sums when the
    # caller proved every per-row product fits it; sums then widen first.
    widen = (lambda e: e.cast(sum_dtype)) if sum_dtype is not None else (lambda e: e)
    definitions = {
        "s": widen(numeric.fill_null(0) * weight).sum(),
        "n": widen(pl.when(known).then(weight).otherwise(0)).sum(),
        "rows": widen(weight).sum(),
        "q": widen(numeric.fill_null(0) * numeric.fill_null(0) * weight).sum(),
        "lo": value.min(),
        "hi": value.max(),
    }
    names = output_names or {}
    expressions = [definitions[name].alias(names.get(name, name)) for name in moments]
    expressions.extend(extra_aggregations)
    if not group_columns:
        return intervals.select(expressions)
    return intervals.group_by(group_columns).agg(expressions)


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
    )
    slot_count = (
        pl.col(segment_count_column).sum().alias("slot_count")
        if segment_count_column is not None
        else pl.len().alias("slot_count")
    )
    result = weighted_moments_lazy(
        weighted, value_column=value_column, weight=pl.col("_duration_s"),
        group_columns=group_columns, moments=("s", "rows", "lo", "hi"),
        extra_aggregations=(slot_count,),
        arithmetic_dtype=pl.Int128 if intervals.collect_schema()[value_column].is_integer() else None,
        output_names={
            "s": "_weighted_sum", "rows": "total_duration_s",
            "lo": f"min_{value_column}", "hi": f"max_{value_column}",
        },
    ).select(
        *group_columns, "_weighted_sum", "total_duration_s", "slot_count",
        f"min_{value_column}", f"max_{value_column}",
    )
    return result.sort(group_columns) if group_columns else result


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
