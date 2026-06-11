"""Boundary-basis carrier for AP-seeded transition streams."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

import polars as pl


def boundary_basis_lazy(
    events: pl.LazyFrame,
    *,
    pk_columns: list[str],
    time_column: str,
    end_dt: datetime,
    valid_expr: pl.Expr,
    observer_exprs: Iterable[pl.Expr],
    observer_columns: Iterable[str],
    carry_columns: Iterable[str],
    include_segment_count: bool = False,
) -> pl.LazyFrame:
    """Build an exact observer-boundary basis from AP-seeded change events.

    The returned basis contains one interval per contiguous run where the
    observer tuple is unchanged for a PK. It is exact for downstream operators
    whose predicates, grouping columns, and values are contained in the supplied
    observer/carry columns.
    """
    observer_exprs = tuple(observer_exprs)
    observer_columns = tuple(dict.fromkeys(observer_columns))
    carry_columns = frozenset(carry_columns)

    prepared = events.with_columns(
        [
            pl.col(time_column).shift(-1).over(pk_columns).alias("_tr_raw_to"),
            valid_expr.alias("_tr_valid"),
        ]
    )
    raw_to = pl.when(pl.col("_tr_raw_to").is_null()).then(pl.lit(end_dt)).otherwise(pl.col("_tr_raw_to"))
    prepared = prepared.with_columns(
        (pl.col("_tr_valid") & (pl.col(time_column) < raw_to))
        .cast(pl.Int64)
        .alias("_tr_positive_segment")
    )
    if observer_exprs:
        prepared = prepared.with_columns(list(observer_exprs))

    prepared = prepared.with_columns(pl.struct(observer_columns).alias("_tr_observer")).with_columns(
        pl.col("_tr_observer").shift(1).over(pk_columns).alias("_tr_prev_observer")
    )
    prepared = prepared.with_columns(
        (
            pl.col("_tr_prev_observer").is_null()
            | pl.col("_tr_observer").ne_missing(pl.col("_tr_prev_observer"))
        ).alias("_tr_new_run")
    )
    if include_segment_count:
        prepared = prepared.with_columns(
            pl.col("_tr_positive_segment").cum_sum().over(pk_columns).alias("_tr_cum_segments")
        ).with_columns(
            [
                (pl.col("_tr_cum_segments") - pl.col("_tr_positive_segment")).alias("_tr_cum_before"),
                pl.col("_tr_cum_segments").max().over(pk_columns).alias("_tr_total_segments"),
            ]
        )

    prepared_columns = set(prepared.collect_schema().names())
    value_columns = [
        column
        for column in carry_columns
        if column not in set(pk_columns + [time_column]) and column in prepared_columns
    ]
    boundary_columns: list[pl.Expr] = [
        *[pl.col(column) for column in pk_columns],
        pl.col(time_column).alias("From"),
        *[pl.col(column) for column in value_columns],
        pl.col("_tr_valid"),
    ]
    if include_segment_count:
        boundary_columns.extend([pl.col("_tr_cum_before"), pl.col("_tr_total_segments")])

    basis = (
        prepared
        .filter(pl.col("_tr_new_run"))
        .select(boundary_columns)
        .with_columns(pl.col("From").shift(-1).over(pk_columns).alias("To"))
        .with_columns(pl.when(pl.col("To").is_null()).then(pl.lit(end_dt)).otherwise(pl.col("To")).alias("To"))
    )
    if include_segment_count:
        basis = basis.with_columns(
            pl.col("_tr_cum_before").shift(-1).over(pk_columns).alias("_tr_next_cum_before")
        ).with_columns(
            (
                pl.when(pl.col("_tr_next_cum_before").is_null())
                .then(pl.col("_tr_total_segments"))
                .otherwise(pl.col("_tr_next_cum_before"))
                - pl.col("_tr_cum_before")
            )
            .cast(pl.Int64)
            .alias("_tr_segment_count")
        )
    basis = basis.filter((pl.col("From") < pl.col("To")) & pl.col("_tr_valid"))
    drop_columns = [
        column
        for column in ("_tr_valid", "_tr_cum_before", "_tr_total_segments", "_tr_next_cum_before")
        if column in basis.collect_schema().names()
    ]
    if drop_columns:
        basis = basis.drop(drop_columns)
    return basis
