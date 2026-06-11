"""Runtime checks for physical carrier invariants."""

from __future__ import annotations

import polars as pl

from vivace_olap.ir.types import CarrierInvariant


def assert_key_time_sorted_non_overlapping(
    frame: pl.DataFrame,
    key_columns: list[str],
    *,
    source: str,
    from_column: str = "From",
    to_column: str = "To",
    prev_to_column: str = "_prev_to",
) -> None:
    """Validate the interval invariant required by presorted carriers.

    The check is intentionally local to the current row order. A presorted
    carrier must already be ordered by key and start time; if that order is
    broken, the shifted previous end will expose an overlap or reversal.
    """
    if frame.height == 0:
        return

    prepared = frame
    if prev_to_column not in prepared.columns:
        prepared = prepared.with_columns(
            pl.col(to_column).shift(1).over(key_columns).alias(prev_to_column)
        )
    invariant = CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING.value
    violation = (
        pl.col(from_column).is_null()
        | pl.col(to_column).is_null()
        | (pl.col(from_column) >= pl.col(to_column))
        | (pl.col(prev_to_column).is_not_null() & (pl.col(from_column) < pl.col(prev_to_column)))
    )
    sample_columns = [
        column
        for column in [*key_columns, from_column, to_column, prev_to_column]
        if column in prepared.columns
    ]
    sample = prepared.filter(violation).select(sample_columns).head(5)
    if sample.height:
        raise ValueError(
            f"{source} requires {invariant}: positive, per-key sorted, non-overlapping intervals; "
            f"violations={sample.to_dicts()}"
        )
