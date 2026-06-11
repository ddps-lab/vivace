"""Reusable sink adapters for physical carrier execution."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from vivace_olap.carriers.count_delta import coalesce_step_timeline_lazy, count_step_timeline_lazy
from vivace_olap.carriers.duration_partials import duration_partials_lazy


@dataclass(frozen=True)
class WindowFilterSink:
    """Emit exact windows by filtering a basis with a predicate expression."""

    predicate: pl.Expr
    pk_columns: tuple[str, ...]
    select_columns: tuple[str, ...] | None = None

    @property
    def sink_id(self) -> str:
        return "window.from_boundary_basis"

    def apply_lazy(self, basis: pl.LazyFrame) -> pl.LazyFrame:
        filtered = basis.filter(self.predicate)
        if self.select_columns is not None:
            return filtered.select(list(self.select_columns))
        return filtered


@dataclass(frozen=True)
class DurationAggregateSink:
    """Emit additive duration partials from exact value windows."""

    value_column: str
    group_columns: tuple[str, ...]
    segment_count_column: str | None = None

    @property
    def sink_id(self) -> str:
        return "duration_aggregate.additive_partials"

    def apply_lazy(self, intervals: pl.LazyFrame) -> pl.LazyFrame:
        return duration_partials_lazy(
            intervals,
            value_column=self.value_column,
            group_columns=list(self.group_columns),
            segment_count_column=self.segment_count_column,
        )


@dataclass(frozen=True)
class CountTimelineSink:
    """Emit a count step timeline from exact windows via count-delta events."""

    group_column: str
    count_threshold: int | None = None
    drop_zero_counts: bool = False

    @property
    def sink_id(self) -> str:
        return "count_timeline.count_delta"

    def apply_lazy(self, intervals: pl.LazyFrame) -> pl.LazyFrame:
        return count_step_timeline_lazy(
            intervals,
            self.group_column,
            count_threshold=self.count_threshold,
            drop_zero_counts=self.drop_zero_counts,
        )


@dataclass(frozen=True)
class ThresholdWindowSink:
    """Materialize threshold windows from a count step timeline."""

    group_column: str
    threshold: int

    @property
    def sink_id(self) -> str:
        return "threshold_window.from_count_timeline"

    def apply_lazy(self, timeline: pl.LazyFrame) -> pl.LazyFrame:
        return coalesce_step_timeline_lazy(
            timeline.filter(pl.col("count") > self.threshold),
            key_columns=[self.group_column],
            value_columns=["count"],
        )
