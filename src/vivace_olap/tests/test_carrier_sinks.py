from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.carriers.sinks import CountTimelineSink, DurationAggregateSink, ThresholdWindowSink, WindowFilterSink
from vivace_olap.core.comparison import dataframes_equal_exact


def _dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


class CarrierSinkTests(unittest.TestCase):
    def test_window_filter_sink_preserves_or_selects_columns(self) -> None:
        intervals = pl.DataFrame(
            {
                "EntityId": ["e1", "e2"],
                "Region": ["us", "eu"],
                "From": [_dt("2024-01-01"), _dt("2024-01-01")],
                "To": [_dt("2024-01-02"), _dt("2024-01-02")],
                "SpotPrice": [0.1, 0.3],
            }
        )

        sink = WindowFilterSink(
            pl.col("SpotPrice") < 0.2,
            pk_columns=("EntityId", "Region"),
        )
        preserved = sink.apply_lazy(intervals.lazy()).collect()
        selected = WindowFilterSink(
            pl.col("SpotPrice") < 0.2,
            pk_columns=("EntityId", "Region"),
            select_columns=("EntityId", "Region", "From", "To"),
        ).apply_lazy(intervals.lazy()).collect()

        self.assertEqual(sink.sink_id, "window.from_boundary_basis")
        self.assertEqual(preserved.columns, ["EntityId", "Region", "From", "To", "SpotPrice"])
        self.assertEqual(selected.columns, ["EntityId", "Region", "From", "To"])
        self.assertEqual(preserved.height, 1)
        self.assertEqual(selected.height, 1)

    def test_duration_aggregate_sink_emits_additive_partials(self) -> None:
        intervals = pl.DataFrame(
            {
                "Region": ["eu", "us", "us"],
                "From": [_dt("2024-01-01"), _dt("2024-01-01"), _dt("2024-01-02")],
                "To": [_dt("2024-01-02"), _dt("2024-01-02"), _dt("2024-01-04")],
                "SpotPrice": [0.2, 0.1, 0.3],
                "_tr_segment_count": [2, 1, 3],
            }
        )

        actual = DurationAggregateSink(
            value_column="SpotPrice",
            group_columns=("Region",),
            segment_count_column="_tr_segment_count",
        ).apply_lazy(intervals.lazy()).collect(engine="streaming")

        expected = pl.DataFrame(
            {
                "Region": ["eu", "us"],
                "_weighted_sum": [17280.0, 60480.0],
                "total_duration_s": [86400, 259200],
                "slot_count": [2, 4],
                "min_SpotPrice": [0.2, 0.1],
                "max_SpotPrice": [0.2, 0.3],
            }
        )

        self.assertEqual(DurationAggregateSink("SpotPrice", ("Region",)).sink_id, "duration_aggregate.additive_partials")
        self.assertTrue(
            dataframes_equal_exact(
                actual,
                expected,
                ["Region", "_weighted_sum", "total_duration_s", "slot_count", "min_SpotPrice", "max_SpotPrice"],
            ),
            f"Actual:\n{actual}\n\nExpected:\n{expected}",
        )

    def test_count_timeline_sink_emits_count_delta_timeline(self) -> None:
        intervals = pl.DataFrame(
            {
                "Region": ["us", "us", "eu"],
                "From": [_dt("2024-01-01"), _dt("2024-01-02"), _dt("2024-01-01")],
                "To": [_dt("2024-01-04"), _dt("2024-01-03"), _dt("2024-01-02")],
            }
        )

        actual = CountTimelineSink("Region", drop_zero_counts=True).apply_lazy(intervals.lazy()).collect()
        expected = pl.DataFrame(
            {
                "Region": ["eu", "us", "us", "us"],
                "From": [_dt("2024-01-01"), _dt("2024-01-01"), _dt("2024-01-02"), _dt("2024-01-03")],
                "To": [_dt("2024-01-02"), _dt("2024-01-02"), _dt("2024-01-03"), _dt("2024-01-04")],
                "count": [1, 1, 2, 1],
            }
        )

        self.assertEqual(CountTimelineSink("Region").sink_id, "count_timeline.count_delta")
        self.assertTrue(
            dataframes_equal_exact(actual, expected, ["Region", "From", "To", "count"]),
            f"Actual:\n{actual}\n\nExpected:\n{expected}",
        )

    def test_threshold_window_sink_coalesces_adjacent_count_windows(self) -> None:
        timeline = pl.DataFrame(
            {
                "Region": ["us", "us", "us", "eu"],
                "From": [_dt("2024-01-01"), _dt("2024-01-02"), _dt("2024-01-03"), _dt("2024-01-01")],
                "To": [_dt("2024-01-02"), _dt("2024-01-03"), _dt("2024-01-04"), _dt("2024-01-02")],
                "count": [2, 2, 1, 2],
            }
        )

        actual = ThresholdWindowSink("Region", 1).apply_lazy(timeline.lazy()).collect()
        expected = pl.DataFrame(
            {
                "Region": ["eu", "us"],
                "From": [_dt("2024-01-01"), _dt("2024-01-01")],
                "To": [_dt("2024-01-02"), _dt("2024-01-03")],
                "count": [2, 2],
            }
        )

        self.assertEqual(ThresholdWindowSink("Region", 1).sink_id, "threshold_window.from_count_timeline")
        self.assertTrue(
            dataframes_equal_exact(actual, expected, ["Region", "From", "To", "count"]),
            f"Actual:\n{actual}\n\nExpected:\n{expected}",
        )


if __name__ == "__main__":
    unittest.main()
