"""Tests for the composable operator API.

Validates that:
1. count_timeline_from_intervals + q1 == q4_full_count_timeline
2. threshold_count_timeline == q4_count_timeline
3. Arbitrary composition chains (Q3-I → count_timeline, etc.) work
4. Merge contracts apply to composition outputs
"""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.core.config import DatasetSpec, QuerySpec
from vivace_olap.core.queries import (
    count_timeline_from_intervals,
    q1_predicate_windows,
    q2_duration_weighted_aggregation,
    q3_i_intersection_windows,
    q3_u_union_windows,
    q4_count_timeline,
    q4_full_count_timeline,
    threshold_count_timeline,
)
from vivace_olap.core.comparison import (
    coalesce_interval_results,
    dataframes_equal_exact,
)


def _dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _make_intervals() -> pl.DataFrame:
    """Synthetic interval dataset with multiple PKs and overlapping time ranges."""
    return pl.DataFrame({
        "EntityId": [
            "e1", "e1", "e1", "e2", "e2", "e3", "e3", "e3",
            "e4", "e4", "e5", "e5", "e5", "e5",
        ],
        "Region": [
            "us-west-2", "us-west-2", "us-west-2",
            "us-west-2", "us-west-2",
            "eu-west-1", "eu-west-1", "eu-west-1",
            "us-west-2", "us-west-2",
            "eu-west-1", "eu-west-1", "eu-west-1", "eu-west-1",
        ],
        "From": [
            _dt("2024-01-01"), _dt("2024-02-01"), _dt("2024-03-01"),
            _dt("2024-01-01"), _dt("2024-02-15"),
            _dt("2024-01-01"), _dt("2024-01-15"), _dt("2024-02-01"),
            _dt("2024-01-01"), _dt("2024-02-01"),
            _dt("2024-01-01"), _dt("2024-01-20"), _dt("2024-02-10"), _dt("2024-03-01"),
        ],
        "To": [
            _dt("2024-02-01"), _dt("2024-03-01"), _dt("2024-04-01"),
            _dt("2024-02-15"), _dt("2024-04-01"),
            _dt("2024-01-15"), _dt("2024-02-01"), _dt("2024-04-01"),
            _dt("2024-02-01"), _dt("2024-04-01"),
            _dt("2024-01-20"), _dt("2024-02-10"), _dt("2024-03-01"), _dt("2024-04-01"),
        ],
        "SpotPrice": [
            0.03, 0.07, 0.02,   # e1: low, high, low
            0.04, 0.08,          # e2: low, high
            0.02, 0.06, 0.03,    # e3: low, high, low
            0.01, 0.09,          # e4: low, high
            0.04, 0.02, 0.06, 0.03,  # e5: low, low, high, low
        ],
        "Savings": [
            90.0, 50.0, 100.0,
            80.0, 40.0,
            100.0, 60.0, 90.0,
            110.0, 30.0,
            80.0, 100.0, 60.0, 90.0,
        ],
    })


PK_COLUMNS = ["EntityId", "Region"]


class TestComposableOperators(unittest.TestCase):
    """Test that composable functions match hardcoded Q4."""

    def setUp(self) -> None:
        self.intervals = _make_intervals()

    def test_count_timeline_matches_q4_full(self) -> None:
        """count_timeline_from_intervals(q1_filter) == q4_full_count_timeline"""
        # Composable path
        filtered = q1_predicate_windows(self.intervals, "SpotPrice", 0.05, "lt")
        composed = count_timeline_from_intervals(filtered, "Region")

        # Hardcoded Q4 path
        hardcoded = q4_full_count_timeline(
            self.intervals, PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt",
        )

        self.assertTrue(
            dataframes_equal_exact(composed, hardcoded, ["Region", "From", "To", "count"]),
            f"Composed:\n{composed}\n\nHardcoded:\n{hardcoded}",
        )

    def test_threshold_matches_q4_count(self) -> None:
        """threshold_count_timeline(full_timeline) == q4_count_timeline"""
        # Composable path
        full_timeline = q4_full_count_timeline(
            self.intervals, PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt",
        )
        composed = threshold_count_timeline(full_timeline, count_threshold=2, group_column="Region")

        # Hardcoded Q4 path
        hardcoded = q4_count_timeline(
            self.intervals, PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt",
            count_threshold=2,
        )

        self.assertTrue(
            dataframes_equal_exact(composed, hardcoded, ["Region", "From", "To", "count"]),
            f"Composed:\n{composed}\n\nHardcoded:\n{hardcoded}",
        )

    def test_full_composable_chain_matches_q4(self) -> None:
        """Full chain: q1 → count_timeline → threshold == q4_count_timeline"""
        filtered = q1_predicate_windows(self.intervals, "SpotPrice", 0.05, "lt")
        timeline = count_timeline_from_intervals(filtered, "Region")
        composed = threshold_count_timeline(timeline, count_threshold=2, group_column="Region")

        hardcoded = q4_count_timeline(
            self.intervals, PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt",
            count_threshold=2,
        )

        self.assertTrue(
            dataframes_equal_exact(composed, hardcoded, ["Region", "From", "To", "count"]),
        )

    def test_q3i_to_count_timeline(self) -> None:
        """Q3-I → count_timeline: intersection intervals can feed sweepline."""
        q3i = q3_i_intersection_windows(
            self.intervals, PK_COLUMNS,
            "SpotPrice", 0.05, "lt",
            "Savings", 85.0, "ge",
        )
        timeline = count_timeline_from_intervals(q3i, "Region")

        # Must have valid schema
        self.assertEqual(set(timeline.columns), {"Region", "From", "To", "count"})
        # Counts must be non-negative
        if timeline.height > 0:
            self.assertTrue((timeline["count"] >= 0).all())

    def test_q3u_to_count_timeline(self) -> None:
        """Q3-U → count_timeline: union intervals can feed sweepline."""
        q3u = q3_u_union_windows(
            self.intervals, PK_COLUMNS,
            "SpotPrice", 0.05, "lt",
            "Savings", 85.0, "ge",
        )
        timeline = count_timeline_from_intervals(q3u, "Region")
        self.assertEqual(set(timeline.columns), {"Region", "From", "To", "count"})

    def test_count_timeline_to_twa(self) -> None:
        """count_timeline → threshold → Q2(TWA of count): full composition chain."""
        filtered = q1_predicate_windows(self.intervals, "SpotPrice", 0.05, "lt")
        timeline = count_timeline_from_intervals(filtered, "Region")
        above_threshold = threshold_count_timeline(timeline, count_threshold=1, group_column="Region")

        # The thresholded timeline can be fed into Q2 using count as the value
        if above_threshold.height > 0:
            twa = q2_duration_weighted_aggregation(
                above_threshold,
                value_column="count",
                group_columns=["Region"],
            )
            self.assertIn("twa_count", twa.columns)
            # TWA of count should be > threshold since we filtered
            if twa.height > 0:
                self.assertTrue((twa["twa_count"] > 1.0).all())

    def test_empty_input(self) -> None:
        """Empty intervals → empty count timeline."""
        empty = self.intervals.head(0)
        timeline = count_timeline_from_intervals(empty, "Region")
        self.assertEqual(timeline.height, 0)
        self.assertEqual(set(timeline.columns), {"Region", "From", "To", "count"})

    def test_empty_threshold(self) -> None:
        """Threshold higher than max count → empty result."""
        filtered = q1_predicate_windows(self.intervals, "SpotPrice", 0.05, "lt")
        timeline = count_timeline_from_intervals(filtered, "Region")
        result = threshold_count_timeline(timeline, count_threshold=999, group_column="Region")
        self.assertEqual(result.height, 0)

    def test_merge_contract_compatibility(self) -> None:
        """Composed output has same schema as Q4 → same merge contract works."""
        filtered = q1_predicate_windows(self.intervals, "SpotPrice", 0.05, "lt")
        composed = count_timeline_from_intervals(filtered, "Region")

        hardcoded = q4_full_count_timeline(
            self.intervals, PK_COLUMNS, "Region", "SpotPrice", 0.05, "lt",
        )

        # Same schema — merge contract expects [group, From, To, count]
        self.assertEqual(composed.schema, hardcoded.schema)
        self.assertEqual(set(composed.columns), {"Region", "From", "To", "count"})

        # Idempotence: coalescing an already-coalesced result is a no-op
        if composed.height > 0:
            re_coalesced = coalesce_interval_results(composed, ["Region"], value_columns=["count"])
            self.assertTrue(
                dataframes_equal_exact(re_coalesced, composed, ["Region", "From", "To", "count"]),
            )


if __name__ == "__main__":
    unittest.main()
