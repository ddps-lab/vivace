from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.carriers.invariants import assert_key_time_sorted_non_overlapping
from vivace_olap.ir.types import CarrierInvariant


def _dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


class CarrierInvariantTests(unittest.TestCase):
    def test_key_time_sorted_non_overlapping_accepts_adjacent_intervals(self) -> None:
        frame = pl.DataFrame(
            {
                "EntityId": ["a", "a", "b"],
                "From": [_dt("2024-01-01"), _dt("2024-02-01"), _dt("2024-01-15")],
                "To": [_dt("2024-02-01"), _dt("2024-03-01"), _dt("2024-02-15")],
            }
        )

        self.assertIsNone(assert_key_time_sorted_non_overlapping(frame, ["EntityId"], source="test"))

    def test_key_time_sorted_non_overlapping_rejects_overlap(self) -> None:
        frame = pl.DataFrame(
            {
                "EntityId": ["a", "a"],
                "From": [_dt("2024-01-01"), _dt("2024-01-15")],
                "To": [_dt("2024-02-01"), _dt("2024-03-01")],
            }
        )

        with self.assertRaisesRegex(
            ValueError,
            CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING.value,
        ):
            assert_key_time_sorted_non_overlapping(frame, ["EntityId"], source="test")

    def test_key_time_sorted_non_overlapping_rejects_non_positive_interval(self) -> None:
        frame = pl.DataFrame(
            {
                "EntityId": ["a"],
                "From": [_dt("2024-02-01")],
                "To": [_dt("2024-02-01")],
            }
        )

        with self.assertRaisesRegex(ValueError, "positive"):
            assert_key_time_sorted_non_overlapping(frame, ["EntityId"], source="test")


if __name__ == "__main__":
    unittest.main()
