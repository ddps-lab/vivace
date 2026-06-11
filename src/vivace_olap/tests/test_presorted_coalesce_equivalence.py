from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.core.comparison import coalesce_interval_results, dataframes_equal_exact
from vivace_olap.lambda_exec.replay import (
    _coalesce_presorted_interval_results_fast,
    _coalesce_presorted_interval_results_pairing,
)


def _dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


class PresortedCoalesceEquivalenceTests(unittest.TestCase):
    def test_presorted_fast_and_pairing_match_canonical_group_coalesce(self) -> None:
        intervals = pl.DataFrame(
            {
                "EntityId": ["a", "a", "a", "a", "b", "b"],
                "From": [
                    _dt("2024-01-01"),
                    _dt("2024-01-10"),
                    _dt("2024-01-20"),
                    _dt("2024-02-01"),
                    _dt("2024-01-01"),
                    _dt("2024-01-05"),
                ],
                "To": [
                    _dt("2024-01-10"),
                    _dt("2024-01-20"),
                    _dt("2024-01-25"),
                    _dt("2024-02-10"),
                    _dt("2024-01-05"),
                    _dt("2024-01-07"),
                ],
            }
        )
        key_columns = ["EntityId"]

        canonical = coalesce_interval_results(intervals, key_columns)
        fast = _coalesce_presorted_interval_results_fast(intervals, key_columns)
        pairing = _coalesce_presorted_interval_results_pairing(intervals, key_columns)

        for candidate in (fast, pairing):
            self.assertTrue(
                dataframes_equal_exact(
                    candidate,
                    canonical,
                    [*key_columns, "From", "To"],
                ),
                f"Candidate:\n{candidate}\n\nCanonical:\n{canonical}",
            )


if __name__ == "__main__":
    unittest.main()
