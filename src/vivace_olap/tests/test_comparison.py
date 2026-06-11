from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.core.comparison import (
    canonicalize_q4_threshold_intervals,
    coalesce_interval_results,
    compare_q2_aggregates,
    compare_q4_threshold_results,
    interval_coverage_jaccard,
)


class TemporalOlapComparisonTests(unittest.TestCase):
    def test_compare_q2_requires_duration_match(self) -> None:
        left = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [600],
            }
        )
        right = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [1200],
            }
        )

        result = compare_q2_aggregates(
            left,
            right,
            group_columns=['Region'],
            value_column='SpotPrice',
        )

        self.assertTrue(result['group_set_equal'])
        self.assertFalse(result['duration_equal'])
        self.assertFalse(result['equivalent'])

    def test_compare_q2_accepts_small_twa_noise_with_equal_duration(self) -> None:
        left = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.0500000001],
                'total_duration_s': [600],
            }
        )
        right = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [600],
            }
        )

        result = compare_q2_aggregates(
            left,
            right,
            group_columns=['Region'],
            value_column='SpotPrice',
        )

        self.assertTrue(result['group_set_equal'])
        self.assertTrue(result['duration_equal'])
        self.assertTrue(result['equivalent'])

    def test_compare_q2_rejects_weighted_sum_mismatch_when_present(self) -> None:
        left = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [600],
                '_weighted_sum': [30.0],
            }
        )
        right = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [600],
                '_weighted_sum': [31.0],
            }
        )

        result = compare_q2_aggregates(
            left,
            right,
            group_columns=['Region'],
            value_column='SpotPrice',
        )

        self.assertFalse(result['weighted_sum_equal'])
        self.assertFalse(result['equivalent'])

    def test_compare_q2_rejects_min_max_mismatch_when_present(self) -> None:
        left = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [600],
                'min_SpotPrice': [0.01],
                'max_SpotPrice': [0.09],
            }
        )
        right = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [600],
                'min_SpotPrice': [0.02],
                'max_SpotPrice': [0.09],
            }
        )

        result = compare_q2_aggregates(
            left,
            right,
            group_columns=['Region'],
            value_column='SpotPrice',
        )

        self.assertFalse(result['bounds_equal'])
        self.assertFalse(result['equivalent'])

    def test_compare_q2_rejects_min_max_schema_mismatch(self) -> None:
        left = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [600],
                'min_SpotPrice': [0.01],
                'max_SpotPrice': [0.09],
            }
        )
        right = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'twa_SpotPrice': [0.05],
                'total_duration_s': [600],
            }
        )

        result = compare_q2_aggregates(
            left,
            right,
            group_columns=['Region'],
            value_column='SpotPrice',
        )

        self.assertFalse(result['bounds_equal'])
        self.assertFalse(result['equivalent'])
        self.assertIn('schema_mismatch', result['diagnostics'])

    def test_canonicalize_q6_threshold_intervals_coalesces_adjacent_same_count(self) -> None:
        df = pl.DataFrame(
            {
                'Region': ['us-west-2', 'us-west-2', 'us-west-2'],
                'From': [
                    datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                ],
                'To': [
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 30, tzinfo=timezone.utc),
                ],
                'count': [2, 2, 3],
            }
        )

        canonical = canonicalize_q4_threshold_intervals(df, 'Region')

        expected = pl.DataFrame(
            {
                'Region': ['us-west-2', 'us-west-2'],
                'From': [
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                ],
                'To': [
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 30, tzinfo=timezone.utc),
                ],
                'count': [2, 3],
            }
        )

        self.assertTrue(canonical.equals(expected))

    def test_compare_q6_threshold_results_normalizes_split_vs_coalesced_output(self) -> None:
        left = pl.DataFrame(
            {
                'Region': ['us-west-2'],
                'From': [datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)],
                'To': [datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc)],
                'count': [2],
            }
        )
        right = pl.DataFrame(
            {
                'Region': ['us-west-2', 'us-west-2'],
                'From': [
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                ],
                'To': [
                    datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                ],
                'count': [2, 2],
            }
        )

        result = compare_q4_threshold_results(left, right, group_column='Region')

        self.assertTrue(result['equivalent'])
        self.assertIsNone(result['diagnostics'])

    def test_coalesce_interval_results_merges_adjacent_null_payloads(self) -> None:
        df = pl.DataFrame(
            {
                'InstanceType': ['m5.large', 'm5.large'],
                'Region': ['us-west-2', 'us-west-2'],
                'AZ': ['us-west-2a', 'us-west-2a'],
                'From': [
                    datetime(2025, 3, 31, 18, 20, tzinfo=timezone.utc),
                    datetime(2025, 3, 31, 19, 0, tzinfo=timezone.utc),
                ],
                'To': [
                    datetime(2025, 3, 31, 19, 0, tzinfo=timezone.utc),
                    datetime(2025, 3, 31, 20, 0, tzinfo=timezone.utc),
                ],
                'SpotPrice': [0.792, 0.792],
                'T3': [None, None],
                'T2': [None, None],
            },
            schema_overrides={'T3': pl.Float64, 'T2': pl.Float64},
        )

        actual = coalesce_interval_results(
            df,
            ['InstanceType', 'Region', 'AZ'],
            value_columns=['SpotPrice', 'T3', 'T2'],
        )

        expected = pl.DataFrame(
            {
                'InstanceType': ['m5.large'],
                'Region': ['us-west-2'],
                'AZ': ['us-west-2a'],
                'From': [datetime(2025, 3, 31, 18, 20, tzinfo=timezone.utc)],
                'To': [datetime(2025, 3, 31, 20, 0, tzinfo=timezone.utc)],
                'SpotPrice': [0.792],
                'T3': [None],
                'T2': [None],
            },
            schema_overrides={'T3': pl.Float64, 'T2': pl.Float64},
        )

        self.assertTrue(actual.equals(expected))

    def test_interval_coverage_jaccard_normalizes_duplicate_overlap(self) -> None:
        left = pl.DataFrame(
            {
                'Region': ['us', 'us'],
                'From': [
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                ],
                'To': [
                    datetime(2024, 6, 1, 1, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 1, 0, tzinfo=timezone.utc),
                ],
            }
        )
        right = pl.DataFrame(
            {
                'Region': ['us'],
                'From': [datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)],
                'To': [datetime(2024, 6, 1, 1, 0, tzinfo=timezone.utc)],
            }
        )

        self.assertEqual(
            interval_coverage_jaccard(left, right, key_columns=['Region']),
            1.0,
        )


if __name__ == '__main__':
    unittest.main()
