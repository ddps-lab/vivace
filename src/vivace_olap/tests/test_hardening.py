from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.baselines.benchmark import (
    _dataframes_equal_exact,
    _estimate_snapshot_memory_bytes,
    _snapshot_q4_to_intervals,
    _snapshot_reconstruct,
    _snapshot_rows_to_intervals,
    run_benchmark,
)
from vivace_olap.core.queries import q4_count_timeline



def _requires_local_corpus(dataset_id):
    import unittest as _unittest
    from pathlib import Path as _Path

    try:
        from vivace_olap.core.config import resolve_dataset_spec as _resolve

        _present = _Path(_resolve(dataset_id).dedup_data_path).exists()
    except Exception:
        _present = False
    return _unittest.skipUnless(_present, f"local corpus for {dataset_id!r} not staged")


class TemporalOlapHardeningTests(unittest.TestCase):
    def test_q6_aggregates_same_timestamp_deltas(self) -> None:
        start = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
        t10 = datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc)
        t20 = datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc)

        intervals = pl.DataFrame(
            {
                "InstanceType": ["a", "b", "c"],
                "Region": ["us-west-2", "us-west-2", "us-west-2"],
                "AZ": ["a", "b", "c"],
                "From": [start, start, t10],
                "To": [t10, t20, t20],
                "SpotPrice": [0.01, 0.01, 0.01],
            }
        )

        result = q4_count_timeline(
            intervals,
            pk_columns=["InstanceType", "Region", "AZ"],
            group_column="Region",
            value_column="SpotPrice",
            value_threshold=0.05,
            value_op="lt",
            count_threshold=1,
        )

        self.assertEqual(result.height, 1)
        self.assertEqual(result["From"].to_list(), [start])
        self.assertEqual(result["To"].to_list(), [t20])
        self.assertEqual(result["count"].to_list(), [2])

    def test_snapshot_reconstruct_uses_global_slot_grid(self) -> None:
        start = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
        end = datetime(2024, 6, 1, 0, 30, tzinfo=timezone.utc)

        intervals = pl.DataFrame(
            {
                "InstanceType": ["m5.large"],
                "Region": ["us-west-2"],
                "AZ": ["us-west-2a"],
                "From": [datetime(2024, 6, 1, 0, 5, tzinfo=timezone.utc)],
                "To": [datetime(2024, 6, 1, 0, 25, tzinfo=timezone.utc)],
                "SpotPrice": [0.01],
            }
        )

        snapshots = _snapshot_reconstruct(
            intervals,
            pk_columns=["InstanceType", "Region", "AZ"],
            start_dt=start,
            end_dt=end,
            slot_minutes=10,
        )

        self.assertEqual(
            snapshots["_slot"].to_list(),
            [
                datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
            ],
        )

    def test_snapshot_rows_to_intervals_coalesces_adjacent_slots(self) -> None:
        end = datetime(2024, 6, 1, 0, 30, tzinfo=timezone.utc)
        snapshots = pl.DataFrame(
            {
                "InstanceType": ["m5.large", "m5.large", "m5.large"],
                "Region": ["us-west-2", "us-west-2", "us-west-2"],
                "AZ": ["us-west-2a", "us-west-2a", "us-west-2a"],
                "_slot": [
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                ],
            }
        )

        result = _snapshot_rows_to_intervals(
            snapshots,
            pk_columns=["InstanceType", "Region", "AZ"],
            end_dt=end,
            slot_minutes=10,
        )

        self.assertEqual(result.height, 1)
        self.assertEqual(result["From"].item(), datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(result["To"].item(), end)

    def test_snapshot_q6_to_intervals_coalesces_same_count_slots(self) -> None:
        end = datetime(2024, 6, 1, 0, 40, tzinfo=timezone.utc)
        counts = pl.DataFrame(
            {
                "Region": ["us-west-2", "us-west-2", "us-west-2"],
                "_slot": [
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                ],
                "count": [101, 101, 102],
            }
        )

        result = _snapshot_q4_to_intervals(counts, "Region", end_dt=end, slot_minutes=10)

        expected = pl.DataFrame(
            {
                "Region": ["us-west-2", "us-west-2"],
                "From": [
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                ],
                "To": [
                    datetime(2024, 6, 1, 0, 20, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 30, tzinfo=timezone.utc),
                ],
                "count": [101, 102],
            }
        )

        self.assertTrue(_dataframes_equal_exact(result, expected, ["Region", "From", "To", "count"]))

    def test_snapshot_memory_estimate_grows_with_theoretical_rows(self) -> None:
        intervals = pl.DataFrame(
            {
                "InstanceType": ["a", "b"],
                "Region": ["us-west-2", "us-west-2"],
                "AZ": ["a", "b"],
                "From": [
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                ],
                "To": [
                    datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 0, 10, tzinfo=timezone.utc),
                ],
                "SpotPrice": [0.01, 0.02],
            }
        )

        small = _estimate_snapshot_memory_bytes(intervals, theoretical_snapshot_rows=100)
        large = _estimate_snapshot_memory_bytes(intervals, theoretical_snapshot_rows=10_000)

        self.assertGreater(large["snapshot_bytes"], small["snapshot_bytes"])
        self.assertGreater(large["peak_bytes"], small["peak_bytes"])

    @_requires_local_corpus("aws")
    def test_run_benchmark_rejects_snapshot_reconstruction_over_budget(self) -> None:
        with self.assertRaises(MemoryError):
            run_benchmark(
                dataset="aws",
                start="2024-06-01",
                end="2024-06-03",
                run_full_snapshot_baseline=False,
                max_snapshot_memory_gb=0.001,
            )


if __name__ == "__main__":
    unittest.main()
