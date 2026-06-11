from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

import polars as pl

from vivace_olap.core.aligned import (
    count_better_than_intervals,
    pairwise_compare_intervals,
    winner_timeline_intervals,
)
from vivace_olap.core.comparison import coalesce_interval_results, dataframes_equal_exact
from vivace_olap.core.queries import (
    count_timeline_from_intervals,
    q1_predicate_windows,
    q4_full_count_timeline,
)
from vivace_olap.core.segment_stream import (
    aligned_value_segment_stream,
    project_segment_stream,
    same_base_segment_stream,
)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def _same_base_intervals() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "EntityId": ["e1", "e1", "e2", "e2", "e3", "e3"],
            "Region": ["us-west-2", "us-west-2", "us-west-2", "us-west-2", "eu-west-1", "eu-west-1"],
            "From": [
                _utc(2024, 1, 1, 0),
                _utc(2024, 1, 1, 2),
                _utc(2024, 1, 1, 0),
                _utc(2024, 1, 1, 3),
                _utc(2024, 1, 1, 1),
                _utc(2024, 1, 1, 4),
            ],
            "To": [
                _utc(2024, 1, 1, 2),
                _utc(2024, 1, 1, 5),
                _utc(2024, 1, 1, 3),
                _utc(2024, 1, 1, 5),
                _utc(2024, 1, 1, 4),
                _utc(2024, 1, 1, 5),
            ],
            "SpotPrice": [0.03, 0.07, 0.04, 0.08, 0.02, 0.09],
        }
    )


def _aligned_intervals() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "InstanceType": [
                "m5.large",
                "m5.large",
                "m5.large",
                "c5.large",
                "c5.large",
                "c5.large",
                "r5.large",
                "r5.large",
            ],
            "Region": ["us-east-1"] * 8,
            "AZ": [
                "use1-az1",
                "use1-az1",
                "use1-az1",
                "use1-az2",
                "use1-az2",
                "use1-az2",
                "use1-az3",
                "use1-az3",
            ],
            "From": [
                _utc(2024, 6, 1, 0),
                _utc(2024, 6, 1, 2),
                _utc(2024, 6, 1, 4),
                _utc(2024, 6, 1, 0),
                _utc(2024, 6, 1, 3),
                _utc(2024, 6, 1, 5),
                _utc(2024, 6, 1, 1),
                _utc(2024, 6, 1, 4),
            ],
            "To": [
                _utc(2024, 6, 1, 2),
                _utc(2024, 6, 1, 4),
                _utc(2024, 6, 1, 6),
                _utc(2024, 6, 1, 3),
                _utc(2024, 6, 1, 5),
                _utc(2024, 6, 1, 6),
                _utc(2024, 6, 1, 4),
                _utc(2024, 6, 1, 6),
            ],
            "SpotPrice": [0.04, 0.09, 0.03, 0.05, 0.04, 0.10, 0.02, 0.08],
        }
    )


LEFT_KEY = {"InstanceType": "m5.large", "Region": "us-east-1", "AZ": "use1-az1"}
RIGHT_KEY = {"InstanceType": "c5.large", "Region": "us-east-1", "AZ": "use1-az2"}
THIRD_KEY = {"InstanceType": "r5.large", "Region": "us-east-1", "AZ": "use1-az3"}


class SegmentStreamModelTests(unittest.TestCase):
    def test_same_base_q1_can_run_via_segment_stream(self) -> None:
        intervals = _same_base_intervals()
        stream = same_base_segment_stream(
            intervals,
            key_columns=["EntityId", "Region"],
            value_columns=["SpotPrice"],
        )

        actual = project_segment_stream(
            stream,
            key_columns=["EntityId", "Region"],
            value_columns=[],
            output_schema={"EntityId": pl.String, "Region": pl.String},
            evaluator=lambda row: (
                {"EntityId": row["EntityId"], "Region": row["Region"]}
                if float(row["SpotPrice"]) < 0.05
                else None
            ),
        )
        expected = coalesce_interval_results(
            q1_predicate_windows(intervals, "SpotPrice", 0.05, "lt").select(
                ["EntityId", "Region", "From", "To"]
            ),
            ["EntityId", "Region"],
        )

        self.assertTrue(
            dataframes_equal_exact(actual, expected, ["EntityId", "Region", "From", "To"]),
        )

    def test_same_base_q4_can_run_via_segment_stream_boolean_projection(self) -> None:
        intervals = _same_base_intervals()
        stream = same_base_segment_stream(
            intervals,
            key_columns=["EntityId", "Region"],
            value_columns=["SpotPrice"],
        )
        windows = project_segment_stream(
            stream,
            key_columns=["EntityId", "Region"],
            value_columns=[],
            output_schema={"EntityId": pl.String, "Region": pl.String},
            evaluator=lambda row: (
                {"EntityId": row["EntityId"], "Region": row["Region"]}
                if float(row["SpotPrice"]) < 0.05
                else None
            ),
        )

        actual = count_timeline_from_intervals(windows, "Region")
        expected = q4_full_count_timeline(
            intervals,
            ["EntityId", "Region"],
            "Region",
            "SpotPrice",
            0.05,
            "lt",
        )

        self.assertTrue(
            dataframes_equal_exact(actual, expected, ["Region", "From", "To", "count"]),
        )

    def test_aligned_boolean_can_run_via_materialized_segment_stream(self) -> None:
        intervals = _aligned_intervals()
        left = intervals.filter(
            (pl.col("InstanceType") == LEFT_KEY["InstanceType"])
            & (pl.col("Region") == LEFT_KEY["Region"])
            & (pl.col("AZ") == LEFT_KEY["AZ"])
        )
        right = intervals.filter(
            (pl.col("InstanceType") == RIGHT_KEY["InstanceType"])
            & (pl.col("Region") == RIGHT_KEY["Region"])
            & (pl.col("AZ") == RIGHT_KEY["AZ"])
        )

        stream = aligned_value_segment_stream(
            [left, right],
            value_column="SpotPrice",
            value_labels=["left_value", "right_value"],
        )
        actual = project_segment_stream(
            stream,
            key_columns=[],
            value_columns=[],
            evaluator=lambda row: (
                {}
                if row["left_value"] is not None
                and row["right_value"] is not None
                and float(row["left_value"]) < float(row["right_value"])
                else None
            ),
        )
        expected = pairwise_compare_intervals(
            left,
            right,
            value_column="SpotPrice",
            comparator="lt",
        )

        self.assertTrue(dataframes_equal_exact(actual, expected, ["From", "To"]))

    def test_aligned_additive_can_run_via_materialized_segment_stream(self) -> None:
        intervals = _aligned_intervals()
        reference = intervals.filter(
            (pl.col("InstanceType") == LEFT_KEY["InstanceType"])
            & (pl.col("Region") == LEFT_KEY["Region"])
            & (pl.col("AZ") == LEFT_KEY["AZ"])
        )
        candidates = [
            intervals.filter(
                (pl.col("InstanceType") == RIGHT_KEY["InstanceType"])
                & (pl.col("Region") == RIGHT_KEY["Region"])
                & (pl.col("AZ") == RIGHT_KEY["AZ"])
            ),
            intervals.filter(
                (pl.col("InstanceType") == THIRD_KEY["InstanceType"])
                & (pl.col("Region") == THIRD_KEY["Region"])
                & (pl.col("AZ") == THIRD_KEY["AZ"])
            ),
        ]

        stream = aligned_value_segment_stream(
            [reference, *candidates],
            value_column="SpotPrice",
            value_labels=["ref_value", "cand_0", "cand_1"],
        )
        actual = project_segment_stream(
            stream,
            key_columns=[],
            value_columns=["count"],
            output_schema={"count": pl.Int64},
            evaluator=lambda row: (
                None
                if row["ref_value"] is None
                else {
                    "count": sum(
                        1
                        for candidate_label in ("cand_0", "cand_1")
                        if row[candidate_label] is not None
                        and float(row[candidate_label]) < float(row["ref_value"])
                    )
                }
            ),
        )
        expected = count_better_than_intervals(
            reference,
            candidates,
            value_column="SpotPrice",
            comparator="lt",
        )

        self.assertTrue(dataframes_equal_exact(actual, expected, ["From", "To", "count"]))

    def test_aligned_extremal_can_run_via_materialized_segment_stream(self) -> None:
        intervals = _aligned_intervals()
        candidates = [
            intervals.filter(
                (pl.col("InstanceType") == LEFT_KEY["InstanceType"])
                & (pl.col("Region") == LEFT_KEY["Region"])
                & (pl.col("AZ") == LEFT_KEY["AZ"])
            ),
            intervals.filter(
                (pl.col("InstanceType") == RIGHT_KEY["InstanceType"])
                & (pl.col("Region") == RIGHT_KEY["Region"])
                & (pl.col("AZ") == RIGHT_KEY["AZ"])
            ),
            intervals.filter(
                (pl.col("InstanceType") == THIRD_KEY["InstanceType"])
                & (pl.col("Region") == THIRD_KEY["Region"])
                & (pl.col("AZ") == THIRD_KEY["AZ"])
            ),
        ]
        candidate_keys = [LEFT_KEY, RIGHT_KEY, THIRD_KEY]
        labels = ["cand_0", "cand_1", "cand_2"]
        stream = aligned_value_segment_stream(
            candidates,
            value_column="SpotPrice",
            value_labels=labels,
        )

        def _winner_payload(row: dict[str, object]) -> dict[str, object] | None:
            winner_idx = None
            winner_value = None
            for idx, label in enumerate(labels):
                value = row[label]
                if value is None:
                    continue
                value_f = float(value)
                if winner_idx is None or value_f < winner_value:
                    winner_idx = idx
                    winner_value = value_f
            if winner_idx is None:
                return None
            winner_key = candidate_keys[winner_idx]
            return {
                "InstanceType": winner_key["InstanceType"],
                "Region": winner_key["Region"],
                "AZ": winner_key["AZ"],
                "winner_value": winner_value,
            }

        actual = project_segment_stream(
            stream,
            key_columns=[],
            value_columns=["InstanceType", "Region", "AZ", "winner_value"],
            output_schema={
                "InstanceType": pl.String,
                "Region": pl.String,
                "AZ": pl.String,
                "winner_value": pl.Float64,
            },
            evaluator=_winner_payload,
        )
        expected = winner_timeline_intervals(
            candidates,
            pk_columns=["InstanceType", "Region", "AZ"],
            candidate_keys=candidate_keys,
            value_column="SpotPrice",
            comparator="lt",
        )

        self.assertTrue(
            dataframes_equal_exact(
                actual,
                expected,
                ["From", "To", "InstanceType", "Region", "AZ", "winner_value"],
            ),
        )

    def test_late_candidate_with_integer_valued_payload_does_not_trip_inference(self) -> None:
        """A candidate active only after >100 segments leaves its value column
        null in the early coalesced rows. With integer-valued float payloads
        (e.g. Wikipedia byte sizes) this used to trip polars schema inference in
        ``_coalesce_rows`` (infer_schema_length=100); inference must span all rows."""
        base = _utc(2024, 1, 1)
        early = pl.DataFrame(
            {
                "From": [base + timedelta(hours=h) for h in range(200)],
                "To": [base + timedelta(hours=h + 1) for h in range(200)],
                "size": pl.Series([float(100 + h) for h in range(200)], dtype=pl.Float64),
                "page_id": ["a"] * 200,
            }
        )
        late = pl.DataFrame(
            {
                "From": [base + timedelta(hours=h) for h in range(150, 200)],
                "To": [base + timedelta(hours=h + 1) for h in range(150, 200)],
                "size": pl.Series([float(10_000 + h) for h in range(150, 200)], dtype=pl.Float64),
                "page_id": ["b"] * 50,
            }
        )
        winner = winner_timeline_intervals(
            [early, late],
            pk_columns=["page_id"],
            candidate_keys=[{"page_id": "a"}, {"page_id": "b"}],
            value_column="size",
            comparator="gt",
        )
        self.assertEqual(winner.schema["winner_value"], pl.Float64)
        # 'b' (always larger once active) wins the final segment.
        self.assertEqual(winner.sort("From").row(-1, named=True)["page_id"], "b")


if __name__ == "__main__":
    unittest.main()
