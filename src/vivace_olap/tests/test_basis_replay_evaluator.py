from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.lambda_exec.basis_replay import BasisReplayEvaluator, basis_evaluator_key_for_strategy


def _dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _collect(frame: pl.LazyFrame) -> pl.DataFrame:
    return frame.collect(engine="streaming")


class BasisReplayEvaluatorTests(unittest.TestCase):
    def test_strategy_key_mapping_keeps_legacy_observable_basis_names(self) -> None:
        self.assertEqual(
            basis_evaluator_key_for_strategy("q1", "window_from_observable_basis"),
            "predicate_window_from_boundary_basis",
        )
        self.assertEqual(
            basis_evaluator_key_for_strategy("q2", "window_from_observable_basis"),
            "duration_additive_partial",
        )
        self.assertEqual(
            basis_evaluator_key_for_strategy("q4", "count_threshold_from_boundary_basis"),
            "count_threshold_from_boundary_basis",
        )
        self.assertIsNone(basis_evaluator_key_for_strategy("q5", "window_from_observable_basis"))

    def test_q1_window_evaluator_uses_window_sink_and_coalescer(self) -> None:
        basis = pl.DataFrame(
            {
                "EntityId": ["e1", "e1", "e2"],
                "Region": ["us", "us", "eu"],
                "From": [_dt("2024-01-01"), _dt("2024-01-02"), _dt("2024-01-01")],
                "To": [_dt("2024-01-02"), _dt("2024-01-03"), _dt("2024-01-03")],
                "_tr_q1": [True, True, False],
            }
        )

        evaluator = _evaluator(basis)
        frame, metrics = evaluator.evaluate("q1", "predicate_window_from_boundary_basis")

        self.assertEqual(frame.height, 1)
        self.assertEqual(frame["From"][0], _dt("2024-01-01"))
        self.assertEqual(frame["To"][0], _dt("2024-01-03"))
        self.assertEqual(metrics["coalesce_strategy"], "test_coalesce")
        self.assertTrue(metrics["transition_basis"])

    def test_q1_physical_visit_evaluator_validates_dispatch_plan(self) -> None:
        basis = pl.DataFrame(
            {
                "EntityId": ["e1"],
                "Region": ["us"],
                "From": [_dt("2024-01-01")],
                "To": [_dt("2024-01-02")],
                "_tr_q1": [True],
            }
        )

        evaluator = _evaluator(basis)
        frame, metrics = evaluator.evaluate_physical_visit(
            "q1",
            {
                "status": "visited",
                "evaluator_key": "predicate_window_from_boundary_basis",
                "sink_ids": ["window.from_boundary_basis"],
                "dispatch_plan": {
                    "evaluator_key": "predicate_window_from_boundary_basis",
                    "sink_ids": ["window.from_boundary_basis"],
                    "required_carriers": ["boundary_basis"],
                },
            },
        )

        self.assertEqual(frame.height, 1)
        self.assertTrue(metrics["physical_dispatch_validated"])
        self.assertEqual(metrics["physical_dispatch_sink_ids"], ["window.from_boundary_basis"])
        self.assertEqual(metrics["physical_dispatch_required_carriers"], ["boundary_basis"])

    def test_physical_visit_evaluator_rejects_sink_mismatch(self) -> None:
        evaluator = _evaluator(
            pl.DataFrame(
                {
                    "EntityId": ["e1"],
                    "Region": ["us"],
                    "From": [_dt("2024-01-01")],
                    "To": [_dt("2024-01-02")],
                    "_tr_q1": [True],
                }
            )
        )

        with self.assertRaises(ValueError):
            evaluator.evaluate_physical_visit(
                "q1",
                {
                    "status": "visited",
                    "evaluator_key": "predicate_window_from_boundary_basis",
                    "sink_ids": ["duration_aggregate.additive_partials"],
                    "dispatch_plan": {
                        "evaluator_key": "predicate_window_from_boundary_basis",
                        "sink_ids": ["duration_aggregate.additive_partials"],
                        "required_carriers": ["boundary_basis"],
                    },
                },
            )

    def test_physical_visit_evaluator_rejects_dispatch_plan_sink_mismatch(self) -> None:
        evaluator = _evaluator(
            pl.DataFrame(
                {
                    "EntityId": ["e1"],
                    "Region": ["us"],
                    "From": [_dt("2024-01-01")],
                    "To": [_dt("2024-01-02")],
                    "_tr_q1": [True],
                }
            )
        )

        with self.assertRaises(ValueError):
            evaluator.evaluate_physical_visit(
                "q1",
                {
                    "status": "visited",
                    "evaluator_key": "predicate_window_from_boundary_basis",
                    "sink_ids": ["window.from_boundary_basis"],
                    "dispatch_plan": {
                        "evaluator_key": "predicate_window_from_boundary_basis",
                        "sink_ids": ["threshold_window.from_count_timeline"],
                        "required_carriers": ["boundary_basis"],
                    },
                },
            )

    def test_physical_visit_evaluator_rejects_required_carrier_mismatch(self) -> None:
        evaluator = _evaluator(
            pl.DataFrame(
                {
                    "EntityId": ["e1"],
                    "Region": ["us"],
                    "From": [_dt("2024-01-01")],
                    "To": [_dt("2024-01-02")],
                    "_tr_q1": [True],
                }
            )
        )

        with self.assertRaisesRegex(ValueError, "required carrier mismatch"):
            evaluator.evaluate_physical_visit(
                "q1",
                {
                    "status": "visited",
                    "evaluator_key": "predicate_window_from_boundary_basis",
                    "sink_ids": ["window.from_boundary_basis"],
                    "dispatch_plan": {
                        "evaluator_key": "predicate_window_from_boundary_basis",
                        "sink_ids": ["window.from_boundary_basis"],
                        "required_carriers": ["window"],
                    },
                },
            )

    def test_q2_duration_evaluator_emits_partial_rows(self) -> None:
        basis = pl.DataFrame(
            {
                "EntityId": ["e1", "e2"],
                "Region": ["us", "eu"],
                "From": [_dt("2024-01-01"), _dt("2024-01-01")],
                "To": [_dt("2024-01-02"), _dt("2024-01-03")],
                "SpotPrice": [0.1, 0.2],
                "_tr_segment_count": [1, 2],
                "_tr_q2_where": [True, True],
            }
        )

        evaluator = _evaluator(basis)
        frame, metrics = evaluator.evaluate("q2", "duration_additive_partial")

        self.assertEqual(set(frame["Region"].to_list()), {"us", "eu"})
        self.assertTrue(metrics["partial"])
        self.assertEqual(metrics["coalesce_time_s"], 0.0)


def _evaluator(basis: pl.DataFrame) -> BasisReplayEvaluator:
    def coalesce_window_frame(_: str, frame: pl.DataFrame) -> tuple[pl.DataFrame, float, str]:
        if frame.height == 0:
            return frame, 0.0, "test_coalesce"
        key_columns = ["EntityId", "Region"]
        return (
            frame
            .group_by(key_columns)
            .agg([pl.col("From").min().alias("From"), pl.col("To").max().alias("To")])
            .sort(key_columns),
            0.0,
            "test_coalesce",
        )

    def q2_partials_lazy(
        intervals: pl.LazyFrame,
        *,
        value_column: str,
        group_columns: list[str],
    ) -> pl.LazyFrame:
        duration = (pl.col("To") - pl.col("From")).dt.total_seconds()
        return (
            intervals
            .with_columns(duration.alias("_duration_s"))
            .group_by(group_columns)
            .agg(
                [
                    (pl.col(value_column) * pl.col("_duration_s")).sum().alias("_weighted_sum"),
                    pl.col("_duration_s").sum().alias("total_duration_s"),
                    pl.col("_tr_segment_count").sum().alias("slot_count"),
                ]
            )
        )

    return BasisReplayEvaluator(
        basis=basis.lazy(),
        pk_columns=["EntityId", "Region"],
        q2_options={"where": "test", "value_column": "SpotPrice", "group_columns": ["Region"]},
        q4_group_column="Region",
        q4_count_threshold=1,
        q4_threshold_pushdown=False,
        q4_lazy_count_threshold=None,
        q4_can_reuse_q1=False,
        carriers={},
        collect_carrier=_collect,
        coalesce_window_frame=coalesce_window_frame,
        q2_basis_partials_lazy=q2_partials_lazy,
        count_step_lazy=lambda *_args, **_kwargs: pl.DataFrame().lazy(),
        compute_q4_from_q1_frame=lambda *_args, **_kwargs: (pl.DataFrame(), {}),
        finalize_q4_count_frame=lambda frame, **_kwargs: (frame, 0.0, {}),
    )


if __name__ == "__main__":
    unittest.main()
