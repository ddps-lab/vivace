from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import polars as pl

from vivace_olap.core.comparison import compare_q4_threshold_results
from vivace_olap.lambda_exec.io import load_transport_dataframe
from vivace_olap.packaging.build_lambda_package import build_role_package
from vivace_olap.lambda_exec.planner import build_runtime_plan
from vivace_olap.lambda_exec.protocol import ExecutionRequest, RuntimePlan
from vivace_olap.lambda_exec.worker_handler import run_execution_request


class LambdaCarrierPlannerTests(unittest.TestCase):
    def test_worker_package_contains_single_mode_carrier_merge_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            package_root = build_role_package("worker", Path(tmpdir))

            self.assertTrue((package_root / "vivace_olap/lambda_exec/worker_handler.py").exists())
            self.assertTrue((package_root / "vivace_olap/lambda_exec/merge.py").exists())

    def test_runtime_plan_uses_carrier_working_set_for_q4_memory(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "q4-carrier-pressure-plan-test",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "chunking_strategy": "monthly",
                "query_options": {
                    "transition_replay": True,
                    "transition_replay_policy": "direct",
                },
            }
        )
        with patch(
            "vivace_olap.lambda_exec.planner.estimate_input_pressure",
            return_value={
                "enabled": True,
                "max_boundary_bytes": 54 * 1024 * 1024,
                "total_bytes": 54 * 1024 * 1024,
            },
        ):
            plan = build_runtime_plan(request)

        self.assertEqual({task.memory_mb for task in plan.worker_tasks}, {5120})
        self.assertIn("carrier_working_set_factor=80", plan.planner_reason)
        self.assertIn("carrier_estimated_working_set_mb=4320.0", plan.planner_reason)
        decision = plan.planner_decision
        self.assertEqual(decision["mode"], "shadow_model_selection")
        self.assertGreaterEqual(decision["candidate_count"], 2)
        self.assertEqual(decision["objective_profile"], "cost")
        self.assertEqual(decision["predicted_peak_memory_mb"], 4320.0)
        self.assertEqual(decision["prediction_status"], "m7_initial_cost_model")
        self.assertIn("model_selected_candidate_id", decision)
        self.assertIn("pressure_table", decision)
        self.assertIn("rescue_policy", decision)

        round_tripped = RuntimePlan.from_dict(plan.to_dict())
        self.assertEqual(round_tripped.planner_decision["selected_candidate_id"], decision["selected_candidate_id"])

    def test_runtime_plan_uses_pk_shard_when_global_barrier_certificate_allows_it(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "q4-carrier-sharding-plan-test",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-04-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
            }
        )
        with patch(
            "vivace_olap.lambda_exec.planner.estimate_input_pressure",
            return_value={
                "enabled": True,
                "max_boundary_bytes": 246_577_081,
                "total_bytes": 246_577_081,
            },
        ):
            plan = build_runtime_plan(request)

        self.assertEqual(len(plan.worker_tasks), 8)
        self.assertEqual({task.memory_mb for task in plan.worker_tasks}, {3072})
        self.assertEqual({task.boundary.pk_shard_count for task in plan.worker_tasks}, {8})
        self.assertEqual({task.boundary.pk_shard for task in plan.worker_tasks}, set(range(8)))
        self.assertIn("pk_shard_count=8", plan.planner_reason)
        self.assertIn("carrier_estimated_working_set_mb=", plan.planner_reason)
        self.assertIn("carrier_shard_target_mb=", plan.planner_reason)
        decision = plan.planner_decision
        self.assertEqual(decision["selected_candidate_id"], "monthly-w3072-pk8-cohort1")
        self.assertIsNone(decision["axis_exactness_adjustment"])
        self.assertTrue(decision["final_axis_exactness_certificate"]["certified"])
        self.assertGreaterEqual(decision["legacy_shadow_rejected_candidate_summary"]["count"], 1)
        self.assertEqual(decision["current_m7_candidate_id"], "monthly-w3072-pk8-direct-s3_exchange")
        self.assertGreater(decision["predicted_working_set_bytes"], decision["predicted_carrier_bytes"])
        self.assertEqual(decision["predicted_merge_policy"]["merge_policy"], "direct_single_merge")
        self.assertEqual(
            decision["predicted_merge_policy"]["reason"],
            "predicted_carrier_bytes_within_direct_merge_budget",
        )

    def test_runtime_plan_sizes_pk_shards_from_projected_interval_bytes_when_available(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "q4-carrier-projected-sharding-plan-test",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-04-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
            }
        )
        projected_bytes = 144 * 1024 * 1024
        with patch(
            "vivace_olap.lambda_exec.planner.estimate_input_pressure",
            return_value={
                "enabled": True,
                "max_boundary_bytes": 246_577_081,
                "total_bytes": 246_577_081,
                "max_boundary_projected_bytes": projected_bytes,
                "total_projected_bytes": projected_bytes,
                "projected_byte_basis": "interval_column_compressed_bytes",
            },
        ):
            plan = build_runtime_plan(request)

        self.assertEqual(len(plan.worker_tasks), 5)
        self.assertEqual({task.boundary.pk_shard_count for task in plan.worker_tasks}, {5})
        self.assertIn("pk_shard_count=5", plan.planner_reason)
        self.assertIn("input_max_boundary_projected_bytes=150994944", plan.planner_reason)
        self.assertIn("carrier_sizing_byte_basis=interval_column_compressed_bytes", plan.planner_reason)
        self.assertIn("carrier_sizing_boundary_bytes=150994944", plan.planner_reason)
        decision = plan.planner_decision
        self.assertEqual(decision["selected_candidate_id"], "monthly-w3072-pk5-cohort1")
        self.assertEqual(decision["input_pressure"]["max_boundary_bytes"], 246_577_081)
        self.assertEqual(decision["input_pressure"]["max_boundary_projected_bytes"], projected_bytes)
        self.assertEqual(decision["input_pressure"]["sizing_boundary_bytes"], projected_bytes)
        self.assertGreater(decision["predicted_working_set_bytes"], decision["predicted_carrier_bytes"])

    def test_runtime_plan_sizes_aligned_cohort_shards_from_projected_selectivity_when_available(self) -> None:
        candidate_keys = [{"page_id": str(index)} for index in range(9)]
        projected_bytes = 256 * 1024 * 1024
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "aq-count-projected-cohort-selectivity-plan-test",
                "dataset": "wikipedia_revision_size_campaign_202603_202605_month",
                "queries": ["aq_count"],
                "cold_tier_form": "interval",
                "start": "2026-03-01",
                "end": "2026-04-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 5120,
                "query_options": {
                    "planner_selection_mode": "shadow",
                    "aq_count": {
                        "reference_key": {"page_id": "reference"},
                        "candidate_keys": candidate_keys,
                        "value_column": "size",
                        "comparator": "gt",
                    },
                },
            }
        )

        with patch(
            "vivace_olap.lambda_exec.planner.estimate_input_pressure",
            return_value={
                "enabled": True,
                "input_form": "interval",
                "pressure_basis": "closed_interval_atom_files",
                "boundary_bytes": [
                    {
                        "ap_period": "2026-03",
                        "start": "2026-03-01",
                        "end": "2026-04-01",
                        "bytes": 707_275_033,
                        "file_count": 1,
                        "projected_bytes_available": True,
                        "projected_bytes": projected_bytes,
                        "interval_distinct_entity_count": 1_000_000,
                    },
                ],
                "row_width_bytes": 128,
                "max_boundary_bytes": 707_275_033,
                "total_bytes": 707_275_033,
                "max_boundary_projected_bytes": projected_bytes,
                "total_projected_bytes": projected_bytes,
                "projected_byte_basis": "interval_column_compressed_bytes",
                "min_boundary_distinct_entity_count": 1_000_000,
            },
        ):
            plan = build_runtime_plan(request)

        self.assertEqual(len(plan.worker_tasks), 1)
        self.assertEqual({task.boundary.cohort_shard_count for task in plan.worker_tasks}, {None})
        self.assertIn("cohort_shard_count=1", plan.planner_reason)
        aligned_pressure = plan.planner_decision["aligned_cohort_pressure"]
        self.assertTrue(aligned_pressure["enabled"])
        self.assertEqual(aligned_pressure["basis_byte_source"], "projected_cohort_selectivity")
        self.assertEqual(aligned_pressure["selected_cohort_shard_count"], 1)
        self.assertLess(aligned_pressure["max_worker_predicted_peak_memory_mb"], aligned_pressure["memory_target_mb"])

    def test_runtime_plan_does_not_shard_small_boundary_even_with_high_expansion_factor(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "q4-carrier-small-boundary-plan-test",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2024-06-01",
                "end": "2024-08-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
            }
        )
        with patch(
            "vivace_olap.lambda_exec.planner.estimate_input_pressure",
            return_value={
                "enabled": True,
                "max_boundary_bytes": 56 * 1024 * 1024,
                "total_bytes": 112 * 1024 * 1024,
            },
        ):
            plan = build_runtime_plan(request)

        self.assertEqual(len(plan.worker_tasks), 2)
        self.assertEqual({task.boundary.pk_shard_count for task in plan.worker_tasks}, {None})
        self.assertIn("pk_shard_count=1", plan.planner_reason)
        self.assertIn("carrier_shard_min_boundary_mb=128.0", plan.planner_reason)

    def test_runtime_plan_groups_adjacent_ap_atoms_under_pressure_budget(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "pressure-grouped-plan-test",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2024-06-01",
                "end": "2024-09-01",
                "chunking_strategy": "pressure_grouped",
                "query_options": {"pressure_group_target_bytes": 100},
            }
        )
        with patch(
            "vivace_olap.lambda_exec.planner.estimate_input_pressure",
            return_value={
                "enabled": True,
                "boundary_bytes": [
                    {"ap_period": "2024-06", "start": "2024-06-01", "end": "2024-07-01", "bytes": 20},
                    {"ap_period": "2024-07", "start": "2024-07-01", "end": "2024-08-01", "bytes": 20},
                    {"ap_period": "2024-08", "start": "2024-08-01", "end": "2024-09-01", "bytes": 90},
                ],
                "max_boundary_bytes": 90,
                "total_bytes": 130,
            },
        ):
            plan = build_runtime_plan(request)

        self.assertEqual([task.boundary.ap_period for task in plan.worker_tasks], ["2024-06..2024-07", "2024-08"])
        self.assertEqual([(task.boundary.start, task.boundary.end) for task in plan.worker_tasks], [
            ("2024-06-01", "2024-08-01"),
            ("2024-08-01", "2024-09-01"),
        ])
        decision = plan.planner_decision
        self.assertTrue(decision["ap_grouping"]["enabled"])
        self.assertEqual(decision["ap_grouping"]["ap_atom_count"], 3)
        self.assertEqual(decision["ap_grouping"]["chunk_count"], 2)
        self.assertEqual(decision["ap_grouping"]["groups"][0]["ap_atoms"], ["2024-06", "2024-07"])
        self.assertIn("base_boundary_strategy=monthly", plan.planner_reason)

    def test_runtime_plan_honors_carrier_sharding_ablation_knob(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "q4-carrier-sharding-off-plan-test",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-04-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {"planner_carrier_sharding": False},
            }
        )
        with patch(
            "vivace_olap.lambda_exec.planner.estimate_input_pressure",
            return_value={
                "enabled": True,
                "max_boundary_bytes": 246_577_081,
                "total_bytes": 246_577_081,
            },
        ):
            plan = build_runtime_plan(request)

        self.assertEqual(len(plan.worker_tasks), 1)
        self.assertIn("pk_shard_count=1", plan.planner_reason)

    def test_runtime_plan_does_not_shard_streaming_python_transition_replay(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "q4-streaming-python-no-shard-plan-test",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-04-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "transition_replay": True,
                    "transition_replay_policy": "streaming_python",
                },
            }
        )
        with patch(
            "vivace_olap.lambda_exec.planner.estimate_input_pressure",
            return_value={
                "enabled": True,
                "max_boundary_bytes": 246_577_081,
                "total_bytes": 246_577_081,
            },
        ):
            plan = build_runtime_plan(request)

        self.assertEqual(len(plan.worker_tasks), 1)
        self.assertIn("pk_shard_count=1", plan.planner_reason)
        self.assertIn(
            "carrier_sharding_disabled_reason=transition_replay_policy=streaming_python",
            plan.planner_reason,
        )

    def test_single_mode_explicit_transition_replay_uses_carrier_and_merge_law(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            pl.DataFrame(
                {
                    "Time": [
                        datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                        datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    ],
                    "InstanceType": ["a", "b"],
                    "Region": ["us-west-2", "us-west-2"],
                    "AZ": ["1a", "1b"],
                    "SpotPrice": [0.04, 0.20],
                    "SPS": [3, 1],
                }
            ).write_parquet(root / "2024-06_AP.parquet")
            pl.DataFrame(
                {
                    "Time": [
                        datetime(2024, 6, 10, 0, 0, tzinfo=timezone.utc),
                        datetime(2024, 6, 20, 0, 0, tzinfo=timezone.utc),
                        datetime(2024, 6, 10, 0, 0, tzinfo=timezone.utc),
                        datetime(2024, 6, 20, 0, 0, tzinfo=timezone.utc),
                    ],
                    "InstanceType": ["a", "a", "b", "b"],
                    "Region": ["us-west-2", "us-west-2", "us-west-2", "us-west-2"],
                    "AZ": ["1a", "1a", "1b", "1b"],
                    "SpotPrice": [0.03, 0.02, 0.30, 0.02],
                    "SPS": [4, 5, 1, 2],
                }
            ).write_parquet(root / "2024-06.parquet")

            base_payload = {
                "mode": "single",
                "query_id": "single-transition-replay",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q4"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
                "query_options": {
                    "carrier_replay": False,
                    "q4": {"count_threshold": 0},
                },
            }
            baseline = run_execution_request(ExecutionRequest.from_dict(base_payload))
            candidate = run_execution_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_id": "single-transition-replay-candidate",
                        "query_options": {
                            "transition_replay": True,
                            "transition_replay_policy": "direct",
                            "assume_pk_time_ordered": True,
                            "q4": {"count_threshold": 0},
                        },
                    }
                )
            )

        self.assertEqual(candidate.status, "ok")
        self.assertTrue(candidate.metrics["single_mode_planned_replay"])
        self.assertEqual(candidate.metrics["replay_mode"], "ap_seeded_transition_replay")
        baseline_q4 = load_transport_dataframe(baseline.results["q4"])
        candidate_q4 = load_transport_dataframe(candidate.results["q4"])
        self.assertTrue(
            compare_q4_threshold_results(
                candidate_q4,
                baseline_q4,
                group_column="Region",
            )["equivalent"]
        )


if __name__ == "__main__":
    unittest.main()
