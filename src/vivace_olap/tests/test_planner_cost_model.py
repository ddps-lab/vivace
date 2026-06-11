from __future__ import annotations

import inspect
from pathlib import Path
import unittest
from unittest.mock import patch

from vivace_olap.core.config import QuerySpec, resolve_dataset_spec, resolve_query_spec
from vivace_olap.ir import LogicalNode, LogicalPlan, LogicalType, logical_plan_to_dict, macro_plan_for_query
from vivace_olap.lambda_exec.logical_plan import logical_plan_for_request_query
from vivace_olap.lambda_exec.planner import _carrier_working_set_factor, build_runtime_plan
from vivace_olap.lambda_exec.protocol import ExecutionRequest, OlapQueryRequest
from vivace_olap.planner.candidates import (
    enumerate_candidates,
    measured_oracle_surface_summary,
    select_certified_feasible_candidate,
    select_costed_operator_candidate,
    select_guarded_model_candidate,
    select_model_candidate,
    select_pressure_regime_candidate,
)
from vivace_olap.planner.cost_model import evaluate_feasibility, merge_plan_diagnostics, predict_cost
from vivace_olap.planner.pressure import APAtomPressure, PressureTable
from vivace_olap.planner.regret import load_measured_candidates_csv, regret_against_surface

TEST_QUERY = QuerySpec(
    id="test",
    dataset_id="aws",
    selection_column="SPS",
    selection_threshold=2,
    selection_op="lt",
    secondary_condition_column="Savings",
    secondary_condition_threshold=25,
    secondary_condition_op="gt",
    group_column="Region",
    aggregation_value_column="SpotPrice",
    aggregation_value_threshold=0.5,
    aggregation_value_op="lt",
    count_threshold=3,
)



def _requires_local_corpus(dataset_id):
    import unittest as _unittest
    from pathlib import Path as _Path

    try:
        from vivace_olap.core.config import resolve_dataset_spec as _resolve

        _present = _Path(_resolve(dataset_id).dedup_data_path).exists()
    except Exception:
        _present = False
    return _unittest.skipUnless(_present, f"local corpus for {dataset_id!r} not staged")


class PlannerCostModelTests(unittest.TestCase):
    def test_merge_plan_diagnostics_separates_tree_levels_from_invocations(self) -> None:
        self.assertEqual(
            merge_plan_diagnostics(worker_count=12, merge_policy="tree_fan_in_4"),
            {
                "fan_in": 4,
                "critical_path_levels": 2,
                "invocation_count": 4,
            },
        )
        self.assertEqual(
            merge_plan_diagnostics(worker_count=64, merge_policy="tree_fan_in_8"),
            {
                "fan_in": 8,
                "critical_path_levels": 2,
                "invocation_count": 9,
            },
        )
        self.assertEqual(
            merge_plan_diagnostics(worker_count=12, merge_policy="direct"),
            {
                "fan_in": 12,
                "critical_path_levels": 1,
                "invocation_count": 1,
            },
        )
        self.assertEqual(
            merge_plan_diagnostics(worker_count=1, merge_policy="tree_fan_in_4"),
            {
                "fan_in": None,
                "critical_path_levels": 0,
                "invocation_count": 0,
            },
        )

    def test_cost_prediction_reports_merge_latency_and_billing_axes_separately(self) -> None:
        feasibility = evaluate_feasibility(
            predicted_peak_memory_mb=100.0,
            worker_memory_mb=3072,
            predicted_carrier_bytes=1024,
            merge_policy="tree_fan_in_4",
            merge_memory_mb=5120,
            transport_policy="s3_exchange",
            rescue_allowed=False,
        )

        prediction = predict_cost(
            scan_bytes=1024,
            basis_rows=1,
            carrier_rows=1,
            predicted_peak_memory_mb=100.0,
            predicted_carrier_bytes=1024,
            worker_memory_mb=3072,
            worker_count=12,
            merge_policy="tree_fan_in_4",
            merge_memory_mb=5120,
            feasibility=feasibility,
        )

        self.assertEqual(prediction.predicted_merge_critical_path_levels, 2)
        self.assertEqual(prediction.predicted_merge_invocation_count, 4)
        self.assertEqual(prediction.predicted_merge_fan_in, 4)
        self.assertEqual(prediction.request_count, 1 + 12 + 4)
        self.assertGreater(prediction.predicted_merge_time_s, 0.0)
        self.assertGreater(prediction.predicted_merge_gb_s, 0.0)

    def test_cost_prediction_models_lambda_memory_tier_speedup(self) -> None:
        feasibility_3072 = evaluate_feasibility(
            predicted_peak_memory_mb=100.0,
            worker_memory_mb=3072,
            predicted_carrier_bytes=1024,
            merge_policy="direct",
            merge_memory_mb=5120,
            transport_policy="s3_exchange",
            rescue_allowed=False,
        )
        feasibility_10240 = evaluate_feasibility(
            predicted_peak_memory_mb=100.0,
            worker_memory_mb=10240,
            predicted_carrier_bytes=1024,
            merge_policy="direct",
            merge_memory_mb=5120,
            transport_policy="s3_exchange",
            rescue_allowed=False,
        )

        low_memory = predict_cost(
            scan_bytes=512 * 1024 * 1024,
            basis_rows=500_000,
            carrier_rows=50_000,
            predicted_peak_memory_mb=100.0,
            predicted_carrier_bytes=1024,
            worker_memory_mb=3072,
            worker_count=2,
            merge_policy="direct",
            merge_memory_mb=5120,
            feasibility=feasibility_3072,
        )
        high_memory = predict_cost(
            scan_bytes=512 * 1024 * 1024,
            basis_rows=500_000,
            carrier_rows=50_000,
            predicted_peak_memory_mb=100.0,
            predicted_carrier_bytes=1024,
            worker_memory_mb=10240,
            worker_count=2,
            merge_policy="direct",
            merge_memory_mb=5120,
            feasibility=feasibility_10240,
        )

        self.assertLess(high_memory.predicted_worker_time_s, low_memory.predicted_worker_time_s)
        self.assertLess(high_memory.predicted_latency_s, low_memory.predicted_latency_s)

    def test_costed_operator_keeps_cpu_bound_high_memory_candidate_outside_slack(self) -> None:
        pressure = PressureTable(
            query_family="q2",
            row_width_bytes=128,
            atoms=tuple(
                APAtomPressure(
                    start=f"2025-0{idx + 1}-01",
                    end=f"2025-0{idx + 2}-01",
                    ap_period=f"2025-0{idx + 1}",
                    cp_bytes=80 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=100_000,
                    ap_rows=0,
                    estimated_basis_rows=100_000,
                    estimated_carrier_rows=5_000,
                    estimated_carrier_bytes=4096,
                )
                for idx in range(2)
            ),
        )
        current_id = "monthly-w3072-pk1-direct-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072, 5120, 10240),
            shard_counts=(1,),
            merge_policies=("direct",),
            max_candidates=20,
        )

        selected = select_costed_operator_candidate(candidates, current_candidate_id=current_id)

        self.assertIsNotNone(selected)
        self.assertEqual(selected.candidate_id, "monthly-w10240-pk1-direct-s3_exchange")

    def test_feasibility_rejects_memory_payload_and_direct_merge_limits(self) -> None:
        result = evaluate_feasibility(
            predicted_peak_memory_mb=4000.0,
            worker_memory_mb=3072,
            predicted_carrier_bytes=200 * 1024 * 1024,
            merge_policy="direct",
            merge_memory_mb=5120,
            transport_policy="direct_payload",
            rescue_allowed=False,
        )

        self.assertFalse(result.feasible)
        self.assertIn("worker_memory_exceeds_tier", result.reject_reasons)
        self.assertIn("payload_exceeds_limit", result.reject_reasons)
        self.assertIn("direct_merge_exceeds_budget", result.reject_reasons)
        self.assertIn("requires_rescue_not_allowed", result.reject_reasons)
        self.assertGreater(result.gate_values["worker_memory_pressure"], 1.0)
        self.assertEqual(result.gate_values["direct_payload_limit_bytes"], 6 * 1024 * 1024)

    def test_feasibility_records_s3_timeout_and_final_materialization_gates(self) -> None:
        result = evaluate_feasibility(
            predicted_peak_memory_mb=100.0,
            worker_memory_mb=3072,
            predicted_carrier_bytes=1024,
            merge_policy="tree_fan_in_4",
            merge_memory_mb=5120,
            transport_policy="s3_exchange",
            rescue_allowed=False,
            predicted_s3_exchange_bytes=600 * 1024 * 1024,
            predicted_merge_payload_bytes=5 * 1024 * 1024 * 1024,
            predicted_final_materialization_bytes=128 * 1024 * 1024,
            predicted_task_time_s=900.0,
            timeout_s=840.0,
        )

        self.assertFalse(result.feasible)
        self.assertIn("s3_exchange_exceeds_limit", result.reject_reasons)
        self.assertIn("merge_payload_exceeds_memory_budget", result.reject_reasons)
        self.assertIn("final_materialization_exceeds_budget", result.reject_reasons)
        self.assertIn("timeout_exceeds_budget", result.reject_reasons)
        self.assertIn("requires_rescue_not_allowed", result.reject_reasons)
        self.assertEqual(result.gate_values["predicted_s3_exchange_bytes"], 600 * 1024 * 1024)
        self.assertEqual(result.gate_values["predicted_final_materialization_bytes"], 128 * 1024 * 1024)
        self.assertEqual(result.gate_values["predicted_task_time_s"], 900.0)

    def test_feasibility_marks_near_timeout_and_large_s3_as_risks(self) -> None:
        result = evaluate_feasibility(
            predicted_peak_memory_mb=100.0,
            worker_memory_mb=3072,
            predicted_carrier_bytes=1024,
            merge_policy="tree_fan_in_4",
            merge_memory_mb=5120,
            transport_policy="s3_exchange",
            rescue_allowed=False,
            predicted_s3_exchange_bytes=256 * 1024 * 1024,
            predicted_merge_payload_bytes=1024,
            predicted_final_materialization_bytes=1024,
            predicted_task_time_s=720.0,
            timeout_s=840.0,
        )

        self.assertTrue(result.feasible)
        self.assertIn("large_s3_exchange", result.risk_reasons)
        self.assertIn("timeout_near_budget", result.risk_reasons)

    def test_candidate_enumeration_scores_and_selects_feasible_candidate(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=32 * 1024 * 1024,
                    ap_bytes=4 * 1024 * 1024,
                    cp_rows=10,
                    ap_rows=1,
                    estimated_basis_rows=11,
                    estimated_carrier_rows=22,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )

        candidates = enumerate_candidates(
            pressure,
            strategies=("single", "monthly"),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            max_candidates=20,
        )
        selected = select_model_candidate(candidates)

        self.assertGreaterEqual(len(candidates), 10)
        self.assertIsNotNone(selected)
        self.assertTrue(any(candidate.feasibility.feasible for candidate in candidates))
        self.assertTrue(all(candidate.prediction.predicted_cost_usd > 0 for candidate in candidates))
        self.assertEqual({candidate.strategy for candidate in candidates}, {"single", "monthly"})
        current_candidates = [candidate for candidate in candidates if candidate.current_heuristic]
        self.assertEqual([candidate.candidate_id for candidate in current_candidates], ["monthly-w3072-pk1-none-s3_exchange"])

    def test_candidate_enumeration_defaults_to_runtime_transport(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=1024,
                    ap_bytes=1024,
                    cp_rows=1,
                    ap_rows=1,
                    estimated_basis_rows=2,
                    estimated_carrier_rows=2,
                    estimated_carrier_bytes=128,
                ),
            ),
        )

        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            max_candidates=20,
        )
        explicit_candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            transport_policies=("direct_payload", "s3_exchange"),
            max_candidates=20,
        )

        self.assertEqual({candidate.transport_policy for candidate in candidates}, {"s3_exchange"})
        self.assertEqual({candidate.transport_policy for candidate in explicit_candidates}, {"direct_payload", "s3_exchange"})

    def test_candidate_enumeration_includes_cohort_shard_axis(self) -> None:
        pressure = PressureTable(
            query_family="aq_topk",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2024-06-01",
                    end="2024-07-01",
                    ap_period="2024-06",
                    cp_bytes=1024,
                    ap_bytes=1024,
                    cp_rows=1,
                    ap_rows=1,
                    estimated_basis_rows=2,
                    estimated_carrier_rows=2,
                    estimated_carrier_bytes=128,
                ),
            ),
        )

        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            current_cohort_shard_count=1,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1,),
            cohort_shard_counts=(1, 2),
            merge_policies=("direct",),
            transport_policies=("s3_exchange",),
            max_candidates=4,
        )

        by_cohort = {candidate.cohort_shard_count: candidate for candidate in candidates}
        self.assertEqual(set(by_cohort), {1, 2})
        self.assertEqual(by_cohort[1].candidate_id, "monthly-w3072-pk1-none-s3_exchange")
        self.assertEqual(by_cohort[2].candidate_id, "monthly-w3072-pk1-cohort2-direct-s3_exchange")
        self.assertEqual(by_cohort[2].worker_count, by_cohort[1].worker_count * 2)
        self.assertEqual(by_cohort[2].to_dict()["cohort_shard_count"], 2)

    def test_candidate_enumeration_exposes_ap_grouping_axis(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=tuple(
                APAtomPressure(
                    start=f"2025-{month:02d}-01",
                    end=f"2025-{month + 1:02d}-01",
                    ap_period=f"2025-{month:02d}",
                    cp_bytes=1024,
                    ap_bytes=1024,
                    cp_rows=1,
                    ap_rows=1,
                    estimated_basis_rows=2,
                    estimated_carrier_rows=4,
                    estimated_carrier_bytes=128,
                )
                for month in range(3, 7)
            ),
        )

        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-direct-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1,),
            ap_grouping_policies=("none", "byte_bounded"),
            byte_bounded_grouped_chunk_count=2,
            merge_policies=("direct",),
            transport_policies=("s3_exchange",),
            max_candidates=4,
        )

        by_grouping = {candidate.ap_grouping: candidate for candidate in candidates}
        self.assertEqual(set(by_grouping), {"none", "byte_bounded"})
        self.assertEqual(by_grouping["none"].chunk_count, 4)
        self.assertEqual(by_grouping["byte_bounded"].chunk_count, 2)
        self.assertIn("-apgroup-byte_bounded-", by_grouping["byte_bounded"].candidate_id)

    def test_candidate_generator_signature_excludes_provider_workload_and_date_inputs(self) -> None:
        parameters = set(inspect.signature(enumerate_candidates).parameters)

        self.assertFalse(
            parameters
            & {
                "provider",
                "dataset",
                "workload_id",
                "benchmark_id",
                "query_id",
                "start",
                "end",
                "date",
            }
        )

    def test_measured_oracle_surface_records_bounded_axis_coverage(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=1024,
                    ap_bytes=1024,
                    cp_rows=1,
                    ap_rows=1,
                    estimated_basis_rows=2,
                    estimated_carrier_rows=4,
                    estimated_carrier_bytes=128,
                ),
                APAtomPressure(
                    start="2025-04-01",
                    end="2025-05-01",
                    ap_period="2025-04",
                    cp_bytes=1024,
                    ap_bytes=1024,
                    cp_rows=1,
                    ap_rows=1,
                    estimated_basis_rows=2,
                    estimated_carrier_rows=4,
                    estimated_carrier_bytes=128,
                ),
            ),
        )
        current_id = "monthly-w3072-pk1-direct-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072, 5120),
            shard_counts=(1,),
            merge_policies=("direct", "tree_fan_in_4"),
            transport_policies=("s3_exchange",),
            max_candidates=16,
        )

        summary = measured_oracle_surface_summary(
            candidates,
            max_candidates=3,
            protected_candidate_ids=(current_id,),
        )

        self.assertFalse(summary["global_oracle_claim"])
        self.assertEqual(summary["policy"], "feasible_dominance_then_axis_representatives")
        self.assertGreater(summary["full_candidate_count"], summary["selected_candidate_count"])
        self.assertIn(current_id, summary["selected_candidate_ids"])
        self.assertLessEqual(summary["selected_candidate_count"], 3)
        self.assertIn("worker_memory_mb", summary["axis_coverage"])
        self.assertIn(5120, summary["axis_coverage"]["worker_memory_mb"])

    def test_candidate_enumeration_rejects_unknown_carrier_law(self) -> None:
        pressure = PressureTable(
            query_family="unknown_query_family",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=1024,
                    ap_bytes=1024,
                    cp_rows=1,
                    ap_rows=1,
                    estimated_basis_rows=2,
                    estimated_carrier_rows=2,
                    estimated_carrier_bytes=128,
                ),
            ),
        )

        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=None,
            max_candidates=2,
        )

        self.assertTrue(candidates)
        self.assertTrue(all("carrier_law_illegal" in candidate.feasibility.reject_reasons for candidate in candidates))

    def test_candidate_enumeration_accepts_aligned_carrier_law(self) -> None:
        pressure = PressureTable(
            query_family="aq_topk",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2024-06-01",
                    end="2024-07-01",
                    ap_period="2024-06",
                    cp_bytes=1024,
                    ap_bytes=1024,
                    cp_rows=1,
                    ap_rows=1,
                    estimated_basis_rows=2,
                    estimated_carrier_rows=2,
                    estimated_carrier_bytes=128,
                ),
            ),
        )

        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=None,
            max_candidates=2,
        )

        self.assertTrue(candidates)
        self.assertTrue(any(candidate.feasibility.feasible for candidate in candidates))
        self.assertTrue(all("carrier_law_illegal" not in candidate.feasibility.reject_reasons for candidate in candidates))

    def test_candidate_enumeration_can_scale_memory_pressure_for_ablation(self) -> None:
        pressure = PressureTable(
            query_family="q2",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=64 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=10,
                    ap_rows=1,
                    estimated_basis_rows=11,
                    estimated_carrier_rows=22,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )

        baseline = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1,),
            working_set_expansion_factor=48,
            max_candidates=4,
        )[0]
        scaled = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1,),
            working_set_expansion_factor=48,
            memory_pressure_scale=0.5,
            max_candidates=4,
        )[0]

        self.assertAlmostEqual(scaled.predicted_peak_memory_mb, baseline.predicted_peak_memory_mb * 0.5)

    def test_large_scan_small_materialized_stays_in_tier_without_pk_shard(self) -> None:
        # SCD2-like atom: the compressed scan is large, but the materialized
        # basis the worker holds after overlap is small. Peak must be driven by
        # the materialized basis, so a single unsharded worker fits the tier.
        scan_bytes = 512 * 1024 * 1024
        pressure = PressureTable(
            query_family="q1",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=scan_bytes,
                    ap_bytes=0,
                    cp_rows=scan_bytes // 128,
                    ap_rows=0,
                    estimated_basis_rows=50_000,
                    estimated_carrier_rows=50_000,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        current_id = "monthly-w3072-pk1-none-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1, 2, 4, 8),
            working_set_expansion_factor=64,
            max_candidates=20,
        )

        selected = select_model_candidate(candidates)

        self.assertIsNotNone(selected)
        # Scan stays large (it is not what bounds memory), peak stays small, and
        # the planner does not add a PK shard it does not need.
        self.assertEqual(selected.scan_bytes, scan_bytes)
        self.assertEqual(selected.shard_count, 1)
        self.assertTrue(selected.feasibility.feasible)
        self.assertLess(selected.predicted_peak_memory_mb, 3072 * 0.95)
        # The old scan-based peak (scan x factor) would have exceeded the tier.
        self.assertGreater((scan_bytes * 64) / (1024 * 1024), 3072)

    def test_large_materialized_basis_forces_pk_shard_via_feasibility_gate(self) -> None:
        # Same large scan, but now the materialized basis is genuinely large, so
        # an unsharded worker exceeds the tier and the feasibility gate must
        # shard the primary key up to fit.
        pressure = PressureTable(
            query_family="q1",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=512 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=2_560_000,
                    ap_rows=0,
                    estimated_basis_rows=2_560_000,
                    estimated_carrier_rows=2_560_000,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        current_id = "monthly-w3072-pk1-none-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1, 2, 4, 8, 12),
            working_set_expansion_factor=64,
            max_candidates=30,
        )

        unsharded = next(
            candidate
            for candidate in candidates
            if candidate.shard_count == 1 and candidate.worker_memory_mb == 3072
        )
        self.assertFalse(unsharded.feasibility.feasible)
        self.assertIn("worker_memory_exceeds_tier", unsharded.feasibility.reject_reasons)

        selected = select_model_candidate(candidates)
        guarded = select_model_candidate(candidates, current_candidate_id=current_id)
        self.assertIsNotNone(selected)
        self.assertGreater(selected.shard_count, 1)
        self.assertTrue(selected.feasibility.feasible)
        self.assertLessEqual(selected.predicted_peak_memory_mb, 3072 * 0.95)
        self.assertIsNotNone(guarded)
        self.assertNotEqual(guarded.candidate_id, current_id)
        self.assertTrue(guarded.feasibility.feasible)

    def test_scan_cost_increases_with_pk_shard(self) -> None:
        # PK shard does not reduce the per-worker scan, so adding shards adds
        # workers that each pay the same scan cost. Worker GB-s must increase
        # with shard count; this protects the existing scan-cost behavior.
        pressure = PressureTable(
            query_family="q1",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=200 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=200 * 1024 * 1024 // 128,
                    ap_rows=0,
                    estimated_basis_rows=50_000,
                    estimated_carrier_rows=50_000,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1, 4),
            working_set_expansion_factor=64,
            max_candidates=20,
        )

        def pick(shard: int):
            return next(
                candidate
                for candidate in candidates
                if candidate.shard_count == shard and candidate.worker_memory_mb == 3072
            )

        shard1 = pick(1)
        shard4 = pick(4)
        # Same per-worker scan, more workers -> higher aggregate scan cost.
        self.assertEqual(shard1.scan_bytes, shard4.scan_bytes)
        self.assertGreater(
            shard4.prediction.predicted_worker_gb_s,
            shard1.prediction.predicted_worker_gb_s,
        )
        self.assertGreater(
            shard4.prediction.predicted_cost_usd,
            shard1.prediction.predicted_cost_usd,
        )

    def test_peak_memory_divides_by_pk_shard_exactly_once(self) -> None:
        # The materialized basis must be divided by the shard count once. If the
        # shard division were applied twice (e.g., to an already-sharded basis),
        # peak would scale as 1/shard^2 and this ratio would be ~4, not ~2.
        pressure = PressureTable(
            query_family="q1",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=256 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=2_000_000,
                    ap_rows=0,
                    estimated_basis_rows=2_000_000,
                    estimated_carrier_rows=2_000_000,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(10240,),
            shard_counts=(1, 2),
            working_set_expansion_factor=64,
            max_candidates=20,
        )

        def peak(shard: int) -> float:
            return next(
                candidate
                for candidate in candidates
                if candidate.shard_count == shard and candidate.worker_memory_mb == 10240
            ).predicted_peak_memory_mb

        self.assertAlmostEqual(peak(1) / peak(2), 2.0, places=6)

    def test_peak_memory_divides_by_cohort_shard_for_aligned_basis(self) -> None:
        pressure = PressureTable(
            query_family="aq_topk",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=256 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=2_000_000,
                    ap_rows=0,
                    estimated_basis_rows=2_000_000,
                    estimated_carrier_rows=2_000_000,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-none-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(10240,),
            shard_counts=(1,),
            cohort_shard_counts=(1, 2),
            working_set_expansion_factor=64,
            max_candidates=20,
        )

        def peak(cohort_shards: int) -> float:
            return next(
                candidate
                for candidate in candidates
                if candidate.cohort_shard_count == cohort_shards and candidate.worker_memory_mb == 10240
            ).predicted_peak_memory_mb

        self.assertAlmostEqual(peak(1) / peak(2), 2.0, places=6)

    def test_non_carrier_replay_icp_factor_floor_is_oom_safe(self) -> None:
        # AWS ICP calibration (2026-05-29) measured an aligned-query worker peak
        # of ~2268 MB on a ~55 MB atom (~41x the compressed scan), far above the
        # prior non-carrier-replay floor of 8. The floor must cover that decode
        # cost so aligned/simple queries are not routed to a too-small tier.
        aligned = OlapQueryRequest(start="2025-03-01", end="2025-04-01", dataset="aws", queries=("aq_topk",))
        self.assertGreaterEqual(_carrier_working_set_factor(aligned), 48)
        # Carrier-replay queries keep their (already RSS-tracking) factors.
        replay = OlapQueryRequest(start="2025-03-01", end="2025-04-01", dataset="aws", queries=("q1",))
        self.assertEqual(_carrier_working_set_factor(replay), 64)

    def test_guarded_selection_stays_inside_bounded_memory_relaxation(self) -> None:
        pressure = PressureTable(
            query_family="q1",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=96 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=10,
                    ap_rows=1,
                    estimated_basis_rows=11,
                    estimated_carrier_rows=22,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        current_id = "monthly-w3072-pk1-none-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072, 5120),
            shard_counts=(1, 2),
            working_set_expansion_factor=32,
            max_candidates=16,
        )

        raw_selected = select_model_candidate(candidates)
        guarded_selected = select_guarded_model_candidate(candidates, current_candidate_id=current_id)

        self.assertIsNotNone(raw_selected)
        self.assertIsNotNone(guarded_selected)
        self.assertEqual(guarded_selected.shard_count, 1)
        self.assertLessEqual(
            guarded_selected.predicted_peak_memory_mb,
            guarded_selected.worker_memory_mb * 1.35,
        )
        self.assertEqual(guarded_selected.candidate_id, current_id)

    def test_guarded_selection_rejects_memory_tier_increase_without_pressure_relief(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=tuple(
                APAtomPressure(
                    start=f"2025-{month:02d}-01",
                    end=f"2025-{month + 1:02d}-01",
                    ap_period=f"2025-{month:02d}",
                    cp_bytes=140 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=10,
                    ap_rows=0,
                    estimated_basis_rows=10,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                )
                for month in range(3, 9)
            ),
        )
        current_id = "monthly-w3072-pk1-direct-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072, 10240),
            shard_counts=(1,),
            working_set_expansion_factor=10,
            max_candidates=16,
        )

        current = next(candidate for candidate in candidates if candidate.candidate_id == current_id)
        overprovision_candidates = [
            candidate
            for candidate in candidates
            if candidate.worker_memory_mb > current.worker_memory_mb
            and candidate.worker_count == current.worker_count
            and candidate.prediction.request_count == current.prediction.request_count
        ]
        guarded_selected = select_guarded_model_candidate(candidates, current_candidate_id=current_id)

        self.assertTrue(overprovision_candidates)
        self.assertIsNotNone(guarded_selected)
        self.assertEqual(guarded_selected.candidate_id, current_id)

    def test_guarded_selection_rejects_unbounded_soft_memory_overflow(self) -> None:
        # Peak memory is now driven by materialized basis, so high pressure is
        # expressed by a large overlap basis consistent with the scan bytes.
        pressure = PressureTable(
            query_family="q3_u",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=420 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=420 * 1024 * 1024 // 128,
                    ap_rows=0,
                    estimated_basis_rows=420 * 1024 * 1024 // 128,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                ),
                APAtomPressure(
                    start="2025-04-01",
                    end="2025-05-01",
                    ap_period="2025-04",
                    cp_bytes=360 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=360 * 1024 * 1024 // 128,
                    ap_rows=0,
                    estimated_basis_rows=360 * 1024 * 1024 // 128,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        current_id = "monthly-w3072-pk15-direct-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=15,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(6, 15),
            working_set_expansion_factor=200,
            max_candidates=16,
        )

        guarded_selected = select_guarded_model_candidate(candidates, current_candidate_id=current_id)

        self.assertIsNone(guarded_selected)

    def test_model_selection_keeps_feasible_current_over_memory_only_overprovision(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=tuple(
                APAtomPressure(
                    start=f"2025-0{month}-01",
                    end=f"2025-0{month + 1}-01",
                    ap_period=f"2025-0{month}",
                    cp_bytes=96 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=10,
                    ap_rows=0,
                    estimated_basis_rows=10,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                )
                for month in range(3, 5)
            ),
        )
        current_id = "monthly-w3072-pk1-direct-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072, 5120),
            shard_counts=(1, 2),
            working_set_expansion_factor=80,
            max_candidates=16,
        )

        unguarded = select_model_candidate(candidates)
        guarded = select_model_candidate(candidates, current_candidate_id=current_id)

        self.assertIsNotNone(unguarded)
        self.assertIsNotNone(guarded)
        self.assertNotEqual(unguarded.candidate_id, current_id)
        self.assertGreater(unguarded.worker_memory_mb, 3072)
        self.assertGreaterEqual(unguarded.worker_count, 2)
        self.assertEqual(guarded.candidate_id, current_id)
        self.assertTrue(guarded.feasibility.feasible)

    def test_pressure_regime_selection_only_deshards_high_shard_current_candidate(self) -> None:
        # High-shard de-sharding test: pressure comes from the materialized basis,
        # so the dominant atom carries a basis consistent with its scan bytes.
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=390 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=390 * 1024 * 1024 // 128,
                    ap_rows=0,
                    estimated_basis_rows=390 * 1024 * 1024 // 128,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                ),
                APAtomPressure(
                    start="2025-04-01",
                    end="2025-05-01",
                    ap_period="2025-04",
                    cp_bytes=64 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=64 * 1024 * 1024 // 128,
                    ap_rows=0,
                    estimated_basis_rows=64 * 1024 * 1024 // 128,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        current_id = "monthly-w3072-pk12-direct-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=12,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1, 2, 4, 6, 8, 12),
            working_set_expansion_factor=80,
            max_candidates=5,
        )

        selected = select_pressure_regime_candidate(candidates, current_candidate_id=current_id)

        self.assertIsNotNone(selected)
        self.assertEqual(selected.shard_count, 8)
        self.assertEqual(selected.transport_policy, "s3_exchange")
        self.assertLess(selected.worker_count, 24)
        self.assertLess(selected.prediction.request_count, 26)

    def test_pressure_regime_selection_keeps_low_shard_current_candidate(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=64 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=10,
                    ap_rows=0,
                    estimated_basis_rows=10,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                ),
                APAtomPressure(
                    start="2025-04-01",
                    end="2025-05-01",
                    ap_period="2025-04",
                    cp_bytes=64 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=10,
                    ap_rows=0,
                    estimated_basis_rows=10,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                ),
                APAtomPressure(
                    start="2025-04-01",
                    end="2025-05-01",
                    ap_period="2025-04",
                    cp_bytes=96 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=10,
                    ap_rows=0,
                    estimated_basis_rows=10,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        current_id = "monthly-w3072-pk1-direct-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072,),
            shard_counts=(1, 2, 4, 6, 8, 12),
            working_set_expansion_factor=80,
            max_candidates=50,
        )

        selected = select_pressure_regime_candidate(candidates, current_candidate_id=current_id)

        self.assertIsNotNone(selected)
        self.assertEqual(selected.candidate_id, current_id)

    def test_certified_feasible_selector_keeps_hard_feasible_current(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=1024,
                    ap_bytes=1024,
                    cp_rows=1,
                    ap_rows=1,
                    estimated_basis_rows=2,
                    estimated_carrier_rows=4,
                    estimated_carrier_bytes=128,
                ),
            ),
        )
        current_id = "monthly-w3072-pk1-none-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("single", "monthly"),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            max_candidates=20,
        )

        selected = select_certified_feasible_candidate(candidates, current_candidate_id=current_id)

        self.assertIsNotNone(selected)
        self.assertEqual(selected.candidate_id, current_id)
        self.assertTrue(selected.feasibility.feasible)

    def test_certified_feasible_selector_skips_rescue_required_current(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    start="2025-03-01",
                    end="2025-04-01",
                    ap_period="2025-03",
                    cp_bytes=600 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=600 * 1024 * 1024 // 128,
                    ap_rows=0,
                    estimated_basis_rows=600 * 1024 * 1024 // 128,
                    estimated_carrier_rows=20,
                    estimated_carrier_bytes=4096,
                ),
            ),
        )
        current_id = "monthly-w3072-pk1-none-s3_exchange"
        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id=current_id,
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            worker_memory_tiers_mb=(3072, 10240),
            shard_counts=(1,),
            working_set_expansion_factor=8,
            max_candidates=20,
        )

        selected = select_certified_feasible_candidate(candidates, current_candidate_id=current_id)

        self.assertIsNotNone(selected)
        self.assertNotEqual(selected.candidate_id, current_id)
        self.assertTrue(selected.feasibility.feasible)
        self.assertNotIn("requires_rescue_not_allowed", selected.feasibility.reject_reasons)

    def test_runtime_planner_emits_m7_candidate_surface_without_changing_execution_shape(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "m7-candidate-surface",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {"planner_use_manifest_stats": False},
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(len(plan.worker_tasks), 2)
        self.assertEqual(decision["mode"], "shadow_model_selection")
        self.assertEqual(decision["planner_selection_mode"], "current")
        self.assertFalse(decision["model_selection_applied"])
        self.assertIn("current_m7_candidate_id", decision)
        self.assertIn("model_selected_candidate_id", decision)
        self.assertGreaterEqual(decision["candidate_count"], 10)
        self.assertEqual(decision["prediction_status"], "m7_initial_cost_model")
        self.assertIsInstance(decision["candidates"], list)
        self.assertFalse(decision["model_selection_applied"])
        current = next(candidate for candidate in decision["candidates"] if candidate["candidate_id"] == decision["current_m7_candidate_id"])
        self.assertIn("predicted_merge_critical_path_levels", current)
        self.assertIn("predicted_merge_invocation_count", current)
        self.assertIn("predicted_merge_fan_in", current)
        self.assertIn("gate_values", current["feasibility"])
        self.assertIn("worker_memory_pressure", current["feasibility"]["gate_values"])
        self.assertIn("predicted_final_materialization_bytes", current["feasibility"]["gate_values"])
        self.assertIn("measured_oracle_surface", decision)
        self.assertFalse(decision["measured_oracle_surface"]["global_oracle_claim"])
        self.assertIn(
            decision["current_m7_candidate_id"],
            decision["measured_oracle_surface"]["selected_candidate_ids"],
        )

    def test_runtime_planner_can_explicitly_use_current_heuristic_for_ablation(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "m21-current-ablation",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_selection_mode": "current",
                    "planner_use_manifest_stats": False,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["planner_selection_mode"], "current")
        self.assertFalse(decision["model_selection_applied"])
        self.assertEqual(decision["selected_m7_candidate_id"], decision["current_m7_candidate_id"])

    def test_runtime_planner_certified_feasible_mode_keeps_feasible_current(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c5-certified-feasible",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_selection_mode": "certified_feasible",
                    "planner_use_manifest_stats": False,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["planner_selection_mode"], "certified_feasible")
        self.assertTrue(decision["exactness_certificate"]["certified"])
        self.assertFalse(decision["model_selection_applied"])
        self.assertEqual(decision["selected_m7_candidate_id"], decision["current_m7_candidate_id"])
        current = next(candidate for candidate in decision["candidates"] if candidate["candidate_id"] == decision["current_m7_candidate_id"])
        self.assertTrue(current["feasibility"]["feasible"])

    def test_runtime_planner_reference_mode_emits_frozen_policy_record(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c0-reference-mode",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_selection_mode": "vivace_reference",
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(len(plan.worker_tasks), 2)
        self.assertEqual(decision["planner_selection_mode"], "vivace_reference")
        self.assertTrue(decision["reference_mode"])
        self.assertFalse(decision["model_selection_applied"])
        self.assertEqual(decision["selected_m7_candidate_id"], decision["current_m7_candidate_id"])
        self.assertEqual(decision["reference_policy"]["policy_id"], "VIVACE-Reference-v1")
        self.assertEqual(decision["reference_policy"]["policy_version"], 1)
        self.assertEqual(decision["reference_policy"]["code_identifier"], "vivace_reference")
        self.assertEqual(decision["reference_policy"]["override_policy"]["mode"], "reject_physical_overrides")

    def test_runtime_planner_reference_mode_rejects_physical_overrides(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c0-reference-mode-override",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_selection_mode": "vivace_reference",
                    "worker_memory_mb": 5120,
                    "pk_shard_count": 2,
                    "planner_cohort_shard_counts": [1, 2],
                    "planner_ap_grouping_policies": ["none", "byte_bounded"],
                    "planner_candidate_memory_pressure_scale": 0.65,
                },
            }
        )

        with self.assertRaisesRegex(
            ValueError,
            "vivace_reference rejects physical planner overrides",
        ) as raised:
            build_runtime_plan(request)

        message = str(raised.exception)
        self.assertIn("query_options.worker_memory_mb", message)
        self.assertIn("query_options.pk_shard_count", message)
        self.assertIn("query_options.planner_cohort_shard_counts", message)
        self.assertIn("query_options.planner_ap_grouping_policies", message)
        self.assertIn("query_options.planner_candidate_memory_pressure_scale", message)
        self.assertIn("chunking_strategy", message)
        self.assertIn("memory_budget_mb", message)

    def test_runtime_planner_uses_operator_certificate_for_named_queries(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c3-named-certificate",
                "dataset": "aws",
                "queries": ["q1", "q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["exactness_legality_source"], "operator_certificate")
        self.assertTrue(decision["exactness_certificate"]["certified"])
        self.assertEqual(
            {output["node_id"] for output in decision["exactness_certificate"]["outputs"]},
            {"q1.window", "q4.threshold_window"},
        )
        pk_sharded = [candidate for candidate in decision["candidates"] if candidate["pk_shard_count"] > 1]
        self.assertTrue(pk_sharded)
        self.assertTrue(
            all(
                candidate["candidate_exactness_certified"] is True
                and "unsafe_local_finalization:pk_shard" not in candidate["candidate_exactness_reject_reasons"]
                for candidate in pk_sharded
            )
        )
        self.assertTrue(
            all(
                candidate["candidate_exactness_certified"] is True
                for candidate in decision["candidates"]
                if candidate["pk_shard_count"] == 1 and candidate["cohort_shard_count"] == 1
            )
        )

    def test_runtime_named_query_dags_match_default_ir_macros(self) -> None:
        dataset_spec = resolve_dataset_spec("aws")
        query_spec = resolve_query_spec(dataset_spec, "default")
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c1-runtime-dag-macro-equivalence",
                "dataset": "aws",
                "queries": ["q1", "q2", "q3_i", "q3_u", "q3_d", "q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
            }
        )

        for query_name in request.queries:
            with self.subTest(query_name=query_name):
                self.assertEqual(
                    logical_plan_to_dict(logical_plan_for_request_query(query_name, request, dataset_spec, query_spec)),
                    logical_plan_to_dict(macro_plan_for_query(query_name, query_spec)),
                )

    def test_runtime_planner_uses_operator_certificate_for_named_and_aligned_queries(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c1-named-aligned-certificate",
                "dataset": "aws",
                "queries": ["q1", "q2", "q3_i", "q3_u", "q3_d", "q4", "aq_winner", "aq_topk"],
                "start": "2024-06-01",
                "end": "2024-08-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "aq_winner": {"value_column": "SpotPrice"},
                    "aq_topk": {"value_column": "SpotPrice", "k": 3},
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["exactness_legality_source"], "operator_certificate")
        self.assertTrue(decision["exactness_certificate"]["certified"])
        outputs = {output["node_id"]: output for output in decision["exactness_certificate"]["outputs"]}
        self.assertEqual(
            set(outputs),
            {
                "q1.window",
                "q2.duration_aggregate",
                "q3_i.window",
                "q3_u.window",
                "q3_d.window",
                "q4.threshold_window",
                "aq_winner.aligned",
                "aq_topk.aligned",
            },
        )
        self.assertEqual(outputs["aq_winner.aligned"]["carrier_law_id"], "aligned_timeline_disjoint_partitions")
        self.assertEqual(outputs["aq_topk.aligned"]["carrier_law_id"], "aligned_timeline_disjoint_partitions")
        pk_sharded = [candidate for candidate in decision["candidates"] if candidate["pk_shard_count"] > 1]
        self.assertTrue(pk_sharded)
        self.assertTrue(
            all(
                candidate["candidate_exactness_certified"] is False
                and "carrier_law_illegal" in candidate["feasibility"]["reject_reasons"]
                and "unsafe_local_finalization:pk_shard" in candidate["candidate_exactness_reject_reasons"]
                for candidate in pk_sharded
            )
        )

    def test_runtime_planner_separates_same_base_pk_axis_from_aq_cohort_axis(self) -> None:
        same_base_request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c3-same-base-axis-surface",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "planner_selection_mode": "model",
                    "planner_strategies": ["monthly"],
                    "worker_memory_mb": 3072,
                    "planner_pk_shard_counts": [1, 2],
                    "planner_merge_policies": ["direct"],
                    "planner_transport_policies": ["s3_exchange"],
                },
            }
        )

        same_base_plan = build_runtime_plan(same_base_request)
        same_base_candidates = same_base_plan.planner_decision["candidates"]
        same_base_pk2 = [candidate for candidate in same_base_candidates if candidate["pk_shard_count"] == 2]

        self.assertTrue(same_base_pk2)
        self.assertEqual({candidate["cohort_shard_count"] for candidate in same_base_candidates}, {1})
        self.assertTrue(
            all(
                candidate["candidate_exactness_certified"] is True
                and "unsafe_local_finalization:pk_shard" not in candidate["candidate_exactness_reject_reasons"]
                for candidate in same_base_pk2
            )
        )

        aq_request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c3-aq-axis-surface",
                "dataset": "aws",
                "queries": ["aq_count"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "planner_selection_mode": "model",
                    "planner_strategies": ["monthly"],
                    "worker_memory_mb": 3072,
                    "planner_pk_shard_counts": [1, 2],
                    "planner_cohort_shard_counts": [1, 2],
                    "planner_merge_policies": ["direct"],
                    "planner_transport_policies": ["s3_exchange"],
                    "aq_count": {
                        "reference_key": {
                            "AZ": "apne1-az2",
                            "InstanceType": "a1.2xlarge",
                            "Region": "ap-northeast-1",
                        },
                        "candidate_keys": [
                            {
                                "AZ": "aps1-az2",
                                "InstanceType": "a1.2xlarge",
                                "Region": "ap-south-1",
                            },
                            {
                                "AZ": "apne1-az4",
                                "InstanceType": "a1.2xlarge",
                                "Region": "ap-northeast-1",
                            },
                        ],
                        "value_column": "SpotPrice",
                        "comparator": "lt",
                    },
                },
            }
        )

        aq_plan = build_runtime_plan(aq_request)
        aq_candidates = aq_plan.planner_decision["candidates"]
        aq_pk2 = [candidate for candidate in aq_candidates if candidate["pk_shard_count"] == 2]
        aq_cohort2 = [
            candidate
            for candidate in aq_candidates
            if candidate["pk_shard_count"] == 1 and candidate["cohort_shard_count"] == 2
        ]

        self.assertTrue(aq_pk2)
        self.assertTrue(aq_cohort2)
        self.assertTrue(
            all(
                candidate["candidate_exactness_certified"] is False
                and "unsafe_local_finalization:pk_shard" in candidate["candidate_exactness_reject_reasons"]
                and "carrier_law_illegal" in candidate["feasibility"]["reject_reasons"]
                for candidate in aq_pk2
            )
        )
        self.assertTrue(
            all(
                candidate["candidate_exactness_certified"] is True
                and candidate["candidate_fanout_axes"]["cohort_shard"] is True
                and not candidate["candidate_exactness_reject_reasons"]
                for candidate in aq_cohort2
            )
        )

    def test_runtime_planner_allows_explicit_pk_shard_when_global_barrier_supported(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c3-explicit-pk-shard-axis-global-barrier",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "pk_shard_count": 2,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["selected_candidate_id"], "monthly-w3072-pk2-cohort1")
        self.assertTrue(decision["exactness_certificate"]["certified"])
        self.assertTrue(decision["final_axis_exactness_certificate"]["certified"])
        self.assertEqual({task.boundary.pk_shard_count for task in plan.worker_tasks}, {2})

    def test_runtime_planner_rejects_explicit_pk_shard_for_aligned_queries(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c3-explicit-pk-shard-aligned-rejected",
                "dataset": "aws",
                "queries": ["aq_count"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "pk_shard_count": 2,
                    "aq_count": {
                        "reference_key": {
                            "AZ": "apne1-az2",
                            "InstanceType": "a1.2xlarge",
                            "Region": "ap-northeast-1",
                        },
                        "candidate_keys": [
                            {
                                "AZ": "aps1-az2",
                                "InstanceType": "a1.2xlarge",
                                "Region": "ap-south-1",
                            }
                        ],
                        "value_column": "SpotPrice",
                    },
                },
            }
        )

        with self.assertRaisesRegex(ValueError, "unsafe_local_finalization:pk_shard"):
            build_runtime_plan(request)

    def test_candidate_axis_exactness_filters_pk_sharded_candidates(self) -> None:
        pressure = PressureTable(
            query_family="q4",
            row_width_bytes=128,
            atoms=(
                APAtomPressure(
                    ap_period="2025-03",
                    start="2025-03-01",
                    end="2025-04-01",
                    cp_bytes=128 * 1024 * 1024,
                    ap_bytes=0,
                    cp_rows=100_000,
                    ap_rows=0,
                    estimated_basis_rows=100_000,
                    estimated_carrier_rows=10_000,
                    estimated_carrier_bytes=1_000_000,
                ),
            ),
        )

        candidates = enumerate_candidates(
            pressure,
            strategies=("monthly",),
            current_candidate_id="monthly-w3072-pk1-direct-s3_exchange",
            current_strategy="monthly",
            current_worker_memory_mb=3072,
            current_shard_count=1,
            merge_memory_mb=5120,
            shard_counts=(1, 2),
            merge_policies=("direct",),
            transport_policies=("s3_exchange",),
            candidate_exactness_check=lambda axes: (
                not axes["pk_shard"],
                () if not axes["pk_shard"] else ("unsafe_local_finalization:pk_shard",),
            ),
        )

        by_shard = {candidate.shard_count: candidate for candidate in candidates}
        self.assertTrue(by_shard[1].feasibility.feasible)
        self.assertFalse(by_shard[2].feasibility.feasible)
        self.assertEqual(by_shard[2].exactness_certified, False)
        self.assertIn("carrier_law_illegal", by_shard[2].feasibility.reject_reasons)
        self.assertEqual(by_shard[2].exactness_reject_reasons, ("unsafe_local_finalization:pk_shard",))

    def test_runtime_planner_marks_terminal_passthrough_candidates_illegal(self) -> None:
        node = LogicalNode(
            node_id="custom.value_window",
            operator="bind_value",
            output_type=LogicalType.VALUE_WINDOW,
            value_column="SpotPrice",
        )
        logical_plan = LogicalPlan(plan_id="custom_passthrough", nodes=(node,), outputs=(node.node_id,))
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c3-custom-certificate-reject",
                "dataset": "aws",
                "logical_plan": logical_plan_to_dict(logical_plan),
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(len(plan.worker_tasks), 1)
        self.assertEqual(plan.merge_tasks, ())
        self.assertEqual(decision["exactness_legality_source"], "operator_certificate")
        self.assertFalse(decision["exactness_certificate"]["certified"])
        self.assertFalse(decision["distributed_fanout_certified"])
        self.assertEqual(decision["uncertified_execution_policy"], "single_worker_fallback")
        self.assertIn("terminal_fanout_certificate_not_allowed", decision["exactness_certificate"]["reject_reasons"])
        self.assertTrue(
            all(
                "carrier_law_illegal" in candidate["feasibility"]["reject_reasons"]
                for candidate in decision["candidates"]
            )
        )

    def test_runtime_planner_allows_certified_custom_logical_plan_fanout(self) -> None:
        logical_plan = macro_plan_for_query("q2", TEST_QUERY)
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c4-custom-certified",
                "dataset": "aws",
                "logical_plan": logical_plan_to_dict(logical_plan),
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(len(plan.worker_tasks), 2)
        self.assertTrue(decision["exactness_certificate"]["certified"])
        self.assertTrue(decision["distributed_fanout_certified"])
        self.assertEqual(decision["uncertified_execution_policy"], "not_applicable")

    def test_runtime_planner_rejects_custom_logical_plan_with_unimplemented_global_barrier(self) -> None:
        logical_plan = macro_plan_for_query("q4", TEST_QUERY)
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c4-custom-global-barrier-reject",
                "dataset": "aws",
                "logical_plan": logical_plan_to_dict(logical_plan),
                "start": "2025-03-01",
                "end": "2025-05-01",
                "query_options": {
                    "planner_use_manifest_stats": False,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(len(plan.worker_tasks), 1)
        self.assertFalse(decision["exactness_certificate"]["certified"])
        self.assertFalse(decision["distributed_fanout_certified"])
        self.assertEqual(decision["uncertified_execution_policy"], "single_worker_fallback")
        self.assertIn(
            "required_global_barrier_not_supported:complete_step_timeline_before_threshold_window",
            decision["exactness_certificate"]["reject_reasons"],
        )

    def test_runtime_planner_model_selection_keeps_aligned_current_when_transport_is_not_runtime_axis(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "m8-aligned-model-selection",
                "dataset": "aws",
                "queries": ["aq_winner"],
                "start": "2024-06-01",
                "end": "2024-08-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_selection_mode": "model",
                    "planner_use_manifest_stats": False,
                    "aq_winner": {
                        "candidate_keys": [
                            {"InstanceType": "c1.xlarge", "Region": "us-west-2", "AZ": "usw2-az2"},
                            {"InstanceType": "c3.2xlarge", "Region": "us-west-2", "AZ": "usw2-az2"},
                        ],
                        "value_column": "SpotPrice",
                        "comparator": "lt",
                    },
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["planner_selection_mode"], "model")
        self.assertFalse(decision["model_selection_applied"])
        self.assertIsNotNone(decision["model_selected_candidate_id"])
        self.assertEqual(decision["selected_m7_candidate_id"], decision["current_m7_candidate_id"])
        self.assertTrue(
            all(
                "carrier_law_illegal" not in candidate["feasibility"]["reject_reasons"]
                for candidate in decision["candidates"]
            )
        )
        self.assertIn("feasibility", decision["candidates"][0])

    def test_runtime_planner_model_selection_does_not_apply_transport_only_difference(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "m7-model-selection-opt-in",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "planner_selection_mode": "model",
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["planner_selection_mode"], "model")
        self.assertFalse(decision["model_selection_applied"])
        self.assertEqual(decision["selected_candidate_id"], decision["current_selected_candidate_id"])
        self.assertIsNotNone(decision["model_selected_candidate_id"])
        self.assertEqual(decision["selected_m7_candidate_id"], decision["current_m7_candidate_id"])
        self.assertEqual(decision["model_selected_candidate_id"], decision["current_m7_candidate_id"])
        self.assertEqual({candidate["transport_policy"] for candidate in decision["candidates"]}, {"s3_exchange"})
        selected_candidates = [candidate["candidate_id"] for candidate in decision["candidates"] if candidate["selected"]]
        self.assertEqual(selected_candidates, [decision["model_selected_candidate_id"]])

    @_requires_local_corpus("azure_rebuilt")
    def test_runtime_planner_preserves_original_current_candidate_after_model_application(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "m9-current-surface-after-model-apply",
                "dataset": "azure_rebuilt",
                "queries": ["q1", "q3_i", "q3_d", "q3_u"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "max_workers": 32,
                "query_options": {
                    "planner_selection_mode": "model",
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision
        current_id = decision["current_m7_candidate_id"]
        model_id = decision["model_selected_candidate_id"]

        self.assertEqual(decision["planner_selection_mode"], "model")
        self.assertTrue(decision["model_selection_applied"])
        self.assertNotEqual(model_id, current_id)
        self.assertIn(current_id, {candidate["candidate_id"] for candidate in decision["candidates"]})
        self.assertIn(model_id, {candidate["candidate_id"] for candidate in decision["candidates"]})
        self.assertEqual(
            [candidate["candidate_id"] for candidate in decision["candidates"] if candidate["current_heuristic"]],
            [current_id],
        )
        self.assertEqual(
            [candidate["candidate_id"] for candidate in decision["candidates"] if candidate["selected"]],
            [model_id],
        )
        selected_candidate = next(candidate for candidate in decision["candidates"] if candidate["candidate_id"] == model_id)
        self.assertEqual(decision["predicted_peak_memory_mb"], selected_candidate["predicted_peak_memory_mb"])

    @_requires_local_corpus("azure_rebuilt")
    def test_runtime_planner_costed_operator_uses_hard_feasible_latency_band(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c6-costed-operator-mode",
                "dataset": "azure_rebuilt",
                "queries": ["q1", "q3_i", "q3_d", "q3_u"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "max_workers": 32,
                "query_options": {
                    "planner_selection_mode": "costed_operator",
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision
        selected_id = decision["selected_m7_candidate_id"]
        selected = next(candidate for candidate in decision["candidates"] if candidate["candidate_id"] == selected_id)

        self.assertEqual(decision["planner_selection_mode"], "costed_operator")
        self.assertTrue(decision["model_selection_applied"])
        self.assertTrue(selected["feasibility"]["feasible"])
        self.assertIn("latency_constrained_cost_minimization", decision["model_selected_reasons"])
        self.assertEqual([candidate["candidate_id"] for candidate in decision["candidates"] if candidate["selected"]], [selected_id])

    def test_runtime_planner_forced_candidate_applies_feasible_candidate_for_measurement(self) -> None:
        forced_id = "monthly-w10240-pk1-direct-s3_exchange"
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "a2-forced-candidate-measurement",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_selection_mode": "forced_candidate",
                    "planner_force_candidate_id": forced_id,
                    "planner_use_manifest_stats": False,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["planner_selection_mode"], "forced_candidate")
        self.assertTrue(decision["model_selection_applied"])
        self.assertEqual(decision["selected_m7_candidate_id"], forced_id)
        self.assertEqual({task.memory_mb for task in plan.worker_tasks}, {10240})
        self.assertIn("forced_candidate_for_measurement", decision["model_selected_reasons"])

    def test_runtime_planner_forced_candidate_rejects_unsupported_tree_merge(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "a2-forced-candidate-tree-reject",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_selection_mode": "forced_candidate",
                    "planner_force_candidate_id": "monthly-w10240-pk1-tree_fan_in_4-s3_exchange",
                    "planner_use_manifest_stats": False,
                },
            }
        )

        with self.assertRaisesRegex(ValueError, "unsupported runtime merge policy"):
            build_runtime_plan(request)

    def test_runtime_planner_guarded_model_can_fall_back_to_current_shape(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "m8-guarded-model-current-shape",
                "dataset": "aws",
                "queries": ["q1"],
                "start": "2025-03-01",
                "end": "2025-09-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "planner_selection_mode": "model_guarded",
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision

        self.assertEqual(decision["planner_selection_mode"], "model_guarded")
        self.assertFalse(decision["model_selection_applied"])
        self.assertEqual(decision["selected_m7_candidate_id"], decision["current_m7_candidate_id"])
        self.assertEqual(decision["model_selected_candidate_id"], decision["current_m7_candidate_id"])
        self.assertEqual(len(plan.worker_tasks), 6)
        self.assertTrue(all(task.memory_mb == 3072 for task in plan.worker_tasks))

    def test_runtime_planner_model_selection_respects_fixed_ablation_axes(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "m8-fixed-ablation-axes",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "planner_selection_mode": "model",
                    "worker_memory_mb": 5120,
                    "pk_shard_count": 1,
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision
        candidates = decision["candidates"]

        self.assertEqual(decision["planner_selection_mode"], "model")
        self.assertFalse(decision["model_selection_applied"])
        self.assertTrue(candidates)
        self.assertEqual({candidate["worker_memory_mb"] for candidate in candidates}, {5120})
        self.assertEqual({candidate["pk_shard_count"] for candidate in candidates}, {1})
        self.assertEqual({candidate["transport_policy"] for candidate in candidates}, {"s3_exchange"})
        self.assertIn("-w5120-pk1-", decision["selected_m7_candidate_id"])

    def test_runtime_planner_model_selection_respects_transport_ablation_axis(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "m8-transport-ablation-axis",
                "dataset": "aws",
                "queries": ["aq_topk"],
                "start": "2024-06-01",
                "end": "2024-08-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "planner_selection_mode": "model",
                    "planner_strategies": ["monthly"],
                    "worker_memory_mb": 3072,
                    "pk_shard_count": 1,
                    "planner_merge_policies": ["direct"],
                    "planner_transport_policies": ["s3_exchange"],
                    "aq_topk": {
                        "value_column": "SpotPrice",
                        "k": 3,
                        "comparator": "lt",
                        "candidate_keys": [
                            {"InstanceType": "c1.xlarge", "Region": "us-west-2", "AZ": "usw2-az2"},
                            {"InstanceType": "c3.2xlarge", "Region": "us-west-2", "AZ": "usw2-az2"},
                            {"InstanceType": "c4.2xlarge", "Region": "us-west-2", "AZ": "usw2-az2"},
                        ],
                    },
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision
        candidates = decision["candidates"]

        self.assertEqual(decision["planner_selection_mode"], "model")
        self.assertFalse(decision["model_selection_applied"])
        self.assertTrue(candidates)
        self.assertEqual({candidate["merge_policy"] for candidate in candidates}, {"direct"})
        self.assertEqual({candidate["transport_policy"] for candidate in candidates}, {"s3_exchange"})
        self.assertTrue(decision["selected_m7_candidate_id"].endswith("-direct-s3_exchange"))

    def test_runtime_planner_model_surface_exposes_cohort_shard_axis(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c4-cohort-shard-axis",
                "dataset": "aws",
                "queries": ["aq_topk"],
                "start": "2024-06-01",
                "end": "2024-08-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "planner_selection_mode": "model",
                    "planner_strategies": ["monthly"],
                    "worker_memory_mb": 3072,
                    "pk_shard_count": 1,
                    "planner_cohort_shard_counts": [1, 2],
                    "planner_merge_policies": ["direct"],
                    "planner_transport_policies": ["s3_exchange"],
                    "aq_topk": {
                        "value_column": "SpotPrice",
                        "k": 3,
                        "comparator": "lt",
                        "candidate_keys": [
                            {"InstanceType": "c1.xlarge", "Region": "us-west-2", "AZ": "usw2-az2"},
                            {"InstanceType": "c3.2xlarge", "Region": "us-west-2", "AZ": "usw2-az2"},
                            {"InstanceType": "c4.2xlarge", "Region": "us-west-2", "AZ": "usw2-az2"},
                        ],
                    },
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision
        candidates = decision["candidates"]

        self.assertEqual(decision["planner_selection_mode"], "model")
        self.assertEqual({candidate["cohort_shard_count"] for candidate in candidates}, {1, 2})
        cohort2 = next(candidate for candidate in candidates if candidate["cohort_shard_count"] == 2)
        cohort1 = next(candidate for candidate in candidates if candidate["cohort_shard_count"] == 1)
        self.assertIn("-cohort2-", cohort2["candidate_id"])
        self.assertEqual(cohort2["worker_task_count"], cohort1["worker_task_count"] * 2)

    def test_runtime_planner_chooses_cohort_shard_for_aq_pressure(self) -> None:
        candidate_keys = [
            {"InstanceType": f"c{i}.large", "Region": "us-west-2", "AZ": "usw2-az2"}
            for i in range(16)
        ]

        def fake_input_pressure(_request, boundaries):
            entries = [
                {
                    "ap_period": boundary.ap_period,
                    "start": boundary.start,
                    "end": boundary.end,
                    "bytes": 64 * 1024 * 1024,
                    "file_count": 1,
                }
                for boundary in boundaries
            ]
            basis_rows = [
                {
                    "ap_period": boundary.ap_period,
                    "start": boundary.start,
                    "end": boundary.end,
                    "active_overlap_rows": 3_500_000,
                }
                for boundary in boundaries
            ]
            return {
                "enabled": True,
                "input_form": "interval",
                "pressure_basis": "test_manifest",
                "boundary_bytes": entries,
                "boundary_basis_rows": basis_rows,
                "row_width_bytes": 128,
                "max_boundary_bytes": 64 * 1024 * 1024,
                "total_bytes": len(entries) * 64 * 1024 * 1024,
            }

        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "aq-pressure-cohort-shard",
                "dataset": "aws",
                "queries": ["aq_count"],
                "cold_tier_form": "interval",
                "start": "2024-06-01",
                "end": "2024-08-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_selection_mode": "shadow",
                    "aq_count": {
                        "reference_key": {"InstanceType": "ref.large", "Region": "us-west-2", "AZ": "usw2-az2"},
                        "candidate_keys": candidate_keys,
                        "value_column": "SpotPrice",
                        "comparator": "lt",
                    },
                },
            }
        )

        with patch("vivace_olap.lambda_exec.planner.estimate_input_pressure", side_effect=fake_input_pressure):
            plan = build_runtime_plan(request)

        self.assertEqual({task.boundary.pk_shard_count for task in plan.worker_tasks}, {None})
        self.assertEqual({task.boundary.cohort_shard_count for task in plan.worker_tasks}, {16})
        self.assertEqual({task.boundary.cohort_shard for task in plan.worker_tasks}, set(range(16)))
        self.assertEqual(plan.planner_decision["selected_m7_candidate_id"], "monthly-w3072-pk1-cohort16-direct-s3_exchange")
        self.assertEqual(plan.planner_decision["reducer_plan"]["expected_reducer_count"], 1)
        aligned_pressure = plan.planner_decision["aligned_cohort_pressure"]
        self.assertTrue(aligned_pressure["enabled"])
        self.assertEqual(aligned_pressure["selected_cohort_shard_count"], 16)
        self.assertEqual(aligned_pressure["binding_query_name"], "aq_count")
        self.assertEqual(aligned_pressure["max_atom_basis_rows"], 3_500_000)
        self.assertEqual(aligned_pressure["max_atom_basis_bytes_estimate"], 448_000_000)
        self.assertEqual(aligned_pressure["max_worker_basis_bytes_estimate"], 52_705_882)
        self.assertLess(aligned_pressure["max_worker_predicted_peak_memory_mb"], aligned_pressure["memory_target_mb"])
        query_pressure = aligned_pressure["queries"][0]
        self.assertEqual(query_pressure["candidate_count"], 16)
        self.assertEqual(query_pressure["reference_count"], 1)
        self.assertEqual(query_pressure["max_assigned_candidate_count"], 1)
        self.assertEqual(query_pressure["candidate_basis_bytes_estimate"], 421_647_058)
        self.assertEqual(query_pressure["reference_basis_bytes_estimate"], 26_352_941)
        self.assertEqual(query_pressure["max_worker_candidate_basis_bytes_estimate"], 26_352_941)
        self.assertEqual(query_pressure["max_worker_reference_basis_bytes_estimate"], 26_352_941)

    def test_runtime_planner_model_surface_exposes_ap_grouping_axis(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "c4-ap-grouping-axis",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "memory_budget_mb": 3072,
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "planner_selection_mode": "model",
                    "planner_strategies": ["monthly"],
                    "planner_ap_grouping_policies": ["none", "byte_bounded"],
                    "worker_memory_mb": 3072,
                    "pk_shard_count": 1,
                    "planner_merge_policies": ["direct"],
                    "planner_transport_policies": ["s3_exchange"],
                },
            }
        )

        plan = build_runtime_plan(request)
        decision = plan.planner_decision
        candidates = decision["candidates"]

        self.assertEqual({candidate["ap_grouping"] for candidate in candidates}, {"none", "byte_bounded"})
        grouped = next(candidate for candidate in candidates if candidate["ap_grouping"] == "byte_bounded")
        ungrouped = next(candidate for candidate in candidates if candidate["ap_grouping"] == "none")
        self.assertLess(grouped["chunk_count"], ungrouped["chunk_count"])
        self.assertIn("-apgroup-byte_bounded-", grouped["candidate_id"])
        self.assertEqual(decision["model_selected_candidate_id"], grouped["candidate_id"])
        self.assertEqual(len(plan.worker_tasks), grouped["worker_task_count"])

    def test_runtime_planner_respects_explicit_merge_memory_for_frontier(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "memory-tier-frontier-merge",
                "dataset": "aws",
                "queries": ["q4"],
                "start": "2025-03-01",
                "end": "2025-05-01",
                "chunking_strategy": "monthly",
                "query_options": {
                    "planner_use_manifest_stats": False,
                    "worker_memory_mb": 1769,
                    "merge_memory_mb": 1769,
                    "pk_shard_count": 1,
                },
            }
        )

        plan = build_runtime_plan(request)

        self.assertGreater(len(plan.worker_tasks), 1)
        self.assertTrue(plan.merge_tasks)
        self.assertEqual({task.memory_mb for task in plan.worker_tasks}, {1769})
        self.assertEqual({task.memory_mb for task in plan.merge_tasks}, {1769})

    def test_m6_summary_can_be_read_as_measured_regret_surface(self) -> None:
        path = Path(__file__).parent / "fixtures" / "serverless_olap_m6_summary.csv"
        candidates = [
            candidate
            for candidate in load_measured_candidates_csv(path)
            if candidate.dataset == "aws" and candidate.start == "2025-03-01" and candidate.end == "2025-09-01" and candidate.queries == "q4"
        ]

        result = regret_against_surface(candidates, chosen_candidate_id="monthly-w3072-pk1-cohort1")

        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(result["candidate_count"], 2)
        self.assertGreaterEqual(result["latency_regret"], 1.0)
        self.assertGreaterEqual(result["cost_regret"], 1.0)

    def test_regret_reader_can_use_model_selected_candidate_column(self) -> None:
        path = Path(__file__).parent / "fixtures" / "serverless_olap_m7_summary.csv"
        candidates = load_measured_candidates_csv(path, candidate_column="planner_model_selected_candidate_ids")

        self.assertTrue(candidates)
        self.assertTrue(any("direct" in candidate.candidate_id for candidate in candidates))


if __name__ == "__main__":
    unittest.main()
