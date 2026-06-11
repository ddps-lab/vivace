from __future__ import annotations

import unittest

from vivace_olap.carriers.laws import carrier_law_by_id
from vivace_olap.core.config import QuerySpec
from vivace_olap.ir.macros import macro_plan_for_query, macro_plan_for_queries
from vivace_olap.ir.nodes import LogicalNode, LogicalPlan
from vivace_olap.ir.types import LogicalType
from vivace_olap.planner.certificates import certify_logical_plan_for_fanout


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


class PlannerCertificateTests(unittest.TestCase):
    def test_q1_q2_q3_q4_macros_emit_minimal_certificates(self) -> None:
        for query_name in ("q1", "q2", "q3_i", "q3_u", "q3_d", "q4"):
            with self.subTest(query_name=query_name):
                plan = macro_plan_for_query(query_name, TEST_QUERY)

                certificate = certify_logical_plan_for_fanout(plan)
                payload = certificate.to_dict()

                self.assertTrue(certificate.certified)
                self.assertEqual(payload["plan_id"], query_name)
                self.assertTrue(payload["outputs"])
                self.assertEqual(payload["reject_reasons"], [])

    def test_q4_macro_certificate_records_terminal_barrier(self) -> None:
        plan = macro_plan_for_query("q4", TEST_QUERY)

        certificate = certify_logical_plan_for_fanout(plan)
        payload = certificate.to_dict()

        self.assertTrue(certificate.certified)
        self.assertEqual(payload["plan_id"], "q4")
        self.assertEqual(payload["fanout_axes"], {"time_ap": True, "pk_shard": False, "cohort_shard": False})
        self.assertEqual(len(payload["outputs"]), 1)
        output = payload["outputs"][0]
        self.assertEqual(output["node_id"], "q4.threshold_window")
        self.assertEqual(output["operator"], "threshold_window")
        self.assertEqual(output["carrier_law_id"], "threshold_from_complete_count_timeline")
        self.assertEqual(output["merge_law"], "interval_union")
        self.assertEqual(output["terminal_carrier"], "window")
        self.assertEqual(output["required_global_barrier"], "complete_step_timeline_before_threshold_window")
        self.assertEqual(output["reject_reasons"], [])
        node_payload = {node["node_id"]: node for node in payload["nodes"]}
        self.assertEqual(
            node_payload["q4.threshold_window"]["required_global_barrier"],
            "complete_step_timeline_before_threshold_window",
        )
        self.assertEqual(
            node_payload["q4.threshold_window"]["input_invariants"],
            ["complete_step_timeline"],
        )
        self.assertEqual(
            node_payload["q4.count_timeline"]["output_invariants"],
            ["complete_step_timeline"],
        )

    def test_q2_composed_certificate_allows_intermediate_passthrough(self) -> None:
        plan = macro_plan_for_query("q2", TEST_QUERY)

        certificate = certify_logical_plan_for_fanout(plan)
        payload = certificate.to_dict()

        self.assertTrue(certificate.certified)
        node_payload = {node["node_id"]: node for node in payload["nodes"]}
        self.assertEqual(node_payload["q2.value_window"]["carrier_law_id"], "same_base_passthrough")
        self.assertEqual(node_payload["q2.value_window"]["merge_law"], "none")
        self.assertEqual(node_payload["q2.value_window"]["reject_reasons"], [])
        self.assertEqual(node_payload["q2.duration_aggregate"]["input_invariants"], ["key_time_sorted_non_overlapping"])
        self.assertEqual(node_payload["q2.duration_aggregate"]["carrier_law_id"], "additive_duration_partials")

    def test_composed_certificate_rejects_missing_required_input_invariant(self) -> None:
        window = LogicalNode(
            node_id="bad.window",
            operator="predicate_window",
            output_type=LogicalType.WINDOW,
        )
        threshold = LogicalNode(
            node_id="bad.threshold_window",
            operator="threshold_window",
            output_type=LogicalType.WINDOW,
            inputs=(window.node_id,),
            threshold=3,
        )
        plan = LogicalPlan(plan_id="bad_threshold_without_count", nodes=(window, threshold), outputs=(threshold.node_id,))

        certificate = certify_logical_plan_for_fanout(plan)
        payload = certificate.to_dict()

        self.assertFalse(certificate.certified)
        self.assertIn(
            "missing_required_input_invariant:bad.threshold_window:bad.window:complete_step_timeline",
            payload["reject_reasons"],
        )
        threshold_node = {node["node_id"]: node for node in payload["nodes"]}["bad.threshold_window"]
        self.assertFalse(threshold_node["certified"])

    def test_composed_certificate_rejects_missing_input_edge(self) -> None:
        aggregate = LogicalNode(
            node_id="bad.duration_aggregate",
            operator="duration_aggregate",
            output_type=LogicalType.PARTIAL_AGGREGATE,
            inputs=("bad.missing_value_window",),
            value_column="SpotPrice",
            group_columns=("Region",),
        )
        plan = LogicalPlan(plan_id="bad_missing_input", nodes=(aggregate,), outputs=(aggregate.node_id,))

        certificate = certify_logical_plan_for_fanout(plan)
        payload = certificate.to_dict()

        self.assertFalse(certificate.certified)
        self.assertIn(
            "missing_input:bad.duration_aggregate:bad.missing_value_window",
            payload["reject_reasons"],
        )

    def test_composed_certificate_ignores_dead_nodes_outside_requested_outputs(self) -> None:
        plan = macro_plan_for_query("q4", TEST_QUERY)
        payload = {
            "plan_id": "q4_count_only",
            "nodes": plan.nodes,
            "outputs": ("q4.count_timeline",),
        }
        count_only = LogicalPlan(**payload)

        certificate = certify_logical_plan_for_fanout(
            count_only,
            global_barriers_supported=False,
        )
        rendered = certificate.to_dict()

        self.assertTrue(certificate.certified)
        self.assertEqual({node["node_id"] for node in rendered["nodes"]}, {"q4.predicate_window", "q4.count_timeline"})
        self.assertEqual(rendered["outputs"][0]["node_id"], "q4.count_timeline")

    def test_q4_threshold_certificate_allows_pk_shard_when_global_barrier_supported(self) -> None:
        plan = macro_plan_for_query("q4", TEST_QUERY)

        certificate = certify_logical_plan_for_fanout(
            plan,
            fanout_axes={"time_ap": True, "pk_shard": True, "cohort_shard": False},
        )
        payload = certificate.to_dict()

        self.assertTrue(certificate.certified)
        self.assertNotIn("unsafe_local_finalization:pk_shard", payload["reject_reasons"])
        self.assertEqual(
            payload["outputs"][0]["required_global_barrier"],
            "complete_step_timeline_before_threshold_window",
        )
        self.assertEqual(payload["outputs"][0]["unsafe_local_finalization"], ["pk_shard", "cohort_shard"])

    def test_q4_threshold_certificate_rejects_pk_shard_without_global_barrier(self) -> None:
        plan = macro_plan_for_query("q4", TEST_QUERY)

        certificate = certify_logical_plan_for_fanout(
            plan,
            fanout_axes={"time_ap": True, "pk_shard": True, "cohort_shard": False},
            global_barriers_supported=False,
        )
        payload = certificate.to_dict()

        self.assertFalse(certificate.certified)
        self.assertIn("unsafe_local_finalization:pk_shard", payload["reject_reasons"])
        self.assertIn(
            "required_global_barrier_not_supported:complete_step_timeline_before_threshold_window",
            payload["reject_reasons"],
        )

    def test_mixed_named_query_certificate_records_each_output(self) -> None:
        plan = macro_plan_for_queries(("q1", "q2"), TEST_QUERY)

        certificate = certify_logical_plan_for_fanout(plan)
        payload = certificate.to_dict()

        self.assertTrue(certificate.certified)
        self.assertEqual(payload["plan_id"], "queries:q1,q2")
        self.assertEqual(
            {output["node_id"]: output["carrier_law_id"] for output in payload["outputs"]},
            {
                "q1.window": "interval_union_disjoint_partitions",
                "q2.duration_aggregate": "additive_duration_partials",
            },
        )

    def test_aligned_terminal_certificate_uses_aligned_timeline_law(self) -> None:
        node = LogicalNode(
            node_id="aq_topk.aligned",
            operator="aligned_top_k_timeline",
            output_type=LogicalType.RANKED_STEP,
            value_column="SpotPrice",
        )
        plan = LogicalPlan(plan_id="aq_topk", nodes=(node,), outputs=(node.node_id,))

        certificate = certify_logical_plan_for_fanout(plan)
        payload = certificate.to_dict()

        self.assertTrue(certificate.certified)
        self.assertEqual(payload["outputs"][0]["carrier_law_id"], "aligned_timeline_disjoint_partitions")
        self.assertEqual(payload["outputs"][0]["terminal_carrier"], "aligned")

    def test_aligned_terminal_certificate_rejects_pk_shard(self) -> None:
        node = LogicalNode(
            node_id="aq_topk.aligned",
            operator="aligned_top_k_timeline",
            output_type=LogicalType.RANKED_STEP,
            value_column="SpotPrice",
        )
        plan = LogicalPlan(plan_id="aq_topk", nodes=(node,), outputs=(node.node_id,))

        certificate = certify_logical_plan_for_fanout(
            plan,
            fanout_axes={"time_ap": True, "pk_shard": True, "cohort_shard": False},
        )
        payload = certificate.to_dict()

        self.assertFalse(certificate.certified)
        self.assertIn("unsafe_local_finalization:pk_shard", payload["reject_reasons"])
        self.assertEqual(payload["outputs"][0]["unsafe_local_finalization"], ["pk_shard"])

    def test_aligned_terminal_certificate_allows_cohort_shard(self) -> None:
        node = LogicalNode(
            node_id="aq_topk.aligned",
            operator="aligned_top_k_timeline",
            output_type=LogicalType.RANKED_STEP,
            value_column="SpotPrice",
        )
        plan = LogicalPlan(plan_id="aq_topk", nodes=(node,), outputs=(node.node_id,))

        certificate = certify_logical_plan_for_fanout(
            plan,
            fanout_axes={"time_ap": True, "pk_shard": False, "cohort_shard": True},
        )
        payload = certificate.to_dict()

        self.assertTrue(certificate.certified)
        self.assertEqual(payload["outputs"][0]["carrier_law_id"], "aligned_timeline_disjoint_partitions")
        self.assertEqual(payload["outputs"][0]["unsafe_local_finalization"], ["pk_shard"])

    def test_terminal_passthrough_certificate_rejects_distributed_fanout(self) -> None:
        node = LogicalNode(
            node_id="custom.value_window",
            operator="bind_value",
            output_type=LogicalType.VALUE_WINDOW,
            value_column="SpotPrice",
        )
        plan = LogicalPlan(plan_id="custom_passthrough", nodes=(node,), outputs=(node.node_id,))

        certificate = certify_logical_plan_for_fanout(plan)
        payload = certificate.to_dict()

        self.assertFalse(certificate.certified)
        self.assertIn("terminal_fanout_certificate_not_allowed", payload["reject_reasons"])
        self.assertIn("terminal_merge_law_none", payload["reject_reasons"])
        self.assertIn("missing_time_partition_invariant", payload["reject_reasons"])
        self.assertEqual(payload["outputs"][0]["carrier_law_id"], "same_base_passthrough")

    def test_passthrough_law_is_intermediate_only(self) -> None:
        law = carrier_law_by_id("same_base_passthrough")
        payload = law.to_dict()

        self.assertFalse(law.terminal_fanout_certificate_allowed)
        self.assertTrue(law.allowed_as_intermediate)
        self.assertFalse(payload["terminal_fanout_certificate_allowed"])
        self.assertTrue(payload["allowed_as_intermediate"])

    def test_q4_threshold_law_records_global_barrier_metadata(self) -> None:
        law = carrier_law_by_id("threshold_from_complete_count_timeline")
        payload = law.to_dict()

        self.assertEqual(law.required_global_barrier, "complete_step_timeline_before_threshold_window")
        self.assertEqual(payload["required_global_barrier"], "complete_step_timeline_before_threshold_window")
        self.assertEqual(payload["unsafe_local_finalization"], ["pk_shard", "cohort_shard"])

    def test_unsupported_operator_certificate_fails_closed(self) -> None:
        node = LogicalNode(
            node_id="custom.join",
            operator="arbitrary_join",
            output_type=LogicalType.RESULT_FRAME,
        )
        plan = LogicalPlan(plan_id="unsupported", nodes=(node,), outputs=(node.node_id,))

        certificate = certify_logical_plan_for_fanout(plan)
        payload = certificate.to_dict()

        self.assertFalse(certificate.certified)
        self.assertTrue(payload["outputs"][0]["reject_reasons"][0].startswith("unsupported_operator:"))


if __name__ == "__main__":
    unittest.main()
