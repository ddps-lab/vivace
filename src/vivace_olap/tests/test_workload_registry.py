from __future__ import annotations

import unittest

from vivace_olap.workloads.registry import (
    get_workload,
    load_all_suites,
    load_workloads,
    workloads_for_suite,
    workloads_for_trigger,
)


class WorkloadRegistryTests(unittest.TestCase):
    def test_all_manifest_suites_load_with_unique_ids(self) -> None:
        suites = load_all_suites()
        self.assertGreaterEqual(len(suites), 6)
        suite_ids = [suite.id for suite in suites]
        self.assertEqual(len(suite_ids), len(set(suite_ids)))

        workloads = [workload for suite in suites for workload in suite.workloads]
        workload_ids = [workload.id for workload in workloads]
        self.assertEqual(len(workload_ids), len(set(workload_ids)))

    def test_default_enabled_workloads_are_local_first(self) -> None:
        workloads = load_workloads()
        self.assertTrue(workloads)
        self.assertTrue(all(not workload.is_remote for workload in workloads))
        self.assertTrue(all(not workload.is_external for workload in workloads))
        self.assertTrue(
            all(
                workload.execution.data_mode in {None, "local"}
                for workload in workloads
                if workload.engine == "vivace_olap"
            )
        )

    def test_always_regression_is_small_and_cost_free(self) -> None:
        workloads = workloads_for_suite("always_regression")
        self.assertEqual(len(workloads), 8)
        self.assertTrue(all("always" in workload.triggers for workload in workloads))
        self.assertTrue(all(workload.guards.max_invokes == 0 for workload in workloads))
        self.assertTrue(all((workload.guards.max_estimated_cost_usd or 0) == 0 for workload in workloads))
        self.assertTrue(all((workload.guards.max_runtime_s or 0) <= 10 for workload in workloads))

    def test_lambda_final_is_disabled_and_explicit(self) -> None:
        self.assertEqual(workloads_for_trigger("lambda_final"), ())
        workloads = workloads_for_trigger("lambda_final", include_disabled=True)
        self.assertTrue(workloads)
        self.assertTrue(all(not workload.enabled for workload in workloads))
        self.assertTrue(all(workload.is_remote for workload in workloads))
        self.assertTrue(all(workload.guards.require_explicit_remote for workload in workloads))
        self.assertTrue(all(workload.guards.max_invokes for workload in workloads))

    def test_contract_validation_is_local_and_contains_legacy_azure_probe(self) -> None:
        workloads = workloads_for_suite("contract_validation")
        self.assertEqual(len(workloads), 4)
        self.assertTrue(all(workload.execution.target == "contract_validation" for workload in workloads))
        self.assertTrue(all(workload.guards.max_invokes == 0 for workload in workloads))

        legacy = get_workload("cv3_azure_legacy_pk_time_violation_local")
        self.assertEqual(legacy.dataset, "azure")
        self.assertTrue(legacy.execution.options["expect_violation"])

        rebuilt = get_workload("cv4_azure_rebuilt_pk_time_unique_local")
        self.assertEqual(rebuilt.dataset, "azure_rebuilt")
        self.assertFalse(rebuilt.execution.options.get("expect_violation", False))

    def test_mobilitydb_baselines_are_planned_external_workloads(self) -> None:
        workload = get_workload("eb1_mobilitydb_temporal_weighted_average")
        self.assertFalse(workload.enabled)
        self.assertEqual(workload.engine, "mobilitydb")
        self.assertEqual(workload.domain, "mobility")
        self.assertTrue(workload.is_external)
        self.assertTrue(workload.guards.require_explicit_external)


if __name__ == "__main__":
    unittest.main()
