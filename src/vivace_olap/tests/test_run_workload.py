from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vivace_olap.cli.run_workload import _env_for_workload, _matrix_case_for_workload, _run_one
from vivace_olap.workloads.registry import workloads_for_suite


class RunWorkloadTests(unittest.TestCase):
    def test_always_regression_synthetic_workloads_execute_without_skips(self) -> None:
        workloads = workloads_for_suite("always_regression")
        with tempfile.TemporaryDirectory(prefix="vivace_workload_test_") as tmpdir:
            results = [_run_one(workload, spill_root=Path(tmpdir)) for workload in workloads]

        self.assertEqual(len(results), 8)
        self.assertTrue(all(result["status"] == "ok" for result in results))
        self.assertTrue(all(result.get("all_queries_exact") is True for result in results))
        self.assertFalse(any(result["status"] == "skipped" for result in results))

        by_id = {result["id"]: result for result in results}
        month_boundary = by_id["r6_month_boundary_merge"]
        self.assertEqual(month_boundary["target"], "synthetic_unit")
        self.assertEqual(
            [check["name"] for check in month_boundary["checks"]],
            ["q1_month_boundary_coalescing", "q4_month_boundary_count_merge"],
        )
        q4_check = month_boundary["checks"][1]
        self.assertGreater(q4_check["details"]["chunk_q4_rows"], 0)



