from __future__ import annotations

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import polars as pl

from vivace_olap.core.config import resolve_dataset_spec, resolve_query_spec
from vivace_olap.ir import logical_plan_to_dict, macro_plan_for_query
from vivace_olap.lambda_exec.io import dataframe_to_transport
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.lambda_exec.protocol import ExecutionResponse
from vivace_olap.serverless_lab.contracts import QUERY_CONTRACTS, get_query_contract
from vivace_olap.serverless_lab.runner import run_coordinator_local, run_fanout_local, run_scaling_sweep, run_single_reference


FAKE_WORKER_MODULE = "vivace_olap.tests.fake_serverless_lab_worker"


class ServerlessLabTests(unittest.TestCase):
    def test_contract_registry_maps_query_families(self) -> None:
        self.assertEqual(get_query_contract("q1").family, "boundary_coalescible_intervals")
        self.assertEqual(get_query_contract("q2").family, "duration_additive_partials")
        self.assertEqual(get_query_contract("q5").family, "carrier_tuple_key_domain_intervals")
        self.assertEqual(get_query_contract("q4").family, "count_step_intervals")
        self.assertEqual(get_query_contract("aq_compare").family, "aligned_boolean_windows")
        self.assertEqual(get_query_contract("aq_count").family, "aligned_additive_step_timeline")
        self.assertEqual(get_query_contract("aq_winner").family, "aligned_extremal_step_timeline")
        self.assertEqual(get_query_contract("aq_topk").family, "aligned_ranked_extremal_timeline")
        self.assertTrue(get_query_contract("q3_u").transport_heavy)
        self.assertEqual(
            set(QUERY_CONTRACTS),
            {"q1", "q2", "q3_i", "q3_u", "q3_d", "q5", "q4", "aq_compare", "aq_count", "aq_winner", "aq_topk"},
        )

    def test_single_reference_runs_in_fake_subprocess_worker(self) -> None:
        with tempfile.TemporaryDirectory(prefix="serverless_lab_test_") as tmpdir:
            request = ExecutionRequest.from_dict(
                {
                    "mode": "single",
                    "dataset": "aws",
                    "query_id": "serverless-lab-single",
                    "start": "2024-06-01",
                    "end": "2024-07-01",
                    "local_spill_dir": tmpdir,
                }
            )
            artifact, rows = run_single_reference(
                request,
                worker_module=FAKE_WORKER_MODULE,
            )

        self.assertEqual(artifact["lab_mode"], "single-reference")
        self.assertEqual(artifact["summary"]["status"], "ok")
        self.assertEqual(artifact["summary"]["query_rows"]["q3_u"], 32)
        self.assertEqual(artifact["summary"]["trial_maxrss_kb"], 12345)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["lab_mode"], "single-reference")

    def test_fanout_local_matches_reference_with_fake_worker(self) -> None:
        with tempfile.TemporaryDirectory(prefix="serverless_lab_test_") as tmpdir:
            request = ExecutionRequest.from_dict(
                {
                    "mode": "coordinator",
                    "dataset": "aws",
                    "query_id": "serverless-lab-fanout",
                    "start": "2024-06-01",
                    "end": "2024-08-01",
                    "local_spill_dir": tmpdir,
                    "max_workers": 2,
                }
            )
            artifact, rows = run_fanout_local(
                request,
                compare_reference=True,
                worker_module=FAKE_WORKER_MODULE,
            )

        self.assertEqual(artifact["lab_mode"], "fanout-local")
        self.assertEqual(artifact["chunk_count"], 2)
        self.assertTrue(artifact["summary"]["all_queries_exact"])
        self.assertEqual(len(artifact["worker_runs"]), 2)
        self.assertTrue(all(artifact["comparison"][query]["equivalent"] for query in request.queries))
        self.assertEqual(artifact["reference"]["trial_maxrss_kb"], 12345)
        self.assertEqual(len(rows), 1)

    def test_coordinator_local_compares_custom_logical_plan_outputs(self) -> None:
        dataset_spec = resolve_dataset_spec("aws")
        query_spec = resolve_query_spec(dataset_spec, "default")
        logical_plan = macro_plan_for_query("q1", query_spec)
        frame = pl.DataFrame(
            {
                "InstanceType": ["m5.large"],
                "Region": ["us-west-2"],
                "AZ": ["usw2-az2"],
                "From": ["2025-03-01T00:00:00"],
                "To": ["2025-03-02T00:00:00"],
            }
        )

        with tempfile.TemporaryDirectory(prefix="serverless_lab_test_") as tmpdir:
            request = ExecutionRequest.from_dict(
                {
                    "mode": "coordinator",
                    "dataset": "aws",
                    "query_id": "serverless-lab-custom-plan",
                    "queries": [],
                    "logical_plan": logical_plan_to_dict(logical_plan),
                    "start": "2025-03-01",
                    "end": "2025-05-01",
                    "local_spill_dir": tmpdir,
                    "max_workers": 2,
                }
            )
            response = ExecutionResponse(
                protocol_version=request.protocol_version,
                status="ok",
                query_id=request.query_id,
                mode="coordinator",
                execution_backend=request.execution_backend,
                dataset=request.dataset,
                query_spec=request.query_spec,
                window_start=request.start,
                window_end=request.end,
                metrics={
                    "worker_count": 2,
                    "merge_count": 1,
                    "end_to_end_s": 0.1,
                },
                results={logical_plan.outputs[0]: dataframe_to_transport(frame, request, query_name=logical_plan.outputs[0])},
            )
            reference = SimpleNamespace(
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                logical_plan=logical_plan,
                outputs={logical_plan.outputs[0]: frame},
                metrics={
                    "logical_plan": logical_plan_to_dict(logical_plan),
                    "build_intervals": {"rows": 1},
                },
            )

            with patch("vivace_olap.serverless_lab.runner.run_coordinator_request", return_value=response), patch(
                "vivace_olap.serverless_lab.runner.compute_custom_logical_plan_reference",
                return_value=reference,
            ):
                artifact, rows = run_coordinator_local(request, compare_reference=True)

        self.assertTrue(artifact["summary"]["all_queries_exact"])
        self.assertEqual(rows[0]["queries"], logical_plan.outputs[0])
        self.assertTrue(artifact["comparison"][logical_plan.outputs[0]]["equivalent"])
        self.assertEqual(artifact["reference"]["query_rows"][logical_plan.outputs[0]], 1)

    def test_scaling_sweep_preserves_exactness(self) -> None:
        with tempfile.TemporaryDirectory(prefix="serverless_lab_test_") as tmpdir:
            request = ExecutionRequest.from_dict(
                {
                    "mode": "coordinator",
                    "dataset": "aws",
                    "query_id": "serverless-lab-sweep",
                    "start": "2024-06-01",
                    "end": "2024-08-01",
                    "local_spill_dir": tmpdir,
                }
            )
            artifact, rows = run_scaling_sweep(
                request,
                concurrency_values=[1, 2],
                compare_reference=True,
                worker_module=FAKE_WORKER_MODULE,
            )

        self.assertEqual(artifact["lab_mode"], "scaling-sweep")
        self.assertEqual(artifact["chunk_count"], 2)
        self.assertEqual(artifact["reference"]["trial_maxrss_kb"], 12345)
        self.assertEqual(len(artifact["sweep"]), 2)
        self.assertTrue(all(point["summary"]["all_queries_exact"] for point in artifact["sweep"]))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["lab_mode"] == "scaling-sweep-point" for row in rows))


if __name__ == "__main__":
    unittest.main()
