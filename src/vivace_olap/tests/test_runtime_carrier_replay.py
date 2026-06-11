from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import polars as pl

from vivace_olap.core.comparison import (
    coalesce_interval_results,
    compare_q2_aggregates,
    compare_q4_threshold_results,
    dataframes_equal_exact,
)
from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.lambda_exec.coordinator import run_coordinator_request
from vivace_olap.lambda_exec.dag_async import (
    LocalAsyncJobStore,
    LocalAsyncTaskQueue,
    LocalJsonManifestStore,
    run_async_task_message,
    submit_worker_stage_job,
)
from vivace_olap.lambda_exec.dag_runtime import run_local_dag_request
from vivace_olap.lambda_exec.io import load_transport_dataframe, read_final_dataframe
from vivace_olap.lambda_exec.key_domain_gate import key_domain_gate_requested, q5_request_options
from vivace_olap.lambda_exec.observers import observer_bridge_summary_for_request
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.lambda_exec.replay import (
    _replay_request_to_carriers_transition_streaming_python,
    _transition_replay_enabled,
    _transition_replay_policy,
)
from vivace_olap.lambda_exec.replay_plan import build_replay_plan, q2_direct_accumulator_readiness


def _dt(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def _write_boundary_family_cold_files(root: Path) -> None:
    pl.DataFrame(
        {
            "Time": [_dt(2024, 6, 1), _dt(2024, 6, 1), _dt(2024, 6, 1)],
            "InstanceType": ["a", "b", "c"],
            "Region": ["us-west-2", "us-west-2", "us-west-2"],
            "AZ": ["1a", "1b", "1c"],
            "SpotPrice": [0.04, 0.20, 0.04],
            "SPS": [3, 1, 1],
        }
    ).write_parquet(root / "2024-06_AP.parquet")
    pl.DataFrame(
        {
            "Time": [
                _dt(2024, 6, 10),
                _dt(2024, 6, 20),
                _dt(2024, 6, 10),
                _dt(2024, 6, 20),
                _dt(2024, 6, 10),
                _dt(2024, 6, 20),
            ],
            "InstanceType": ["a", "a", "b", "b", "c", "c"],
            "Region": ["us-west-2"] * 6,
            "AZ": ["1a", "1a", "1b", "1b", "1c", "1c"],
            "SpotPrice": [0.03, 0.02, 0.30, 0.25, 0.03, 0.02],
            "SPS": [4, 5, 1, 1, 2, 2],
        }
    ).write_parquet(root / "2024-06.parquet")


def _write_ap_only_cold_files(root: Path) -> None:
    ap = pl.DataFrame(
        {
            "Time": [_dt(2024, 6, 1), _dt(2024, 6, 1), _dt(2024, 6, 1)],
            "InstanceType": ["a", "b", "c"],
            "Region": ["us-west-2", "us-west-2", "us-east-1"],
            "AZ": ["1a", "1b", "1a"],
            "SpotPrice": [0.04, 0.20, 0.03],
            "SPS": [3, 1, 4],
        }
    )
    ap.write_parquet(root / "2024-06_AP.parquet")
    ap.head(0).write_parquet(root / "2024-06.parquet")


def _write_q5_cross_atom_cold_files(root: Path) -> None:
    june = pl.DataFrame(
        {
            "Time": [_dt(2024, 6, 1), _dt(2024, 6, 1), _dt(2024, 6, 1)],
            "InstanceType": ["a", "b", "c"],
            "Region": ["us-west-2", "us-west-2", "us-west-2"],
            "AZ": ["1a", "1b", "1c"],
            "SpotPrice": [0.20, 0.20, 0.20],
            "SPS": [3, 3, 1],
        }
    )
    july = pl.DataFrame(
        {
            "Time": [_dt(2024, 7, 1), _dt(2024, 7, 1), _dt(2024, 7, 1)],
            "InstanceType": ["a", "b", "c"],
            "Region": ["us-west-2", "us-west-2", "us-west-2"],
            "AZ": ["1a", "1b", "1c"],
            "SpotPrice": [0.04, 0.20, 0.04],
            "SPS": [1, 1, 1],
        }
    )
    june.write_parquet(root / "2024-06_AP.parquet")
    june.head(0).write_parquet(root / "2024-06.parquet")
    july.write_parquet(root / "2024-07_AP.parquet")
    july.head(0).write_parquet(root / "2024-07.parquet")


def _q3_d_key_domain_gate_options(*, carrier_replay: bool | None = None) -> dict[str, object]:
    options: dict[str, object] = {
        "q3_d": {
            "left": {"column": "SPS", "threshold": 3, "op": "ge"},
            "right": {"column": "SpotPrice", "threshold": 0.05, "op": "lt"},
            "key_domain_gate": {"column": "SpotPrice", "threshold": 0.05, "op": "lt"},
        }
    }
    if carrier_replay is not None:
        options["carrier_replay"] = carrier_replay
    return options


def _q1_key_domain_gate_options(*, carrier_replay: bool | None = None) -> dict[str, object]:
    options: dict[str, object] = {
        "q1": {
            "column": "SpotPrice",
            "threshold": 0.05,
            "op": "lt",
            "key_domain_gate": {"column": "SPS", "threshold": 3, "op": "ge"},
        }
    }
    if carrier_replay is not None:
        options["carrier_replay"] = carrier_replay
    return options


def _q3_i_key_domain_gate_options(*, carrier_replay: bool | None = None) -> dict[str, object]:
    cheap = {"column": "SpotPrice", "threshold": 0.05, "op": "lt"}
    options: dict[str, object] = {
        "q3_i": {
            "left": cheap,
            "right": cheap,
            "key_domain_gate": {"column": "SPS", "threshold": 3, "op": "ge"},
        }
    }
    if carrier_replay is not None:
        options["carrier_replay"] = carrier_replay
    return options


class RuntimeCarrierReplayTests(unittest.TestCase):
    def _assert_transport_results_equivalent(
        self,
        *,
        query_name: str,
        candidate,
        baseline,
        pk_columns: list[str],
    ) -> None:
        baseline_frame = load_transport_dataframe(baseline.results[query_name])
        candidate_frame = load_transport_dataframe(candidate.results[query_name])
        if query_name == "q2":
            self.assertTrue(
                compare_q2_aggregates(
                    candidate_frame,
                    baseline_frame,
                    group_columns=["Region"],
                    value_column="SpotPrice",
                )["equivalent"]
            )
        elif query_name == "q4":
            self.assertTrue(
                compare_q4_threshold_results(
                    candidate_frame,
                    baseline_frame,
                    group_column="Region",
                )["equivalent"]
            )
        else:
            self.assertTrue(
                dataframes_equal_exact(
                    coalesce_interval_results(candidate_frame, pk_columns),
                    coalesce_interval_results(baseline_frame, pk_columns),
                    [*pk_columns, "From", "To"],
                )
            )

    def _run_async_cross_atom_key_domain_gate(
        self,
        *,
        query_name: str,
        query_options: dict[str, object],
    ) -> tuple[dict[str, object], dict[str, dict[str, object]], pl.DataFrame]:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            root = base / "cold"
            root.mkdir()
            _write_q5_cross_atom_cold_files(root)
            request = ExecutionRequest.from_dict(
                {
                    "mode": "coordinator",
                    "query_id": f"{query_name}-cross-atom-key-gate-async-dag",
                    "dataset": "aws",
                    "cold_root_override": str(root),
                    "queries": [query_name],
                    "start": "2024-06-01",
                    "end": "2024-08-01",
                    "chunking_strategy": "monthly",
                    "max_workers": 2,
                    "return_mode": "handle",
                    "local_exchange_dir": str(base / "exchange"),
                    "exchange_prefix": f"serverless_olap/{query_name}_gate_test",
                    "query_options": {
                        **query_options,
                        "planner_use_manifest_stats": False,
                    },
                }
            )
            manifest_store = LocalJsonManifestStore(base / "manifests")
            job_store = LocalAsyncJobStore()
            task_queue = LocalAsyncTaskQueue()
            submit = submit_worker_stage_job(
                request,
                manifest_store=manifest_store,
                job_store=job_store,
                task_queue=task_queue,
            )
            while len(task_queue):
                for message in task_queue.drain():
                    run_async_task_message(
                        message,
                        manifest_store=manifest_store,
                        job_store=job_store,
                        task_queue=task_queue,
                    )
            job = job_store.get_job(job_id=request.query_id)
            stages = {stage["stage_id"]: stage for stage in job_store.list_stages(job_id=request.query_id)}
            frame = read_final_dataframe(job["final_results"][query_name]).sort(["InstanceType", "Region", "AZ", "From"])
            return submit, stages, frame

    def _assert_cross_atom_gate_result(self, frame: pl.DataFrame) -> None:
        self.assertEqual(
            frame.to_dicts(),
            [
                {
                    "InstanceType": "a",
                    "Region": "us-west-2",
                    "AZ": "1a",
                    "From": _dt(2024, 7, 1),
                    "To": _dt(2024, 8, 1),
                }
            ],
        )

    def test_key_domain_gate_requested_handles_missing_request(self) -> None:
        self.assertFalse(key_domain_gate_requested(None, "q1"))
        self.assertFalse(key_domain_gate_requested(None, "q3_i"))
        self.assertTrue(key_domain_gate_requested(None, "q5"))

    def test_q5_request_options_accepts_key_domain_gate_alias(self) -> None:
        dataset_spec = resolve_dataset_spec_with_override("aws", dedup_data_path="/unused")
        query_spec = resolve_query_spec(dataset_spec)
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "q5-key-domain-gate-alias",
                "dataset": "aws",
                "queries": ["q5"],
                "start": "2024-06-01",
                "end": "2024-08-01",
                "query_options": {
                    "q5": {
                        "key_domain_gate": {"column": "SPS", "threshold": 3, "op": "ge"},
                    }
                },
            }
        )

        _, _, gate = q5_request_options(request, query_spec)

        self.assertEqual(gate, ("SPS", 3, "ge"))

    def test_observer_bridge_records_q4_non_reuse_when_predicate_differs_from_q1(self) -> None:
        dataset_spec = resolve_dataset_spec_with_override("aws", dedup_data_path="/unused")
        query_spec = resolve_query_spec(dataset_spec)
        request = ExecutionRequest.from_dict(
            {
                "mode": "worker",
                "query_id": "observer-bridge-q4-non-reuse",
                "dataset": "aws",
                "queries": ["q1", "q4"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "query_options": {"q4": {"value_threshold": 0.01, "count_threshold": 0}},
                "chunk": {
                    "chunk_id": "2024-06",
                    "chunk_start": "2024-06-01",
                    "chunk_end": "2024-07-01",
                    "chunk_index": 0,
                    "chunk_count": 1,
                },
            }
        )

        bridge = observer_bridge_summary_for_request(
            request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            pk_columns=list(dataset_spec.pk_columns),
        )

        self.assertFalse(bridge["q4_reuses_q1_observer"])
        self.assertIn("_tr_q1", bridge["observer_columns"])
        self.assertIn("_tr_q4", bridge["observer_columns"])
        self.assertIn("SpotPrice", bridge["raw_required_value_columns"])
        self.assertEqual(bridge["missing_ir_required_columns"], [])

    def test_observer_bridge_records_q2_value_group_and_where_requirements(self) -> None:
        dataset_spec = resolve_dataset_spec_with_override("aws", dedup_data_path="/unused")
        query_spec = resolve_query_spec(dataset_spec)
        request = ExecutionRequest.from_dict(
            {
                "mode": "worker",
                "query_id": "observer-bridge-q2",
                "dataset": "aws",
                "queries": ["q2"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "query_options": {
                    "q2": {
                        "value_column": "SpotPrice",
                        "group_columns": ["SPS"],
                        "where": {"column": "Savings", "op": "ge", "threshold": 50.0},
                    }
                },
                "chunk": {
                    "chunk_id": "2024-06",
                    "chunk_start": "2024-06-01",
                    "chunk_end": "2024-07-01",
                    "chunk_index": 0,
                    "chunk_count": 1,
                },
            }
        )

        bridge = observer_bridge_summary_for_request(
            request,
            dataset_spec=dataset_spec,
            query_spec=query_spec,
            pk_columns=list(dataset_spec.pk_columns),
        )

        self.assertIn("SpotPrice", bridge["observer_columns"])
        self.assertIn("SPS", bridge["observer_columns"])
        self.assertIn("_tr_q2_where", bridge["observer_columns"])
        self.assertIn("SpotPrice", bridge["raw_required_value_columns"])
        self.assertIn("SPS", bridge["raw_required_value_columns"])
        self.assertIn("Savings", bridge["raw_required_value_columns"])
        self.assertEqual(bridge["missing_ir_required_columns"], [])

    def test_boundary_family_explicit_transition_replay_matches_interval_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_boundary_family_cold_files(root)

            base_payload = {
                "mode": "coordinator",
                "query_id": "boundary-family-baseline",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q1", "q3_i", "q3_u", "q3_d", "q4"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "chunking_strategy": "monthly",
                "max_workers": 1,
                "return_mode": "inline",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
                "query_options": {
                    "transition_replay": True,
                    "typed_physical_dispatch_required": True,
                    "q4": {"count_threshold": 0},
                },
            }
            baseline = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_id": "boundary-family-interval-baseline",
                        "query_options": {"carrier_replay": False, "q4": {"count_threshold": 0}},
                    }
                ),
                local=True,
            )
            candidate_request = ExecutionRequest.from_dict(base_payload)
            candidate = run_coordinator_request(candidate_request, local=True)

        self.assertEqual(baseline.status, "ok")
        self.assertEqual(candidate.status, "ok")
        default_request = ExecutionRequest.from_dict(
            {
                **base_payload,
                "query_options": {"q4": {"count_threshold": 0}},
            }
        )
        self.assertFalse(_transition_replay_enabled(default_request))
        self.assertTrue(_transition_replay_enabled(candidate_request))
        self.assertEqual(_transition_replay_policy(candidate_request), "boundary_basis")

        pk_columns = ["InstanceType", "Region", "AZ"]
        for query_name in base_payload["queries"]:
            baseline_frame = load_transport_dataframe(baseline.results[query_name])
            candidate_frame = load_transport_dataframe(candidate.results[query_name])
            if query_name == "q4":
                self.assertTrue(
                    compare_q4_threshold_results(
                        candidate_frame,
                        baseline_frame,
                        group_column="Region",
                    )["equivalent"]
                )
            else:
                self.assertTrue(
                    dataframes_equal_exact(
                        coalesce_interval_results(candidate_frame, pk_columns),
                        coalesce_interval_results(baseline_frame, pk_columns),
                        [*pk_columns, "From", "To"],
                    )
                )

        worker_metrics = candidate.metrics["worker_metrics"]["w0000-2024-06"]
        self.assertEqual(worker_metrics["replay_mode"], "ap_seeded_transition_replay")
        self.assertEqual(worker_metrics["transition_basis"]["policy"], "boundary_basis")
        self.assertFalse(worker_metrics["timeline"]["materialized"])
        self.assertTrue(worker_metrics["materialization_summary"]["basis_materialized"])
        self.assertEqual(worker_metrics["materialization_summary"]["basis_policy"], "boundary_basis")
        self.assertFalse(worker_metrics["materialization_summary"]["full_timeline_materialized"])
        self.assertEqual(worker_metrics["materialization_summary"]["materialized_carriers"], ["transition_basis"])
        self.assertEqual(worker_metrics["materialization_summary"]["unmaterialized_carriers"], ["full_timeline"])
        typed_plan = worker_metrics["typed_plan_shadow"]
        self.assertEqual(typed_plan["execution_status"], "route_validated")
        self.assertEqual(typed_plan["physical_status"], "planned")
        self.assertEqual(typed_plan["physical"]["basis_node_id"], "stage.boundary_basis")
        self.assertEqual(typed_plan["route_validation"]["status"], "validated")
        self.assertEqual(typed_plan["route_validation"]["missing"], [])
        self.assertEqual(typed_plan["execution_binding"]["status"], "bound")
        self.assertEqual(
            typed_plan["execution_binding"]["queries"]["q4"]["physical_node_ids"],
            [
                "q4.predicate_window.boundary_basis",
                "q4.count_timeline.count_delta",
                "q4.threshold_window.window",
            ],
        )
        self.assertEqual(
            worker_metrics["queries"]["q4"]["typed_route"]["physical_node_ids"],
            typed_plan["execution_binding"]["queries"]["q4"]["physical_node_ids"],
        )
        self.assertEqual(worker_metrics["queries"]["q4"]["dispatch_source"], "typed_physical_binding")
        self.assertEqual(worker_metrics["queries"]["q4"]["query_strategy"], "count_threshold_from_boundary_basis")
        self.assertEqual(worker_metrics["queries"]["q4"]["evaluator_key"], "count_threshold_from_boundary_basis")
        self.assertEqual(worker_metrics["queries"]["q4"]["physical_evaluator_key"], "count_threshold_from_boundary_basis")
        self.assertEqual(worker_metrics["queries"]["q4"]["strategy_evaluator_key"], "count_threshold_from_boundary_basis")
        self.assertEqual(worker_metrics["queries"]["q4"]["physical_visit"]["status"], "visited")
        self.assertEqual(
            worker_metrics["queries"]["q4"]["physical_visit"]["evaluator_key"],
            "count_threshold_from_boundary_basis",
        )
        self.assertEqual(
            worker_metrics["queries"]["q4"]["physical_visit"]["sink_ids"],
            ["count_timeline.count_delta", "threshold_window.from_count_timeline"],
        )
        self.assertTrue(worker_metrics["queries"]["q4"]["physical_dispatch_validated"])
        self.assertEqual(
            worker_metrics["queries"]["q4"]["physical_dispatch_sink_ids"],
            ["count_timeline.count_delta", "threshold_window.from_count_timeline"],
        )
        self.assertTrue(worker_metrics["queries"]["q4"]["typed_physical_dispatch_required"])
        self.assertFalse(worker_metrics["queries"]["q4"]["fallback_used"])
        self.assertIn(
            "q4.count_timeline.count_delta",
            [node["node_id"] for node in typed_plan["physical"]["nodes"]],
        )
        observer_bridge = typed_plan["lambda_observer_bridge"]
        self.assertIn("_tr_q1", observer_bridge["observer_columns"])
        self.assertIn("_tr_q3_i_left", observer_bridge["observer_columns"])
        self.assertTrue(observer_bridge["q4_reuses_q1_observer"])
        self.assertNotIn("_tr_q4", observer_bridge["observer_columns"])
        self.assertIn("SpotPrice", observer_bridge["raw_required_value_columns"])
        self.assertIn("SpotPrice", observer_bridge["ir_required_columns"])
        self.assertIn("SpotPrice:lt:0.05", observer_bridge["ir_required_observers"])
        self.assertEqual(observer_bridge["missing_ir_required_columns"], [])

    def test_boundary_family_transition_replay_matrix_matches_interval_baseline(self) -> None:
        scenarios = [
            ("q1_only", ["q1"], {}),
            ("q3_i_only", ["q3_i"], {}),
            ("q3_u_only", ["q3_u"], {}),
            ("q3_d_only", ["q3_d"], {}),
            ("q4_only", ["q4"], {"q4": {"count_threshold": 0}}),
            ("q1_q4_reuse", ["q1", "q4"], {"q4": {"count_threshold": 0}}),
            (
                "q1_q4_no_reuse",
                ["q1", "q4"],
                {"q4": {"value_threshold": 0.01, "count_threshold": 0}},
            ),
            (
                "full_boundary_family",
                ["q1", "q3_i", "q3_u", "q3_d", "q4"],
                {"q4": {"count_threshold": 0}},
            ),
        ]
        pk_columns = ["InstanceType", "Region", "AZ"]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            root.mkdir()
            _write_boundary_family_cold_files(root)

            for case_id, queries, query_options in scenarios:
                with self.subTest(case_id=case_id):
                    exchange = Path(tmpdir) / f"exchange-{case_id}"
                    exchange.mkdir()
                    base_payload = {
                        "mode": "coordinator",
                        "query_id": f"boundary-matrix-{case_id}",
                        "dataset": "aws",
                        "cold_root_override": str(root),
                        "queries": queries,
                        "start": "2024-06-01",
                        "end": "2024-07-01",
                        "chunking_strategy": "monthly",
                        "max_workers": 1,
                        "return_mode": "inline",
                        "local_exchange_dir": str(exchange),
                        "inline_payload_limit_bytes": 10 * 1024 * 1024,
                    }
                    baseline = run_coordinator_request(
                        ExecutionRequest.from_dict(
                            {
                                **base_payload,
                                "query_id": f"boundary-matrix-{case_id}-baseline",
                                "query_options": {"carrier_replay": False, **query_options},
                            }
                        ),
                        local=True,
                    )
                    candidate = run_coordinator_request(
                        ExecutionRequest.from_dict(
                            {
                                **base_payload,
                                "query_id": f"boundary-matrix-{case_id}-candidate",
                                "query_options": {"transition_replay": True, **query_options},
                            }
                        ),
                        local=True,
                    )

                    self.assertEqual(baseline.status, "ok")
                    self.assertEqual(candidate.status, "ok")
                    for query_name in queries:
                        self._assert_transport_results_equivalent(
                            query_name=query_name,
                            candidate=candidate,
                            baseline=baseline,
                            pk_columns=pk_columns,
                        )
                    worker_metrics = candidate.metrics["worker_metrics"]["w0000-2024-06"]
                    self.assertEqual(worker_metrics["replay_mode"], "ap_seeded_transition_replay")
                    self.assertEqual(worker_metrics["transition_basis"]["policy"], "boundary_basis")
                    self.assertEqual(worker_metrics["typed_plan_shadow"]["execution_status"], "route_validated")
                    self.assertEqual(worker_metrics["typed_plan_shadow"]["physical_status"], "planned")
                    self.assertEqual(
                        worker_metrics["typed_plan_shadow"]["route_validation"]["status"],
                        "validated",
                    )
                    for query_name in queries:
                        self.assertEqual(
                            worker_metrics["queries"][query_name]["typed_route"],
                            worker_metrics["typed_plan_shadow"]["execution_binding"]["queries"][query_name],
                        )
                        self.assertEqual(
                            worker_metrics["queries"][query_name]["dispatch_source"],
                            "typed_physical_binding",
                        )
                        self.assertIsNotNone(worker_metrics["queries"][query_name]["evaluator_key"])
                        self.assertIsNotNone(worker_metrics["queries"][query_name]["physical_evaluator_key"])
                        self.assertEqual(worker_metrics["queries"][query_name]["physical_visit"]["status"], "visited")
                        self.assertTrue(worker_metrics["queries"][query_name]["physical_dispatch_validated"])
                        self.assertFalse(worker_metrics["queries"][query_name]["fallback_used"])
                    self.assertEqual(
                        worker_metrics["typed_plan_shadow"]["lambda_observer_bridge"]["missing_ir_required_columns"],
                        [],
                    )

    def test_q5_key_domain_gate_is_global_across_time_atoms(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_q5_cross_atom_cold_files(root)

            response = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        "mode": "coordinator",
                        "query_id": "q5-cross-atom-gate",
                        "dataset": "aws",
                        "cold_root_override": str(root),
                        "queries": ["q5"],
                        "start": "2024-06-01",
                        "end": "2024-08-01",
                        "chunking_strategy": "monthly",
                        "max_workers": 2,
                        "return_mode": "inline",
                        "local_exchange_dir": str(exchange),
                        "inline_payload_limit_bytes": 10 * 1024 * 1024,
                        "query_options": {"carrier_replay": False},
                    }
                ),
                local=True,
            )

        self.assertEqual(response.status, "ok")
        self.assertIn("q5", response.results)
        self.assertNotIn("_q5_gate", response.results)
        frame = load_transport_dataframe(response.results["q5"]).sort(["InstanceType", "Region", "AZ", "From"])
        self.assertEqual(
            frame.to_dicts(),
            [
                {
                    "InstanceType": "a",
                    "Region": "us-west-2",
                    "AZ": "1a",
                    "From": _dt(2024, 6, 1),
                    "To": _dt(2024, 7, 1),
                }
            ],
        )

    def test_q5_carrier_replay_matches_interval_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_q5_cross_atom_cold_files(root)
            base_payload = {
                "mode": "coordinator",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q5"],
                "start": "2024-06-01",
                "end": "2024-08-01",
                "chunking_strategy": "monthly",
                "max_workers": 2,
                "return_mode": "inline",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
            }
            baseline = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_id": "q5-carrier-replay-baseline",
                        "query_options": {"carrier_replay": False},
                    }
                ),
                local=True,
            )
            candidate = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_id": "q5-carrier-replay-candidate",
                    }
                ),
                local=True,
            )

        self.assertEqual(baseline.status, "ok")
        self.assertEqual(candidate.status, "ok")
        self.assertNotIn("_q5_gate", candidate.results)
        self._assert_transport_results_equivalent(
            query_name="q5",
            candidate=candidate,
            baseline=baseline,
            pk_columns=["InstanceType", "Region", "AZ"],
        )

    def test_key_domain_gate_finalizer_is_generic_for_q3_d_across_time_atoms(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_q5_cross_atom_cold_files(root)

            response = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        "mode": "coordinator",
                        "query_id": "q3d-cross-atom-key-domain-gate",
                        "dataset": "aws",
                        "cold_root_override": str(root),
                        "queries": ["q3_d"],
                        "start": "2024-06-01",
                        "end": "2024-08-01",
                        "chunking_strategy": "monthly",
                        "max_workers": 2,
                        "return_mode": "inline",
                        "local_exchange_dir": str(exchange),
                        "inline_payload_limit_bytes": 10 * 1024 * 1024,
                        "query_options": _q3_d_key_domain_gate_options(carrier_replay=False),
                    }
                ),
                local=True,
            )

        self.assertEqual(response.status, "ok")
        self.assertIn("q3_d", response.results)
        self.assertNotIn("_q3_d_key_gate", response.results)
        frame = load_transport_dataframe(response.results["q3_d"]).sort(["InstanceType", "Region", "AZ", "From"])
        self.assertEqual(
            frame.to_dicts(),
            [
                {
                    "InstanceType": "a",
                    "Region": "us-west-2",
                    "AZ": "1a",
                    "From": _dt(2024, 6, 1),
                    "To": _dt(2024, 7, 1),
                }
            ],
        )

    def test_key_domain_gate_carrier_replay_matches_interval_baseline_for_q3_d(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_q5_cross_atom_cold_files(root)
            base_payload = {
                "mode": "coordinator",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q3_d"],
                "start": "2024-06-01",
                "end": "2024-08-01",
                "chunking_strategy": "monthly",
                "max_workers": 2,
                "return_mode": "inline",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
            }
            baseline = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_id": "q3d-gate-replay-baseline",
                        "query_options": _q3_d_key_domain_gate_options(carrier_replay=False),
                    }
                ),
                local=True,
            )
            candidate = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_id": "q3d-gate-replay-candidate",
                        "query_options": _q3_d_key_domain_gate_options(),
                    }
                ),
                local=True,
            )

        self.assertEqual(baseline.status, "ok")
        self.assertEqual(candidate.status, "ok")
        self.assertNotIn("_q3_d_key_gate", candidate.results)
        self._assert_transport_results_equivalent(
            query_name="q3_d",
            candidate=candidate,
            baseline=baseline,
            pk_columns=["InstanceType", "Region", "AZ"],
        )

    def test_q5_key_domain_gate_is_global_in_local_durable_dag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_q5_cross_atom_cold_files(root)

            response = run_local_dag_request(
                ExecutionRequest.from_dict(
                    {
                        "mode": "coordinator",
                        "query_id": "q5-cross-atom-local-dag",
                        "dataset": "aws",
                        "cold_root_override": str(root),
                        "queries": ["q5"],
                        "start": "2024-06-01",
                        "end": "2024-08-01",
                        "chunking_strategy": "monthly",
                        "max_workers": 2,
                        "return_mode": "inline",
                        "local_exchange_dir": str(exchange),
                        "inline_payload_limit_bytes": 10 * 1024 * 1024,
                        "query_options": {"carrier_replay": False},
                    }
                )
            )

        self.assertEqual(response.status, "ok")
        self.assertIn("q5", response.results)
        self.assertNotIn("_q5_gate", response.results)
        self.assertEqual(response.metrics["worker_count"], 2)
        frame = load_transport_dataframe(response.results["q5"]).sort(["InstanceType", "Region", "AZ", "From"])
        self.assertEqual(
            frame.to_dicts(),
            [
                {
                    "InstanceType": "a",
                    "Region": "us-west-2",
                    "AZ": "1a",
                    "From": _dt(2024, 6, 1),
                    "To": _dt(2024, 7, 1),
                }
            ],
        )

    def test_key_domain_gate_is_generic_in_async_dag_scheduler(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            root = base / "cold"
            root.mkdir()
            _write_q5_cross_atom_cold_files(root)
            request = ExecutionRequest.from_dict(
                {
                    "mode": "coordinator",
                    "query_id": "q3d-cross-atom-key-gate-async-dag",
                    "dataset": "aws",
                    "cold_root_override": str(root),
                    "queries": ["q3_d"],
                    "start": "2024-06-01",
                    "end": "2024-08-01",
                    "chunking_strategy": "monthly",
                    "max_workers": 2,
                    "return_mode": "handle",
                    "local_exchange_dir": str(base / "exchange"),
                    "exchange_prefix": "serverless_olap/q3d_gate_test",
                    "query_options": {
                        **_q3_d_key_domain_gate_options(carrier_replay=False),
                        "planner_use_manifest_stats": False,
                    },
                }
            )
            manifest_store = LocalJsonManifestStore(base / "manifests")
            job_store = LocalAsyncJobStore()
            task_queue = LocalAsyncTaskQueue()
            submit = submit_worker_stage_job(
                request,
                manifest_store=manifest_store,
                job_store=job_store,
                task_queue=task_queue,
            )
            while len(task_queue):
                for message in task_queue.drain():
                    run_async_task_message(
                        message,
                        manifest_store=manifest_store,
                        job_store=job_store,
                        task_queue=task_queue,
                    )
            job = job_store.get_job(job_id=request.query_id)
            stages = {stage["stage_id"]: stage for stage in job_store.list_stages(job_id=request.query_id)}
            frame = read_final_dataframe(job["final_results"]["q3_d"]).sort(["InstanceType", "Region", "AZ", "From"])

        self.assertEqual(submit["worker_task_count"], 2)
        self.assertEqual(job["status"], "complete")
        self.assertIn("stage-100-reducer-q3_d-l00", stages)
        self.assertEqual(stages["stage-100-reducer-q3_d-l00"]["completed_task_count"], 1)
        self.assertNotIn("_q3_d_key_gate", job["final_results"])
        self.assertEqual(
            frame.to_dicts(),
            [
                {
                    "InstanceType": "a",
                    "Region": "us-west-2",
                    "AZ": "1a",
                    "From": _dt(2024, 6, 1),
                    "To": _dt(2024, 7, 1),
                }
            ],
        )

    def test_q1_key_domain_gate_uses_reducer_in_async_dag_scheduler(self) -> None:
        submit, stages, frame = self._run_async_cross_atom_key_domain_gate(
            query_name="q1",
            query_options=_q1_key_domain_gate_options(carrier_replay=False),
        )

        self.assertEqual(submit["worker_task_count"], 2)
        self.assertIn("stage-100-reducer-q1-l00", stages)
        self.assertEqual(stages["stage-100-reducer-q1-l00"]["completed_task_count"], 1)
        self._assert_cross_atom_gate_result(frame)

    def test_q3_i_key_domain_gate_uses_reducer_in_async_dag_scheduler(self) -> None:
        submit, stages, frame = self._run_async_cross_atom_key_domain_gate(
            query_name="q3_i",
            query_options=_q3_i_key_domain_gate_options(carrier_replay=False),
        )

        self.assertEqual(submit["worker_task_count"], 2)
        self.assertIn("stage-100-reducer-q3_i-l00", stages)
        self.assertEqual(stages["stage-100-reducer-q3_i-l00"]["completed_task_count"], 1)
        self._assert_cross_atom_gate_result(frame)

    def test_q5_key_domain_gate_is_global_in_async_dag_scheduler(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            root = base / "cold"
            root.mkdir()
            _write_q5_cross_atom_cold_files(root)
            request = ExecutionRequest.from_dict(
                {
                    "mode": "coordinator",
                    "query_id": "q5-cross-atom-async-dag",
                    "dataset": "aws",
                    "cold_root_override": str(root),
                    "queries": ["q5"],
                    "start": "2024-06-01",
                    "end": "2024-08-01",
                    "chunking_strategy": "monthly",
                    "max_workers": 2,
                    "return_mode": "handle",
                    "local_exchange_dir": str(base / "exchange"),
                    "exchange_prefix": "serverless_olap/q5_test",
                    "query_options": {
                        "carrier_replay": False,
                        "planner_use_manifest_stats": False,
                    },
                }
            )
            manifest_store = LocalJsonManifestStore(base / "manifests")
            job_store = LocalAsyncJobStore()
            task_queue = LocalAsyncTaskQueue()
            submit = submit_worker_stage_job(
                request,
                manifest_store=manifest_store,
                job_store=job_store,
                task_queue=task_queue,
            )
            while len(task_queue):
                for message in task_queue.drain():
                    run_async_task_message(
                        message,
                        manifest_store=manifest_store,
                        job_store=job_store,
                        task_queue=task_queue,
                    )
            job = job_store.get_job(job_id=request.query_id)
            stages = {stage["stage_id"]: stage for stage in job_store.list_stages(job_id=request.query_id)}
            frame = read_final_dataframe(job["final_results"]["q5"]).sort(["InstanceType", "Region", "AZ", "From"])

        self.assertEqual(submit["worker_task_count"], 2)
        self.assertEqual(job["status"], "complete")
        self.assertIn("stage-100-reducer-q5-l00", stages)
        self.assertEqual(stages["stage-100-reducer-q5-l00"]["completed_task_count"], 1)
        self.assertNotIn("_q5_gate", job["final_results"])
        self.assertEqual(
            frame.to_dicts(),
            [
                {
                    "InstanceType": "a",
                    "Region": "us-west-2",
                    "AZ": "1a",
                    "From": _dt(2024, 6, 1),
                    "To": _dt(2024, 7, 1),
                }
            ],
        )

    def test_typed_physical_dispatch_required_rejects_missing_evaluator(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_boundary_family_cold_files(root)

            request = ExecutionRequest.from_dict(
                {
                    "mode": "coordinator",
                    "query_id": "typed-dispatch-required-missing-evaluator",
                    "dataset": "aws",
                    "cold_root_override": str(root),
                    "queries": ["q1"],
                    "start": "2024-06-01",
                    "end": "2024-07-01",
                    "chunking_strategy": "monthly",
                    "max_workers": 1,
                    "return_mode": "inline",
                    "local_exchange_dir": str(exchange),
                    "inline_payload_limit_bytes": 10 * 1024 * 1024,
                    "query_options": {
                        "transition_replay": True,
                        "typed_physical_dispatch_required": True,
                    },
                }
            )
            with patch(
                "vivace_olap.lambda_exec.replay.basis_replay_physical_visit",
                return_value={
                    "status": "unsupported_physical_nodes",
                    "source": "test",
                    "evaluator_key": None,
                    "physical_node_ids": ["q1.predicate_window.window"],
                    "reason": "test missing evaluator",
                },
            ):
                with self.assertRaisesRegex(ValueError, "does not have a typed physical evaluator"):
                    run_coordinator_request(request, local=True)

    def test_boundary_family_transition_replay_handles_ap_only_month(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_ap_only_cold_files(root)

            base_payload = {
                "mode": "coordinator",
                "query_id": "ap-only-boundary-family",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q1", "q4"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "chunking_strategy": "monthly",
                "max_workers": 1,
                "return_mode": "inline",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
                "query_options": {"transition_replay": True, "q4": {"count_threshold": 0}},
            }
            baseline = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_id": "ap-only-interval-baseline",
                        "query_options": {"carrier_replay": False, "q4": {"count_threshold": 0}},
                    }
                ),
                local=True,
            )
            candidate = run_coordinator_request(ExecutionRequest.from_dict(base_payload), local=True)

        self.assertEqual(baseline.status, "ok")
        self.assertEqual(candidate.status, "ok")
        pk_columns = ["InstanceType", "Region", "AZ"]
        for query_name in base_payload["queries"]:
            baseline_frame = load_transport_dataframe(baseline.results[query_name])
            candidate_frame = load_transport_dataframe(candidate.results[query_name])
            if query_name == "q4":
                self.assertTrue(
                    compare_q4_threshold_results(candidate_frame, baseline_frame, group_column="Region")[
                        "equivalent"
                    ]
                )
            else:
                self.assertTrue(
                    dataframes_equal_exact(
                        coalesce_interval_results(candidate_frame, pk_columns),
                        coalesce_interval_results(baseline_frame, pk_columns),
                        [*pk_columns, "From", "To"],
                    )
                )

        worker_metrics = candidate.metrics["worker_metrics"]["w0000-2024-06"]
        self.assertEqual(worker_metrics["transition_basis"]["policy"], "boundary_basis")
        self.assertEqual(worker_metrics["transition_basis"]["rows"], 3)

    def test_observable_basis_mixed_q1_q2_dispatch_matches_interval_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_boundary_family_cold_files(root)
            base_payload = {
                "mode": "coordinator",
                "query_id": "observable-mixed-q1-q2",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q1", "q2"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "chunking_strategy": "monthly",
                "max_workers": 1,
                "return_mode": "inline",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
            }
            baseline = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {**base_payload, "query_options": {"carrier_replay": False}}
                ),
                local=True,
            )
            candidate = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {**base_payload, "query_options": {"transition_replay": True}}
                ),
                local=True,
            )

        self.assertEqual(baseline.status, "ok")
        self.assertEqual(candidate.status, "ok")
        pk_columns = ["InstanceType", "Region", "AZ"]
        for query_name in base_payload["queries"]:
            self._assert_transport_results_equivalent(
                query_name=query_name,
                candidate=candidate,
                baseline=baseline,
                pk_columns=pk_columns,
            )

        worker_metrics = candidate.metrics["worker_metrics"]["w0000-2024-06"]
        self.assertEqual(worker_metrics["replay_plan"]["policy"], "observable_basis")
        self.assertEqual(worker_metrics["queries"]["q1"]["query_strategy"], "window_from_observable_basis")
        self.assertEqual(worker_metrics["queries"]["q1"]["evaluator_key"], "predicate_window_from_boundary_basis")
        self.assertEqual(worker_metrics["queries"]["q1"]["dispatch_source"], "typed_physical_binding")
        self.assertEqual(worker_metrics["queries"]["q1"]["physical_visit"]["status"], "visited")
        self.assertEqual(worker_metrics["queries"]["q2"]["query_strategy"], "window_from_observable_basis")
        self.assertEqual(worker_metrics["queries"]["q2"]["evaluator_key"], "duration_additive_partial")
        self.assertEqual(worker_metrics["queries"]["q2"]["dispatch_source"], "typed_physical_binding")
        self.assertEqual(worker_metrics["queries"]["q2"]["physical_visit"]["status"], "visited")
        self.assertEqual(
            worker_metrics["queries"]["q2"]["physical_visit"]["sink_ids"],
            ["duration_aggregate.additive_partials"],
        )
        self.assertTrue(worker_metrics["queries"]["q1"]["physical_dispatch_validated"])
        self.assertTrue(worker_metrics["queries"]["q2"]["physical_dispatch_validated"])
        self.assertFalse(worker_metrics["queries"]["q1"]["fallback_used"])
        self.assertFalse(worker_metrics["queries"]["q2"]["fallback_used"])
        self.assertEqual(worker_metrics["typed_plan_shadow"]["route_validation"]["status"], "not_applicable")

    def test_q2_explicit_transition_replay_matches_interval_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_boundary_family_cold_files(root)
            base_payload = {
                "mode": "coordinator",
                "query_id": "q2-transition",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q2"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "chunking_strategy": "monthly",
                "max_workers": 1,
                "return_mode": "inline",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
            }
            baseline = run_coordinator_request(
                ExecutionRequest.from_dict({**base_payload, "query_options": {"carrier_replay": False}}),
                local=True,
            )
            default_request = ExecutionRequest.from_dict(base_payload)
            candidate_request = ExecutionRequest.from_dict(
                {**base_payload, "query_options": {"transition_replay": True}}
            )
            candidate = run_coordinator_request(candidate_request, local=True)

        self.assertEqual(baseline.status, "ok")
        self.assertEqual(candidate.status, "ok")
        self.assertFalse(_transition_replay_enabled(default_request))
        self.assertTrue(_transition_replay_enabled(candidate_request))
        self.assertTrue(
            compare_q2_aggregates(
                load_transport_dataframe(candidate.results["q2"]),
                load_transport_dataframe(baseline.results["q2"]),
                group_columns=["Region"],
                value_column="SpotPrice",
            )["equivalent"]
        )
        worker_metrics = candidate.metrics["worker_metrics"]["w0000-2024-06"]
        self.assertEqual(worker_metrics["replay_mode"], "ap_seeded_transition_replay")
        self.assertEqual(worker_metrics["transition_events"]["policy"], "multi_sink")

    def test_q2_streaming_direct_accumulator_matches_interval_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            _write_boundary_family_cold_files(root)
            base_payload = {
                "mode": "coordinator",
                "query_id": "q2-streaming-direct-accumulator",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q2"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "chunking_strategy": "monthly",
                "max_workers": 1,
                "return_mode": "inline",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
            }
            baseline = run_coordinator_request(
                ExecutionRequest.from_dict({**base_payload, "query_options": {"carrier_replay": False}}),
                local=True,
            )
            candidate = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_options": {
                            "transition_replay": True,
                            "transition_replay_policy": "streaming_python",
                        },
                    }
                ),
                local=True,
            )

        self.assertEqual(baseline.status, "ok")
        self.assertEqual(candidate.status, "ok")
        self.assertTrue(
            compare_q2_aggregates(
                load_transport_dataframe(candidate.results["q2"]),
                load_transport_dataframe(baseline.results["q2"]),
                group_columns=["Region"],
                value_column="SpotPrice",
            )["equivalent"]
        )
        worker_metrics = candidate.metrics["worker_metrics"]["w0000-2024-06"]
        self.assertEqual(worker_metrics["transition_events"]["policy"], "streaming_python")
        self.assertEqual(worker_metrics["replay_plan"]["query_strategies"]["q2"], "duration_direct_accumulator")
        self.assertEqual(worker_metrics["replay_plan"]["materialization_points"][1], "direct_accumulators")
        self.assertIn(
            "duration_direct_accumulator.s3_streaming_reader",
            worker_metrics["replay_plan"]["capability_rules"]["q2"],
        )
        self.assertIn(
            "duration_direct_accumulator.explicit_opt_in_required",
            worker_metrics["queries"]["q2"]["capability_rules"],
        )
        self.assertEqual(worker_metrics["queries"]["q2"]["query_strategy"], "duration_direct_accumulator")
        self.assertTrue(worker_metrics["queries"]["q2"]["q2_direct_accumulator"])
        self.assertIn("_weighted_sum", worker_metrics["queries"]["q2"]["accumulator_fields"])

    def test_streaming_direct_accumulator_supports_s3_cold_root_reader(self) -> None:
        dataset_spec = resolve_dataset_spec_with_override(
            "aws",
            dedup_data_path="s3://vivace-spotlake-data/aws",
        )
        query_spec = resolve_query_spec(dataset_spec)
        request = ExecutionRequest.from_dict(
            {
                "mode": "worker",
                "query_id": "q2-streaming-direct-accumulator-s3",
                "dataset": "aws",
                "queries": ["q2"],
                "start": "2024-06-01",
                "end": "2024-07-01",
                "query_options": {
                    "transition_replay": True,
                    "transition_replay_policy": "streaming_python",
                },
                "chunk": {
                    "chunk_id": "2024-06",
                    "chunk_start": "2024-06-01",
                    "chunk_end": "2024-07-01",
                    "chunk_index": 0,
                    "chunk_count": 1,
                },
            }
        )
        carry_in = pl.DataFrame(
            {
                "Time": [_dt(2024, 6, 1)],
                "InstanceType": ["a"],
                "Region": ["us-west-2"],
                "AZ": ["1a"],
                "SpotPrice": [0.04],
            }
        )

        with patch(
            "vivace_olap.lambda_exec.replay._load_carry_in",
            return_value=carry_in,
        ), patch(
            "vivace_olap.lambda_exec.replay.get_required_file_groups",
            return_value=("", [], ["s3://vivace-spotlake-data/aws/2024-06.parquet"]),
        ), patch(
            "vivace_olap.lambda_exec.replay.filter_existing_paths",
            side_effect=lambda paths: list(paths),
        ), patch(
            "vivace_olap.lambda_exec.replay._iter_parquet_rows_for_streaming",
            return_value=iter(()),
        ) as stream_mock:
            carriers = _replay_request_to_carriers_transition_streaming_python(
                request,
                dataset_spec=dataset_spec,
                query_spec=query_spec,
                load_metrics={},
            )
        stream_mock.assert_called_once()
        self.assertEqual(stream_mock.call_args.args[0], "s3://vivace-spotlake-data/aws/2024-06.parquet")
        self.assertEqual(carriers.carriers["q2"].height, 1)
        self.assertEqual(carriers.metrics["queries"]["q2"]["query_strategy"], "duration_direct_accumulator")

    def test_q2_direct_accumulator_readiness_records_remote_claim_boundary(self) -> None:
        readiness = q2_direct_accumulator_readiness()

        self.assertEqual(readiness["status"], "remote_smoke_exact_slow_ablation_pending")
        self.assertEqual(readiness["strategy"], "duration_direct_accumulator")
        self.assertIn("aws_2024_06_remote_smoke_exact", readiness["completed_artifacts"])
        self.assertIn(
            "duration_direct_accumulator.s3_streaming_reader",
            readiness["capability_rules"],
        )
        self.assertIn(
            "duration_direct_accumulator.explicit_opt_in_required",
            readiness["capability_rules"],
        )
        self.assertNotIn("s3_cold_root_streaming_reader", readiness["missing_capabilities"])
        self.assertNotIn("remote_exactness_matrix", readiness["missing_capabilities"])
        self.assertIn("one AWS remote smoke passed exactness", readiness["claim_boundary"])
        self.assertIn("must not be promoted as the default remote Lambda policy", readiness["claim_boundary"])

    def test_bucketed_q2_transition_replay_is_explicit_opt_in(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "start": "2024-06-01",
                "end": "2024-07-01",
                "queries": ["q2"],
                "query_options": {"q2": {"bucket_by": "hour_of_week", "timezone": "UTC"}},
            }
        )
        auto_disabled = build_replay_plan(request)
        self.assertFalse(auto_disabled.enabled)
        self.assertIn("q2.bucketed_transition_replay=auto_disabled", auto_disabled.opt_outs)

        missing_top_level_opt_in = build_replay_plan(
            ExecutionRequest.from_dict(
                {
                    "start": "2024-06-01",
                    "end": "2024-07-01",
                    "queries": ["q2"],
                    "query_options": {
                        "q2": {
                            "bucket_by": "hour_of_week",
                            "timezone": "UTC",
                            "bucketed_transition_replay": True,
                        }
                    },
                }
            )
        )
        self.assertFalse(missing_top_level_opt_in.enabled)
        self.assertIn("transition_replay!=true", missing_top_level_opt_in.opt_outs)

        mixed_request = ExecutionRequest.from_dict(
            {
                "start": "2024-06-01",
                "end": "2024-07-01",
                "queries": ["q1", "q2"],
                "query_options": {
                    "transition_replay": True,
                    "q2": {
                        "bucket_by": "hour_of_week",
                        "timezone": "UTC",
                        "bucketed_transition_replay": True,
                    },
                },
            }
        )
        mixed_plan = build_replay_plan(mixed_request)
        self.assertFalse(mixed_plan.enabled)
        self.assertIn("q2_bucketed_mixed_query", mixed_plan.opt_outs)

    def test_explicit_bucketed_q2_transition_replay_matches_interval_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "cold"
            exchange = Path(tmpdir) / "exchange"
            root.mkdir()
            exchange.mkdir()
            pl.DataFrame(
                {
                    "Time": [_dt(2024, 6, 1), _dt(2024, 6, 1)],
                    "InstanceType": ["a", "b"],
                    "Region": ["us-west-2", "us-west-2"],
                    "AZ": ["1a", "1b"],
                    "SpotPrice": [0.10, 0.20],
                    "SPS": [3, 4],
                }
            ).write_parquet(root / "2024-06_AP.parquet")
            pl.DataFrame(
                {
                    "Time": [_dt(2024, 6, 1, 1, 30), _dt(2024, 6, 1, 2, 15)],
                    "InstanceType": ["a", "b"],
                    "Region": ["us-west-2", "us-west-2"],
                    "AZ": ["1a", "1b"],
                    "SpotPrice": [0.30, 0.40],
                    "SPS": [3, 4],
                }
            ).write_parquet(root / "2024-06.parquet")

            base_payload = {
                "mode": "coordinator",
                "query_id": "bucketed-q2",
                "dataset": "aws",
                "cold_root_override": str(root),
                "queries": ["q2"],
                "start": "2024-06-01",
                "end": "2024-06-02",
                "chunking_strategy": "single",
                "max_workers": 1,
                "return_mode": "inline",
                "local_exchange_dir": str(exchange),
                "inline_payload_limit_bytes": 10 * 1024 * 1024,
                "query_options": {"q2": {"bucket_by": "hour_of_week", "timezone": "UTC"}},
            }
            baseline = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_options": {
                            "q2": {
                                "bucket_by": "hour_of_week",
                                "timezone": "UTC",
                                "bucketed_transition_replay": False,
                            }
                        },
                    }
                ),
                local=True,
            )
            candidate = run_coordinator_request(
                ExecutionRequest.from_dict(
                    {
                        **base_payload,
                        "query_options": {
                            "transition_replay": True,
                            "q2": {
                                "bucket_by": "hour_of_week",
                                "timezone": "UTC",
                                "bucketed_transition_replay": True,
                            }
                        },
                    }
                ),
                local=True,
            )

        self.assertEqual(baseline.status, "ok")
        self.assertEqual(candidate.status, "ok")
        self.assertTrue(
            compare_q2_aggregates(
                load_transport_dataframe(candidate.results["q2"]),
                load_transport_dataframe(baseline.results["q2"]),
                group_columns=["Region", "dow", "hour"],
                value_column="SpotPrice",
            )["equivalent"]
        )
        worker_metrics = candidate.metrics["worker_metrics"]["w0000-single"]
        self.assertEqual(worker_metrics["transition_events"]["policy"], "multi_sink")
        self.assertTrue(worker_metrics["queries"]["q2"]["q2_bucketed_transition_replay"])


if __name__ == "__main__":
    unittest.main()
