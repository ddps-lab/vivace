from __future__ import annotations

import unittest

from vivace_olap.core.config import QUERY_SPECS
from vivace_olap.ir import logical_plan_to_dict, macro_plan_for_query
from vivace_olap.lambda_exec.planner import build_runtime_plan
from vivace_olap.lambda_exec.protocol import ExecutionRequest, TaskSpec


AWS_QUERY_SPEC = QUERY_SPECS["aws"]["default"]


def _q1_logical_plan_payload() -> dict[str, object]:
    return logical_plan_to_dict(macro_plan_for_query("q1", AWS_QUERY_SPEC))


class LogicalPlanRequestProtocolTests(unittest.TestCase):
    def test_logical_plan_request_round_trips_without_named_queries(self) -> None:
        payload = {
            "dataset": "aws",
            "start": "2024-06-01",
            "end": "2024-07-01",
            "logical_plan": _q1_logical_plan_payload(),
        }

        request = ExecutionRequest.from_dict(payload)
        round_trip = ExecutionRequest.from_dict(request.to_dict())

        self.assertEqual(request.queries, ())
        self.assertEqual(round_trip.queries, ())
        self.assertEqual(round_trip.logical_plan, payload["logical_plan"])

    def test_logical_plan_request_rejects_named_query_mix(self) -> None:
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            ExecutionRequest.from_dict(
                {
                    "dataset": "aws",
                    "start": "2024-06-01",
                    "end": "2024-07-01",
                    "queries": ["q1"],
                    "logical_plan": _q1_logical_plan_payload(),
                }
            )

    def test_logical_plan_request_rejects_invalid_plan_payload(self) -> None:
        bad_payload = _q1_logical_plan_payload()
        bad_payload["outputs"] = ["missing.output"]

        with self.assertRaisesRegex(ValueError, "unknown nodes"):
            ExecutionRequest.from_dict(
                {
                    "dataset": "aws",
                    "start": "2024-06-01",
                    "end": "2024-07-01",
                    "logical_plan": bad_payload,
                }
            )

    def test_logical_plan_task_query_names_preserve_output_ids(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "query_id": "logical-plan-task-roundtrip",
                "dataset": "aws",
                "start": "2024-06-01",
                "end": "2024-07-01",
                "logical_plan": _q1_logical_plan_payload(),
                "chunking_strategy": "single",
            }
        )
        task = build_runtime_plan(request).worker_tasks[0]
        round_trip = TaskSpec.from_dict(task.to_dict())

        self.assertEqual(task.query_names, ("q1.window",))
        self.assertEqual(round_trip.query_names, ("q1.window",))

    def test_logical_plan_request_multi_chunk_plan_uses_output_ids(self) -> None:
        request = ExecutionRequest.from_dict(
            {
                "mode": "coordinator",
                "dataset": "aws",
                "start": "2024-06-01",
                "end": "2024-08-01",
                "logical_plan": _q1_logical_plan_payload(),
                "chunking_strategy": "monthly",
            }
        )
        plan = build_runtime_plan(request)

        self.assertEqual(len(plan.worker_tasks), 2)
        self.assertEqual(plan.worker_tasks[0].query_names, ("q1.window",))
        self.assertEqual(plan.merge_tasks[0].query_names, ("q1.window",))


if __name__ == "__main__":
    unittest.main()
