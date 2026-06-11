from __future__ import annotations

import unittest
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import polars as pl

from vivace_olap.core.comparison import dataframes_equal_exact
from vivace_olap.core.config import DatasetSpec, QuerySpec
from vivace_olap.ir import LogicalNode, LogicalPlan, LogicalType
from vivace_olap.lambda_exec.dag_async import (
    LocalAsyncJobStore,
    LocalAsyncTaskQueue,
    LocalJsonManifestStore,
    run_async_task_message,
    submit_worker_stage_job,
)
from vivace_olap.lambda_exec.io import read_final_dataframe
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.planner import execute_local_stage_dag, execute_same_base_stage, plan_fused_stage_dag


def _dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _q6_like_plan() -> LogicalPlan:
    project = LogicalNode(
        node_id="q6.item_category",
        operator="project_window",
        output_type=LogicalType.WINDOW,
        columns=("EntityId", "Category", "From", "To"),
    )
    coalesce = LogicalNode(
        node_id="q6.item_category_windows",
        operator="coalesce_window",
        output_type=LogicalType.WINDOW,
        inputs=(project.node_id,),
        group_columns=("EntityId", "Category"),
    )
    count = LogicalNode(
        node_id="q6.count",
        operator="count_timeline",
        output_type=LogicalType.STEP_TIMELINE,
        inputs=(coalesce.node_id,),
        group_columns=("Category",),
    )
    threshold = LogicalNode(
        node_id="q6.threshold",
        operator="threshold_window",
        output_type=LogicalType.WINDOW,
        inputs=(count.node_id,),
        group_columns=("Category",),
        threshold=1,
    )
    final_project = LogicalNode(
        node_id="q6.project",
        operator="project_window",
        output_type=LogicalType.WINDOW,
        inputs=(threshold.node_id,),
        columns=("Category", "From", "To"),
    )
    out = LogicalNode(
        node_id="q6.out",
        operator="coalesce_window",
        output_type=LogicalType.WINDOW,
        inputs=(final_project.node_id,),
        group_columns=("Category",),
    )
    return LogicalPlan(
        plan_id="test.q6.stage_dag",
        nodes=(project, coalesce, count, threshold, final_project, out),
        outputs=(out.node_id,),
    )


def _intervals() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "EntityId": ["e1", "e2", "e3"],
            "Category": ["A", "A", "B"],
            "From": [_dt("2024-01-01"), _dt("2024-01-15"), _dt("2024-01-10")],
            "To": [_dt("2024-03-01"), _dt("2024-02-15"), _dt("2024-02-01")],
        }
    )


def _clip_intervals(frame: pl.DataFrame, start: datetime, end: datetime) -> pl.DataFrame:
    return (
        frame.filter((pl.col("From") < end) & (pl.col("To") > start))
        .with_columns(
            pl.max_horizontal(pl.col("From"), pl.lit(start)).alias("From"),
            pl.min_horizontal(pl.col("To"), pl.lit(end)).alias("To"),
        )
        .select(frame.columns)
    )


def _time_shards(frame: pl.DataFrame) -> list[pl.DataFrame]:
    return [
        _clip_intervals(frame, _dt("2024-01-01"), _dt("2024-02-01")),
        _clip_intervals(frame, _dt("2024-02-01"), _dt("2024-03-01")),
    ]


def _pk_shards(frame: pl.DataFrame) -> list[pl.DataFrame]:
    return [
        frame.filter(pl.col("EntityId") == "e1"),
        frame.filter(pl.col("EntityId") != "e1"),
    ]


TEST_DATASET = DatasetSpec(
    id="stage_dag_test",
    name="Stage DAG Test",
    dedup_data_path="/unused",
    raw_data_path="/unused",
    raw_file_prefix="unused",
    pk_columns=("EntityId",),
    interval_stable_columns=("Category",),
)

TEST_QUERY = QuerySpec(
    id="stage_dag_test",
    dataset_id="stage_dag_test",
    selection_column="Category",
    selection_threshold="A",
    selection_op="eq",
    secondary_condition_column="Category",
    secondary_condition_threshold="A",
    secondary_condition_op="eq",
    group_column="Category",
    aggregation_value_column="Category",
    aggregation_value_threshold="A",
    aggregation_value_op="eq",
    count_threshold=1,
)


class FusedStageDagTests(unittest.TestCase):
    def test_q6_like_plan_splits_at_count_threshold_barrier(self) -> None:
        stage_plan = plan_fused_stage_dag(_q6_like_plan())

        self.assertTrue(stage_plan.requires_barrier)
        self.assertEqual([stage.stage_id for stage in stage_plan.stages], ["stage0", "stage1"])
        self.assertEqual(stage_plan.stages[0].outputs, ("q6.count",))
        self.assertEqual(stage_plan.stages[0].output_carrier, "count_delta")
        self.assertEqual(stage_plan.stages[1].input_carrier, "step_timeline")
        self.assertEqual(stage_plan.stages[1].outputs, ("q6.out",))
        self.assertEqual(stage_plan.barriers[0].merge_law, "count_delta_endpoint_addition")
        threshold = stage_plan.stages[1].nodes[0]
        self.assertEqual(threshold.node_id, "q6.threshold")
        self.assertEqual(threshold.inputs, ())
        self.assertEqual(stage_plan.to_dict()["barriers"][0]["required_invariants"], ["complete_step_timeline"])

    def test_non_barrier_families_stay_in_single_stage(self) -> None:
        cases = [
            LogicalPlan(
                plan_id="test.q1",
                nodes=(
                    LogicalNode(
                        node_id="q1.window",
                        operator="predicate_window",
                        output_type=LogicalType.WINDOW,
                    ),
                ),
                outputs=("q1.window",),
            ),
            LogicalPlan(
                plan_id="test.q3",
                nodes=(
                    LogicalNode(
                        node_id="q3_i.window",
                        operator="boolean_window",
                        output_type=LogicalType.WINDOW,
                    ),
                ),
                outputs=("q3_i.window",),
            ),
            LogicalPlan(
                plan_id="test.q4",
                nodes=(
                    LogicalNode(
                        node_id="q4.count",
                        operator="count_timeline",
                        output_type=LogicalType.STEP_TIMELINE,
                        group_columns=("Category",),
                    ),
                ),
                outputs=("q4.count",),
            ),
        ]

        for plan in cases:
            with self.subTest(plan=plan.plan_id):
                stage_plan = plan_fused_stage_dag(plan)
                self.assertFalse(stage_plan.requires_barrier)
                self.assertEqual(len(stage_plan.stages), 1)
                self.assertEqual(stage_plan.stages[0].outputs, plan.outputs)
                self.assertEqual(stage_plan.to_dict()["stages"][0]["stage_role"], "worker_segment")

    def test_local_stage_dag_merges_pk_shard_counts_before_threshold(self) -> None:
        intervals = _intervals()
        plan = _q6_like_plan()
        shards = _pk_shards(intervals)

        expected = execute_same_base_stage(
            intervals,
            plan,
            pk_columns=["EntityId"],
        ).outputs["q6.out"]
        actual = execute_local_stage_dag(
            shards,
            plan,
            pk_columns=["EntityId"],
        )

        self.assertEqual(actual.metrics["barrier_count"], 1)
        self.assertEqual(actual.metrics["barrier0"]["merge_law"], "count_delta_endpoint_addition")
        self.assertGreater(actual.metrics["barrier0"]["output_rows"], 0)
        self.assertGreater(actual.metrics["barrier0"]["exchange_bytes"], 0)
        self.assertIn("q6.out", actual.metrics["stage1"]["output_schema_hash"])
        self.assertTrue(
            dataframes_equal_exact(
                actual.outputs["q6.out"],
                expected,
                ["Category", "From", "To"],
            )
        )
        self.assertEqual(
            actual.outputs["q6.out"].to_dicts(),
            [{"Category": "A", "From": _dt("2024-01-15"), "To": _dt("2024-02-15")}],
        )

    def test_local_stage_dag_matches_oracle_for_time_and_pk_fanout(self) -> None:
        intervals = _intervals()
        plan = _q6_like_plan()
        expected = execute_same_base_stage(
            intervals,
            plan,
            pk_columns=["EntityId"],
        ).outputs["q6.out"]
        cases = {
            "q6_single": [intervals],
            "q6_time_fanout": _time_shards(intervals),
            "q6_pk_shard": _pk_shards(intervals),
            "q6_time_pk_fanout": [
                shard
                for time_shard in _time_shards(intervals)
                for shard in _pk_shards(time_shard)
                if shard.height > 0
            ],
        }

        for name, shards in cases.items():
            with self.subTest(name=name):
                actual = execute_local_stage_dag(
                    shards,
                    plan,
                    pk_columns=["EntityId"],
                )
                self.assertTrue(
                    dataframes_equal_exact(
                        actual.outputs["q6.out"],
                        expected,
                        ["Category", "From", "To"],
                    )
                )
                self.assertEqual(actual.outputs["q6.out"].height, expected.height)
                self.assertGreater(actual.metrics["stage0"]["input_bytes"], 0)
                self.assertGreater(actual.metrics["stage0"]["exchange_bytes"], 0)
                self.assertGreater(actual.metrics["barrier0"]["output_bytes"], 0)
                self.assertGreaterEqual(actual.metrics["stage1"]["stage_elapsed_s"], 0.0)
                self.assertIn("q6.out", actual.metrics["stage1"]["output_schema_hash"])

    def test_async_stage_dag_runs_q6_like_pk_shard_barrier(self) -> None:
        intervals = _intervals()
        plan = _q6_like_plan()
        expected = execute_same_base_stage(
            intervals,
            plan,
            pk_columns=["EntityId"],
        ).outputs["q6.out"]

        def fake_build(*args, **kwargs):
            pk_shard = kwargs.get("pk_shard")
            pk_shard_count = kwargs.get("pk_shard_count")
            if pk_shard_count == 2:
                frame = (
                    intervals.filter(pl.col("EntityId") == "e1")
                    if pk_shard == 0
                    else intervals.filter(pl.col("EntityId") != "e1")
                )
            else:
                frame = intervals
            return frame, {"build_intervals": {"rows": frame.height, "time": 0.0}}

        with tempfile.TemporaryDirectory(prefix="vivace_stage_dag_test_") as tmpdir, patch(
            "vivace_olap.lambda_exec.custom_logical_plan.build_intervals_with_stats",
            side_effect=fake_build,
        ), patch(
            "vivace_olap.lambda_exec.custom_logical_plan.resolve_dataset_spec_with_override",
            return_value=TEST_DATASET,
        ), patch(
            "vivace_olap.lambda_exec.custom_logical_plan.resolve_query_spec",
            return_value=TEST_QUERY,
        ), patch(
            "vivace_olap.lambda_exec.merge_handler.resolve_dataset_spec_with_override",
            return_value=TEST_DATASET,
        ), patch(
            "vivace_olap.lambda_exec.merge_handler.resolve_query_spec",
            return_value=TEST_QUERY,
        ), patch(
            "vivace_olap.lambda_exec.planner.resolve_dataset_spec_with_override",
            return_value=TEST_DATASET,
        ), patch(
            "vivace_olap.lambda_exec.planner.resolve_query_spec",
            return_value=TEST_QUERY,
        ):
            base = Path(tmpdir)
            request = ExecutionRequest.from_dict(
                {
                    "mode": "coordinator",
                    "query_id": "async-stage-dag-q6-test",
                    "dataset": TEST_DATASET.id,
                    "start": "2024-01-01",
                    "end": "2024-03-01",
                    "logical_plan": {
                        "plan_id": plan.plan_id,
                        "nodes": [
                            {
                                "node_id": node.node_id,
                                "operator": node.operator,
                                "output_type": node.output_type.value,
                                "inputs": list(node.inputs),
                                "group_columns": list(node.group_columns),
                                "columns": list(node.columns),
                                "threshold": node.threshold,
                            }
                            for node in plan.nodes
                        ],
                        "outputs": list(plan.outputs),
                    },
                    "return_mode": "handle",
                    "chunking_strategy": "single",
                    "max_workers": 2,
                    "local_exchange_dir": str(base / "exchange"),
                    "exchange_prefix": "serverless_olap/stage_dag_test",
                    "query_options": {
                        "custom_logical_plan_stage_dag": True,
                        "custom_logical_plan_global_barriers_supported": True,
                        "planner_use_manifest_stats": False,
                        "pk_shard_count": 2,
                        "tree_merge_fan_in": 2,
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
            self.assertIn("q6.out", job.get("final_results", {}), job)
            actual = read_final_dataframe(job["final_results"]["q6.out"])

        self.assertEqual(submit["worker_task_count"], 2)
        self.assertEqual(job["status"], "complete")
        self.assertIn("stage-100-reducer-q6.count-l00", stages)
        self.assertEqual(stages["stage-100-reducer-q6.count-l00"]["completed_task_count"], 1)
        self.assertTrue(dataframes_equal_exact(actual, expected, ["Category", "From", "To"]))


if __name__ == "__main__":
    unittest.main()
