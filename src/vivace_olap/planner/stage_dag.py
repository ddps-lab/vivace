"""Stage-DAG planning for fused logical plans with carrier barriers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

import polars as pl

from vivace_olap.core.comparison import coalesce_interval_results
from vivace_olap.ir import CarrierInvariant, LogicalNode, LogicalPlan, PhysicalCarrier
from vivace_olap.planner.execution import execute_same_base_stage


@dataclass(frozen=True)
class FusedStageSpec:
    stage_id: str
    stage_role: str
    input_carrier: str
    output_carrier: str
    nodes: tuple[LogicalNode, ...]
    outputs: tuple[str, ...]
    merge_law: str | None = None
    required_invariants: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "stage_role": self.stage_role,
            "input_carrier": self.input_carrier,
            "output_carrier": self.output_carrier,
            "nodes": [node.node_id for node in self.nodes],
            "outputs": list(self.outputs),
            "merge_law": self.merge_law,
            "required_invariants": list(self.required_invariants),
        }


@dataclass(frozen=True)
class CarrierBarrierSpec:
    barrier_id: str
    input_stage_id: str
    output_stage_id: str
    input_node_id: str
    output_node_id: str
    input_carrier: str
    output_carrier: str
    merge_law: str
    required_invariants: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "barrier_id": self.barrier_id,
            "input_stage_id": self.input_stage_id,
            "output_stage_id": self.output_stage_id,
            "input_node_id": self.input_node_id,
            "output_node_id": self.output_node_id,
            "input_carrier": self.input_carrier,
            "output_carrier": self.output_carrier,
            "merge_law": self.merge_law,
            "required_invariants": list(self.required_invariants),
        }


@dataclass(frozen=True)
class FusedStageDagPlan:
    plan_id: str
    final_outputs: tuple[str, ...]
    stages: tuple[FusedStageSpec, ...]
    barriers: tuple[CarrierBarrierSpec, ...]

    @property
    def requires_barrier(self) -> bool:
        return bool(self.barriers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "final_outputs": list(self.final_outputs),
            "requires_barrier": self.requires_barrier,
            "stages": [stage.to_dict() for stage in self.stages],
            "barriers": [barrier.to_dict() for barrier in self.barriers],
        }


@dataclass(frozen=True)
class LocalStageDagResult:
    outputs: dict[str, pl.DataFrame]
    metrics: dict[str, Any]
    stage_plan: FusedStageDagPlan


def plan_fused_stage_dag(logical_plan: LogicalPlan) -> FusedStageDagPlan:
    """Split a logical plan at the first count-timeline/threshold barrier.

    The first slice intentionally targets Q6/Q4-style chains where a
    `threshold_window` consumes a `count_timeline`. The pre-threshold segment
    can fan out by time and PK shard, the barrier merges count timelines into a
    complete step timeline, and the post-threshold segment runs over that
    complete carrier.
    """

    barrier_edge = _find_count_threshold_barrier(logical_plan)
    if barrier_edge is None:
        return FusedStageDagPlan(
            plan_id=logical_plan.plan_id,
            final_outputs=logical_plan.outputs,
            stages=(
                FusedStageSpec(
                    stage_id="stage0",
                    stage_role="worker_segment",
                    input_carrier=PhysicalCarrier.BOUNDARY_BASIS.value,
                    output_carrier="terminal_outputs",
                    nodes=logical_plan.nodes,
                    outputs=logical_plan.outputs,
                ),
            ),
            barriers=(),
        )

    count_node, threshold_node = barrier_edge
    ancestors = _ancestor_ids(logical_plan, count_node.node_id)
    stage0_nodes = tuple(node for node in logical_plan.nodes if node.node_id in ancestors)
    downstream = _downstream_ids(logical_plan, threshold_node.node_id)
    stage1_nodes = tuple(
        _drop_stage_input(node, input_id=count_node.node_id)
        for node in logical_plan.nodes
        if node.node_id in downstream
    )
    if not stage0_nodes or not stage1_nodes:
        raise ValueError(f"Unable to split logical plan at barrier {count_node.node_id}->{threshold_node.node_id}")

    return FusedStageDagPlan(
        plan_id=logical_plan.plan_id,
        final_outputs=logical_plan.outputs,
        stages=(
            FusedStageSpec(
                stage_id="stage0",
                stage_role="worker_segment",
                input_carrier=PhysicalCarrier.BOUNDARY_BASIS.value,
                output_carrier=PhysicalCarrier.COUNT_DELTA.value,
                nodes=stage0_nodes,
                outputs=(count_node.node_id,),
                merge_law="count_delta_endpoint_addition",
                required_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING.value,),
            ),
            FusedStageSpec(
                stage_id="stage1",
                stage_role="reducer_finalizer_segment",
                input_carrier=PhysicalCarrier.STEP_TIMELINE.value,
                output_carrier=PhysicalCarrier.WINDOW.value,
                nodes=stage1_nodes,
                outputs=logical_plan.outputs,
                merge_law="interval_union",
                required_invariants=(CarrierInvariant.COMPLETE_STEP_TIMELINE.value,),
            ),
        ),
        barriers=(
            CarrierBarrierSpec(
                barrier_id="barrier0",
                input_stage_id="stage0",
                output_stage_id="stage1",
                input_node_id=count_node.node_id,
                output_node_id=count_node.node_id,
                input_carrier=PhysicalCarrier.COUNT_DELTA.value,
                output_carrier=PhysicalCarrier.STEP_TIMELINE.value,
                merge_law="count_delta_endpoint_addition",
                required_invariants=(CarrierInvariant.COMPLETE_STEP_TIMELINE.value,),
            ),
        ),
    )


def execute_local_stage_dag(
    interval_shards: list[pl.DataFrame],
    logical_plan: LogicalPlan,
    *,
    pk_columns: list[str],
) -> LocalStageDagResult:
    """Execute a planned fused stage DAG over local interval shards."""

    stage_plan = plan_fused_stage_dag(logical_plan)
    if not interval_shards:
        raise ValueError("execute_local_stage_dag requires at least one interval shard")
    if not stage_plan.requires_barrier:
        t0 = perf_counter()
        frame = pl.concat(interval_shards, how="vertical") if len(interval_shards) > 1 else interval_shards[0]
        execution = execute_same_base_stage(frame, logical_plan, pk_columns=pk_columns)
        return LocalStageDagResult(
            outputs=execution.outputs,
            stage_plan=stage_plan,
            metrics={
                "stage_count": 1,
                "barrier_count": 0,
                "stage0": {
                    "input_rows": frame.height,
                    "input_bytes": frame.estimated_size(),
                    "output_rows": {name: output.height for name, output in execution.outputs.items()},
                    "output_bytes": {name: output.estimated_size() for name, output in execution.outputs.items()},
                    "output_schema_hash": {name: _schema_hash(output) for name, output in execution.outputs.items()},
                    "stage_elapsed_s": perf_counter() - t0,
                },
            },
        )

    stage0, stage1 = stage_plan.stages
    barrier = stage_plan.barriers[0]
    stage0_plan = LogicalPlan(
        plan_id=f"{logical_plan.plan_id}.{stage0.stage_id}",
        nodes=stage0.nodes,
        outputs=stage0.outputs,
    )
    stage0_outputs: list[pl.DataFrame] = []
    stage0_metrics: list[dict[str, Any]] = []
    stage0_started = perf_counter()
    for shard_index, shard in enumerate(interval_shards):
        shard_started = perf_counter()
        execution = execute_same_base_stage(shard, stage0_plan, pk_columns=pk_columns)
        frame = execution.outputs[stage0.outputs[0]]
        stage0_outputs.append(frame)
        stage0_metrics.append(
            {
                "shard_index": shard_index,
                "input_rows": shard.height,
                "input_bytes": shard.estimated_size(),
                "output_rows": frame.height,
                "output_bytes": frame.estimated_size(),
                "stage_elapsed_s": perf_counter() - shard_started,
            }
        )

    barrier_started = perf_counter()
    complete_timeline = _merge_count_timeline_partials(
        stage0_outputs,
        group_column=_single_group_column(stage0.nodes[-1]),
    )
    barrier_metrics = {
        "input_rows": sum(frame.height for frame in stage0_outputs),
        "input_bytes": sum(frame.estimated_size() for frame in stage0_outputs),
        "output_rows": complete_timeline.height,
        "output_bytes": complete_timeline.estimated_size(),
        "exchange_bytes": sum(frame.estimated_size() for frame in stage0_outputs),
        "stage_elapsed_s": perf_counter() - barrier_started,
        "merge_law": barrier.merge_law,
    }

    stage1_started = perf_counter()
    stage1_plan = LogicalPlan(
        plan_id=f"{logical_plan.plan_id}.{stage1.stage_id}",
        nodes=stage1.nodes,
        outputs=stage1.outputs,
    )
    stage1_execution = execute_same_base_stage(
        complete_timeline,
        stage1_plan,
        pk_columns=[_single_group_column(stage1.nodes[0])],
    )
    outputs = stage1_execution.outputs
    metrics = {
        "stage_count": 2,
        "barrier_count": 1,
        "stage0": {
            "input_rows": sum(shard.height for shard in interval_shards),
            "input_bytes": sum(shard.estimated_size() for shard in interval_shards),
            "output_rows": sum(frame.height for frame in stage0_outputs),
            "output_bytes": sum(frame.estimated_size() for frame in stage0_outputs),
            "exchange_bytes": sum(frame.estimated_size() for frame in stage0_outputs),
            "shards": stage0_metrics,
            "stage_elapsed_s": perf_counter() - stage0_started,
        },
        "barrier0": barrier_metrics,
        "stage1": {
            "input_rows": complete_timeline.height,
            "input_bytes": complete_timeline.estimated_size(),
            "output_rows": {name: frame.height for name, frame in outputs.items()},
            "output_bytes": {name: frame.estimated_size() for name, frame in outputs.items()},
            "output_schema_hash": {name: _schema_hash(frame) for name, frame in outputs.items()},
            "stage_elapsed_s": perf_counter() - stage1_started,
        },
    }
    return LocalStageDagResult(outputs=outputs, metrics=metrics, stage_plan=stage_plan)


def _find_count_threshold_barrier(logical_plan: LogicalPlan) -> tuple[LogicalNode, LogicalNode] | None:
    by_id = {node.node_id: node for node in logical_plan.nodes}
    matches: list[tuple[LogicalNode, LogicalNode]] = []
    for node in logical_plan.nodes:
        if node.operator != "threshold_window":
            continue
        if len(node.inputs) != 1:
            continue
        input_node = by_id.get(node.inputs[0])
        if input_node is not None and input_node.operator == "count_timeline":
            matches.append((input_node, node))
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError("Only one count_timeline -> threshold_window barrier is supported in the first stage-DAG slice")
    return matches[0]


def _ancestor_ids(logical_plan: LogicalPlan, node_id: str) -> set[str]:
    by_id = {node.node_id: node for node in logical_plan.nodes}
    result: set[str] = set()

    def visit(current: str) -> None:
        if current in result:
            return
        result.add(current)
        node = by_id[current]
        for input_id in node.inputs:
            visit(input_id)

    visit(node_id)
    return result


def _downstream_ids(logical_plan: LogicalPlan, node_id: str) -> set[str]:
    result: set[str] = set()
    wanted = {node_id}
    changed = True
    while changed:
        changed = False
        for node in logical_plan.nodes:
            if node.node_id in result:
                continue
            if node.node_id in wanted or any(input_id in wanted for input_id in node.inputs):
                result.add(node.node_id)
                wanted.add(node.node_id)
                changed = True
    return result


def _drop_stage_input(node: LogicalNode, *, input_id: str) -> LogicalNode:
    if input_id not in node.inputs:
        return node
    return replace(node, inputs=tuple(value for value in node.inputs if value != input_id))


def _single_group_column(nodes: tuple[LogicalNode, ...] | LogicalNode) -> str:
    node = nodes if isinstance(nodes, LogicalNode) else nodes[0]
    if len(node.group_columns) != 1:
        raise ValueError(f"Stage-DAG count barrier requires exactly one group column: {node.node_id}")
    return node.group_columns[0]


def _merge_count_timeline_partials(frames: list[pl.DataFrame], *, group_column: str) -> pl.DataFrame:
    non_empty = [frame for frame in frames if frame.height > 0]
    if not non_empty:
        return pl.DataFrame(
            schema={
                group_column: pl.String,
                "From": pl.Datetime("us", "UTC"),
                "To": pl.Datetime("us", "UTC"),
                "count": pl.Int64,
            }
        )
    frame = pl.concat(non_empty, how="vertical")
    events = pl.concat(
        [
            frame.select([group_column, pl.col("From").alias("Time"), pl.col("count").alias("_delta")]),
            frame.select([group_column, pl.col("To").alias("Time"), (-pl.col("count")).alias("_delta")]),
        ],
        how="vertical",
    )
    grouped = events.group_by([group_column, "Time"]).agg(pl.col("_delta").sum()).sort([group_column, "Time"])
    timeline = (
        grouped
        .with_columns(pl.col("_delta").cum_sum().over(group_column).alias("count"))
        .with_columns(pl.col("Time").shift(-1).over(group_column).alias("To"))
        .rename({"Time": "From"})
        .filter(pl.col("To").is_not_null() & (pl.col("From") < pl.col("To")) & (pl.col("count") != 0))
        .select([group_column, "From", "To", pl.col("count").cast(pl.Int64)])
    )
    return coalesce_interval_results(timeline, [group_column], value_columns=["count"])


def _schema_hash(frame: pl.DataFrame) -> str:
    payload = "|".join(f"{name}:{dtype}" for name, dtype in frame.schema.items())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
