"""Named workload macros over the temporal OLAP IR skeleton."""

from __future__ import annotations

from collections.abc import Iterable

from vivace_olap.core.config import QuerySpec
from vivace_olap.ir.expr import BooleanExpr, ColumnPredicate
from vivace_olap.ir.nodes import LogicalNode, LogicalPlan
from vivace_olap.ir.types import LogicalType


def _selection_predicate(query_spec: QuerySpec) -> ColumnPredicate:
    return ColumnPredicate(
        column=query_spec.selection_column,
        op=query_spec.selection_op,  # type: ignore[arg-type]
        value=query_spec.selection_threshold,
    )


def _secondary_predicate(query_spec: QuerySpec) -> ColumnPredicate:
    return ColumnPredicate(
        column=query_spec.secondary_condition_column,
        op=query_spec.secondary_condition_op,  # type: ignore[arg-type]
        value=query_spec.secondary_condition_threshold,
    )


def _aggregation_predicate(query_spec: QuerySpec) -> ColumnPredicate:
    return ColumnPredicate(
        column=query_spec.aggregation_value_column,
        op=query_spec.aggregation_value_op,  # type: ignore[arg-type]
        value=query_spec.aggregation_value_threshold,
    )


def q1_plan(query_spec: QuerySpec) -> LogicalPlan:
    node = LogicalNode(
        node_id="q1.window",
        operator="predicate_window",
        output_type=LogicalType.WINDOW,
        predicate=_selection_predicate(query_spec),
    )
    return LogicalPlan(plan_id="q1", nodes=(node,), outputs=(node.node_id,))


def q2_plan(query_spec: QuerySpec, group_columns: tuple[str, ...] | None = None) -> LogicalPlan:
    groups = group_columns or (query_spec.group_column,)
    bind = LogicalNode(
        node_id="q2.value_window",
        operator="bind_value",
        output_type=LogicalType.VALUE_WINDOW,
        value_column=query_spec.aggregation_value_column,
        group_columns=groups,
    )
    aggregate = LogicalNode(
        node_id="q2.duration_aggregate",
        operator="duration_aggregate",
        output_type=LogicalType.PARTIAL_AGGREGATE,
        inputs=(bind.node_id,),
        value_column=query_spec.aggregation_value_column,
        group_columns=groups,
    )
    return LogicalPlan(plan_id="q2", nodes=(bind, aggregate), outputs=(aggregate.node_id,))


def q3_plan(query_spec: QuerySpec, variant: str) -> LogicalPlan:
    if variant not in {"i", "u", "d"}:
        raise ValueError(f"Unsupported Q3 variant: {variant}")
    left = _selection_predicate(query_spec)
    right = _secondary_predicate(query_spec)
    op = {"i": "and", "u": "or", "d": "and"}[variant]
    predicate = BooleanExpr(op=op, operands=(left, right if variant != "d" else BooleanExpr(op="not", operands=(right,))))
    node = LogicalNode(
        node_id=f"q3_{variant}.window",
        operator="boolean_window",
        output_type=LogicalType.WINDOW,
        predicate=predicate,
    )
    return LogicalPlan(plan_id=f"q3_{variant}", nodes=(node,), outputs=(node.node_id,))


def q4_plan(query_spec: QuerySpec) -> LogicalPlan:
    window = LogicalNode(
        node_id="q4.predicate_window",
        operator="predicate_window",
        output_type=LogicalType.WINDOW,
        predicate=_aggregation_predicate(query_spec),
        group_columns=(query_spec.group_column,),
    )
    count = LogicalNode(
        node_id="q4.count_timeline",
        operator="count_timeline",
        output_type=LogicalType.STEP_TIMELINE,
        inputs=(window.node_id,),
        group_columns=(query_spec.group_column,),
    )
    threshold = LogicalNode(
        node_id="q4.threshold_window",
        operator="threshold_window",
        output_type=LogicalType.WINDOW,
        inputs=(count.node_id,),
        group_columns=(query_spec.group_column,),
        threshold=query_spec.count_threshold,
    )
    return LogicalPlan(plan_id="q4", nodes=(window, count, threshold), outputs=(threshold.node_id,))


def macro_plan_for_query(query_name: str, query_spec: QuerySpec) -> LogicalPlan:
    if query_name == "q1":
        return q1_plan(query_spec)
    if query_name == "q2":
        return q2_plan(query_spec)
    if query_name in {"q3_i", "q3_u", "q3_d"}:
        return q3_plan(query_spec, query_name.removeprefix("q3_"))
    if query_name == "q4":
        return q4_plan(query_spec)
    raise ValueError(f"Unsupported query macro: {query_name}")


def combine_logical_plans(plan_id: str, plans: Iterable[LogicalPlan]) -> LogicalPlan:
    nodes: list[LogicalNode] = []
    outputs: list[str] = []
    seen_nodes: set[str] = set()
    for plan in plans:
        for node in plan.nodes:
            if node.node_id in seen_nodes:
                raise ValueError(f"Duplicate logical node id in combined plan: {node.node_id}")
            seen_nodes.add(node.node_id)
            nodes.append(node)
        outputs.extend(plan.outputs)
    if not nodes:
        raise ValueError("Cannot combine an empty logical plan list")
    return LogicalPlan(plan_id=plan_id, nodes=tuple(nodes), outputs=tuple(outputs))


def macro_plan_for_queries(query_names: Iterable[str], query_spec: QuerySpec) -> LogicalPlan:
    names = tuple(query_names)
    if not names:
        raise ValueError("At least one query macro is required")
    return combine_logical_plans(
        "queries:" + ",".join(names),
        (macro_plan_for_query(query_name, query_spec) for query_name in names),
    )
