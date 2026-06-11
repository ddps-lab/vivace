"""Request-aware logical plan summaries for Lambda OLAP artifacts."""

from __future__ import annotations

from typing import Any

from vivace_olap.core.config import DatasetSpec, QuerySpec
from vivace_olap.ir import (
    BooleanExpr,
    ColumnPredicate,
    LogicalNode,
    LogicalPlan,
    LogicalType,
    combine_logical_plans,
    logical_plan_to_dict,
)
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.lambda_exec.key_domain_gate import q5_request_options
from vivace_olap.planner.physical import physical_plan_to_dict, plan_same_base_stage


def _q1_options(request: ExecutionRequest, query_spec: QuerySpec) -> tuple[str, float, str]:
    options = request.query_options or {}
    q1_options = options.get("q1") if isinstance(options.get("q1"), dict) else {}
    return (
        str(q1_options.get("column", query_spec.selection_column)),
        float(q1_options.get("threshold", query_spec.selection_threshold)),
        str(q1_options.get("op", query_spec.selection_op)),
    )


def _q2_options(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    options = request.query_options or {}
    q2_options = options.get("q2") if isinstance(options.get("q2"), dict) else {}
    requested_groups = q2_options.get("group_columns")
    if requested_groups:
        group_columns = tuple(str(column) for column in requested_groups)
    else:
        group_columns = (query_spec.group_column,)
    where_payload = q2_options.get("where")
    where = None
    if isinstance(where_payload, dict):
        where = ColumnPredicate(
            column=str(where_payload["column"]),
            op=str(where_payload.get("op", "lt")),  # type: ignore[arg-type]
            value=float(where_payload["threshold"]),
        )
    return {
        "value_column": str(q2_options.get("value_column", query_spec.aggregation_value_column)),
        "group_columns": group_columns,
        "bucket_by": str(q2_options["bucket_by"]) if q2_options.get("bucket_by") is not None else None,
        "timezone": str(q2_options["timezone"]) if q2_options.get("timezone") is not None else None,
        "where": where,
        "region_column": dataset_spec.region_column if dataset_spec.region_column in group_columns else None,
    }


def _boolean_options(
    request: ExecutionRequest,
    query_spec: QuerySpec,
    query_name: str,
) -> tuple[ColumnPredicate, ColumnPredicate]:
    options = request.query_options or {}
    query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
    left = query_options.get("left") if isinstance(query_options.get("left"), dict) else {}
    right = query_options.get("right") if isinstance(query_options.get("right"), dict) else {}
    return (
        ColumnPredicate(
            column=str(left.get("column", query_spec.selection_column)),
            op=str(left.get("op", query_spec.selection_op)),  # type: ignore[arg-type]
            value=left.get("threshold", query_spec.selection_threshold),
        ),
        ColumnPredicate(
            column=str(right.get("column", query_spec.secondary_condition_column)),
            op=str(right.get("op", query_spec.secondary_condition_op)),  # type: ignore[arg-type]
            value=right.get("threshold", query_spec.secondary_condition_threshold),
        ),
    )


def _q4_options(request: ExecutionRequest, query_spec: QuerySpec) -> tuple[str, ColumnPredicate, int | None]:
    options = request.query_options or {}
    q4_options = options.get("q4") if isinstance(options.get("q4"), dict) else {}
    raw_threshold = q4_options.get("count_threshold", query_spec.count_threshold)
    count_threshold = None if raw_threshold is None else int(raw_threshold)
    return (
        str(q4_options.get("group_column", query_spec.group_column)),
        ColumnPredicate(
            column=str(q4_options.get("value_column", query_spec.aggregation_value_column)),
            op=str(q4_options.get("value_op", query_spec.aggregation_value_op)),  # type: ignore[arg-type]
            value=float(q4_options.get("value_threshold", query_spec.aggregation_value_threshold)),
        ),
        count_threshold,
    )


def logical_plan_for_request_query(
    query_name: str,
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> LogicalPlan:
    if query_name == "q1":
        column, threshold, op = _q1_options(request, query_spec)
        node = LogicalNode(
            node_id="q1.window",
            operator="predicate_window",
            output_type=LogicalType.WINDOW,
            predicate=ColumnPredicate(column=column, op=op, value=threshold),  # type: ignore[arg-type]
        )
        return LogicalPlan(plan_id="q1", nodes=(node,), outputs=(node.node_id,))

    if query_name == "q2":
        q2_options = _q2_options(request, dataset_spec, query_spec)
        input_node_id: str | None = None
        nodes: list[LogicalNode] = []
        where = q2_options["where"]
        if where is not None:
            where_node = LogicalNode(
                node_id="q2.where_window",
                operator="predicate_window",
                output_type=LogicalType.WINDOW,
                predicate=where,
            )
            nodes.append(where_node)
            input_node_id = where_node.node_id
        bind = LogicalNode(
            node_id="q2.value_window",
            operator="bind_value",
            output_type=LogicalType.VALUE_WINDOW,
            inputs=() if input_node_id is None else (input_node_id,),
            value_column=q2_options["value_column"],
            group_columns=q2_options["group_columns"],
        )
        aggregate = LogicalNode(
            node_id="q2.duration_aggregate",
            operator="duration_aggregate",
            output_type=LogicalType.PARTIAL_AGGREGATE,
            inputs=(bind.node_id,),
            value_column=q2_options["value_column"],
            group_columns=q2_options["group_columns"],
        )
        nodes.extend([bind, aggregate])
        return LogicalPlan(plan_id="q2", nodes=tuple(nodes), outputs=(aggregate.node_id,))

    if query_name in {"q3_i", "q3_u", "q3_d"}:
        left, right = _boolean_options(request, query_spec, query_name)
        if query_name == "q3_i":
            predicate = BooleanExpr(op="and", operands=(left, right))
        elif query_name == "q3_u":
            predicate = BooleanExpr(op="or", operands=(left, right))
        else:
            predicate = BooleanExpr(op="and", operands=(left, BooleanExpr(op="not", operands=(right,))))
        node = LogicalNode(
            node_id=f"{query_name}.window",
            operator="boolean_window",
            output_type=LogicalType.WINDOW,
            predicate=predicate,
        )
        return LogicalPlan(plan_id=query_name, nodes=(node,), outputs=(node.node_id,))

    if query_name == "q4":
        group_column, predicate, count_threshold = _q4_options(request, query_spec)
        window = LogicalNode(
            node_id="q4.predicate_window",
            operator="predicate_window",
            output_type=LogicalType.WINDOW,
            predicate=predicate,
            group_columns=(group_column,),
        )
        count = LogicalNode(
            node_id="q4.count_timeline",
            operator="count_timeline",
            output_type=LogicalType.STEP_TIMELINE,
            inputs=(window.node_id,),
            group_columns=(group_column,),
        )
        nodes = [window, count]
        output_node = count
        if count_threshold is not None:
            output_node = LogicalNode(
                node_id="q4.threshold_window",
                operator="threshold_window",
                output_type=LogicalType.WINDOW,
                inputs=(count.node_id,),
                group_columns=(group_column,),
                threshold=count_threshold,
            )
            nodes.append(output_node)
        return LogicalPlan(plan_id="q4", nodes=tuple(nodes), outputs=(output_node.node_id,))

    if query_name == "q5":
        left, right, gate = q5_request_options(request, query_spec)
        difference = LogicalNode(
            node_id="q5.difference_window",
            operator="boolean_window",
            output_type=LogicalType.WINDOW,
            predicate=BooleanExpr(
                op="and",
                operands=(
                    ColumnPredicate(column=left[0], op=left[2], value=left[1]),  # type: ignore[arg-type]
                    BooleanExpr(
                        op="not",
                        operands=(ColumnPredicate(column=right[0], op=right[2], value=right[1]),),  # type: ignore[arg-type]
                    ),
                ),
            ),
        )
        gate_window = LogicalNode(
            node_id="q5.gate_window",
            operator="predicate_window",
            output_type=LogicalType.WINDOW,
            predicate=ColumnPredicate(column=gate[0], op=gate[2], value=gate[1]),  # type: ignore[arg-type]
        )
        return LogicalPlan(
            plan_id="q5",
            nodes=(difference, gate_window),
            outputs=(difference.node_id, gate_window.node_id),
        )

    if query_name.startswith("aq_"):
        options = request.query_options or {}
        query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
        value_column = str(query_options.get("value_column", query_spec.aggregation_value_column))
        aligned_operator_by_query = {
            "aq_compare": ("aligned_compare_window", LogicalType.ALIGNED_WINDOW),
            "aq_count": ("aligned_count_timeline", LogicalType.STEP_TIMELINE),
            "aq_winner": ("aligned_winner_timeline", LogicalType.RANKED_STEP),
            "aq_topk": ("aligned_top_k_timeline", LogicalType.RANKED_STEP),
        }
        operator, output_type = aligned_operator_by_query[query_name]
        node = LogicalNode(
            node_id=f"{query_name}.aligned",
            operator=operator,
            output_type=output_type,
            value_column=value_column,
        )
        return LogicalPlan(plan_id=query_name, nodes=(node,), outputs=(node.node_id,))

    raise ValueError(f"Unsupported request logical plan query: {query_name}")


def logical_plan_summary_for_request(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    queries: dict[str, Any] = {}
    excluded_queries: dict[str, str] = {}
    for query_name in request.queries:
        plan_summary = logical_plan_to_dict(
            logical_plan_for_request_query(query_name, request, dataset_spec, query_spec)
        )
        if query_name == "q2":
            q2_options = _q2_options(request, dataset_spec, query_spec)
            if q2_options["bucket_by"] is not None or q2_options["timezone"] is not None:
                plan_summary["representation_status"] = "partial"
                plan_summary["representation_notes"] = [
                    "q2 bucket_by/timezone are execution sink options and are not yet modeled as logical IR nodes",
                ]
                plan_summary["execution_options"] = {
                    "bucket_by": q2_options["bucket_by"],
                    "timezone": q2_options["timezone"],
                }
        if query_name == "q5":
            plan_summary["representation_status"] = "carrier_tuple_finalizer"
            plan_summary["representation_notes"] = [
                "q5 emits a difference window and a gate window; the key-domain semi-restriction finalizer runs after both carriers are complete",
            ]
        queries[query_name] = plan_summary
    summary = {
        "scope": "named_query_macro_bridge",
        "version": 1,
        "dataset": dataset_spec.id,
        "query_spec": query_spec.id,
        "queries": queries,
    }
    if excluded_queries:
        summary["excluded_queries"] = excluded_queries
    return summary


def plan_shadow_summary_for_request(
    request: ExecutionRequest,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
) -> dict[str, Any]:
    """Return logical and physical plan summaries without changing execution.

    This bridge is intentionally descriptive. Lambda replay still follows the
    existing replay paths; the summary records how the same named query set maps
    into the typed same-base IR and rule-based physical carrier planner.
    """
    summary = logical_plan_summary_for_request(request, dataset_spec, query_spec)
    query_plans: list[LogicalPlan] = []
    excluded_queries = dict(summary.get("excluded_queries", {}))
    for query_name in request.queries:
        if query_name in excluded_queries:
            continue
        query_plans.append(logical_plan_for_request_query(query_name, request, dataset_spec, query_spec))

    summary["execution_status"] = "shadow_only"
    if not query_plans:
        summary["physical_status"] = "not_applicable"
        return summary

    combined = combine_logical_plans(
        "request:" + ",".join(plan.plan_id for plan in query_plans),
        query_plans,
    )
    physical = plan_same_base_stage(combined)
    summary["combined_logical"] = logical_plan_to_dict(combined)
    summary["physical"] = physical_plan_to_dict(physical)
    summary["physical_status"] = "planned"
    return summary
