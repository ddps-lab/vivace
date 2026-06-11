"""Serializable summaries for logical temporal OLAP plans."""

from __future__ import annotations

from typing import Any

from vivace_olap.ir.contracts import OperatorContract, contracts_for_plan
from vivace_olap.ir.expr import BooleanExpr, ColumnPredicate, PredicateExpr
from vivace_olap.ir.nodes import LogicalNode, LogicalPlan
from vivace_olap.ir.types import LogicalType


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def predicate_to_dict(predicate: PredicateExpr | None) -> dict[str, Any] | None:
    if predicate is None:
        return None
    if isinstance(predicate, ColumnPredicate):
        return {
            "type": "column_predicate",
            "column": predicate.column,
            "op": predicate.op,
            "value": predicate.value,
            "observer_id": predicate.observer_id,
        }
    if isinstance(predicate, BooleanExpr):
        return {
            "type": "boolean_expr",
            "op": predicate.op,
            "operands": [predicate_to_dict(operand) for operand in predicate.operands],
            "observer_id": predicate.observer_id,
        }
    raise TypeError(f"Unsupported predicate type: {type(predicate).__name__}")


def predicate_from_dict(payload: dict[str, Any] | None) -> PredicateExpr | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("predicate must be an object or null")
    predicate_type = payload.get("type")
    if predicate_type == "column_predicate":
        column = payload.get("column")
        op = payload.get("op")
        if not isinstance(column, str) or not column:
            raise ValueError("column_predicate requires non-empty column")
        if op not in {"lt", "gt", "le", "ge", "eq"}:
            raise ValueError(f"Unsupported column predicate op: {op!r}")
        if "value" not in payload:
            raise ValueError("column_predicate requires value")
        return ColumnPredicate(column=column, op=op, value=payload["value"])
    if predicate_type == "boolean_expr":
        op = payload.get("op")
        if op not in {"and", "or", "not"}:
            raise ValueError(f"Unsupported boolean expression op: {op!r}")
        operands = payload.get("operands")
        if not isinstance(operands, list):
            raise ValueError("boolean_expr requires operands list")
        return BooleanExpr(op=op, operands=tuple(_require_predicate(predicate_from_dict(item)) for item in operands))
    raise ValueError(f"Unsupported predicate type: {predicate_type!r}")


def node_to_dict(node: LogicalNode) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "node_id": node.node_id,
        "operator": node.operator,
        "output_type": _enum_value(node.output_type),
        "inputs": list(node.inputs),
        "group_columns": list(node.group_columns),
        "columns": list(node.columns),
    }
    if node.predicate is not None:
        payload["predicate"] = predicate_to_dict(node.predicate)
    if node.value_column is not None:
        payload["value_column"] = node.value_column
    if node.threshold is not None:
        payload["threshold"] = node.threshold
    return payload


def node_from_dict(payload: dict[str, Any]) -> LogicalNode:
    if not isinstance(payload, dict):
        raise ValueError("logical node must be an object")
    node_id = payload.get("node_id")
    operator = payload.get("operator")
    output_type = payload.get("output_type")
    if not isinstance(node_id, str) or not node_id:
        raise ValueError("logical node requires non-empty node_id")
    if not isinstance(operator, str) or not operator:
        raise ValueError(f"logical node '{node_id}' requires non-empty operator")
    try:
        logical_type = LogicalType(str(output_type))
    except ValueError as exc:
        raise ValueError(f"logical node '{node_id}' has unsupported output_type: {output_type!r}") from exc

    inputs = payload.get("inputs", [])
    if not isinstance(inputs, list):
        raise ValueError(f"logical node '{node_id}' inputs must be a list")
    group_columns = payload.get("group_columns", [])
    if not isinstance(group_columns, list):
        raise ValueError(f"logical node '{node_id}' group_columns must be a list")
    columns = payload.get("columns", [])
    if not isinstance(columns, list):
        raise ValueError(f"logical node '{node_id}' columns must be a list")

    return LogicalNode(
        node_id=node_id,
        operator=operator,
        output_type=logical_type,
        inputs=tuple(str(input_id) for input_id in inputs),
        predicate=predicate_from_dict(payload.get("predicate")),
        value_column=str(payload["value_column"]) if payload.get("value_column") is not None else None,
        group_columns=tuple(str(column) for column in group_columns),
        columns=tuple(str(column) for column in columns),
        threshold=payload.get("threshold"),
    )


def contract_to_dict(contract: OperatorContract) -> dict[str, Any]:
    return {
        "node_id": contract.node_id,
        "operator": contract.operator,
        "output_type": _enum_value(contract.output_type),
        "required_columns": sorted(contract.required_columns),
        "required_observers": sorted(contract.required_observers),
        "preserves_same_base": contract.preserves_same_base,
        "merge_law": _enum_value(contract.merge_law),
        "coalesce_law": _enum_value(contract.coalesce_law),
        "materialization_policy": _enum_value(contract.materialization_policy),
        "valid_carriers": [_enum_value(carrier) for carrier in contract.valid_carriers],
        "exactness_preconditions": list(contract.exactness_preconditions),
        "carrier_preconditions": list(contract.carrier_preconditions),
        "input_invariants": [_enum_value(invariant) for invariant in contract.input_invariants],
        "output_invariants": [_enum_value(invariant) for invariant in contract.output_invariants],
    }


def logical_plan_to_dict(plan: LogicalPlan) -> dict[str, Any]:
    return {
        "plan_id": plan.plan_id,
        "nodes": [node_to_dict(node) for node in plan.nodes],
        "outputs": list(plan.outputs),
        "contracts": [contract_to_dict(contract) for contract in contracts_for_plan(plan)],
    }


def logical_plan_from_dict(payload: dict[str, Any]) -> LogicalPlan:
    """Parse and validate the serializable logical plan payload.

    This is intentionally independent of the Lambda wire protocol. It only
    establishes a reproducible payload contract for later custom-plan execution.
    """
    if not isinstance(payload, dict):
        raise ValueError("logical plan must be an object")
    plan_id = payload.get("plan_id")
    if not isinstance(plan_id, str) or not plan_id:
        raise ValueError("logical plan requires non-empty plan_id")
    raw_nodes = payload.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("logical plan requires non-empty nodes list")
    nodes = tuple(node_from_dict(node_payload) for node_payload in raw_nodes)
    _validate_unique_node_ids(nodes)
    _validate_topological_inputs(nodes)

    outputs = payload.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise ValueError("logical plan requires non-empty outputs list")
    output_ids = tuple(str(output) for output in outputs)
    known_ids = {node.node_id for node in nodes}
    missing_outputs = [output for output in output_ids if output not in known_ids]
    if missing_outputs:
        raise ValueError(f"logical plan outputs reference unknown nodes: {missing_outputs}")

    plan = LogicalPlan(plan_id=plan_id, nodes=nodes, outputs=output_ids)
    # Reuse contract construction as the supported-operator validation gate.
    contracts_for_plan(plan)
    return plan


def _require_predicate(predicate: PredicateExpr | None) -> PredicateExpr:
    if predicate is None:
        raise ValueError("boolean_expr operands cannot be null")
    return predicate


def _validate_unique_node_ids(nodes: tuple[LogicalNode, ...]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for node in nodes:
        if node.node_id in seen:
            duplicates.append(node.node_id)
        seen.add(node.node_id)
    if duplicates:
        raise ValueError(f"logical plan contains duplicate node ids: {duplicates}")


def _validate_topological_inputs(nodes: tuple[LogicalNode, ...]) -> None:
    seen: set[str] = set()
    for node in nodes:
        missing = [input_id for input_id in node.inputs if input_id not in seen]
        if missing:
            raise ValueError(
                f"logical node '{node.node_id}' references unknown or non-topological inputs: {missing}"
            )
        seen.add(node.node_id)
