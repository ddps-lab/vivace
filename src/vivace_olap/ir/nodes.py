"""Logical plan node definitions for the temporal OLAP IR skeleton."""

from __future__ import annotations

from dataclasses import dataclass

from vivace_olap.ir.expr import PredicateExpr
from vivace_olap.ir.types import LogicalType


@dataclass(frozen=True)
class LogicalNode:
    node_id: str
    operator: str
    output_type: LogicalType
    inputs: tuple[str, ...] = ()
    predicate: PredicateExpr | None = None
    value_column: str | None = None
    group_columns: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    threshold: float | int | None = None


@dataclass(frozen=True)
class LogicalPlan:
    plan_id: str
    nodes: tuple[LogicalNode, ...]
    outputs: tuple[str, ...]

    def node(self, node_id: str) -> LogicalNode:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(node_id)

    @property
    def output_nodes(self) -> tuple[LogicalNode, ...]:
        return tuple(self.node(node_id) for node_id in self.outputs)
