"""Typed temporal OLAP IR skeleton.

This package is intentionally descriptive in its first iteration. It lets
named Q-family workloads expand into logical nodes and contracts without
changing the existing execution paths.
"""

from vivace_olap.ir.contracts import OperatorContract, contract_for_node, contracts_for_plan
from vivace_olap.ir.expr import BooleanExpr, ColumnPredicate, PredicateExpr
from vivace_olap.ir.macros import (
    combine_logical_plans,
    macro_plan_for_queries,
    macro_plan_for_query,
    q1_plan,
    q2_plan,
    q3_plan,
    q4_plan,
)
from vivace_olap.ir.nodes import LogicalNode, LogicalPlan
from vivace_olap.ir.polars_expr import column_predicate_to_polars, predicate_to_polars
from vivace_olap.ir.summary import (
    contract_to_dict,
    logical_plan_from_dict,
    logical_plan_to_dict,
    node_to_dict,
    node_from_dict,
    predicate_from_dict,
    predicate_to_dict,
)
from vivace_olap.ir.types import (
    CarrierInvariant,
    CoalesceLaw,
    LogicalType,
    MaterializationPolicy,
    MergeLaw,
    PhysicalCarrier,
)

__all__ = [
    "BooleanExpr",
    "CarrierInvariant",
    "CoalesceLaw",
    "ColumnPredicate",
    "LogicalNode",
    "LogicalPlan",
    "LogicalType",
    "MaterializationPolicy",
    "MergeLaw",
    "OperatorContract",
    "PhysicalCarrier",
    "PredicateExpr",
    "combine_logical_plans",
    "column_predicate_to_polars",
    "contract_for_node",
    "contract_to_dict",
    "contracts_for_plan",
    "logical_plan_to_dict",
    "logical_plan_from_dict",
    "macro_plan_for_queries",
    "macro_plan_for_query",
    "node_to_dict",
    "node_from_dict",
    "predicate_from_dict",
    "predicate_to_dict",
    "predicate_to_polars",
    "q1_plan",
    "q2_plan",
    "q3_plan",
    "q4_plan",
]
