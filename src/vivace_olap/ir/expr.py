"""Small expression model for current Q-family predicates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias


Scalar: TypeAlias = str | int | float | bool


@dataclass(frozen=True)
class ColumnPredicate:
    column: str
    op: Literal["lt", "gt", "le", "ge", "eq"]
    value: Scalar

    @property
    def required_columns(self) -> frozenset[str]:
        return frozenset({self.column})

    @property
    def observer_id(self) -> str:
        return f"{self.column}:{self.op}:{self.value!r}"


@dataclass(frozen=True)
class BooleanExpr:
    op: Literal["and", "or", "not"]
    operands: tuple["PredicateExpr", ...]

    def __post_init__(self) -> None:
        if self.op == "not" and len(self.operands) != 1:
            raise ValueError("not expression must have exactly one operand")
        if self.op in {"and", "or"} and len(self.operands) < 2:
            raise ValueError(f"{self.op} expression must have at least two operands")

    @property
    def required_columns(self) -> frozenset[str]:
        columns: set[str] = set()
        for operand in self.operands:
            columns.update(required_columns(operand))
        return frozenset(columns)

    @property
    def observer_id(self) -> str:
        joined = ",".join(observer_id(operand) for operand in self.operands)
        return f"{self.op}({joined})"


PredicateExpr: TypeAlias = ColumnPredicate | BooleanExpr


def required_columns(expr: PredicateExpr | None) -> frozenset[str]:
    if expr is None:
        return frozenset()
    return expr.required_columns


def observer_id(expr: PredicateExpr) -> str:
    return expr.observer_id


def observer_ids(expr: PredicateExpr | None) -> frozenset[str]:
    if expr is None:
        return frozenset()
    if isinstance(expr, ColumnPredicate):
        return frozenset({expr.observer_id})
    ids: set[str] = {expr.observer_id}
    for operand in expr.operands:
        ids.update(observer_ids(operand))
    return frozenset(ids)
