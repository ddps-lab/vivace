"""Polars compiler for the current typed predicate IR."""

from __future__ import annotations

import polars as pl

from vivace_olap.ir.expr import BooleanExpr, ColumnPredicate, PredicateExpr


def predicate_to_polars(predicate: PredicateExpr) -> pl.Expr:
    """Compile a typed predicate expression to a Polars expression."""
    if isinstance(predicate, ColumnPredicate):
        return column_predicate_to_polars(predicate)
    if isinstance(predicate, BooleanExpr):
        if predicate.op == "not":
            return ~predicate_to_polars(predicate.operands[0])
        if predicate.op == "and":
            expr = predicate_to_polars(predicate.operands[0])
            for operand in predicate.operands[1:]:
                expr = expr & predicate_to_polars(operand)
            return expr
        if predicate.op == "or":
            expr = predicate_to_polars(predicate.operands[0])
            for operand in predicate.operands[1:]:
                expr = expr | predicate_to_polars(operand)
            return expr
    raise ValueError(f"Unsupported predicate expression: {predicate!r}")


def column_predicate_to_polars(predicate: ColumnPredicate) -> pl.Expr:
    if predicate.op == "lt":
        return pl.col(predicate.column) < predicate.value
    if predicate.op == "gt":
        return pl.col(predicate.column) > predicate.value
    if predicate.op == "le":
        return pl.col(predicate.column) <= predicate.value
    if predicate.op == "ge":
        return pl.col(predicate.column) >= predicate.value
    if predicate.op == "eq":
        return pl.col(predicate.column) == predicate.value
    raise ValueError(f"Unknown predicate op: {predicate.op}")
