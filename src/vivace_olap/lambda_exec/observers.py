"""Observer requirements for AP-seeded replay carriers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from vivace_olap.ir import ColumnPredicate, combine_logical_plans, contracts_for_plan, predicate_to_polars
from vivace_olap.lambda_exec.engine import (
    _boolean_request_options,
    _q1_request_options,
    _q2_request_options,
)
from vivace_olap.lambda_exec.logical_plan import logical_plan_for_request_query
from vivace_olap.lambda_exec.protocol import OlapQueryRequest


@dataclass(frozen=True)
class TransitionObserverSpec:
    observer_exprs: tuple[pl.Expr, ...]
    observer_columns: tuple[str, ...]
    carry_columns: frozenset[str]
    q2_options: dict[str, Any] | None = None


def predicate_mask(column: str, threshold: float, op: str) -> pl.Expr:
    return predicate_to_polars(ColumnPredicate(column=column, op=op, value=threshold))  # type: ignore[arg-type]


def q4_request_options(request: OlapQueryRequest, query_spec: Any) -> tuple[str, str, float, str]:
    request_options = request.query_options or {}
    q4_options = request_options.get("q4") if isinstance(request_options.get("q4"), dict) else {}
    return (
        str(q4_options.get("group_column", query_spec.group_column)),
        str(q4_options.get("value_column", query_spec.aggregation_value_column)),
        float(q4_options.get("value_threshold", query_spec.aggregation_value_threshold)),
        str(q4_options.get("value_op", query_spec.aggregation_value_op)),
    )


def q4_can_reuse_q1(request: OlapQueryRequest, query_spec: Any, pk_columns: list[str]) -> bool:
    if "q1" not in request.queries or "q4" not in request.queries:
        return False
    group_column, value_column, value_threshold, value_op = q4_request_options(request, query_spec)
    if group_column not in pk_columns:
        return False
    q1_column, q1_threshold, q1_op = _q1_request_options(request, query_spec)
    return value_column == q1_column and value_threshold == float(q1_threshold) and value_op == q1_op


def transition_required_value_columns(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    query_spec: Any,
    pk_columns: list[str],
) -> tuple[str, ...]:
    """Return raw event payload columns required by transition replay sinks.

    This deliberately excludes synthetic observer columns such as `_tr_q1`.
    Those live in `TransitionObserverSpec`; this helper is for selecting raw
    columns when materializing transition intervals.
    """
    value_columns: list[str] = []

    def remember(column: str) -> None:
        if column not in pk_columns and column not in value_columns:
            value_columns.append(column)

    if "q1" in request.queries or ("q4" in request.queries and q4_can_reuse_q1(request, query_spec, pk_columns)):
        q1_column, _, _ = _q1_request_options(request, query_spec)
        remember(q1_column)

    for query_name in ("q3_i", "q3_u", "q3_d"):
        if query_name not in request.queries:
            continue
        left, right = _boolean_request_options(request, query_spec, query_name)
        remember(left[0])
        remember(right[0])

    if "q2" in request.queries:
        q2_options = _q2_request_options(request, dataset_spec, query_spec)
        remember(q2_options["value_column"])
        for group_column in q2_options["group_columns"]:
            remember(group_column)
        if q2_options["where"] is not None:
            remember(q2_options["where"][0])

    q4_reuses_q1 = q4_can_reuse_q1(request, query_spec, pk_columns)
    if "q4" in request.queries and not q4_reuses_q1:
        group_column, value_column, _, _ = q4_request_options(request, query_spec)
        remember(group_column)
        remember(value_column)

    return tuple(value_columns)


def transition_observer_spec(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    query_spec: Any,
    pk_columns: list[str],
) -> TransitionObserverSpec:
    observer_exprs: list[pl.Expr] = []
    observer_columns: list[str] = ["_tr_valid"]
    carry_columns: set[str] = set(pk_columns + [dataset_spec.time_column])

    if "q1" in request.queries or ("q4" in request.queries and q4_can_reuse_q1(request, query_spec, pk_columns)):
        q1_options = _q1_request_options(request, query_spec)
        q1_expr = predicate_mask(q1_options[0], q1_options[1], q1_options[2])
        observer_exprs.append(pl.when(pl.col("_tr_valid")).then(q1_expr).otherwise(None).alias("_tr_q1"))
        observer_columns.append("_tr_q1")
        carry_columns.add("_tr_q1")

    for query_name in ("q3_i", "q3_u", "q3_d"):
        if query_name not in request.queries:
            continue
        left, right = _boolean_request_options(request, query_spec, query_name)
        left_name = f"_tr_{query_name}_left"
        right_name = f"_tr_{query_name}_right"
        observer_exprs.extend(
            [
                pl.when(pl.col("_tr_valid"))
                .then(predicate_mask(left[0], left[1], left[2]))
                .otherwise(None)
                .alias(left_name),
                pl.when(pl.col("_tr_valid"))
                .then(predicate_mask(right[0], right[1], right[2]))
                .otherwise(None)
                .alias(right_name),
            ]
        )
        observer_columns.extend([left_name, right_name])
        carry_columns.update({left_name, right_name})

    q2_options: dict[str, Any] | None = None
    if "q2" in request.queries:
        q2_options = _q2_request_options(request, dataset_spec, query_spec)
        value_column = q2_options["value_column"]
        observer_exprs.append(
            pl.when(pl.col("_tr_valid")).then(pl.col(value_column)).otherwise(None).alias(value_column)
        )
        observer_columns.append(value_column)
        carry_columns.add(value_column)
        for group_column in q2_options["group_columns"]:
            if group_column not in pk_columns:
                observer_exprs.append(
                    pl.when(pl.col("_tr_valid")).then(pl.col(group_column)).otherwise(None).alias(group_column)
                )
                observer_columns.append(group_column)
            carry_columns.add(group_column)
        if q2_options["where"] is not None:
            where = q2_options["where"]
            observer_exprs.append(
                pl.when(pl.col("_tr_valid"))
                .then(predicate_mask(where[0], where[1], where[2]))
                .otherwise(None)
                .alias("_tr_q2_where")
            )
            observer_columns.append("_tr_q2_where")
            carry_columns.add("_tr_q2_where")

    if "q4" in request.queries:
        group_column, value_column, value_threshold, value_op = q4_request_options(request, query_spec)
        if not q4_can_reuse_q1(request, query_spec, pk_columns):
            observer_exprs.append(
                pl.when(pl.col("_tr_valid"))
                .then(predicate_mask(value_column, value_threshold, value_op))
                .otherwise(None)
                .alias("_tr_q4")
            )
            observer_columns.append("_tr_q4")
            carry_columns.add("_tr_q4")
        if group_column not in pk_columns:
            observer_exprs.append(
                pl.when(pl.col("_tr_valid")).then(pl.col(group_column)).otherwise(None).alias(group_column)
            )
            observer_columns.append(group_column)
            carry_columns.add(group_column)

    return TransitionObserverSpec(
        observer_exprs=tuple(observer_exprs),
        observer_columns=tuple(dict.fromkeys(observer_columns)),
        carry_columns=frozenset(carry_columns),
        q2_options=q2_options,
    )


def observer_bridge_summary_for_request(
    request: OlapQueryRequest,
    *,
    dataset_spec: Any,
    query_spec: Any,
    pk_columns: list[str],
) -> dict[str, Any]:
    """Summarize Lambda observer construction against typed IR contracts.

    This is a bridge, not yet a source-of-truth replacement. It makes the
    relationship explicit so artifacts and tests can catch drift between the
    typed logical contracts and the Lambda observer columns used by replay.
    """
    observer_spec = transition_observer_spec(
        request,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        pk_columns=pk_columns,
    )
    raw_required_value_columns = transition_required_value_columns(
        request,
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        pk_columns=pk_columns,
    )
    logical_plans = []
    excluded_queries: dict[str, str] = {}
    for query_name in request.queries:
        if query_name.startswith("aq_"):
            excluded_queries[query_name] = "aligned query observer bridge is not modeled in same-base IR"
            continue
        logical_plans.append(logical_plan_for_request_query(query_name, request, dataset_spec, query_spec))

    ir_required_columns: set[str] = set()
    ir_required_observers: set[str] = set()
    if logical_plans:
        combined = combine_logical_plans(
            "request:" + ",".join(plan.plan_id for plan in logical_plans),
            logical_plans,
        )
        for contract in contracts_for_plan(combined):
            ir_required_columns.update(contract.required_columns)
            ir_required_observers.update(contract.required_observers)

    lambda_available_columns = set(pk_columns)
    lambda_available_columns.add(dataset_spec.time_column)
    lambda_available_columns.update(raw_required_value_columns)
    lambda_available_columns.update(observer_spec.carry_columns)
    return {
        "observer_columns": list(observer_spec.observer_columns),
        "carry_columns": sorted(observer_spec.carry_columns),
        "raw_required_value_columns": list(raw_required_value_columns),
        "q4_reuses_q1_observer": q4_can_reuse_q1(request, query_spec, pk_columns),
        "ir_required_columns": sorted(ir_required_columns),
        "ir_required_observers": sorted(ir_required_observers),
        "missing_ir_required_columns": sorted(ir_required_columns - lambda_available_columns),
        "excluded_queries": excluded_queries,
    }
