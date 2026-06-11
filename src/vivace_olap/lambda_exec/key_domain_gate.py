"""Key-domain finalizer helpers.

Q5 is the named benchmark instance of this pattern: a same-base interval-window
carrier is finalized by a key-domain carrier derived from another predicate.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from vivace_olap.core.comparison import coalesce_interval_results
from vivace_olap.core.config import QuerySpec
from vivace_olap.core.queries import q1_predicate_windows, q3_d_difference_windows
from vivace_olap.lambda_exec.protocol import ExecutionRequest

Q5_GATE_QUERY_NAME = "_q5_gate"
KEY_DOMAIN_GATE_OPTION = "key_domain_gate"
KEY_DOMAIN_GATE_SUFFIX = "_key_gate"
KEY_DOMAIN_GATE_QUERIES = frozenset({"q1", "q3_i", "q3_u", "q3_d", "q5"})

PredicateOptions = tuple[str, Any, str]


def key_domain_gate_output_name(query_name: str) -> str:
    if query_name == "q5":
        return Q5_GATE_QUERY_NAME
    return f"_{query_name}{KEY_DOMAIN_GATE_SUFFIX}"


def is_key_domain_gate_output_name(output_name: str) -> bool:
    return output_name == Q5_GATE_QUERY_NAME or (
        output_name.startswith("_") and output_name.endswith(KEY_DOMAIN_GATE_SUFFIX)
    )


def key_domain_gate_source_query(output_name: str) -> str | None:
    if output_name == Q5_GATE_QUERY_NAME:
        return "q5"
    if not is_key_domain_gate_output_name(output_name):
        return None
    return output_name[1 : -len(KEY_DOMAIN_GATE_SUFFIX)]


def key_domain_gate_requested(request: ExecutionRequest | None, query_name: str) -> bool:
    if query_name not in KEY_DOMAIN_GATE_QUERIES:
        return False
    if query_name == "q5":
        return True
    if request is None:
        return False
    options = request.query_options or {}
    query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
    return isinstance(query_options.get(KEY_DOMAIN_GATE_OPTION), dict)


def q5_request_options(
    request: ExecutionRequest,
    query_spec: QuerySpec,
) -> tuple[PredicateOptions, PredicateOptions, PredicateOptions]:
    """Return Q5 left/right/gate predicates.

    The default maps MobilityDB-TPCDS Q5 to brand minus price, gated by keys that
    have a price record in the query window. This is the reverse direction of the
    generic Q3-D defaults, where selection is the left predicate.
    """
    options = request.query_options or {}
    query_options = options.get("q5") if isinstance(options.get("q5"), dict) else {}
    left_payload = query_options.get("left") if isinstance(query_options.get("left"), dict) else {}
    right_payload = query_options.get("right") if isinstance(query_options.get("right"), dict) else {}
    gate_payload = query_options.get(KEY_DOMAIN_GATE_OPTION)
    if not isinstance(gate_payload, dict):
        gate_payload = query_options.get("gate") if isinstance(query_options.get("gate"), dict) else right_payload

    left = (
        str(left_payload.get("column", query_spec.secondary_condition_column)),
        left_payload.get("threshold", query_spec.secondary_condition_threshold),
        str(left_payload.get("op", query_spec.secondary_condition_op)),
    )
    right = (
        str(right_payload.get("column", query_spec.selection_column)),
        right_payload.get("threshold", query_spec.selection_threshold),
        str(right_payload.get("op", query_spec.selection_op)),
    )
    gate = (
        str(gate_payload.get("column", right[0])),
        gate_payload.get("threshold", right[1]),
        str(gate_payload.get("op", right[2])),
    )
    return left, right, gate


def key_domain_gate_options(
    request: ExecutionRequest,
    query_spec: QuerySpec,
    query_name: str,
) -> PredicateOptions | None:
    if query_name not in KEY_DOMAIN_GATE_QUERIES:
        return None
    if query_name == "q5":
        _, _, gate = q5_request_options(request, query_spec)
        return gate

    options = request.query_options or {}
    query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
    gate_payload = query_options.get(KEY_DOMAIN_GATE_OPTION)
    if not isinstance(gate_payload, dict):
        return None
    return (
        str(gate_payload.get("column", query_spec.selection_column)),
        gate_payload.get("threshold", query_spec.selection_threshold),
        str(gate_payload.get("op", query_spec.selection_op)),
    )


def key_domain_gate_required_columns(
    request: ExecutionRequest,
    query_spec: QuerySpec,
    query_name: str,
) -> list[str]:
    gate = key_domain_gate_options(request, query_spec, query_name)
    return [gate[0]] if gate is not None else []


def q5_required_columns(request: ExecutionRequest, query_spec: QuerySpec) -> list[str]:
    left, right, gate = q5_request_options(request, query_spec)
    return sorted({left[0], right[0], gate[0]})


def key_domain_gate_carrier(
    intervals: pl.DataFrame,
    *,
    pk_columns: list[str],
    gate: PredicateOptions,
) -> pl.DataFrame:
    columns = pk_columns + ["From", "To"]
    return q1_predicate_windows(
        intervals,
        gate[0],
        gate[1],
        gate[2],
    ).select(columns)


def q5_worker_carriers(
    intervals: pl.DataFrame,
    *,
    pk_columns: list[str],
    request: ExecutionRequest,
    query_spec: QuerySpec,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build atom-local Q5 difference and gate window carriers."""
    left, right, gate = q5_request_options(request, query_spec)
    columns = pk_columns + ["From", "To"]
    difference = q3_d_difference_windows(
        intervals,
        pk_columns,
        left[0],
        left[1],
        left[2],
        right[0],
        right[1],
        right[2],
    ).select(columns)
    gate_frame = key_domain_gate_carrier(intervals, pk_columns=pk_columns, gate=gate)
    return difference, gate_frame


def finalize_key_domain_gate(
    window: pl.DataFrame,
    gate: pl.DataFrame,
    *,
    pk_columns: list[str],
) -> pl.DataFrame:
    """Apply a global key-domain restriction to complete window carriers."""
    columns = pk_columns + ["From", "To"]
    window = window.select(columns)
    gate = gate.select(columns)
    if window.height == 0 or gate.height == 0:
        return window.head(0)
    gate_keys = gate.select(pk_columns).unique()
    restricted = window.join(gate_keys, on=pk_columns, how="semi")
    return coalesce_interval_results(restricted, pk_columns).select(columns)


def finalize_q5_from_carriers(
    difference: pl.DataFrame,
    gate: pl.DataFrame,
    *,
    pk_columns: list[str],
) -> pl.DataFrame:
    """Compatibility wrapper for the benchmark Q5 named query."""
    return finalize_key_domain_gate(difference, gate, pk_columns=pk_columns)
