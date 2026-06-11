"""Shared merge policy helpers for sync coordinator and async DAG reducers."""

from __future__ import annotations

from typing import Any, Callable


def merge_batch_target_bytes(query_name: str, memory_mb: int) -> int:
    base = 48 * 1024 * 1024 if memory_mb <= 5120 else 96 * 1024 * 1024
    if query_name in {"q3_u", "q1", "q3_i", "q5", "aq_topk", "aq_winner"}:
        return base
    return base * 2


def direct_merge_target_bytes(memory_mb: int) -> int:
    base = 48 * 1024 * 1024 if memory_mb <= 5120 else 96 * 1024 * 1024
    return base * 2


def model_selected_merge_policy_from_plan(runtime_plan: Any) -> str | None:
    decision = runtime_plan.planner_decision if isinstance(runtime_plan.planner_decision, dict) else {}
    if decision.get("planner_selection_mode") not in {"model", "model_guarded"} or decision.get("model_selection_applied") is not True:
        return None
    candidate_id = decision.get("model_selected_candidate_id")
    if not candidate_id:
        return None
    candidates = decision.get("candidates")
    if not isinstance(candidates, list):
        return None
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("candidate_id") == candidate_id:
            policy = candidate.get("merge_policy")
            return str(policy) if policy is not None else None
    return None


def direct_merge_policy_for_ref_bytes(
    *,
    query_options: dict[str, Any],
    model_policy: str | None,
    query_name: str,
    ref_bytes: list[int],
    memory_mb: int,
) -> dict[str, Any]:
    total_bytes = sum(ref_bytes)
    target_bytes = int(query_options.get("direct_merge_target_bytes") or direct_merge_target_bytes(memory_mb))
    max_inputs = int(query_options.get("direct_merge_max_inputs") or 64)
    explicit_fan_in = query_options.get("tree_merge_fan_in") is not None
    model_forces_tree = model_policy in {"tree_fan_in_4", "tree_fan_in_8"}
    enabled = bool(query_options.get("direct_merge_enabled", not model_forces_tree))
    feasible = enabled and not explicit_fan_in and len(ref_bytes) <= max_inputs and total_bytes <= target_bytes
    if feasible:
        policy = "direct_single_merge"
        reason = "actual_carrier_bytes_within_direct_merge_budget"
    elif explicit_fan_in:
        policy = "tree_fan_in"
        reason = "explicit_tree_merge_fan_in"
    elif not enabled:
        policy = "tree_fan_in"
        reason = "model_selected_tree_merge" if model_forces_tree else "direct_merge_disabled"
    elif len(ref_bytes) > max_inputs:
        policy = "tree_fan_in"
        reason = "input_count_exceeds_direct_merge_max_inputs"
    else:
        policy = "tree_fan_in"
        reason = "actual_carrier_bytes_exceed_direct_merge_budget"
    return {
        "merge_policy": policy,
        "reason": reason,
        "query_name": query_name,
        "input_count": len(ref_bytes),
        "actual_carrier_bytes": total_bytes,
        "direct_merge_target_bytes": target_bytes,
        "direct_merge_max_inputs": max_inputs,
        "memory_mb": memory_mb,
    }


def direct_merge_enabled_for_ref_bytes(
    *,
    query_options: dict[str, Any],
    model_policy: str | None,
    ref_bytes: list[int],
    memory_mb: int,
) -> bool:
    policy = direct_merge_policy_for_ref_bytes(
        query_options=query_options,
        model_policy=model_policy,
        query_name="",
        ref_bytes=ref_bytes,
        memory_mb=memory_mb,
    )
    return policy["merge_policy"] == "direct_single_merge"


def merge_batches_for_refs(
    refs: list[Any],
    *,
    query_name: str,
    fan_in: int,
    memory_mb: int,
    ref_bytes: Callable[[Any], int],
) -> list[list[Any]]:
    target_bytes = merge_batch_target_bytes(query_name, memory_mb)
    batches: list[list[Any]] = []
    current: list[Any] = []
    current_bytes = 0
    for ref in refs:
        size = ref_bytes(ref)
        would_exceed_bytes = bool(current) and current_bytes + size > target_bytes
        would_exceed_count = len(current) >= fan_in
        if would_exceed_bytes or would_exceed_count:
            batches.append(current)
            current = []
            current_bytes = 0
        current.append(ref)
        current_bytes += size
    if current:
        batches.append(current)
    if len(refs) > 1 and len(batches) >= len(refs):
        batches = [refs[idx : idx + 2] for idx in range(0, len(refs), 2)]
    return batches
