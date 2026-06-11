"""Small cost model for the root serverless OLAP planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any


LAMBDA_ARM_GB_SECOND_USD = 0.0000133334
LAMBDA_REQUEST_USD = 0.20 / 1_000_000
DEFAULT_DIRECT_PAYLOAD_LIMIT_BYTES = 6 * 1024 * 1024
DEFAULT_S3_EXCHANGE_TARGET_BYTES = 128 * 1024 * 1024
DEFAULT_S3_EXCHANGE_LIMIT_BYTES = 512 * 1024 * 1024
DEFAULT_FINAL_MATERIALIZATION_LIMIT_BYTES = 96 * 1024 * 1024
DEFAULT_TASK_TIMEOUT_S = 840.0
DEFAULT_TIMEOUT_RISK_FRACTION = 0.85
DEFAULT_MERGE_MEMORY_PAYLOAD_FRACTION = 0.75


@dataclass(frozen=True)
class CostModelConfig:
    fixed_worker_overhead_s: float = 0.75
    scan_seconds_per_byte: float = 16e-9
    basis_seconds_per_row: float = 0.20e-6
    carrier_seconds_per_row: float = 0.10e-6
    worker_memory_speedup_reference_mb: int = 3072
    worker_memory_speedup_exponent: float = 1.0
    fixed_merge_overhead_s: float = 0.35
    merge_seconds_per_byte: float = 20e-9
    coordinator_overhead_s: float = 0.50
    serialized_atom_penalty_s: float = 0.75
    risk_penalty_weight: float = 2.0
    latency_weight: float = 1.0
    cost_weight: float = 1000.0
    source: str = "m7_initial_model_from_m6_remote_scale"
    status: str = "m7_initial_cost_model"


@dataclass(frozen=True)
class FeasibilityResult:
    feasible: bool
    reject_reasons: tuple[str, ...] = ()
    risk_reasons: tuple[str, ...] = ()
    gate_values: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "reject_reasons": list(self.reject_reasons),
            "risk_reasons": list(self.risk_reasons),
            "gate_values": self.gate_values,
        }


@dataclass(frozen=True)
class CostPrediction:
    predicted_latency_s: float
    predicted_cost_usd: float
    predicted_worker_time_s: float
    predicted_merge_time_s: float
    predicted_merge_critical_path_levels: int
    predicted_merge_invocation_count: int
    predicted_merge_fan_in: int | None
    predicted_peak_memory_mb: float
    predicted_carrier_bytes: int
    predicted_worker_gb_s: float
    predicted_merge_gb_s: float
    request_count: int
    risk_penalty: float
    score: float
    model_source: str
    prediction_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_latency_s": self.predicted_latency_s,
            "predicted_cost_usd": self.predicted_cost_usd,
            "predicted_worker_time_s": self.predicted_worker_time_s,
            "predicted_merge_time_s": self.predicted_merge_time_s,
            "predicted_merge_critical_path_levels": self.predicted_merge_critical_path_levels,
            "predicted_merge_invocation_count": self.predicted_merge_invocation_count,
            "predicted_merge_fan_in": self.predicted_merge_fan_in,
            "predicted_peak_memory_mb": self.predicted_peak_memory_mb,
            "predicted_carrier_bytes": self.predicted_carrier_bytes,
            "predicted_worker_gb_s": self.predicted_worker_gb_s,
            "predicted_merge_gb_s": self.predicted_merge_gb_s,
            "request_count": self.request_count,
            "risk_penalty": self.risk_penalty,
            "score": self.score,
            "model_source": self.model_source,
            "prediction_status": self.prediction_status,
        }


def direct_merge_target_bytes(merge_memory_mb: int | None) -> int:
    if merge_memory_mb is None:
        return 0
    base = 48 * 1024 * 1024 if merge_memory_mb <= 5120 else 96 * 1024 * 1024
    return base * 2


def merge_plan_diagnostics(*, worker_count: int, merge_policy: str) -> dict[str, int | None]:
    """Return latency and cost dimensions for a merge shape.

    ``critical_path_levels`` is the number of sequential merge stages on the
    latency path. ``invocation_count`` is the total number of merge Lambda
    invocations billed across all levels.
    """
    if worker_count <= 1 or merge_policy == "none":
        return {
            "fan_in": None,
            "critical_path_levels": 0,
            "invocation_count": 0,
        }
    if merge_policy == "direct":
        return {
            "fan_in": worker_count,
            "critical_path_levels": 1,
            "invocation_count": 1,
        }

    fan_in = 4 if merge_policy == "tree_fan_in_4" else 8
    remaining = max(1, int(worker_count))
    critical_path_levels = 0
    invocation_count = 0
    while remaining > 1:
        level_invocations = ceil(remaining / fan_in)
        invocation_count += level_invocations
        critical_path_levels += 1
        remaining = level_invocations
    return {
        "fan_in": fan_in,
        "critical_path_levels": critical_path_levels,
        "invocation_count": invocation_count,
    }


def evaluate_feasibility(
    *,
    predicted_peak_memory_mb: float,
    worker_memory_mb: int,
    predicted_carrier_bytes: int,
    merge_policy: str,
    merge_memory_mb: int | None,
    transport_policy: str,
    rescue_allowed: bool,
    carrier_law_legal: bool = True,
    predicted_s3_exchange_bytes: int | None = None,
    predicted_merge_payload_bytes: int | None = None,
    predicted_final_materialization_bytes: int | None = None,
    predicted_task_time_s: float | None = None,
    timeout_s: float = DEFAULT_TASK_TIMEOUT_S,
) -> FeasibilityResult:
    reasons: list[str] = []
    risks: list[str] = []
    s3_exchange_bytes = predicted_carrier_bytes if predicted_s3_exchange_bytes is None else int(predicted_s3_exchange_bytes)
    merge_payload_bytes = predicted_carrier_bytes if predicted_merge_payload_bytes is None else int(predicted_merge_payload_bytes)
    final_materialization_bytes = (
        predicted_carrier_bytes
        if predicted_final_materialization_bytes is None
        else int(predicted_final_materialization_bytes)
    )
    direct_merge_target = direct_merge_target_bytes(merge_memory_mb)
    merge_memory_payload_budget = (
        int(merge_memory_mb * 1024 * 1024 * DEFAULT_MERGE_MEMORY_PAYLOAD_FRACTION)
        if merge_memory_mb is not None
        else None
    )
    gate_values = {
        "worker_memory_pressure": predicted_peak_memory_mb / worker_memory_mb if worker_memory_mb else None,
        "predicted_peak_memory_mb": predicted_peak_memory_mb,
        "worker_memory_mb": worker_memory_mb,
        "predicted_carrier_bytes": predicted_carrier_bytes,
        "direct_payload_limit_bytes": DEFAULT_DIRECT_PAYLOAD_LIMIT_BYTES,
        "predicted_s3_exchange_bytes": s3_exchange_bytes,
        "s3_exchange_target_bytes": DEFAULT_S3_EXCHANGE_TARGET_BYTES,
        "s3_exchange_limit_bytes": DEFAULT_S3_EXCHANGE_LIMIT_BYTES,
        "predicted_merge_payload_bytes": merge_payload_bytes,
        "direct_merge_target_bytes": direct_merge_target,
        "merge_memory_payload_budget_bytes": merge_memory_payload_budget,
        "predicted_final_materialization_bytes": final_materialization_bytes,
        "final_materialization_limit_bytes": DEFAULT_FINAL_MATERIALIZATION_LIMIT_BYTES,
        "predicted_task_time_s": predicted_task_time_s,
        "timeout_s": timeout_s,
    }
    if not carrier_law_legal:
        reasons.append("carrier_law_illegal")
    if predicted_peak_memory_mb > worker_memory_mb * 0.95:
        reasons.append("worker_memory_exceeds_tier")
    if transport_policy == "direct_payload" and predicted_carrier_bytes > DEFAULT_DIRECT_PAYLOAD_LIMIT_BYTES:
        reasons.append("payload_exceeds_limit")
    if transport_policy not in {"direct_payload", "s3_exchange"}:
        reasons.append("unsupported_transport_policy")
    if transport_policy == "s3_exchange" and s3_exchange_bytes > DEFAULT_S3_EXCHANGE_LIMIT_BYTES:
        reasons.append("s3_exchange_exceeds_limit")
    if merge_policy == "direct" and merge_memory_mb is not None:
        if merge_payload_bytes > direct_merge_target:
            reasons.append("direct_merge_exceeds_budget")
    elif merge_policy not in {"none", "direct"} and merge_memory_payload_budget is not None:
        if merge_payload_bytes > merge_memory_payload_budget:
            reasons.append("merge_payload_exceeds_memory_budget")
    if final_materialization_bytes > DEFAULT_FINAL_MATERIALIZATION_LIMIT_BYTES:
        reasons.append("final_materialization_exceeds_budget")
    if predicted_task_time_s is not None and predicted_task_time_s > timeout_s:
        reasons.append("timeout_exceeds_budget")
    elif predicted_task_time_s is not None and predicted_task_time_s > timeout_s * DEFAULT_TIMEOUT_RISK_FRACTION:
        risks.append("timeout_near_budget")
    if s3_exchange_bytes > DEFAULT_S3_EXCHANGE_TARGET_BYTES:
        risks.append("large_s3_exchange")
    if reasons and not rescue_allowed:
        reasons.append("requires_rescue_not_allowed")
    return FeasibilityResult(
        feasible=not reasons,
        reject_reasons=tuple(reasons),
        risk_reasons=tuple(risks),
        gate_values=gate_values,
    )


def estimate_worker_time_s(
    *,
    scan_bytes: int,
    basis_rows: int,
    carrier_rows: int,
    worker_memory_mb: int | None = None,
    serialized_atom_count: int = 1,
    config: CostModelConfig | None = None,
) -> float:
    cfg = config or CostModelConfig()
    variable_time_s = (
        scan_bytes * cfg.scan_seconds_per_byte
        + basis_rows * cfg.basis_seconds_per_row
        + carrier_rows * cfg.carrier_seconds_per_row
    )
    if worker_memory_mb is not None and worker_memory_mb > 0:
        # Lambda grants CPU roughly in proportion to configured memory. This
        # speedup applies only to the variable worker terms; fixed invocation,
        # S3, and coordination overheads remain outside the scaling term.
        reference_mb = max(1, int(cfg.worker_memory_speedup_reference_mb))
        speedup = max(1.0, (float(worker_memory_mb) / reference_mb) ** max(0.0, cfg.worker_memory_speedup_exponent))
        variable_time_s /= speedup
    worker_time_s = cfg.fixed_worker_overhead_s + variable_time_s
    worker_time_s = max(cfg.fixed_worker_overhead_s, worker_time_s)
    serialization_penalty_s = max(0, int(serialized_atom_count) - 1) * cfg.serialized_atom_penalty_s
    return worker_time_s + serialization_penalty_s


def predict_cost(
    *,
    scan_bytes: int,
    basis_rows: int,
    carrier_rows: int,
    predicted_peak_memory_mb: float,
    predicted_carrier_bytes: int,
    worker_memory_mb: int,
    worker_count: int,
    merge_policy: str,
    merge_memory_mb: int | None,
    feasibility: FeasibilityResult,
    serialized_atom_count: int = 1,
    config: CostModelConfig | None = None,
) -> CostPrediction:
    cfg = config or CostModelConfig()
    worker_time_s = estimate_worker_time_s(
        scan_bytes=scan_bytes,
        basis_rows=basis_rows,
        carrier_rows=carrier_rows,
        worker_memory_mb=worker_memory_mb,
        serialized_atom_count=serialized_atom_count,
        config=cfg,
    )
    merge_diagnostics = merge_plan_diagnostics(worker_count=worker_count, merge_policy=merge_policy)
    merge_levels = int(merge_diagnostics["critical_path_levels"] or 0)
    merge_invocations = int(merge_diagnostics["invocation_count"] or 0)
    merge_level_time_s = 0.0
    if merge_levels > 0:
        merge_level_time_s = cfg.fixed_merge_overhead_s + predicted_carrier_bytes * cfg.merge_seconds_per_byte
    merge_time_s = merge_levels * merge_level_time_s
    worker_gb_s = worker_count * worker_time_s * (worker_memory_mb / 1024.0)
    merge_gb_s = 0.0
    if merge_memory_mb is not None and merge_invocations > 0:
        merge_gb_s = merge_invocations * merge_level_time_s * (merge_memory_mb / 1024.0)
    request_count = 1 + worker_count + merge_invocations
    compute_cost = (worker_gb_s + merge_gb_s) * LAMBDA_ARM_GB_SECOND_USD
    request_cost = request_count * LAMBDA_REQUEST_USD
    risk_penalty = len(feasibility.risk_reasons) * cfg.risk_penalty_weight
    if not feasibility.feasible:
        risk_penalty += 1000.0
    latency = worker_time_s + merge_time_s + cfg.coordinator_overhead_s
    cost = compute_cost + request_cost
    score = cfg.latency_weight * latency + cfg.cost_weight * cost + risk_penalty
    return CostPrediction(
        predicted_latency_s=latency,
        predicted_cost_usd=cost,
        predicted_worker_time_s=worker_time_s,
        predicted_merge_time_s=merge_time_s,
        predicted_merge_critical_path_levels=merge_levels,
        predicted_merge_invocation_count=merge_invocations,
        predicted_merge_fan_in=merge_diagnostics["fan_in"],
        predicted_peak_memory_mb=predicted_peak_memory_mb,
        predicted_carrier_bytes=predicted_carrier_bytes,
        predicted_worker_gb_s=worker_gb_s,
        predicted_merge_gb_s=merge_gb_s,
        request_count=request_count,
        risk_penalty=risk_penalty,
        score=score,
        model_source=cfg.source,
        prediction_status=cfg.status,
    )
