"""Candidate enumeration for pressure-bounded serverless OLAP planning."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, Callable

from vivace_olap.carriers.laws import carrier_law_by_id
from vivace_olap.planner.cost_model import (
    CostPrediction,
    FeasibilityResult,
    estimate_worker_time_s,
    evaluate_feasibility,
    predict_cost,
)
from vivace_olap.planner.pressure import PressureTable

# Expansion from a worker's materialized input bytes (basis rows x row width) to
# its peak in-memory working set. This factor multiplies the materialized basis,
# not the compressed scan: PK shard reduces the materialized working set, while
# the compressed scan is charged separately in the worker-time / GB-s path. The
# live planner injects a query-family-specific factor (planner._carrier_working_set_factor);
# this default applies only when callers omit working_set_expansion_factor. The
# materialized-basis factor is calibrated against AWS ICP measured peak;
# ICP basis ~= scan/row_width keeps prior behavior.
POLARS_WORKING_SET_EXPANSION_FACTOR = 24
CANDIDATE_AXIS_NAMES = (
    "strategy",
    "ap_grouping",
    "worker_memory_mb",
    "pk_shard_count",
    "cohort_shard_count",
    "merge_policy",
    "transport_policy",
)

CandidateExactnessCheck = Callable[[dict[str, bool]], tuple[bool, tuple[str, ...]]]
CohortBasisScale = Callable[[int], float]


@dataclass(frozen=True)
class PlannerCandidate:
    candidate_id: str
    strategy: str
    ap_grouping: str
    worker_memory_mb: int
    shard_count: int
    cohort_shard_count: int
    merge_policy: str
    transport_policy: str
    chunk_count: int
    worker_count: int
    scan_bytes: int
    basis_rows: int
    carrier_rows: int
    predicted_peak_memory_mb: float
    predicted_carrier_bytes: int
    feasibility: FeasibilityResult
    prediction: CostPrediction
    fanout_axes: dict[str, bool] | None = None
    exactness_certified: bool | None = None
    exactness_reject_reasons: tuple[str, ...] = ()
    selected: bool = False
    current_heuristic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "selected": self.selected,
            "current_heuristic": self.current_heuristic,
            "strategy": self.strategy,
            "ap_grouping": self.ap_grouping,
            "worker_memory_mb": self.worker_memory_mb,
            "pk_shard_count": self.shard_count,
            "cohort_shard_count": self.cohort_shard_count,
            "merge_policy": self.merge_policy,
            "transport_policy": self.transport_policy,
            "chunk_count": self.chunk_count,
            "worker_task_count": self.worker_count,
            "scan_bytes": self.scan_bytes,
            "basis_rows": self.basis_rows,
            "carrier_rows": self.carrier_rows,
            "predicted_peak_memory_mb": self.predicted_peak_memory_mb,
            "predicted_carrier_bytes": self.predicted_carrier_bytes,
            "candidate_fanout_axes": self.fanout_axes,
            "candidate_exactness_certified": self.exactness_certified,
            "candidate_exactness_reject_reasons": list(self.exactness_reject_reasons),
            "feasibility": self.feasibility.to_dict(),
            **self.prediction.to_dict(),
        }


def candidate_id(
    *,
    strategy: str,
    worker_memory_mb: int,
    shard_count: int,
    cohort_shard_count: int = 1,
    ap_grouping: str = "none",
    merge_policy: str,
    transport_policy: str,
) -> str:
    cohort = "" if int(cohort_shard_count) == 1 else f"-cohort{int(cohort_shard_count)}"
    grouping = "" if ap_grouping in {"none", "pressure_grouped"} else f"-apgroup-{ap_grouping}"
    return f"{strategy}{grouping}-w{worker_memory_mb}-pk{shard_count}{cohort}-{merge_policy}-{transport_policy}"


def candidate_fanout_axes(
    *,
    strategy: str,
    chunk_count: int,
    shard_count: int,
    cohort_shard_count: int = 1,
) -> dict[str, bool]:
    return {
        "time_ap": strategy != "single" or int(chunk_count) > 1,
        "pk_shard": int(shard_count) > 1,
        "cohort_shard": int(cohort_shard_count) > 1,
    }


def _ap_grouping_values(strategy: str, ap_grouping_policies: tuple[str, ...]) -> tuple[str, ...]:
    if strategy == "pressure_grouped":
        return ("pressure_grouped",)
    return tuple(dict.fromkeys(ap_grouping_policies))


def _strategy_chunk_count(
    strategy: str,
    *,
    ap_grouping: str,
    ap_atom_count: int,
    pressure_grouped_chunk_count: int | None,
    byte_bounded_grouped_chunk_count: int | None,
) -> int:
    if strategy == "single":
        return 1
    if ap_grouping == "byte_bounded":
        return max(1, int(byte_bounded_grouped_chunk_count or ap_atom_count))
    if ap_grouping == "pressure_grouped":
        return max(1, int(pressure_grouped_chunk_count or ap_atom_count))
    return max(1, ap_atom_count)


def _strategy_scan_bytes(strategy: str, pressure: PressureTable, *, chunk_count: int) -> int:
    if strategy == "single":
        return pressure.total_bytes
    if chunk_count <= 0:
        return pressure.max_atom_bytes
    return max(pressure.max_atom_bytes, pressure.total_bytes // chunk_count)


def _max_atom_basis_rows(pressure: PressureTable) -> int:
    return max((atom.estimated_basis_rows for atom in pressure.atoms), default=0)


def _strategy_basis_rows(strategy: str, pressure: PressureTable, *, chunk_count: int) -> int:
    """Per-worker materialized basis rows, mirroring ``_strategy_scan_bytes``.

    Peak memory is driven by the materialized input a worker holds after filter
    and overlap, not by the compressed scan. A fan-out worker handles one chunk
    (a single time-atom, or a pressure group of atoms), so the worst-case worker
    holds at least the largest single atom and on average a ``1/chunk_count``
    share of the total basis. Using the max-atom floor (instead of the plain
    per-worker average ``basis_rows`` used for worker time/cost) keeps the
    feasibility gate OOM-safe for skewed corpora. PK shard is applied by the
    caller, once.
    """
    max_atom_basis_rows = _max_atom_basis_rows(pressure)
    if strategy == "single":
        return pressure.total_estimated_basis_rows
    if chunk_count <= 0:
        return max_atom_basis_rows
    return max(max_atom_basis_rows, pressure.total_estimated_basis_rows // chunk_count)


def _default_cohort_basis_fraction(query_family: str, cohort_shard_count: int) -> float:
    if int(cohort_shard_count) <= 1:
        return 1.0
    if query_family in {"aq_winner", "aq_topk"}:
        return 1.0 / float(cohort_shard_count)
    return 1.0


def _cohort_basis_fraction(
    query_family: str,
    cohort_shard_count: int,
    cohort_basis_scale: CohortBasisScale | None,
) -> float:
    if int(cohort_shard_count) <= 1:
        return 1.0
    fraction = (
        cohort_basis_scale(int(cohort_shard_count))
        if cohort_basis_scale is not None
        else _default_cohort_basis_fraction(query_family, int(cohort_shard_count))
    )
    return min(1.0, max(0.0, float(fraction)))


def _scale_rows(rows: int, fraction: float) -> int:
    if rows <= 0:
        return 0
    if fraction <= 0.0:
        return 0
    return max(1, int(ceil(float(rows) * fraction)))


def _carrier_law_legal(query_family: str) -> bool:
    law_by_family = {
        "q1": "interval_union_disjoint_partitions",
        "q2": "additive_duration_partials",
        "q3_i": "interval_union_disjoint_partitions",
        "q3_d": "interval_union_disjoint_partitions",
        "q3_u": "interval_union_disjoint_partitions",
        "q4": "count_delta_endpoint_addition",
        "aq_compare": "aligned_timeline_disjoint_partitions",
        "aq_count": "aligned_timeline_disjoint_partitions",
        "aq_winner": "aligned_timeline_disjoint_partitions",
        "aq_topk": "aligned_timeline_disjoint_partitions",
        "custom_logical_plan": "same_base_passthrough",
        "mixed_named_queries": "same_base_passthrough",
    }
    law_id = law_by_family.get(query_family)
    if law_id is None:
        return False
    try:
        carrier_law_by_id(law_id)
    except KeyError:
        return False
    return True


def enumerate_candidates(
    pressure: PressureTable,
    *,
    strategies: tuple[str, ...],
    current_candidate_id: str,
    current_strategy: str,
    current_worker_memory_mb: int,
    current_shard_count: int,
    merge_memory_mb: int | None,
    current_cohort_shard_count: int = 1,
    pressure_grouped_chunk_count: int | None = None,
    byte_bounded_grouped_chunk_count: int | None = None,
    worker_memory_tiers_mb: tuple[int, ...] = (3072, 5120, 10240),
    shard_counts: tuple[int, ...] = (1, 2, 4, 6, 8, 12),
    cohort_shard_counts: tuple[int, ...] = (1,),
    ap_grouping_policies: tuple[str, ...] = ("none",),
    merge_policies: tuple[str, ...] = ("direct", "tree_fan_in_4", "tree_fan_in_8"),
    transport_policies: tuple[str, ...] = ("s3_exchange",),
    working_set_expansion_factor: int = POLARS_WORKING_SET_EXPANSION_FACTOR,
    memory_pressure_scale: float = 1.0,
    cohort_basis_scale: CohortBasisScale | None = None,
    carrier_law_legal: bool | None = None,
    candidate_exactness_check: CandidateExactnessCheck | None = None,
    max_candidates: int = 50,
) -> list[PlannerCandidate]:
    candidates: list[PlannerCandidate] = []
    legal_carrier_law = _carrier_law_legal(pressure.query_family) if carrier_law_legal is None else bool(carrier_law_legal)
    memory_tiers = tuple(dict.fromkeys((current_worker_memory_mb, *worker_memory_tiers_mb)))
    candidate_shards = tuple(dict.fromkeys((current_shard_count, *shard_counts)))
    candidate_cohort_shards = tuple(dict.fromkeys((current_cohort_shard_count, *cohort_shard_counts)))
    for strategy in strategies:
        for ap_grouping in _ap_grouping_values(strategy, ap_grouping_policies):
            chunk_count = _strategy_chunk_count(
                strategy,
                ap_grouping=ap_grouping,
                ap_atom_count=pressure.atom_count,
                pressure_grouped_chunk_count=pressure_grouped_chunk_count,
                byte_bounded_grouped_chunk_count=byte_bounded_grouped_chunk_count,
            )
            for memory in memory_tiers:
                for shard_count in candidate_shards:
                    for cohort_shard_count in candidate_cohort_shards:
                        cohort_fraction = _cohort_basis_fraction(
                            pressure.query_family,
                            cohort_shard_count,
                            cohort_basis_scale,
                        )
                        worker_count = chunk_count * max(1, shard_count) * max(1, cohort_shard_count)
                        scan_bytes = _strategy_scan_bytes(strategy, pressure, chunk_count=chunk_count)
                        basis_rows = max(
                            1,
                            _scale_rows(
                                pressure.total_estimated_basis_rows // max(1, chunk_count * shard_count),
                                cohort_fraction,
                            ),
                        )
                        carrier_rows = max(
                            1,
                            _scale_rows(
                                sum(atom.estimated_carrier_rows for atom in pressure.atoms) // max(1, chunk_count),
                                cohort_fraction,
                            ),
                        )
                        # Peak working set comes from the materialized basis a worker holds
                        # (after filter/overlap), reduced by PK shard exactly once. scan_bytes
                        # stays out of this term; it drives worker time and GB-s cost, where PK
                        # shard does not reduce per-worker scan.
                        peak_basis_rows = max(
                            1,
                            _scale_rows(
                                _strategy_basis_rows(strategy, pressure, chunk_count=chunk_count) // max(1, shard_count),
                                cohort_fraction,
                            ),
                        )
                        materialized_peak_bytes = peak_basis_rows * max(1, int(pressure.row_width_bytes))
                        raw_peak_memory_mb = (
                            materialized_peak_bytes * max(1, int(working_set_expansion_factor))
                        ) / (1024 * 1024)
                        predicted_peak_memory_mb = raw_peak_memory_mb * max(0.01, float(memory_pressure_scale))
                        predicted_carrier_bytes = max(
                            1,
                            _scale_rows(
                                pressure.total_estimated_carrier_bytes // max(1, chunk_count),
                                cohort_fraction,
                            ),
                        )
                        serialized_atom_count = pressure.atom_count if strategy == "single" else 1
                        predicted_worker_time_s = estimate_worker_time_s(
                            scan_bytes=scan_bytes,
                            basis_rows=basis_rows,
                            carrier_rows=carrier_rows,
                            worker_memory_mb=memory,
                            serialized_atom_count=serialized_atom_count,
                        )
                        for merge_policy in merge_policies:
                            for transport_policy in transport_policies:
                                effective_merge = "none" if worker_count <= 1 else merge_policy
                                cid = candidate_id(
                                    strategy=strategy,
                                    worker_memory_mb=memory,
                                    shard_count=shard_count,
                                    cohort_shard_count=cohort_shard_count,
                                    ap_grouping=ap_grouping,
                                    merge_policy=effective_merge,
                                    transport_policy=transport_policy,
                                )
                                axes = candidate_fanout_axes(
                                    strategy=strategy,
                                    chunk_count=chunk_count,
                                    shard_count=shard_count,
                                    cohort_shard_count=cohort_shard_count,
                                )
                                if candidate_exactness_check is not None:
                                    candidate_law_legal, exactness_reject_reasons = candidate_exactness_check(axes)
                                    candidate_exactness_certified: bool | None = bool(candidate_law_legal)
                                else:
                                    candidate_law_legal = legal_carrier_law
                                    exactness_reject_reasons = ()
                                    candidate_exactness_certified = None if carrier_law_legal is None else legal_carrier_law
                                rescue_allowed = False
                                feasibility = evaluate_feasibility(
                                    predicted_peak_memory_mb=predicted_peak_memory_mb,
                                    worker_memory_mb=memory,
                                    predicted_carrier_bytes=predicted_carrier_bytes,
                                    merge_policy="direct" if effective_merge == "direct" else effective_merge,
                                    merge_memory_mb=merge_memory_mb,
                                    transport_policy=transport_policy,
                                    rescue_allowed=rescue_allowed,
                                    carrier_law_legal=candidate_law_legal,
                                    predicted_s3_exchange_bytes=predicted_carrier_bytes if transport_policy == "s3_exchange" else 0,
                                    predicted_merge_payload_bytes=predicted_carrier_bytes if worker_count > 1 else 0,
                                    predicted_final_materialization_bytes=predicted_carrier_bytes,
                                    predicted_task_time_s=predicted_worker_time_s,
                                )
                                prediction = predict_cost(
                                    scan_bytes=scan_bytes,
                                    basis_rows=basis_rows,
                                    carrier_rows=carrier_rows,
                                    predicted_peak_memory_mb=predicted_peak_memory_mb,
                                    predicted_carrier_bytes=predicted_carrier_bytes,
                                    worker_memory_mb=memory,
                                    worker_count=worker_count,
                                    merge_policy=effective_merge,
                                    merge_memory_mb=merge_memory_mb,
                                    feasibility=feasibility,
                                    serialized_atom_count=serialized_atom_count,
                                )
                                candidates.append(
                                    PlannerCandidate(
                                        candidate_id=cid,
                                        strategy=strategy,
                                        ap_grouping=ap_grouping,
                                        worker_memory_mb=memory,
                                        shard_count=shard_count,
                                        cohort_shard_count=cohort_shard_count,
                                        merge_policy=effective_merge,
                                        transport_policy=transport_policy,
                                        chunk_count=chunk_count,
                                        worker_count=worker_count,
                                        scan_bytes=scan_bytes,
                                        basis_rows=basis_rows,
                                        carrier_rows=carrier_rows,
                                        predicted_peak_memory_mb=predicted_peak_memory_mb,
                                        predicted_carrier_bytes=predicted_carrier_bytes,
                                        feasibility=feasibility,
                                        prediction=prediction,
                                        fanout_axes=axes,
                                        exactness_certified=candidate_exactness_certified,
                                        exactness_reject_reasons=tuple(exactness_reject_reasons),
                                        selected=cid == current_candidate_id,
                                        current_heuristic=cid == current_candidate_id,
                                    )
                                )
    return _trim_candidate_surface(candidates, max_candidates=max_candidates)


def _trim_candidate_surface(candidates: list[PlannerCandidate], *, max_candidates: int) -> list[PlannerCandidate]:
    if len(candidates) <= max_candidates:
        return candidates

    selected: dict[str, PlannerCandidate] = {}

    def add(candidate: PlannerCandidate) -> None:
        if len(selected) < max_candidates:
            selected.setdefault(candidate.candidate_id, candidate)

    for candidate in candidates:
        if candidate.selected or candidate.current_heuristic:
            add(candidate)

    for current in [candidate for candidate in candidates if candidate.current_heuristic and candidate.shard_count >= 8]:
        pressure_neighbors = [
            candidate
            for candidate in candidates
            if candidate.strategy == current.strategy
            and candidate.worker_memory_mb == current.worker_memory_mb
            and candidate.shard_count < current.shard_count
            and candidate.worker_count <= current.worker_count * 0.75
        ]
        for candidate in sorted(
            pressure_neighbors,
            key=lambda item: (
                abs(item.predicted_peak_memory_mb - item.worker_memory_mb),
                -item.shard_count,
                item.prediction.predicted_cost_usd,
                item.candidate_id,
            ),
        )[:4]:
            add(candidate)

    strategies = tuple(dict.fromkeys(candidate.strategy for candidate in candidates))
    for strategy in strategies:
        strategy_candidates = [candidate for candidate in candidates if candidate.strategy == strategy]
        for candidate in sorted(
            strategy_candidates,
            key=lambda item: (
                not item.feasibility.feasible,
                item.prediction.score,
                item.worker_count,
                item.candidate_id,
            ),
        )[: max(2, max_candidates // max(1, len(strategies) * 4))]:
            add(candidate)

    for candidate in sorted(
        candidates,
        key=lambda item: (
            not item.feasibility.feasible,
            item.prediction.score,
            item.worker_count,
            item.candidate_id,
        ),
    ):
        add(candidate)
        if len(selected) >= max_candidates:
            break

    return list(selected.values())


_SOFT_MEMORY_REJECT_REASONS = frozenset({"worker_memory_exceeds_tier", "requires_rescue_not_allowed"})


def _eligible_for_guarded_selection(candidate: PlannerCandidate) -> bool:
    if candidate.feasibility.feasible:
        return True
    return set(candidate.feasibility.reject_reasons).issubset(_SOFT_MEMORY_REJECT_REASONS)


def _is_memory_only_overprovision(candidate: PlannerCandidate, *, current: PlannerCandidate) -> bool:
    return (
        current.feasibility.feasible
        and candidate.strategy == current.strategy
        and candidate.worker_memory_mb > current.worker_memory_mb
        and candidate.worker_count >= current.worker_count
        and candidate.prediction.request_count >= current.prediction.request_count
    )


def _has_pressure_relief(candidate: PlannerCandidate, *, current: PlannerCandidate) -> bool:
    return (
        candidate.worker_count < current.worker_count
        or candidate.prediction.request_count < current.prediction.request_count
    )


def select_model_candidate(
    candidates: list[PlannerCandidate],
    *,
    current_candidate_id: str | None = None,
) -> PlannerCandidate | None:
    feasible = [candidate for candidate in candidates if candidate.feasibility.feasible]
    if not feasible:
        return None
    selected = min(feasible, key=lambda candidate: (candidate.prediction.score, candidate.worker_count, candidate.candidate_id))
    current = next((candidate for candidate in candidates if candidate.candidate_id == current_candidate_id), None)
    if current is not None and _is_memory_only_overprovision(selected, current=current):
        return current
    return selected


def select_costed_operator_candidate(
    candidates: list[PlannerCandidate],
    *,
    current_candidate_id: str | None = None,
    latency_slack: float = 0.15,
) -> PlannerCandidate | None:
    """Select the cheapest hard-feasible candidate within a latency band."""
    feasible = [candidate for candidate in candidates if candidate.feasibility.feasible]
    if not feasible:
        return None
    fastest_latency = min(candidate.prediction.predicted_latency_s for candidate in feasible)
    latency_limit = fastest_latency * (1.0 + max(0.0, float(latency_slack)))
    within_band = [
        candidate
        for candidate in feasible
        if candidate.prediction.predicted_latency_s <= latency_limit
    ]
    return min(
        within_band,
        key=lambda candidate: (
            candidate.prediction.predicted_cost_usd,
            len(candidate.feasibility.risk_reasons),
            candidate.candidate_id != current_candidate_id,
            candidate.worker_count,
            candidate.candidate_id,
        ),
    )


def select_v1_component_candidate(
    candidates: list[PlannerCandidate],
    *,
    current_candidate_id: str | None = None,
    latency_slack: float = 0.25,
) -> PlannerCandidate | None:
    """Select a deployable component-cost candidate for the v1 fresh stage.

    This selector is intentionally small: it uses only the existing component
    predictions, keeps hard feasibility gates, and limits itself to the remote
    runtime-supported direct/none merge plus S3 exchange surface. It is an
    ablation mode until fresh remote regret is measured.
    """
    del current_candidate_id
    feasible = [
        candidate
        for candidate in candidates
        if candidate.feasibility.feasible
        and candidate.merge_policy in {"direct", "none"}
        and candidate.transport_policy == "s3_exchange"
    ]
    if not feasible:
        return None
    fastest_latency = min(candidate.prediction.predicted_latency_s for candidate in feasible)
    latency_limit = fastest_latency * (1.0 + max(0.0, float(latency_slack)))
    within_band = [
        candidate
        for candidate in feasible
        if candidate.prediction.predicted_latency_s <= latency_limit
    ]
    return min(
        within_band,
        key=lambda candidate: (
            candidate.prediction.predicted_cost_usd,
            len(candidate.feasibility.risk_reasons),
            candidate.worker_count,
            candidate.prediction.request_count,
            candidate.worker_memory_mb,
            candidate.shard_count,
            candidate.candidate_id,
        ),
    )


def select_guarded_model_candidate(
    candidates: list[PlannerCandidate],
    *,
    current_candidate_id: str | None = None,
    latency_slack: float = 0.15,
    max_worker_memory_relaxation: float = 1.35,
) -> PlannerCandidate | None:
    """Pick a cost-minimal candidate inside a latency band.

    The raw M7 score can pay a large memory/shard cost for a tiny predicted
    latency win. Guarded selection keeps hard legality checks intact, treats
    memory-pressure overflow as risk rather than an automatic promotion
    trigger, and chooses the cheapest candidate within a small latency band.
    """
    memory_relaxation = max(1.0, float(max_worker_memory_relaxation))
    current = next((candidate for candidate in candidates if candidate.candidate_id == current_candidate_id), None)
    eligible = [
        candidate
        for candidate in candidates
        if _eligible_for_guarded_selection(candidate)
        and candidate.predicted_peak_memory_mb <= candidate.worker_memory_mb * memory_relaxation
        and (
            current is None
            or candidate.candidate_id == current.candidate_id
            or (
                candidate.worker_count <= current.worker_count
                and candidate.prediction.request_count <= current.prediction.request_count
                and (
                    candidate.worker_memory_mb <= current.worker_memory_mb
                    or _has_pressure_relief(candidate, current=current)
                )
            )
        )
    ]
    if not eligible:
        return None
    fastest_latency = min(candidate.prediction.predicted_latency_s for candidate in eligible)
    latency_limit = fastest_latency * (1.0 + max(0.0, float(latency_slack)))
    within_band = [
        candidate
        for candidate in eligible
        if candidate.prediction.predicted_latency_s <= latency_limit
    ]
    return min(
        within_band,
        key=lambda candidate: (
            candidate.prediction.predicted_cost_usd,
            len(candidate.feasibility.risk_reasons),
            candidate.candidate_id != current_candidate_id,
            candidate.worker_count,
            candidate.candidate_id,
        ),
    )


def select_certified_feasible_candidate(
    candidates: list[PlannerCandidate],
    *,
    current_candidate_id: str,
) -> PlannerCandidate | None:
    """Choose a hard-feasible candidate without promoting a cost optimizer."""
    current = next((candidate for candidate in candidates if candidate.candidate_id == current_candidate_id), None)
    if current is not None and current.feasibility.feasible:
        return current
    feasible = [candidate for candidate in candidates if candidate.feasibility.feasible]
    if not feasible:
        return current
    return min(
        feasible,
        key=lambda candidate: (
            candidate.worker_memory_mb,
            candidate.shard_count,
            candidate.worker_count,
            candidate.prediction.request_count,
            candidate.strategy != "monthly",
            candidate.merge_policy != "direct",
            candidate.transport_policy != "s3_exchange",
            candidate.candidate_id,
        ),
    )


def select_pressure_regime_candidate(
    candidates: list[PlannerCandidate],
    *,
    current_candidate_id: str,
    high_shard_threshold: int = 8,
    max_worker_memory_relaxation: float = 1.35,
    min_worker_count_reduction: float = 0.25,
) -> PlannerCandidate | None:
    """Select a provider-independent de-sharding candidate in high-shard regimes.

    This policy is intentionally narrow.  It only changes plans that are
    already fragmented by PK sharding, and only when a lower-shard candidate
    reduces Lambda worker/request pressure while staying inside a bounded
    memory-risk envelope.  Low-shard corpora therefore keep the current
    heuristic shape.
    """
    current = next((candidate for candidate in candidates if candidate.candidate_id == current_candidate_id), None)
    if current is None:
        return None
    if current.shard_count < high_shard_threshold:
        return current

    max_peak_mb = current.worker_memory_mb * max(1.0, float(max_worker_memory_relaxation))
    max_worker_count = current.worker_count * (1.0 - max(0.0, float(min_worker_count_reduction)))
    eligible = [
        candidate
        for candidate in candidates
        if candidate.strategy == current.strategy
        and candidate.worker_memory_mb == current.worker_memory_mb
        and candidate.shard_count < current.shard_count
        and candidate.merge_policy == current.merge_policy
        and candidate.transport_policy == current.transport_policy
        and candidate.worker_count <= max_worker_count
        and candidate.prediction.request_count < current.prediction.request_count
        and candidate.predicted_peak_memory_mb <= max_peak_mb
        and _eligible_for_guarded_selection(candidate)
    ]
    if not eligible:
        return current
    return min(
        eligible,
        key=lambda candidate: (
            candidate.worker_count,
            candidate.prediction.predicted_cost_usd,
            candidate.transport_policy != current.transport_policy,
            len(candidate.feasibility.reject_reasons),
            candidate.candidate_id,
        ),
    )


def rejection_summary(candidates: list[PlannerCandidate]) -> dict[str, Any]:
    rejected = [candidate for candidate in candidates if not candidate.feasibility.feasible]
    by_reason: dict[str, int] = {}
    for candidate in rejected:
        for reason in candidate.feasibility.reject_reasons:
            by_reason[reason] = by_reason.get(reason, 0) + 1
    return {
        "count": len(rejected),
        "by_reason": by_reason,
        "items": [candidate.to_dict() for candidate in rejected[:20]],
    }


def _axis_value(candidate: PlannerCandidate, axis: str) -> Any:
    if axis == "pk_shard_count":
        return candidate.shard_count
    return getattr(candidate, axis)


def _dominates(left: PlannerCandidate, right: PlannerCandidate) -> bool:
    if left.candidate_id == right.candidate_id:
        return False
    if not left.feasibility.feasible or not right.feasibility.feasible:
        return False
    left_risks = len(left.feasibility.risk_reasons)
    right_risks = len(right.feasibility.risk_reasons)
    no_worse = (
        left.prediction.predicted_latency_s <= right.prediction.predicted_latency_s
        and left.prediction.predicted_cost_usd <= right.prediction.predicted_cost_usd
        and left.prediction.request_count <= right.prediction.request_count
        and left_risks <= right_risks
    )
    strictly_better = (
        left.prediction.predicted_latency_s < right.prediction.predicted_latency_s
        or left.prediction.predicted_cost_usd < right.prediction.predicted_cost_usd
        or left.prediction.request_count < right.prediction.request_count
        or left_risks < right_risks
    )
    return no_worse and strictly_better


def measured_oracle_surface_summary(
    candidates: list[PlannerCandidate],
    *,
    max_candidates: int = 12,
    protected_candidate_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Choose a bounded measured-oracle subset from the full candidate surface.

    This helper is intentionally deterministic and model-transparent.  It does
    not claim to find a global oracle; it records the feasible subset that is
    worth measuring next after exactness/feasibility and obvious dominance.
    """
    protected = set(protected_candidate_ids)
    feasible = [candidate for candidate in candidates if candidate.feasibility.feasible]
    dominated_by: dict[str, str] = {}
    for candidate in feasible:
        if candidate.candidate_id in protected:
            continue
        dominator = next(
            (
                other
                for other in feasible
                if _dominates(other, candidate)
            ),
            None,
        )
        if dominator is not None:
            dominated_by[candidate.candidate_id] = dominator.candidate_id

    undominated = [candidate for candidate in feasible if candidate.candidate_id not in dominated_by]
    selected: dict[str, PlannerCandidate] = {}
    reasons: dict[str, list[str]] = {}

    def add(candidate: PlannerCandidate, reason: str) -> None:
        if candidate.candidate_id not in selected and len(selected) >= max_candidates:
            return
        selected.setdefault(candidate.candidate_id, candidate)
        reasons.setdefault(candidate.candidate_id, []).append(reason)

    for candidate in undominated:
        if candidate.candidate_id in protected or candidate.current_heuristic or candidate.selected:
            add(candidate, "protected_or_current_candidate")

    if undominated:
        add(
            min(undominated, key=lambda item: (item.prediction.predicted_latency_s, item.candidate_id)),
            "predicted_fastest_candidate",
        )
        add(
            min(undominated, key=lambda item: (item.prediction.predicted_cost_usd, item.candidate_id)),
            "predicted_cheapest_candidate",
        )

    for axis in CANDIDATE_AXIS_NAMES:
        axis_values = tuple(dict.fromkeys(_axis_value(candidate, axis) for candidate in undominated))
        for value in axis_values:
            representative = min(
                (candidate for candidate in undominated if _axis_value(candidate, axis) == value),
                key=lambda item: (item.prediction.score, item.worker_count, item.candidate_id),
            )
            add(representative, f"axis_representative:{axis}={value}")

    for candidate in sorted(
        undominated,
        key=lambda item: (
            item.prediction.score,
            item.worker_count,
            item.candidate_id,
        ),
    ):
        add(candidate, "score_fill")
        if len(selected) >= max_candidates:
            break

    selected_candidates = list(selected.values())
    selected_ids = [candidate.candidate_id for candidate in selected_candidates]
    axis_coverage = {
        axis: sorted({_axis_value(candidate, axis) for candidate in selected_candidates}, key=str)
        for axis in CANDIDATE_AXIS_NAMES
    }
    feasible_axis_coverage = {
        axis: sorted({_axis_value(candidate, axis) for candidate in feasible}, key=str)
        for axis in CANDIDATE_AXIS_NAMES
    }
    missing_axis_values = {
        axis: [
            value
            for value in feasible_axis_coverage[axis]
            if value not in axis_coverage[axis]
        ]
        for axis in CANDIDATE_AXIS_NAMES
    }
    return {
        "policy": "feasible_dominance_then_axis_representatives",
        "global_oracle_claim": False,
        "max_candidates": max_candidates,
        "full_candidate_count": len(candidates),
        "feasible_candidate_count": len(feasible),
        "dominance_pruned_count": len(dominated_by),
        "undominated_candidate_count": len(undominated),
        "selected_candidate_count": len(selected_candidates),
        "selected_candidate_ids": selected_ids,
        "selected_reasons": {candidate_id: reasons[candidate_id] for candidate_id in selected_ids},
        "axis_coverage": axis_coverage,
        "feasible_axis_coverage": feasible_axis_coverage,
        "missing_axis_values_after_budget": missing_axis_values,
        "dominance_pruned_sample": [
            {
                "candidate_id": candidate_id,
                "dominated_by": dominator_id,
            }
            for candidate_id, dominator_id in list(dominated_by.items())[:20]
        ],
    }
