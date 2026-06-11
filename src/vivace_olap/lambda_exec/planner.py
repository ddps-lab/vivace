"""Manifest-aware task graph planner for serverless temporal OLAP."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import ceil
from typing import Any

from vivace_olap.core.cold_layout import load_cold_layout, periods_intersecting
from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.core.file_utils import (
    get_cp_only_carry_in_files,
    get_in_range_anchor_files,
    get_interval_duration_files,
    get_interval_files,
    get_interval_physical_pk_shard_count,
    get_interval_partitioned_files,
    get_open_interval_files,
    get_required_file_groups,
    get_scd2_source_files,
)
from vivace_olap.core.storage import path_getsize
from vivace_olap.ir import LogicalPlan, combine_logical_plans, logical_plan_from_dict
from vivace_olap.lambda_exec.logical_plan import logical_plan_for_request_query
from vivace_olap.lambda_exec.protocol import BoundarySummary, OlapQueryRequest, RuntimePlan, TaskSpec
from vivace_olap.lambda_exec.replay_plan import (
    carrier_replay_enabled,
    transition_replay_enabled,
    transition_replay_policy,
)
from vivace_olap.planner.candidates import (
    candidate_id as m7_candidate_id,
    candidate_fanout_axes,
    enumerate_candidates as enumerate_m7_candidates,
    measured_oracle_surface_summary as m7_measured_oracle_surface_summary,
    rejection_summary as m7_rejection_summary,
    select_certified_feasible_candidate,
    select_costed_operator_candidate,
    select_guarded_model_candidate,
    select_model_candidate,
    select_pressure_regime_candidate,
    select_v1_component_candidate,
)
from vivace_olap.planner.certificates import ExactnessCertificate, certify_logical_plan_for_fanout
from vivace_olap.planner.pressure import pressure_table_from_manifest

REFERENCE_POLICY_ID = "VIVACE-Reference-v1"
REFERENCE_POLICY_VERSION = 1
REFERENCE_PLANNER_MODE = "vivace_reference"

REFERENCE_REJECTED_QUERY_OPTION_KEYS = frozenset(
    {
        "worker_memory_mb",
        "pk_shard_count",
        "cohort_shard_count",
        "planner_profile",
        "execution_profile",
        "planner_working_set_factor",
        "planner_carrier_shard_target_fraction",
        "planner_carrier_shard_cap",
        "planner_carrier_shard_min_boundary_mb",
        "planner_carrier_sharding",
        "planner_use_manifest_stats",
        "pressure_grouping_enabled",
        "pressure_group_target_bytes",
        "pressure_group_target_memory_fraction",
        "pressure_group_max_ap_atoms",
        "planner_worker_memory_tiers_mb",
        "planner_pk_shard_counts",
        "planner_cohort_shard_counts",
        "planner_ap_grouping_policies",
        "planner_merge_policies",
        "planner_transport_policies",
        "planner_strategies",
        "planner_candidate_memory_pressure_scale",
        "planner_force_candidate_id",
        "planner_guarded_latency_slack",
        "planner_guarded_memory_relaxation",
        "planner_pressure_regime_high_shard_threshold",
        "planner_pressure_regime_memory_relaxation",
        "planner_pressure_regime_min_worker_reduction",
    }
)


def _reference_override_policy() -> dict[str, Any]:
    return {
        "mode": "reject_physical_overrides",
        "allowed_query_option_keys": ["planner_selection_mode"],
        "rejected_query_option_keys": sorted(REFERENCE_REJECTED_QUERY_OPTION_KEYS),
        "rejected_request_fields": ["chunking_strategy", "memory_budget_mb", "max_workers"],
    }


def _reference_policy_record() -> dict[str, Any]:
    return {
        "policy_id": REFERENCE_POLICY_ID,
        "policy_version": REFERENCE_POLICY_VERSION,
        "code_identifier": REFERENCE_PLANNER_MODE,
        "override_policy": _reference_override_policy(),
    }


def _parse_day(value: str) -> datetime:
    if "T" not in value:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _month_floor(dt: datetime) -> datetime:
    return datetime(dt.year, dt.month, 1, tzinfo=timezone.utc)


def _next_month(dt: datetime) -> datetime:
    if dt.year == 9999 and dt.month == 12:
        return datetime.max.replace(tzinfo=timezone.utc)
    year = dt.year + (1 if dt.month == 12 else 0)
    month = 1 if dt.month == 12 else dt.month + 1
    return datetime(year, month, 1, tzinfo=timezone.utc)


def _day_floor(dt: datetime) -> datetime:
    return datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)


def _next_boundary(dt: datetime, strategy: str) -> datetime:
    if strategy == "monthly":
        return _next_month(_month_floor(dt))
    if strategy == "weekly":
        day = _day_floor(dt)
        return day + timedelta(days=7 - day.weekday())
    if strategy == "biweekly":
        return _day_floor(dt) + timedelta(days=14)
    if strategy == "daily":
        return _day_floor(dt) + timedelta(days=1)
    if strategy == "single":
        return datetime.max.replace(tzinfo=timezone.utc)
    raise ValueError(f"Unsupported chunking strategy '{strategy}'")


def _period_id(dt: datetime, strategy: str) -> str:
    if strategy == "monthly":
        return dt.strftime("%Y-%m")
    if strategy == "weekly":
        iso_year, iso_week, _ = dt.isocalendar()
        return f"{iso_year}-W{iso_week:02d}"
    if strategy == "biweekly":
        return f"{dt.strftime('%Y-%m-%d')}-bw14"
    if strategy == "daily":
        return dt.strftime("%Y-%m-%d")
    return "single"


def plan_boundaries(start: str, end: str, *, strategy: str) -> list[BoundarySummary]:
    start_dt = _parse_day(start)
    end_dt = _parse_day(end)
    if not start_dt < end_dt:
        raise ValueError("start must be before end")
    if strategy == "single":
        return [
            BoundarySummary(
                start=start_dt.strftime("%Y-%m-%d"),
                end=end_dt.strftime("%Y-%m-%d"),
                ap_period="single",
            )
        ]
    boundaries: list[BoundarySummary] = []
    current = start_dt
    while current < end_dt:
        chunk_end = min(end_dt, _next_boundary(current, strategy))
        boundaries.append(
            BoundarySummary(
                start=current.strftime("%Y-%m-%d"),
                end=chunk_end.strftime("%Y-%m-%d"),
                ap_period=_period_id(current, strategy),
            )
        )
        current = chunk_end
    return boundaries


def _plan_boundary_atoms_for_request(request: OlapQueryRequest, *, strategy: str) -> list[BoundarySummary]:
    """Plan AP atoms, using explicit pressure layout periods when available."""
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    layout = load_cold_layout(dataset_spec.dedup_data_path)
    options = request.query_options or {}
    use_explicit = options.get("use_explicit_layout_boundaries", True) is not False
    if not layout.is_explicit or not use_explicit:
        return plan_boundaries(request.start, request.end, strategy=strategy)

    start_dt = _parse_day(request.start)
    end_dt = _parse_day(request.end)
    periods = periods_intersecting(start_dt, end_dt, layout)
    if not periods:
        raise ValueError(
            "pressure_bounded cold layout does not cover request window "
            f"{request.start}..{request.end}"
        )
    boundaries: list[BoundarySummary] = []
    for period in periods:
        boundary_start = _format_boundary_dt(max(period.start, start_dt))
        boundary_end = _format_boundary_dt(min(period.end, end_dt))
        if boundary_start >= boundary_end:
            continue
        boundaries.append(
            BoundarySummary(
                start=boundary_start,
                end=boundary_end,
                ap_period=period.period_id,
            )
        )
    if not boundaries:
        raise ValueError(
            "pressure_bounded cold layout produced no non-empty request boundaries "
            f"for {request.start}..{request.end}"
        )
    return boundaries


def _boundary_atom_source_for_request(request: OlapQueryRequest, *, strategy: str) -> dict[str, Any]:
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    layout = load_cold_layout(dataset_spec.dedup_data_path)
    options = request.query_options or {}
    use_explicit = options.get("use_explicit_layout_boundaries", True) is not False
    if layout.is_explicit and use_explicit:
        return {
            "boundary_atom_source": "explicit_cold_layout_manifest",
            "layout_period_type": layout.period_type,
            "layout_period_count": len(layout.periods),
        }
    return {
        "boundary_atom_source": "calendar_strategy",
        "layout_period_type": layout.period_type,
        "layout_period_count": None,
        "calendar_strategy": strategy,
    }


def choose_strategy(request: OlapQueryRequest) -> str:
    if request.chunking_strategy:
        return request.chunking_strategy
    return "single" if request.mode == "single" else "monthly"


def _format_boundary_dt(value: datetime) -> str:
    value = value.astimezone(timezone.utc)
    if value.hour == 0 and value.minute == 0 and value.second == 0 and value.microsecond == 0:
        return value.strftime("%Y-%m-%d")
    return value.isoformat().replace("+00:00", "Z")


def _boundary_atom_strategy(strategy: str) -> str:
    if strategy in {"pressure_grouped", "pressure-bounded", "pressure_grouped_monthly"}:
        return "monthly"
    return strategy


def _pressure_grouping_enabled(request: OlapQueryRequest, *, strategy: str) -> bool:
    options = request.query_options or {}
    if options.get("pressure_grouping_enabled") is not None:
        return bool(options.get("pressure_grouping_enabled"))
    return strategy in {"pressure_grouped", "pressure-bounded", "pressure_grouped_monthly"}


def _window_days(start: str, end: str) -> int:
    return max(1, (_parse_day(end) - _parse_day(start)).days)


def _query_pressure(request: OlapQueryRequest) -> int:
    pressure = 1
    if any(query in request.queries for query in ("q1", "q3_i", "q3_u", "q3_d", "q5")):
        pressure += 2
    if "q4" in request.queries:
        pressure += 2
    if any(query.startswith("aq_") for query in request.queries):
        pressure += 1
    return pressure


def _merge_output_pressure(request: OlapQueryRequest) -> int:
    if request.logical_plan is not None:
        return 3
    pressure = 1
    if "q3_u" in request.queries:
        pressure += 6
    if "q1" in request.queries:
        pressure += 3
    if "q3_i" in request.queries or "q3_d" in request.queries or "q5" in request.queries:
        pressure += 3
    if "q4" in request.queries:
        pressure += 2
    if any(query in request.queries for query in ("aq_topk", "aq_winner")):
        pressure += 3
    return pressure


def _carrier_working_set_factor(request: OlapQueryRequest) -> int:
    """Estimate compressed-manifest to in-memory working-set expansion.

    The planner must not key off provider names. This factor is intentionally
    tied to physical carrier shape: transition/window carriers pay for sort,
    lead/lag, and event expansion even when the final output is small.
    """
    options = request.query_options or {}
    explicit = options.get("planner_working_set_factor")
    if explicit is not None:
        return max(1, int(explicit))
    if request.cold_tier_form in {"scd2", "scd2_duration"}:
        # SCD2 worker peak scales with the materialized active-overlap frame, not
        # the multi-source-month scan. AWS probe (2026-05-29, q1 2026-02, shard1):
        # worker RSS 1358 MB on a 959 MB frame (~1.4x). The scan-calibrated factors
        # below are tuned for single-file ICP (RSS ~41-70x the compressed scan).
        # SCD2 re-reads ~12 source months to rebuild the same frame, so its RSS/scan
        # is only ~2.3x; the ICP factors over-predict SCD2 ~20x and force spurious
        # 9-14x PK sharding (each shard re-reads the full source). A frame-scale
        # factor lets SCD2 collapse to shard1 like ICP. q3_u keeps extra headroom
        # for its larger union working set pending matrix measurement.
        # confidence: fit (single AWS atom; validate across the SCD2 matrix before paper-claim).
        return 4 if "q3_u" in request.queries else 3
    if not _uses_carrier_replay(request):
        # Even without carrier replay, a worker decodes the full atom-local
        # ICP frame into memory. AWS ICP calibration (2026-05-29) measured an
        # aligned-query worker peak of ~2268 MB on a ~55 MB atom (~41x scan),
        # far above the prior floor of 8. The floor covers this decode cost with
        # margin so aligned/simple queries are not routed to a too-small tier.
        # confidence: fit (single-atom AWS ICP calibration).
        return 48
    factor = 32
    if any(query in request.queries for query in ("q1", "q3_i", "q3_d", "q5")):
        factor = max(factor, 64)
    if "q3_u" in request.queries:
        factor = max(factor, 96)
    if "q4" in request.queries:
        factor = max(factor, 80)
    if any(query in request.queries for query in ("q2",)):
        factor = max(factor, 48)
    return factor


def estimate_carrier_working_set_mb(
    request: OlapQueryRequest,
    *,
    manifest_pressure: dict[str, Any],
) -> dict[str, Any]:
    max_boundary_bytes = int(manifest_pressure.get("max_boundary_bytes", 0) or 0)
    max_projected_bytes = int(manifest_pressure.get("max_boundary_projected_bytes", 0) or 0)
    sizing_boundary_bytes = max_projected_bytes or max_boundary_bytes
    sizing_byte_basis = (
        str(manifest_pressure.get("projected_byte_basis") or "projected_input_bytes")
        if max_projected_bytes
        else str(manifest_pressure.get("pressure_basis") or "input_files")
    )
    factor = _carrier_working_set_factor(request)
    estimated_mb = (sizing_boundary_bytes * factor) / (1024 * 1024)
    return {
        "enabled": bool(manifest_pressure.get("enabled", False)),
        "max_boundary_bytes": max_boundary_bytes,
        "max_boundary_projected_bytes": max_projected_bytes,
        "sizing_boundary_bytes": sizing_boundary_bytes,
        "sizing_byte_basis": sizing_byte_basis,
        "factor": factor,
        "estimated_mb": estimated_mb,
        "max_physical_pk_shard_count": int(manifest_pressure.get("max_physical_pk_shard_count", 1) or 1),
        "max_physical_pk_shard_bytes": int(manifest_pressure.get("max_physical_pk_shard_bytes", 0) or 0),
    }


def _planner_profile(request: OlapQueryRequest) -> str:
    options = request.query_options or {}
    profile = str(options.get("planner_profile", options.get("execution_profile", "cost"))).lower()
    if profile not in {"cost", "latency"}:
        return "cost"
    return profile


def _has_aligned_query(request: OlapQueryRequest) -> bool:
    return any(query.startswith("aq_") for query in request.queries)


def _has_only_aligned_queries(request: OlapQueryRequest) -> bool:
    return bool(request.queries) and all(query.startswith("aq_") for query in request.queries)


def _task_query_names(request: OlapQueryRequest) -> tuple[str, ...]:
    if request.logical_plan is None:
        return request.queries
    return tuple(logical_plan_from_dict(request.logical_plan).outputs)


def _logical_plan_for_request(request: OlapQueryRequest) -> tuple[LogicalPlan, bool] | None:
    if request.logical_plan is not None:
        options = request.query_options or {}
        return logical_plan_from_dict(request.logical_plan), bool(
            options.get("custom_logical_plan_global_barriers_supported", False)
        )
    if not request.queries:
        return None
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    plans = tuple(
        logical_plan_for_request_query(query_name, request, dataset_spec, query_spec)
        for query_name in request.queries
    )
    combined = combine_logical_plans(
        "request:" + ",".join(plan.plan_id for plan in plans),
        plans,
    )
    return combined, True


def _fanout_certificate_for_axes(
    request: OlapQueryRequest,
    fanout_axes: dict[str, bool] | None = None,
) -> ExactnessCertificate | None:
    plan_info = _logical_plan_for_request(request)
    if plan_info is None:
        return None
    logical_plan, global_barriers_supported = plan_info
    return certify_logical_plan_for_fanout(
        logical_plan,
        fanout_axes=fanout_axes,
        global_barriers_supported=global_barriers_supported,
    )


def _certificate_has_global_barrier(certificate: ExactnessCertificate | None) -> bool:
    return certificate is not None and any(output.required_global_barrier for output in certificate.outputs)


def _fanout_certificate_for_request(request: OlapQueryRequest) -> ExactnessCertificate | None:
    return _fanout_certificate_for_axes(request)


def _candidate_exactness_check_for_request(request: OlapQueryRequest):
    plan_info = _logical_plan_for_request(request)
    if plan_info is None:
        return None
    logical_plan, global_barriers_supported = plan_info
    cache: dict[tuple[bool, bool, bool], ExactnessCertificate] = {}

    def check(fanout_axes: dict[str, bool]) -> tuple[bool, tuple[str, ...]]:
        key = (
            bool(fanout_axes.get("time_ap", True)),
            bool(fanout_axes.get("pk_shard", False)),
            bool(fanout_axes.get("cohort_shard", False)),
        )
        certificate = cache.get(key)
        if certificate is None:
            certificate = certify_logical_plan_for_fanout(
                logical_plan,
                fanout_axes={
                    "time_ap": key[0],
                    "pk_shard": key[1],
                    "cohort_shard": key[2],
                },
                global_barriers_supported=global_barriers_supported,
            )
            cache[key] = certificate
        return certificate.certified, certificate.reject_reasons

    return check


def _uncertified_single_worker_fallback(request: OlapQueryRequest, certificate: ExactnessCertificate | None) -> bool:
    return request.logical_plan is not None and certificate is not None and not certificate.certified


def _validate_named_query_certificate(request: OlapQueryRequest, certificate: ExactnessCertificate | None) -> None:
    if request.logical_plan is not None or certificate is None or certificate.certified:
        return
    raise ValueError(
        "named query fan-out certificate failed: "
        + ", ".join(certificate.reject_reasons or ("unknown_reject_reason",))
    )


def _uses_carrier_replay(request: OlapQueryRequest) -> bool:
    return carrier_replay_enabled(request)


def _carrier_sharding_disabled_reason(request: OlapQueryRequest) -> str | None:
    if transition_replay_enabled(request) and transition_replay_policy(request) == "streaming_python":
        return "transition_replay_policy=streaming_python"
    return None


def _carrier_sharding_target_mb(request: OlapQueryRequest, *, worker_memory_mb: int) -> float:
    options = request.query_options or {}
    target_fraction = float(options.get("planner_carrier_shard_target_fraction", 0.85))
    target_fraction = min(0.95, max(0.25, target_fraction))
    return max(512.0, float(worker_memory_mb) * target_fraction)


def _carrier_shard_cap(request: OlapQueryRequest) -> int:
    options = request.query_options or {}
    return max(1, int(options.get("planner_carrier_shard_cap", 16)))


def _carrier_shard_min_boundary_mb(request: OlapQueryRequest) -> float:
    options = request.query_options or {}
    return max(0.0, float(options.get("planner_carrier_shard_min_boundary_mb", 128.0)))


def choose_pk_shard_count(
    request: OlapQueryRequest,
    *,
    strategy: str,
    carrier_pressure: dict[str, Any] | None = None,
    worker_memory_mb: int | None = None,
) -> int:
    options = request.query_options or {}
    explicit = options.get("pk_shard_count")
    physical_shard_count = int((carrier_pressure or {}).get("max_physical_pk_shard_count", 1) or 1)
    if physical_shard_count > 1:
        if explicit is not None and int(explicit) != physical_shard_count:
            raise ValueError(
                "query_options.pk_shard_count conflicts with physical INTERVAL pk shard layout "
                f"({explicit} vs {physical_shard_count})"
            )
        return physical_shard_count
    if explicit is not None:
        return max(1, int(explicit))
    if request.logical_plan is not None:
        return 1
    if _uses_carrier_replay(request):
        if _carrier_sharding_disabled_reason(request) is not None:
            return 1
        if options.get("planner_carrier_sharding") is False:
            return 1
        pressure = carrier_pressure or {}
        max_boundary_bytes = int(
            pressure.get("sizing_boundary_bytes", pressure.get("max_boundary_bytes", 0)) or 0
        )
        min_boundary_bytes = int(_carrier_shard_min_boundary_mb(request) * 1024 * 1024)
        if max_boundary_bytes < min_boundary_bytes:
            return 1
        estimated_mb = float(pressure.get("estimated_mb", 0.0) or 0.0)
        if estimated_mb <= 0.0:
            return 1
        memory = int(worker_memory_mb or request.memory_budget_mb or 3072)
        target_mb = _carrier_sharding_target_mb(request, worker_memory_mb=memory)
        if estimated_mb <= target_mb:
            return 1
        shard_count = ceil(estimated_mb / target_mb)
        return min(_carrier_shard_cap(request), max(1, shard_count))
    if _has_aligned_query(request):
        return 1
    if strategy in {"daily", "weekly"} and _query_pressure(request) <= 3:
        return 1
    days = _window_days(request.start, request.end)
    pressure = _query_pressure(request)
    memory = int(request.memory_budget_mb or 3072)
    if days <= 120:
        return 1
    if pressure <= 2 and days <= 370:
        return 1
    target = 60 if memory <= 3072 else 120 if memory <= 5120 else 180
    shard_count = ceil((days * pressure) / target)
    return min(16, max(1, shard_count))


def _aligned_candidate_count(request: OlapQueryRequest) -> int:
    options = request.query_options or {}
    counts: list[int] = []
    if "aq_compare" in request.queries:
        query_options = options.get("aq_compare") if isinstance(options.get("aq_compare"), dict) else {}
        if isinstance(query_options.get("left_key"), dict) and isinstance(query_options.get("right_key"), dict):
            counts.append(2)
    for query_name in ("aq_count", "aq_winner", "aq_topk"):
        if query_name not in request.queries:
            continue
        query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
        candidates = query_options.get("candidate_keys")
        if isinstance(candidates, list):
            counts.append(len(candidates))
    return max(counts) if counts else 0


def _aligned_cohort_fraction(request: OlapQueryRequest, cohort_shard_count: int) -> float:
    if int(cohort_shard_count) <= 1:
        return 1.0
    if not _has_only_aligned_queries(request):
        return 1.0
    options = request.query_options or {}
    fractions: list[float] = []
    if "aq_compare" in request.queries:
        fractions.append(1.0)
    for query_name in ("aq_count", "aq_winner", "aq_topk"):
        if query_name not in request.queries:
            continue
        query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
        candidates = query_options.get("candidate_keys")
        if not isinstance(candidates, list) or not candidates:
            continue
        candidate_count = len(candidates)
        assigned_candidates = ceil(candidate_count / max(1, int(cohort_shard_count)))
        replicated_references = 1 if query_name == "aq_count" else 0
        denominator = max(1, candidate_count + replicated_references)
        numerator = min(candidate_count, assigned_candidates) + replicated_references
        fractions.append(numerator / denominator)
    if not fractions:
        return 1.0
    return min(1.0, max(fractions))


def _cohort_basis_scale_for_request(request: OlapQueryRequest):
    if not _has_aligned_query(request):
        return None
    return lambda cohort_shard_count: _aligned_cohort_fraction(request, cohort_shard_count)


def _aligned_selectivity_safety_factor(request: OlapQueryRequest) -> float:
    options = request.query_options or {}
    raw = options.get("planner_aligned_cohort_selectivity_safety_factor", 1024.0)
    try:
        return max(1.0, float(raw))
    except (TypeError, ValueError):
        return 1024.0


def _manifest_min_distinct_entity_count(manifest_pressure: dict[str, Any]) -> int:
    candidates: list[int] = []
    for key in (
        "min_boundary_distinct_entity_count",
        "min_distinct_entity_count",
        "distinct_entity_count",
        "interval_distinct_entity_count",
        "entity_count",
        "interval_entity_count",
    ):
        value = manifest_pressure.get(key)
        if value is not None:
            count = int(value)
            if count > 0:
                candidates.append(count)
    for entry in manifest_pressure.get("boundary_bytes") or []:
        if not isinstance(entry, dict):
            continue
        for key in (
            "interval_distinct_entity_count",
            "distinct_entity_count",
            "entity_count",
            "interval_entity_count",
        ):
            value = entry.get(key)
            if value is not None:
                count = int(value)
                if count > 0:
                    candidates.append(count)
    return min(candidates, default=0)


def _aligned_basis_context(
    request: OlapQueryRequest,
    *,
    manifest_pressure: dict[str, Any],
    pressure_table: Any,
) -> dict[str, Any]:
    row_width = max(1, int(pressure_table.row_width_bytes))
    max_basis_rows = max((atom.estimated_basis_rows for atom in pressure_table.atoms), default=0)
    full_basis_bytes = max_basis_rows * row_width
    projected_basis_bytes = int(manifest_pressure.get("max_boundary_projected_bytes", 0) or 0)
    distinct_entity_count = _manifest_min_distinct_entity_count(manifest_pressure)
    if projected_basis_bytes > 0 and distinct_entity_count > 0:
        basis_bytes = projected_basis_bytes
        basis_source = "projected_cohort_selectivity"
    elif projected_basis_bytes > 0:
        basis_bytes = projected_basis_bytes
        basis_source = str(manifest_pressure.get("projected_byte_basis") or "projected_input_bytes")
    else:
        basis_bytes = full_basis_bytes
        basis_source = "basis_rows_estimate"
    return {
        "row_width_bytes": row_width,
        "max_atom_basis_rows": max_basis_rows,
        "full_basis_bytes": full_basis_bytes,
        "basis_bytes": basis_bytes,
        "basis_byte_source": basis_source,
        "distinct_entity_count": distinct_entity_count,
        "selectivity_safety_factor": _aligned_selectivity_safety_factor(request),
    }


def _aligned_query_cohort_pressure_entries(
    request: OlapQueryRequest,
    *,
    total_basis_bytes: int,
    cohort_shard_count: int,
    distinct_entity_count: int = 0,
    basis_byte_source: str = "basis_rows_estimate",
    selectivity_safety_factor: float = 1024.0,
) -> list[dict[str, Any]]:
    options = request.query_options or {}
    entries: list[dict[str, Any]] = []
    for query_name in ("aq_compare", "aq_count", "aq_winner", "aq_topk"):
        if query_name not in request.queries:
            continue
        query_options = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
        if query_name == "aq_compare":
            if not (isinstance(query_options.get("left_key"), dict) and isinstance(query_options.get("right_key"), dict)):
                continue
            candidate_count = 1
            reference_count = 1
        else:
            candidates = query_options.get("candidate_keys")
            if not isinstance(candidates, list) or not candidates:
                continue
            candidate_count = len(candidates)
            reference_count = 1 if query_name == "aq_count" else 0
        entity_count = max(1, candidate_count + reference_count)
        shard_count = max(1, int(cohort_shard_count))
        assigned_candidates = min(candidate_count, ceil(candidate_count / shard_count))
        query_total_basis_bytes = int(total_basis_bytes)
        selectivity_estimate: float | None = None
        if distinct_entity_count > 0:
            selectivity_estimate = min(
                1.0,
                (entity_count * max(1.0, float(selectivity_safety_factor))) / distinct_entity_count,
            )
            query_total_basis_bytes = max(1, int(total_basis_bytes * selectivity_estimate))
        per_entity_basis_bytes = query_total_basis_bytes / entity_count if entity_count else 0.0
        candidate_basis_bytes = per_entity_basis_bytes * candidate_count
        reference_basis_bytes = per_entity_basis_bytes * reference_count
        max_worker_candidate_basis_bytes = per_entity_basis_bytes * assigned_candidates
        max_worker_reference_basis_bytes = per_entity_basis_bytes * reference_count
        max_worker_basis_bytes = max_worker_candidate_basis_bytes + max_worker_reference_basis_bytes
        entries.append(
            {
                "query_name": query_name,
                "candidate_count": candidate_count,
                "reference_count": reference_count,
                "cohort_shard_count": shard_count,
                "max_assigned_candidate_count": assigned_candidates,
                "entity_count_for_estimate": entity_count,
                "basis_byte_source": basis_byte_source,
                "full_basis_bytes_estimate": int(total_basis_bytes),
                "total_basis_bytes_estimate": int(query_total_basis_bytes),
                "distinct_entity_count_for_estimate": int(distinct_entity_count),
                "selectivity_safety_factor": float(selectivity_safety_factor),
                "selectivity_estimate": selectivity_estimate,
                "basis_fraction": (
                    max_worker_basis_bytes / query_total_basis_bytes
                    if query_total_basis_bytes
                    else 1.0
                ),
                "candidate_basis_bytes_estimate": int(candidate_basis_bytes),
                "reference_basis_bytes_estimate": int(reference_basis_bytes),
                "max_worker_candidate_basis_bytes_estimate": int(max_worker_candidate_basis_bytes),
                "max_worker_reference_basis_bytes_estimate": int(max_worker_reference_basis_bytes),
                "max_worker_basis_bytes_estimate": int(max_worker_basis_bytes),
            }
        )
    return entries


def _aligned_cohort_pressure_breakdown(
    request: OlapQueryRequest,
    *,
    boundaries: list[BoundarySummary],
    manifest_pressure: dict[str, Any],
    worker_memory_mb: int,
    factor: int,
    cohort_shard_count: int,
) -> dict[str, Any] | None:
    if not _has_only_aligned_queries(request) or any(query == "aq_compare" for query in request.queries):
        return None
    pressure_table = pressure_table_from_manifest(request, boundaries, manifest_pressure)
    max_basis_rows = max((atom.estimated_basis_rows for atom in pressure_table.atoms), default=0)
    if max_basis_rows <= 0:
        return {
            "enabled": False,
            "reason": "no_estimated_basis_rows",
        }
    basis_context = _aligned_basis_context(
        request,
        manifest_pressure=manifest_pressure,
        pressure_table=pressure_table,
    )
    row_width = int(basis_context["row_width_bytes"])
    max_atom_basis_bytes = int(basis_context["basis_bytes"])
    entries = _aligned_query_cohort_pressure_entries(
        request,
        total_basis_bytes=max_atom_basis_bytes,
        cohort_shard_count=cohort_shard_count,
        distinct_entity_count=int(basis_context["distinct_entity_count"]),
        basis_byte_source=str(basis_context["basis_byte_source"]),
        selectivity_safety_factor=float(basis_context["selectivity_safety_factor"]),
    )
    if not entries:
        return {
            "enabled": False,
            "reason": "no_candidate_keys",
        }
    selected = max(entries, key=lambda item: float(item["basis_fraction"]))
    memory_pressure_scale = _model_memory_pressure_scale(request)
    max_worker_basis_bytes = int(selected["max_worker_basis_bytes_estimate"])
    predicted_peak_mb = (
        max_worker_basis_bytes
        * max(1, int(factor))
        * memory_pressure_scale
    ) / (1024 * 1024)
    return {
        "enabled": True,
        "pressure_basis": manifest_pressure.get("pressure_basis"),
        "row_width_bytes": row_width,
        "max_atom_basis_rows": max_basis_rows,
        "max_atom_basis_bytes_estimate": max_atom_basis_bytes,
        "full_atom_basis_bytes_estimate": int(basis_context["full_basis_bytes"]),
        "basis_byte_source": basis_context["basis_byte_source"],
        "distinct_entity_count_for_estimate": int(basis_context["distinct_entity_count"]),
        "selectivity_safety_factor": float(basis_context["selectivity_safety_factor"]),
        "worker_memory_mb": int(worker_memory_mb),
        "memory_target_mb": float(worker_memory_mb) * 0.85,
        "working_set_factor": int(factor),
        "memory_pressure_scale": memory_pressure_scale,
        "selected_cohort_shard_count": max(1, int(cohort_shard_count)),
        "max_worker_basis_bytes_estimate": max_worker_basis_bytes,
        "max_worker_predicted_peak_memory_mb": predicted_peak_mb,
        "binding_query_name": selected["query_name"],
        "queries": entries,
    }


def _aligned_pressure_shard_count(
    request: OlapQueryRequest,
    *,
    boundaries: list[BoundarySummary] | None,
    manifest_pressure: dict[str, Any] | None,
    worker_memory_mb: int | None,
    factor: int | None,
    max_shard_count: int,
) -> int:
    if max_shard_count <= 1 or boundaries is None or manifest_pressure is None:
        return 1
    if not manifest_pressure.get("enabled", False):
        return 1
    pressure_table = pressure_table_from_manifest(request, boundaries, manifest_pressure)
    max_basis_rows = max((atom.estimated_basis_rows for atom in pressure_table.atoms), default=0)
    if max_basis_rows <= 0:
        return 1
    memory = int(worker_memory_mb or request.memory_budget_mb or choose_worker_memory_mb(request))
    working_set_factor = int(factor or _carrier_working_set_factor(request))
    memory_pressure_scale = _model_memory_pressure_scale(request)
    basis_context = _aligned_basis_context(
        request,
        manifest_pressure=manifest_pressure,
        pressure_table=pressure_table,
    )
    total_basis_bytes = int(basis_context["basis_bytes"])
    if total_basis_bytes <= 0:
        return 1
    target_mb = memory * 0.85
    for shard_count in range(1, max_shard_count + 1):
        entries = _aligned_query_cohort_pressure_entries(
            request,
            total_basis_bytes=total_basis_bytes,
            cohort_shard_count=shard_count,
            distinct_entity_count=int(basis_context["distinct_entity_count"]),
            basis_byte_source=str(basis_context["basis_byte_source"]),
            selectivity_safety_factor=float(basis_context["selectivity_safety_factor"]),
        )
        if not entries:
            return 1
        selected = max(entries, key=lambda item: float(item["max_worker_basis_bytes_estimate"]))
        predicted_peak_mb = (
            int(selected["max_worker_basis_bytes_estimate"])
            * working_set_factor
            * memory_pressure_scale
        ) / (1024 * 1024)
        if predicted_peak_mb <= target_mb:
            return shard_count
    return max_shard_count


def choose_cohort_shard_count(
    request: OlapQueryRequest,
    *,
    boundaries: list[BoundarySummary] | None = None,
    manifest_pressure: dict[str, Any] | None = None,
    worker_memory_mb: int | None = None,
    factor: int | None = None,
) -> int:
    options = request.query_options or {}
    explicit = options.get("cohort_shard_count")
    if explicit is not None:
        return max(1, int(explicit))
    if not _has_aligned_query(request):
        return 1
    if not _has_only_aligned_queries(request):
        return 1
    if any(query == "aq_compare" for query in request.queries):
        return 1
    candidate_count = _aligned_candidate_count(request)
    max_shard_count = min(16, max(1, candidate_count))
    candidate_count_shards = 1 if candidate_count <= 64 else min(max_shard_count, max(1, ceil(candidate_count / 256)))
    pressure_shards = _aligned_pressure_shard_count(
        request,
        boundaries=boundaries,
        manifest_pressure=manifest_pressure,
        worker_memory_mb=worker_memory_mb,
        factor=factor,
        max_shard_count=max_shard_count,
    )
    return min(max_shard_count, max(1, candidate_count_shards, pressure_shards))


def choose_worker_memory_mb(request: OlapQueryRequest) -> int:
    options = request.query_options or {}
    explicit = options.get("worker_memory_mb")
    if explicit is not None:
        return int(explicit)
    if request.memory_budget_mb is not None:
        return int(request.memory_budget_mb)
    if (
        _planner_profile(request) == "latency"
        and _uses_carrier_replay(request)
        and _merge_output_pressure(request) >= 8
    ):
        return 5120
    return 3072


def _manifest_stats_enabled(request: OlapQueryRequest) -> bool:
    options = request.query_options or {}
    return options.get("planner_use_manifest_stats", True) is not False


def _projected_input_bytes_enabled(request: OlapQueryRequest) -> bool:
    options = request.query_options or {}
    return options.get("planner_use_projected_input_bytes", True) is not False


def _safe_path_size(path: str) -> int:
    # path_getsize raises for missing objects (404 ClientError / OSError), so a
    # single HEAD doubles as the existence probe.
    try:
        return path_getsize(path)
    except Exception:
        return 0


def _boundary_manifest_bytes(request: OlapQueryRequest, boundary: BoundarySummary) -> int:
    files, _ = _boundary_input_files(request, boundary)
    return sum(_safe_path_size(path) for path in files)


def _boundary_input_files(request: OlapQueryRequest, boundary: BoundarySummary) -> tuple[list[str], str]:
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    data_path = dataset_spec.dedup_data_path
    form = request.cold_tier_form
    if form == "interval":
        return (
            get_interval_files(
                boundary.start,
                boundary.end,
                data_path,
                pk_shard=boundary.pk_shard,
                pk_shard_count=boundary.pk_shard_count,
            ),
            "closed_interval_atom_files",
        )
    if form == "interval_duration":
        return get_interval_duration_files(boundary.start, boundary.end, data_path), "duration_interval_atom_files"
    if form == "scd2":
        return get_scd2_source_files(boundary.start, boundary.end, data_path), "scd2_source_prefix_files"
    if form == "scd2_duration":
        return get_scd2_source_files(boundary.start, boundary.end, data_path), "scd2_duration_source_prefix_files"
    if form == "interval_open":
        ap_file, interval_files = get_open_interval_files(boundary.start, boundary.end, data_path)
        return [ap_file, *interval_files], "open_interval_plus_boundary_state_files"
    if form == "interval_partitioned":
        ap_files, cp_files = get_interval_partitioned_files(boundary.start, boundary.end, data_path)
        return [*ap_files, *cp_files], "partitioned_interval_atom_files"

    anchor_file, carry_in_cps, in_range_cps = get_required_file_groups(
        boundary.start,
        boundary.end,
        data_path,
    )
    in_range_aps = get_in_range_anchor_files(
        boundary.start,
        boundary.end,
        data_path,
    ) if request.use_anchor_points else []
    carry_files = (
        [anchor_file, *carry_in_cps]
        if request.use_anchor_points
        else get_cp_only_carry_in_files(boundary.start, data_path)
    )
    return [*carry_files, *in_range_cps, *in_range_aps], "change_point_anchor_files"


def _query_option_dict(request: OlapQueryRequest, query_name: str) -> dict[str, Any]:
    options = request.query_options or {}
    payload = options.get(query_name) if isinstance(options.get(query_name), dict) else {}
    return dict(payload)


def _predicate_column(
    request: OlapQueryRequest,
    query_spec: Any,
    query_name: str,
    side: str,
    *,
    default_column: str,
) -> str:
    query_options = _query_option_dict(request, query_name)
    side_options = query_options.get(side) if isinstance(query_options.get(side), dict) else {}
    return str(side_options.get("column", default_column))


def _interval_projection_columns(request: OlapQueryRequest) -> set[str] | None:
    """Return physical INTERVAL columns the worker will read, or None to fall back.

    This mirrors the named-query column choices used by the worker well enough
    for pressure sizing. Unknown/custom logical plans fall back to full-file
    bytes so the planner does not under-count a projected working set.
    """
    if request.logical_plan is not None:
        return None
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    columns: set[str] = set(dataset_spec.pk_columns)
    columns.update({"From", "To"})
    for query_name in request.queries:
        if query_name == "q1":
            query_options = _query_option_dict(request, "q1")
            columns.add(str(query_options.get("column", query_spec.selection_column)))
        elif query_name == "q2":
            query_options = _query_option_dict(request, "q2")
            columns.add(str(query_options.get("value_column", query_spec.aggregation_value_column)))
            requested_groups = query_options.get("group_columns")
            if requested_groups:
                columns.update(str(column) for column in requested_groups)
            else:
                columns.add(query_spec.group_column)
            where_payload = query_options.get("where")
            if isinstance(where_payload, dict):
                columns.add(str(where_payload["column"]))
        elif query_name in {"q3_i", "q3_u", "q3_d"}:
            columns.add(
                _predicate_column(
                    request,
                    query_spec,
                    query_name,
                    "left",
                    default_column=query_spec.selection_column,
                )
            )
            columns.add(
                _predicate_column(
                    request,
                    query_spec,
                    query_name,
                    "right",
                    default_column=query_spec.secondary_condition_column,
                )
            )
        elif query_name == "q4":
            query_options = _query_option_dict(request, "q4")
            columns.add(str(query_options.get("value_column", query_spec.aggregation_value_column)))
            if query_options.get("group_literal_value") is None:
                columns.add(str(query_options.get("group_column", query_spec.group_column)))
        elif query_name in {"aq_compare", "aq_count", "aq_winner", "aq_topk"}:
            query_options = _query_option_dict(request, query_name)
            value_column = query_options.get("value_column")
            if value_column is None:
                return None
            columns.add(str(value_column))
        else:
            return None
    return columns


def _column_compressed_bytes_from_pressure(pressure: dict[str, Any]) -> dict[str, int] | None:
    raw = (
        pressure.get("interval_column_compressed_bytes")
        or pressure.get("column_compressed_bytes")
        or pressure.get("parquet_column_compressed_bytes")
    )
    if not isinstance(raw, dict):
        return None
    result: dict[str, int] = {}
    for column, value in raw.items():
        if isinstance(value, dict):
            value = value.get("compressed_bytes")
        if value is None:
            continue
        result[str(column)] = int(value)
    return result or None


def _distinct_entity_count_from_pressure(pressure: dict[str, Any]) -> int:
    for key in (
        "interval_distinct_entity_count",
        "distinct_entity_count",
        "entity_count",
        "interval_entity_count",
        "entity_key_count",
        "pk_distinct_entity_count",
    ):
        value = pressure.get(key)
        if value is None:
            continue
        if isinstance(value, dict):
            values = [int(item) for item in value.values() if item is not None]
            return min(values, default=0)
        return int(value)
    return 0


def _boundary_interval_projected_pressure(
    request: OlapQueryRequest,
    boundary: BoundarySummary,
    *,
    physical_pk_shard_count: int,
) -> dict[str, Any] | None:
    if request.cold_tier_form != "interval" or physical_pk_shard_count > 1:
        return None
    if not _projected_input_bytes_enabled(request):
        return None
    projected_columns = _interval_projection_columns(request)
    if not projected_columns:
        return None
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    layout = load_cold_layout(dataset_spec.dedup_data_path)
    if not layout.is_explicit:
        return None
    start_dt = _parse_day(boundary.start)
    end_dt = _parse_day(boundary.end)
    projected_bytes = 0
    period_count = 0
    distinct_entity_counts: list[int] = []
    for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=False):
        pressure = period.pressure if isinstance(period.pressure, dict) else {}
        column_bytes = _column_compressed_bytes_from_pressure(pressure)
        if not column_bytes:
            return None
        missing = sorted(column for column in projected_columns if column not in column_bytes)
        if missing:
            return {
                "projected_bytes_available": False,
                "projected_missing_columns": missing,
            }
        projected_bytes += sum(column_bytes[column] for column in projected_columns)
        distinct_entity_count = _distinct_entity_count_from_pressure(pressure)
        if distinct_entity_count > 0:
            distinct_entity_counts.append(distinct_entity_count)
        period_count += 1
    if period_count == 0:
        return None
    result = {
        "projected_bytes_available": True,
        "projected_bytes": projected_bytes,
        "projected_columns": sorted(projected_columns),
        "projected_period_count": period_count,
        "projected_byte_basis": "interval_column_compressed_bytes",
    }
    if len(distinct_entity_counts) == period_count:
        result["interval_distinct_entity_count"] = min(distinct_entity_counts)
    return result


def _boundary_input_pressure_entry(
    request: OlapQueryRequest,
    boundary: BoundarySummary,
) -> tuple[dict[str, Any], str]:
    files, pressure_basis = _boundary_input_files(request, boundary)
    physical_pk_shard_count = 1
    max_physical_pk_shard_bytes = 0
    if request.cold_tier_form == "interval":
        dataset_spec = resolve_dataset_spec_with_override(
            request.dataset,
            dedup_data_path=request.cold_root_override,
        )
        physical_pk_shard_count = get_interval_physical_pk_shard_count(
            boundary.start,
            boundary.end,
            dataset_spec.dedup_data_path,
        )
        if physical_pk_shard_count > 1:
            shard_bytes: list[int] = []
            for shard in range(physical_pk_shard_count):
                shard_files = get_interval_files(
                    boundary.start,
                    boundary.end,
                    dataset_spec.dedup_data_path,
                    pk_shard=shard,
                    pk_shard_count=physical_pk_shard_count,
                )
                shard_bytes.append(sum(_safe_path_size(path) for path in shard_files))
            max_physical_pk_shard_bytes = max(shard_bytes, default=0)
    projected_pressure = _boundary_interval_projected_pressure(
        request,
        boundary,
        physical_pk_shard_count=physical_pk_shard_count,
    )
    entry = {
        "ap_period": boundary.ap_period,
        "start": boundary.start,
        "end": boundary.end,
        "bytes": sum(_safe_path_size(path) for path in files),
        "file_count": len(files),
        "physical_pk_shard_count": physical_pk_shard_count,
        "max_physical_pk_shard_bytes": max_physical_pk_shard_bytes,
    }
    if projected_pressure:
        entry.update(projected_pressure)
    return (
        entry,
        pressure_basis,
    )


def estimate_input_pressure(
    request: OlapQueryRequest,
    boundaries: list[BoundarySummary],
) -> dict[str, Any]:
    """Estimate per-boundary bytes using the source files read by the request form."""
    if not _manifest_stats_enabled(request):
        return {"enabled": False}
    # Per-boundary file-size probes are independent S3 HEAD/LIST calls; running
    # them serially dominates submit latency at wide windows (e.g. ~24 HEADs for
    # a 12-month monthly plan). Fan them out across threads. executor.map keeps
    # boundary order, so the pressure values and pressure_basis are identical to
    # the serial computation -- this is a pure I/O-latency optimization.
    if len(boundaries) <= 1:
        entries_and_basis = [_boundary_input_pressure_entry(request, boundary) for boundary in boundaries]
    else:
        with ThreadPoolExecutor(max_workers=min(16, len(boundaries))) as executor:
            entries_and_basis = list(
                executor.map(lambda boundary: _boundary_input_pressure_entry(request, boundary), boundaries)
            )
    boundary_bytes = [entry for entry, _ in entries_and_basis]
    pressure_basis = entries_and_basis[0][1] if entries_and_basis else request.cold_tier_form
    physical_piece_bytes = [
        int(entry.get("max_physical_pk_shard_bytes", 0) or 0)
        for entry in boundary_bytes
        if int(entry.get("physical_pk_shard_count", 1) or 1) > 1
    ]
    max_bytes = max(physical_piece_bytes, default=0) if physical_piece_bytes else max(
        (entry["bytes"] for entry in boundary_bytes),
        default=0,
    )
    total_bytes = sum(entry["bytes"] for entry in boundary_bytes)
    projected_entries = [
        int(entry.get("projected_bytes", 0) or 0)
        for entry in boundary_bytes
        if entry.get("projected_bytes_available") is True
    ]
    projected_complete = bool(boundary_bytes) and len(projected_entries) == len(boundary_bytes) and not physical_piece_bytes
    max_projected_bytes = max(projected_entries, default=0) if projected_complete else 0
    total_projected_bytes = sum(projected_entries) if projected_complete else 0
    distinct_entity_counts = [
        int(entry.get("interval_distinct_entity_count", 0) or 0)
        for entry in boundary_bytes
        if int(entry.get("interval_distinct_entity_count", 0) or 0) > 0
    ]
    physical_shard_counts = [
        int(entry.get("physical_pk_shard_count", 1) or 1)
        for entry in boundary_bytes
    ]
    result = {
        "enabled": True,
        "input_form": request.cold_tier_form,
        "pressure_basis": pressure_basis,
        "boundary_bytes": boundary_bytes,
        "max_boundary_bytes": max_bytes,
        "total_bytes": total_bytes,
        "max_boundary_projected_bytes": max_projected_bytes,
        "total_projected_bytes": total_projected_bytes,
        "projected_byte_basis": (
            "interval_column_compressed_bytes" if max_projected_bytes else None
        ),
        "max_physical_pk_shard_count": max(physical_shard_counts, default=1),
        "max_physical_pk_shard_bytes": max(physical_piece_bytes, default=0),
    }
    if len(distinct_entity_counts) == len(boundary_bytes):
        result["min_boundary_distinct_entity_count"] = min(distinct_entity_counts)
        result["max_boundary_distinct_entity_count"] = max(distinct_entity_counts)
    return result


def estimate_manifest_pressure(
    request: OlapQueryRequest,
    boundaries: list[BoundarySummary],
) -> dict[str, Any]:
    """Compatibility wrapper for older tests and scripts."""
    return estimate_input_pressure(request, boundaries)


def _apply_scd2_input_pressure_manifest(
    request: OlapQueryRequest,
    atom_manifest_pressure: dict[str, Any],
) -> dict[str, Any]:
    """Inject SCD2 materialized basis (active overlap rows) from the offline manifest.

    SCD2 scan grows with history while the active overlap per time-atom stays
    bounded, so the planner must size worker peak from overlap rows rather than
    scan bytes. The ``vivace_input_pressure.json`` manifest is required for SCD2
    plans: a missing or stale manifest raises a preflight error unless the caller
    sets ``planner_allow_missing_input_pressure_manifest`` to fall back to the
    scan-based basis.
    """
    if request.cold_tier_form != "scd2":
        return atom_manifest_pressure
    # Imported lazily: the input-pressure manifest helper lives under cold_tier
    # (offline materialization), which is excluded from the runtime Lambda
    # packages. Only SCD2 plans need it. When the package is absent (deployed
    # coordinator), fall back to the scan-prefix basis: the SCD2 frame-scale
    # working-set factor already collapses SCD2 to shard1 from the scan estimate,
    # so the manifest is a refinement rather than a hard requirement at runtime.
    try:
        from vivace_olap.cold_tier.input_pressure_manifest import (
            INPUT_PRESSURE_MANIFEST_FILENAME,
            input_pressure_manifest_staleness,
            load_input_pressure_manifest,
        )
    except ImportError:
        return {**atom_manifest_pressure, "pressure_basis": "scd2_source_prefix_files_no_cold_tier_pkg"}

    options = request.query_options or {}
    allow_missing = bool(options.get("planner_allow_missing_input_pressure_manifest", False))
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    root = dataset_spec.dedup_data_path
    manifest = load_input_pressure_manifest(root)
    if manifest is None:
        if allow_missing:
            return {**atom_manifest_pressure, "pressure_basis": "scd2_source_prefix_files_no_manifest"}
        raise ValueError(
            f"SCD2 plan for dataset '{request.dataset}' requires an input-pressure manifest "
            f"({INPUT_PRESSURE_MANIFEST_FILENAME}) under {root}. Generate it with "
            f"`uv run python -m vivace_olap.cold_tier.input_pressure_manifest --dataset {request.dataset}`, "
            "or set query_options.planner_allow_missing_input_pressure_manifest=true."
        )
    stale, reason = input_pressure_manifest_staleness(manifest, root)
    if stale and not allow_missing:
        raise ValueError(
            f"SCD2 input-pressure manifest under {root} is stale: {reason}. Regenerate it with "
            f"`uv run python -m vivace_olap.cold_tier.input_pressure_manifest --dataset {request.dataset}`, "
            "or set query_options.planner_allow_missing_input_pressure_manifest=true."
        )
    atom_pressure = [atom for atom in (manifest.get("atom_pressure") or []) if isinstance(atom, dict)]
    boundary_basis_rows = [
        {
            "start": atom.get("start"),
            "end": atom.get("end"),
            "ap_period": atom.get("ap_period"),
            "active_overlap_rows": int(atom.get("active_overlap_rows", 0) or 0),
        }
        for atom in atom_pressure
    ]
    merged = {
        **atom_manifest_pressure,
        "enabled": True,
        "input_form": "scd2",
        "boundary_basis_rows": boundary_basis_rows,
        "row_width_bytes": int(manifest.get("row_width_bytes") or 0) or 128,
        "pressure_basis": "scd2_overlap_manifest",
        "input_pressure_manifest_generated_at": manifest.get("generated_at"),
        "input_pressure_manifest_stale": stale,
    }
    # If the runtime scan estimate is unavailable, fall back to the manifest scan
    # bytes so worker time/cost still see the SCD2 prefix scan.
    if not atom_manifest_pressure.get("boundary_bytes"):
        boundary_bytes = [
            {
                "start": atom.get("start"),
                "end": atom.get("end"),
                "ap_period": atom.get("ap_period"),
                "bytes": int(atom.get("scan_bytes", 0) or 0),
            }
            for atom in atom_pressure
        ]
        merged["boundary_bytes"] = boundary_bytes
        merged["max_boundary_bytes"] = max((entry["bytes"] for entry in boundary_bytes), default=0)
        merged["total_bytes"] = sum(entry["bytes"] for entry in boundary_bytes)
    return merged


def _pressure_group_target_bytes(request: OlapQueryRequest, *, worker_memory_mb: int, factor: int) -> int:
    options = request.query_options or {}
    explicit = options.get("pressure_group_target_bytes")
    if explicit is not None:
        return max(1, int(explicit))
    target_fraction = float(options.get("pressure_group_target_memory_fraction", 0.70))
    target_fraction = min(0.90, max(0.10, target_fraction))
    return max(1, int(worker_memory_mb * 1024 * 1024 * target_fraction / max(1, factor)))


def _boundary_bytes_by_key(manifest_pressure: dict[str, Any]) -> dict[tuple[str, str, str], int]:
    entries = manifest_pressure.get("boundary_bytes") or []
    result: dict[tuple[str, str, str], int] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        key = (str(entry.get("start")), str(entry.get("end")), str(entry.get("ap_period")))
        result[key] = int(entry.get("bytes", 0) or 0)
    return result


def pressure_group_boundaries(
    request: OlapQueryRequest,
    boundaries: list[BoundarySummary],
    manifest_pressure: dict[str, Any],
    *,
    strategy: str,
    base_strategy: str,
    worker_memory_mb: int,
    factor: int,
) -> tuple[list[BoundarySummary], dict[str, Any], dict[str, Any]]:
    if not _pressure_grouping_enabled(request, strategy=strategy) or base_strategy != "monthly" or len(boundaries) <= 1:
        grouping = {
            "enabled": False,
            "strategy": strategy,
            "base_strategy": base_strategy,
            "ap_atom_count": len(boundaries),
            "chunk_count": len(boundaries),
        }
        return boundaries, manifest_pressure, grouping

    options = request.query_options or {}
    target_bytes = _pressure_group_target_bytes(request, worker_memory_mb=worker_memory_mb, factor=factor)
    max_atoms = max(1, int(options.get("pressure_group_max_ap_atoms", 12)))
    bytes_by_key = _boundary_bytes_by_key(manifest_pressure)

    grouped: list[BoundarySummary] = []
    grouped_entries: list[dict[str, Any]] = []
    current: list[BoundarySummary] = []
    current_bytes = 0

    def _entry_bytes(boundary: BoundarySummary) -> int:
        return bytes_by_key.get((boundary.start, boundary.end, boundary.ap_period), 0)

    def _flush() -> None:
        nonlocal current, current_bytes
        if not current:
            return
        ap_period = current[0].ap_period if len(current) == 1 else f"{current[0].ap_period}..{current[-1].ap_period}"
        grouped_boundary = BoundarySummary(
            start=current[0].start,
            end=current[-1].end,
            ap_period=ap_period,
        )
        grouped.append(grouped_boundary)
        grouped_entries.append(
            {
                "ap_period": grouped_boundary.ap_period,
                "start": grouped_boundary.start,
                "end": grouped_boundary.end,
                "bytes": current_bytes,
                "ap_atoms": [boundary.ap_period for boundary in current],
                "ap_atom_count": len(current),
            }
        )
        current = []
        current_bytes = 0

    for boundary in boundaries:
        boundary_bytes = _entry_bytes(boundary)
        would_exceed_bytes = current and current_bytes + boundary_bytes > target_bytes
        would_exceed_atoms = current and len(current) >= max_atoms
        if would_exceed_bytes or would_exceed_atoms:
            _flush()
        current.append(boundary)
        current_bytes += boundary_bytes
    _flush()

    grouped_pressure = {
        **manifest_pressure,
        "boundary_bytes": grouped_entries,
        "max_boundary_bytes": max((entry["bytes"] for entry in grouped_entries), default=0),
        "total_bytes": sum(entry["bytes"] for entry in grouped_entries),
    }
    grouping = {
        "enabled": True,
        "strategy": strategy,
        "base_strategy": base_strategy,
        "target_bytes": target_bytes,
        "max_ap_atoms": max_atoms,
        "ap_atom_count": len(boundaries),
        "chunk_count": len(grouped),
        "groups": grouped_entries,
    }
    return grouped, grouped_pressure, grouping


def _candidate_pressure_grouped_chunk_count(
    request: OlapQueryRequest,
    *,
    ap_atom_boundaries: list[BoundarySummary],
    atom_manifest_pressure: dict[str, Any],
    base_strategy: str,
    worker_memory_mb: int,
) -> int:
    grouped, _, _ = pressure_group_boundaries(
        request,
        ap_atom_boundaries,
        atom_manifest_pressure,
        strategy="pressure_grouped",
        base_strategy=base_strategy,
        worker_memory_mb=worker_memory_mb,
        factor=_carrier_working_set_factor(request),
    )
    return len(grouped)


def choose_worker_memory_with_pressure(
    request: OlapQueryRequest,
    *,
    manifest_pressure: dict[str, Any],
) -> int:
    base_memory = choose_worker_memory_mb(request)
    options = request.query_options or {}
    if options.get("worker_memory_mb") is not None or request.memory_budget_mb is not None:
        return base_memory
    max_boundary_bytes = int(
        manifest_pressure.get("max_boundary_projected_bytes")
        or manifest_pressure.get("max_boundary_bytes", 0)
        or 0
    )
    if max_boundary_bytes >= 768 * 1024 * 1024:
        return max(base_memory, 10240)
    if max_boundary_bytes >= 192 * 1024 * 1024:
        return max(base_memory, 5120)
    carrier_pressure = estimate_carrier_working_set_mb(request, manifest_pressure=manifest_pressure)
    estimated_mb = float(carrier_pressure.get("estimated_mb", 0.0) or 0.0)
    if estimated_mb >= 7200:
        return max(base_memory, 10240)
    if estimated_mb >= 2600:
        return max(base_memory, 5120)
    return base_memory


def _candidate_id(*, strategy: str, worker_memory: int, pk_shards: int, cohort_shards: int) -> str:
    return f"{strategy}-w{worker_memory}-pk{pk_shards}-cohort{cohort_shards}"


def _rejection_summary(rejections: list[dict[str, Any]]) -> dict[str, Any]:
    by_reason: dict[str, int] = {}
    for rejection in rejections:
        reason = str(rejection.get("reason", "unknown"))
        by_reason[reason] = by_reason.get(reason, 0) + 1
    return {
        "count": len(rejections),
        "by_reason": by_reason,
        "items": rejections,
    }


def _predicted_direct_merge_target_bytes(merge_memory: int | None) -> int | None:
    if merge_memory is None:
        return None
    base = 48 * 1024 * 1024 if merge_memory <= 5120 else 96 * 1024 * 1024
    return base * 2


def _predicted_merge_policy(
    *,
    worker_count: int,
    predicted_carrier_bytes: int,
    merge_memory: int | None,
) -> dict[str, Any]:
    target_bytes = _predicted_direct_merge_target_bytes(merge_memory)
    if worker_count <= 1:
        return {
            "merge_policy": "no_merge_single_worker",
            "reason": "single_worker",
            "predicted_carrier_bytes": predicted_carrier_bytes,
            "direct_merge_target_bytes": target_bytes,
            "merge_memory_mb": merge_memory,
        }
    if target_bytes is not None and predicted_carrier_bytes <= target_bytes:
        return {
            "merge_policy": "direct_single_merge",
            "reason": "predicted_carrier_bytes_within_direct_merge_budget",
            "predicted_carrier_bytes": predicted_carrier_bytes,
            "direct_merge_target_bytes": target_bytes,
            "merge_memory_mb": merge_memory,
        }
    return {
        "merge_policy": "tree_fan_in",
        "reason": "predicted_carrier_bytes_exceed_direct_merge_budget",
        "predicted_carrier_bytes": predicted_carrier_bytes,
        "direct_merge_target_bytes": target_bytes,
        "merge_memory_mb": merge_memory,
    }


def _m7_merge_policy_name(predicted_merge_policy: dict[str, Any]) -> str:
    merge_policy = str(predicted_merge_policy.get("merge_policy") or "tree_fan_in")
    if merge_policy == "direct_single_merge":
        return "direct"
    if merge_policy == "no_merge_single_worker":
        return "none"
    return "tree_fan_in_4"


def _planner_selection_mode(request: OlapQueryRequest) -> str:
    options = request.query_options or {}
    mode = str(options.get("planner_selection_mode", "current")).lower()
    if mode not in {"current", "shadow", "model", "costed_operator", "v1_component", "component_v1", "model_guarded", "guarded_model", "pressure_regime", "certified_feasible", "forced_candidate", REFERENCE_PLANNER_MODE}:
        return "current"
    if mode == "guarded_model":
        return "model_guarded"
    if mode == "component_v1":
        return "v1_component"
    return "current" if mode == "shadow" else mode


def _reference_mode_requested(request: OlapQueryRequest) -> bool:
    return _planner_selection_mode(request) == REFERENCE_PLANNER_MODE


def _reference_override_violations(request: OlapQueryRequest) -> list[str]:
    violations: list[str] = []
    options = request.query_options or {}
    for key in sorted(REFERENCE_REJECTED_QUERY_OPTION_KEYS):
        if key in options:
            violations.append(f"query_options.{key}")
    if request.chunking_strategy is not None:
        violations.append("chunking_strategy")
    if request.memory_budget_mb is not None:
        violations.append("memory_budget_mb")
    if request.max_workers is not None:
        violations.append("max_workers")
    return violations


def _validate_reference_mode_request(request: OlapQueryRequest) -> None:
    if not _reference_mode_requested(request):
        return
    violations = _reference_override_violations(request)
    if violations:
        joined = ", ".join(violations)
        raise ValueError(
            f"{REFERENCE_PLANNER_MODE} rejects physical planner overrides: {joined}. "
            "Use planner_selection_mode=current/certified_feasible/model/model_guarded/pressure_regime for ablation axes."
        )


def _model_selection_requested(request: OlapQueryRequest) -> bool:
    return _planner_selection_mode(request) in {"certified_feasible", "model", "costed_operator", "v1_component", "model_guarded", "pressure_regime", "forced_candidate"}


def _guarded_model_latency_slack(request: OlapQueryRequest) -> float:
    options = request.query_options or {}
    return max(0.0, float(options.get("planner_guarded_latency_slack", 0.15)))


def _v1_component_latency_slack(request: OlapQueryRequest) -> float:
    options = request.query_options or {}
    return max(0.0, float(options.get("planner_v1_latency_slack", 0.25)))


def _guarded_model_memory_relaxation(request: OlapQueryRequest) -> float:
    options = request.query_options or {}
    return max(1.0, float(options.get("planner_guarded_memory_relaxation", 1.35)))


def _pressure_regime_high_shard_threshold(request: OlapQueryRequest) -> int:
    options = request.query_options or {}
    return max(2, int(options.get("planner_pressure_regime_high_shard_threshold", 8)))


def _pressure_regime_memory_relaxation(request: OlapQueryRequest) -> float:
    options = request.query_options or {}
    return max(1.0, float(options.get("planner_pressure_regime_memory_relaxation", 1.35)))


def _pressure_regime_min_worker_reduction(request: OlapQueryRequest) -> float:
    options = request.query_options or {}
    return min(0.95, max(0.0, float(options.get("planner_pressure_regime_min_worker_reduction", 0.25))))


def _model_worker_memory_tiers(request: OlapQueryRequest, *, current_worker_memory_mb: int) -> tuple[int, ...]:
    options = request.query_options or {}
    explicit = options.get("worker_memory_mb")
    if explicit is not None:
        return (max(1, int(explicit)),)
    configured = options.get("planner_worker_memory_tiers_mb")
    if isinstance(configured, list) and configured:
        return tuple(dict.fromkeys(max(1, int(value)) for value in configured))
    return (3072, 5120, 10240)


def _model_pk_shard_counts(request: OlapQueryRequest, *, current_shard_count: int) -> tuple[int, ...]:
    options = request.query_options or {}
    explicit = options.get("pk_shard_count")
    if explicit is not None:
        return (max(1, int(explicit)),)
    configured = options.get("planner_pk_shard_counts")
    if isinstance(configured, list) and configured:
        return tuple(dict.fromkeys(max(1, int(value)) for value in configured))
    if _has_only_aligned_queries(request):
        return (max(1, int(current_shard_count)),)
    return (1, 2, 4, 6, 8, 12)


def _model_cohort_shard_counts(request: OlapQueryRequest, *, current_cohort_shard_count: int) -> tuple[int, ...]:
    options = request.query_options or {}
    explicit = options.get("cohort_shard_count")
    if explicit is not None:
        return (max(1, int(explicit)),)
    configured = options.get("planner_cohort_shard_counts")
    if isinstance(configured, list) and configured:
        return tuple(dict.fromkeys(max(1, int(value)) for value in configured))
    if _has_only_aligned_queries(request):
        max_shard_count = min(16, max(1, _aligned_candidate_count(request)))
        defaults = (1, 2, 4, 8, 12, 16)
        return tuple(
            dict.fromkeys(
                value
                for value in (max(1, int(current_cohort_shard_count)), *defaults)
                if value <= max_shard_count
            )
        )
    return (current_cohort_shard_count,)


def _model_ap_grouping_policies(request: OlapQueryRequest) -> tuple[str, ...]:
    return _model_string_axis(
        request,
        "planner_ap_grouping_policies",
        allowed={"none", "byte_bounded"},
        default=("none",),
    )


def _model_string_axis(
    request: OlapQueryRequest,
    option_name: str,
    *,
    allowed: set[str],
    default: tuple[str, ...],
) -> tuple[str, ...]:
    options = request.query_options or {}
    configured = options.get(option_name)
    if configured is None:
        return default
    values = [configured] if isinstance(configured, str) else configured
    if not isinstance(values, list) or not values:
        raise ValueError(f"{option_name} must be a non-empty string or list")
    parsed = tuple(dict.fromkeys(str(value) for value in values))
    invalid = [value for value in parsed if value not in allowed]
    if invalid:
        raise ValueError(f"{option_name} contains unsupported values: {invalid}")
    return parsed


def _model_merge_policies(request: OlapQueryRequest) -> tuple[str, ...]:
    return _model_string_axis(
        request,
        "planner_merge_policies",
        allowed={"direct", "tree_fan_in_4", "tree_fan_in_8"},
        default=("direct", "tree_fan_in_4", "tree_fan_in_8"),
    )


def _model_transport_policies(request: OlapQueryRequest) -> tuple[str, ...]:
    return _model_string_axis(
        request,
        "planner_transport_policies",
        allowed={"direct_payload", "s3_exchange"},
        default=("s3_exchange",),
    )


def _model_strategies(request: OlapQueryRequest) -> tuple[str, ...]:
    return _model_string_axis(
        request,
        "planner_strategies",
        allowed={"single", "monthly", "pressure_grouped"},
        default=("single", "monthly", "pressure_grouped"),
    )


def _model_memory_pressure_scale(request: OlapQueryRequest) -> float:
    options = request.query_options or {}
    return max(0.01, float(options.get("planner_candidate_memory_pressure_scale", 1.0)))


def _select_m7_candidate_for_mode(
    request: OlapQueryRequest,
    candidates: list[Any],
    *,
    current_candidate_id: str,
):
    mode = _planner_selection_mode(request)
    if mode == "forced_candidate":
        options = request.query_options or {}
        forced_id = str(options.get("planner_force_candidate_id") or "")
        candidate = next((item for item in candidates if item.candidate_id == forced_id), None)
        if candidate is None:
            raise ValueError(f"planner_force_candidate_id not found in candidate surface: {forced_id}")
        if not candidate.feasibility.feasible:
            reasons = ",".join(candidate.feasibility.reject_reasons)
            raise ValueError(f"planner_force_candidate_id is infeasible: {forced_id}; reasons={reasons}")
        if candidate.merge_policy not in {"direct", "none"}:
            raise ValueError(
                f"planner_force_candidate_id requires unsupported runtime merge policy: {forced_id}; "
                f"merge_policy={candidate.merge_policy}"
            )
        if candidate.transport_policy != "s3_exchange":
            raise ValueError(
                f"planner_force_candidate_id requires unsupported runtime transport policy: {forced_id}; "
                f"transport_policy={candidate.transport_policy}"
            )
        return candidate
    if mode == "model_guarded":
        return select_guarded_model_candidate(
            candidates,
            current_candidate_id=current_candidate_id,
            latency_slack=_guarded_model_latency_slack(request),
            max_worker_memory_relaxation=_guarded_model_memory_relaxation(request),
        )
    if mode == "costed_operator":
        return select_costed_operator_candidate(
            candidates,
            current_candidate_id=current_candidate_id,
            latency_slack=_guarded_model_latency_slack(request),
        )
    if mode == "v1_component":
        return select_v1_component_candidate(
            candidates,
            current_candidate_id=current_candidate_id,
            latency_slack=_v1_component_latency_slack(request),
        )
    if mode == "pressure_regime":
        return select_pressure_regime_candidate(
            candidates,
            current_candidate_id=current_candidate_id,
            high_shard_threshold=_pressure_regime_high_shard_threshold(request),
            max_worker_memory_relaxation=_pressure_regime_memory_relaxation(request),
            min_worker_count_reduction=_pressure_regime_min_worker_reduction(request),
        )
    if mode == "certified_feasible":
        return select_certified_feasible_candidate(
            candidates,
            current_candidate_id=current_candidate_id,
        )
    return select_model_candidate(candidates, current_candidate_id=current_candidate_id)


def _planner_decision(
    request: OlapQueryRequest,
    *,
    strategy: str,
    base_strategy: str,
    applied_model_candidate_id: str | None,
    original_current_m7_candidate_id: str | None,
    preselection_m7_candidates: list[Any] | None,
    preselection_model_candidate_id: str | None,
    ap_atom_boundaries: list[BoundarySummary],
    atom_manifest_pressure: dict[str, Any],
    boundaries: list[BoundarySummary],
    manifest_pressure: dict[str, Any],
    carrier_pressure: dict[str, Any],
    ap_grouping: dict[str, Any],
    worker_memory: int,
    pk_shard_count: int,
    cohort_shard_count: int,
    merge_memory: int | None,
    merge_task_count: int,
    exactness_certificate: ExactnessCertificate | None,
    final_axis_exactness_certificate: ExactnessCertificate | None,
    axis_exactness_adjustment: dict[str, Any] | None,
    candidate_exactness_check: Any | None,
    uncertified_single_worker_fallback: bool,
) -> dict[str, Any]:
    """Build a shadow planner decision object without changing behavior yet."""
    estimated_peak_mb = float(carrier_pressure.get("estimated_mb", 0.0) or 0.0)
    max_boundary_bytes = int(manifest_pressure.get("max_boundary_bytes", 0) or 0)
    sizing_boundary_bytes = int(carrier_pressure.get("sizing_boundary_bytes", max_boundary_bytes) or 0)
    max_boundary_projected_bytes = int(manifest_pressure.get("max_boundary_projected_bytes", 0) or 0)
    total_bytes = int(manifest_pressure.get("total_bytes", 0) or 0)
    factor = int(carrier_pressure.get("factor", 1) or 1)
    predicted_working_set_bytes = int(sizing_boundary_bytes * factor)
    pressure_table = pressure_table_from_manifest(request, ap_atom_boundaries, atom_manifest_pressure)
    predicted_carrier_bytes = int(pressure_table.total_estimated_carrier_bytes)
    worker_count = len(boundaries) * pk_shard_count * cohort_shard_count
    aligned_cohort_pressure = _aligned_cohort_pressure_breakdown(
        request,
        boundaries=boundaries,
        manifest_pressure=manifest_pressure,
        worker_memory_mb=worker_memory,
        factor=factor,
        cohort_shard_count=cohort_shard_count,
    )
    predicted_merge_policy = _predicted_merge_policy(
        worker_count=worker_count,
        predicted_carrier_bytes=predicted_carrier_bytes,
        merge_memory=merge_memory,
    )
    current_m7_merge_policy = _m7_merge_policy_name(predicted_merge_policy)
    current_m7_cohort_shard_count = max(1, int(cohort_shard_count))
    selected_candidate_id = _candidate_id(
        strategy=strategy,
        worker_memory=worker_memory,
        pk_shards=pk_shard_count,
        cohort_shards=cohort_shard_count,
    )
    candidates: list[dict[str, Any]] = [
        {
            "candidate_id": selected_candidate_id,
            "selected": True,
            "strategy": strategy,
            "base_strategy": base_strategy,
            "worker_memory_mb": worker_memory,
            "merge_memory_mb": merge_memory,
            "pk_shard_count": pk_shard_count,
            "cohort_shard_count": cohort_shard_count,
            "chunk_count": len(boundaries),
            "worker_task_count": worker_count,
            "predicted_peak_memory_mb": estimated_peak_mb,
            "predicted_carrier_bytes": predicted_carrier_bytes,
            "predicted_merge_policy": predicted_merge_policy,
            "aligned_cohort_pressure": aligned_cohort_pressure,
        }
    ]
    rejections: list[dict[str, Any]] = []

    shadow_strategy = "single" if strategy != "single" else "monthly"
    shadow_boundaries = plan_boundaries(request.start, request.end, strategy=shadow_strategy)
    shadow_peak_mb = (total_bytes * factor) / (1024 * 1024) if shadow_strategy == "single" else estimated_peak_mb
    shadow_candidate = {
        "candidate_id": _candidate_id(
            strategy=shadow_strategy,
            worker_memory=worker_memory,
            pk_shards=1,
            cohort_shards=cohort_shard_count,
        ),
        "selected": False,
        "strategy": shadow_strategy,
        "base_strategy": _boundary_atom_strategy(shadow_strategy),
        "worker_memory_mb": worker_memory,
        "merge_memory_mb": merge_memory,
        "pk_shard_count": 1,
        "cohort_shard_count": cohort_shard_count,
        "chunk_count": len(shadow_boundaries),
        "predicted_peak_memory_mb": shadow_peak_mb,
        "predicted_carrier_bytes": int((total_bytes if shadow_strategy == "single" else max_boundary_bytes) * factor),
    }
    shadow_candidate["predicted_merge_policy"] = _predicted_merge_policy(
        worker_count=int(shadow_candidate["chunk_count"]) * int(shadow_candidate["pk_shard_count"]) * int(shadow_candidate["cohort_shard_count"]),
        predicted_carrier_bytes=int(shadow_candidate["predicted_carrier_bytes"]),
        merge_memory=merge_memory,
    )
    if shadow_peak_mb > 10240 * 0.95:
        rejections.append({
            **shadow_candidate,
            "reason": "predicted_peak_memory_exceeds_max_tier",
        })
    else:
        candidates.append(shadow_candidate)

    if pk_shard_count > 1:
        no_shard_candidate = {
            "candidate_id": _candidate_id(
                strategy=strategy,
                worker_memory=worker_memory,
                pk_shards=1,
                cohort_shards=cohort_shard_count,
            ),
            "selected": False,
            "strategy": strategy,
            "base_strategy": base_strategy,
            "worker_memory_mb": worker_memory,
            "merge_memory_mb": merge_memory,
            "pk_shard_count": 1,
            "cohort_shard_count": cohort_shard_count,
            "chunk_count": len(boundaries),
            "worker_task_count": len(boundaries) * cohort_shard_count,
            "predicted_peak_memory_mb": estimated_peak_mb,
            "predicted_carrier_bytes": predicted_carrier_bytes,
        }
        no_shard_candidate["predicted_merge_policy"] = _predicted_merge_policy(
            worker_count=int(no_shard_candidate["worker_task_count"]),
            predicted_carrier_bytes=predicted_carrier_bytes,
            merge_memory=merge_memory,
        )
        if estimated_peak_mb > worker_memory * 0.95:
            rejections.append({
                **no_shard_candidate,
                "reason": "predicted_peak_memory_exceeds_selected_worker_tier",
            })
        else:
            candidates.append(no_shard_candidate)

    decision = {
        "version": 1,
        "mode": "shadow",
        "candidate_count": len(candidates) + len(rejections),
        "selected_candidate_id": selected_candidate_id,
        "objective_profile": _planner_profile(request),
        "predicted_latency_s": None,
        "predicted_cost_usd": None,
        "predicted_peak_memory_mb": estimated_peak_mb,
        "predicted_working_set_bytes": predicted_working_set_bytes,
        "predicted_carrier_bytes": predicted_carrier_bytes,
        "predicted_merge_policy": predicted_merge_policy,
        "aligned_cohort_pressure": aligned_cohort_pressure,
        "reducer_plan": {
            "expected_reducer_count": int(merge_task_count),
            "merge_task_count": int(merge_task_count),
            "merge_memory_mb": merge_memory,
            "predicted_merge_policy": predicted_merge_policy,
        },
        "input_pressure": {
            "input_form": manifest_pressure.get("input_form", request.cold_tier_form),
            "pressure_basis": manifest_pressure.get("pressure_basis"),
            "max_boundary_bytes": max_boundary_bytes,
            "max_boundary_projected_bytes": max_boundary_projected_bytes,
            "sizing_boundary_bytes": sizing_boundary_bytes,
            "sizing_byte_basis": carrier_pressure.get("sizing_byte_basis"),
            "total_bytes": total_bytes,
            "total_projected_bytes": manifest_pressure.get("total_projected_bytes", 0),
            "min_boundary_distinct_entity_count": manifest_pressure.get("min_boundary_distinct_entity_count"),
            "max_boundary_distinct_entity_count": manifest_pressure.get("max_boundary_distinct_entity_count"),
            "boundary_count": len(manifest_pressure.get("boundary_bytes") or []),
        },
        "ap_grouping": ap_grouping,
        "prediction_status": "shadow_uncalibrated_latency_cost",
        "selected_reasons": [
            f"strategy={strategy}",
            f"base_strategy={base_strategy}",
            f"time_atom_grouping_enabled={ap_grouping.get('enabled')}",
            f"worker_memory_mb={worker_memory}",
            f"pk_shard_count={pk_shard_count}",
            f"cohort_shard_count={cohort_shard_count}",
            f"carrier_estimated_working_set_mb={estimated_peak_mb}",
            f"carrier_sizing_byte_basis={carrier_pressure.get('sizing_byte_basis')}",
            f"expected_reducer_count={merge_task_count}",
        ],
        "candidates": candidates,
        "rejected_candidate_summary": _rejection_summary(rejections),
        "rescue_policy": {
            "mode": "tiered_retry",
            "worker_memory_tiers_mb": [1024, 3072, 5120, 10240],
            "merge_memory_tiers_mb": [5120, 10240],
            "escalate_on": ["OutOfMemory", "ReadTimeout", "timeout", "signal:killed"],
            "pure_low_memory_success_requires_no_rescue": True,
        },
    }
    recomputed_current_m7_candidate_id = m7_candidate_id(
        strategy=strategy,
        worker_memory_mb=worker_memory,
        shard_count=pk_shard_count,
        cohort_shard_count=current_m7_cohort_shard_count,
        merge_policy=current_m7_merge_policy,
        transport_policy="s3_exchange",
    )
    current_m7_candidate_id = original_current_m7_candidate_id or recomputed_current_m7_candidate_id
    if preselection_m7_candidates is None:
        m7_candidates = enumerate_m7_candidates(
            pressure_table,
            strategies=_model_strategies(request),
            current_candidate_id=current_m7_candidate_id,
            current_strategy=strategy,
            current_worker_memory_mb=worker_memory,
            current_shard_count=pk_shard_count,
            merge_memory_mb=merge_memory,
            current_cohort_shard_count=current_m7_cohort_shard_count,
            pressure_grouped_chunk_count=ap_grouping.get("chunk_count") if isinstance(ap_grouping, dict) else None,
            byte_bounded_grouped_chunk_count=_candidate_pressure_grouped_chunk_count(
                request,
                ap_atom_boundaries=ap_atom_boundaries,
                atom_manifest_pressure=atom_manifest_pressure,
                base_strategy=base_strategy,
                worker_memory_mb=worker_memory,
            ),
            working_set_expansion_factor=_carrier_working_set_factor(request),
            worker_memory_tiers_mb=_model_worker_memory_tiers(request, current_worker_memory_mb=worker_memory),
            shard_counts=_model_pk_shard_counts(request, current_shard_count=pk_shard_count),
            cohort_shard_counts=_model_cohort_shard_counts(
                request,
                current_cohort_shard_count=current_m7_cohort_shard_count,
            ),
            ap_grouping_policies=_model_ap_grouping_policies(request),
            merge_policies=_model_merge_policies(request),
            transport_policies=_model_transport_policies(request),
            memory_pressure_scale=_model_memory_pressure_scale(request),
            cohort_basis_scale=_cohort_basis_scale_for_request(request),
            carrier_law_legal=None if exactness_certificate is None else exactness_certificate.certified,
            candidate_exactness_check=candidate_exactness_check,
        )
        model_candidate = _select_m7_candidate_for_mode(
            request,
            m7_candidates,
            current_candidate_id=current_m7_candidate_id,
        )
    else:
        m7_candidates = preselection_m7_candidates
        model_candidate = next(
            (candidate for candidate in m7_candidates if candidate.candidate_id == preselection_model_candidate_id),
            None,
        )
    current_candidate = next((candidate for candidate in m7_candidates if candidate.candidate_id == current_m7_candidate_id), None)
    if _model_selection_requested(request) and applied_model_candidate_id is not None:
        model_candidate = next(
            (candidate for candidate in m7_candidates if candidate.candidate_id == applied_model_candidate_id),
            model_candidate,
        )
    model_selection_applied = (
        _model_selection_requested(request)
        and applied_model_candidate_id is not None
        and model_candidate is not None
    )
    selected_m7_candidate_id = (
        model_candidate.candidate_id
        if model_selection_applied and model_candidate is not None
        else current_m7_candidate_id
    )
    candidate_dicts: list[dict[str, Any]] = []
    for candidate in m7_candidates:
        item = candidate.to_dict()
        item["selected"] = candidate.candidate_id == selected_m7_candidate_id
        item["current_heuristic"] = candidate.candidate_id == current_m7_candidate_id
        item["model_selected"] = model_candidate is not None and candidate.candidate_id == model_candidate.candidate_id
        candidate_dicts.append(item)
    prediction_candidate = model_candidate if model_selection_applied else current_candidate
    prediction = prediction_candidate.prediction if prediction_candidate is not None else (model_candidate.prediction if model_candidate else None)
    decision = {
        **decision,
        "version": 2,
        "mode": "shadow_model_selection",
        "candidate_count": len(m7_candidates),
        "current_selected_candidate_id": selected_candidate_id,
        "current_m7_candidate_id": current_m7_candidate_id,
        "selected_m7_candidate_id": selected_m7_candidate_id,
        "model_selected_candidate_id": None if model_candidate is None else model_candidate.candidate_id,
        "measured_oracle_surface": m7_measured_oracle_surface_summary(
            m7_candidates,
            protected_candidate_ids=tuple(
                candidate_id
                for candidate_id in (current_m7_candidate_id, None if model_candidate is None else model_candidate.candidate_id)
                if candidate_id is not None
            ),
        ),
        "model_selected_reasons": [] if model_candidate is None else [
            (
                "latency_constrained_lowest_cost_candidate"
                if _planner_selection_mode(request) == "model_guarded"
                else "latency_constrained_cost_minimization"
                if _planner_selection_mode(request) == "costed_operator"
                else "hard_feasible_current_or_minimal_safe_candidate"
                if _planner_selection_mode(request) == "certified_feasible"
                else "high_shard_pressure_regime_desharding"
                if _planner_selection_mode(request) == "pressure_regime"
                else "forced_candidate_for_measurement"
                if _planner_selection_mode(request) == "forced_candidate"
                else "lowest_score_among_feasible_candidates"
            ),
            f"score={model_candidate.prediction.score:.6f}",
            f"latency={model_candidate.prediction.predicted_latency_s:.6f}",
            f"cost={model_candidate.prediction.predicted_cost_usd:.12f}",
        ],
        "prediction_status": None if prediction is None else prediction.prediction_status,
        "planner_selection_mode": _planner_selection_mode(request),
        "reference_mode": _reference_mode_requested(request),
        "reference_policy": _reference_policy_record() if _reference_mode_requested(request) else None,
        "exactness_legality_source": "legacy_family_lookup" if exactness_certificate is None else "operator_certificate",
        "exactness_certificate": None if exactness_certificate is None else exactness_certificate.to_dict(),
        "final_axis_exactness_certificate": (
            None if final_axis_exactness_certificate is None else final_axis_exactness_certificate.to_dict()
        ),
        "axis_exactness_adjustment": axis_exactness_adjustment,
        "distributed_fanout_certified": None if exactness_certificate is None else exactness_certificate.certified,
        "uncertified_execution_policy": (
            "single_worker_fallback"
            if uncertified_single_worker_fallback
            else "not_applicable"
            if exactness_certificate is None or exactness_certificate.certified
            else "rejected"
        ),
        "model_selection_applied": model_selection_applied,
        "prediction_model_source": None if prediction is None else prediction.model_source,
        "predicted_latency_s": None if prediction is None else prediction.predicted_latency_s,
        "predicted_cost_usd": None if prediction is None else prediction.predicted_cost_usd,
        "predicted_peak_memory_mb": None if prediction is None else prediction.predicted_peak_memory_mb,
        "pressure_table": pressure_table.to_dict(),
        "candidates": candidate_dicts,
        "rejected_candidate_summary": m7_rejection_summary(m7_candidates),
        "legacy_shadow_candidates": candidates,
        "legacy_shadow_rejected_candidate_summary": _rejection_summary(rejections),
    }
    return decision


def build_runtime_plan(request: OlapQueryRequest) -> RuntimePlan:
    _validate_reference_mode_request(request)
    exactness_certificate = _fanout_certificate_for_request(request)
    candidate_exactness_check = _candidate_exactness_check_for_request(request)
    _validate_named_query_certificate(request, exactness_certificate)
    uncertified_fallback = _uncertified_single_worker_fallback(request, exactness_certificate)
    strategy = "single" if uncertified_fallback else choose_strategy(request)
    base_strategy = _boundary_atom_strategy(strategy)
    ap_atom_boundaries = _plan_boundary_atoms_for_request(request, strategy=base_strategy)
    boundary_atom_source = _boundary_atom_source_for_request(request, strategy=base_strategy)
    atom_manifest_pressure = estimate_input_pressure(request, ap_atom_boundaries)
    atom_manifest_pressure = _apply_scd2_input_pressure_manifest(request, atom_manifest_pressure)
    initial_worker_memory = choose_worker_memory_with_pressure(request, manifest_pressure=atom_manifest_pressure)
    initial_factor = _carrier_working_set_factor(request)
    boundaries, manifest_pressure, ap_grouping = pressure_group_boundaries(
        request,
        ap_atom_boundaries,
        atom_manifest_pressure,
        strategy=strategy,
        base_strategy=base_strategy,
        worker_memory_mb=initial_worker_memory,
        factor=initial_factor,
    )
    ap_grouping = {**ap_grouping, **boundary_atom_source}
    carrier_pressure = estimate_carrier_working_set_mb(request, manifest_pressure=manifest_pressure)
    worker_memory = choose_worker_memory_with_pressure(request, manifest_pressure=manifest_pressure)
    pk_shard_count = choose_pk_shard_count(
        request,
        strategy=strategy,
        carrier_pressure=carrier_pressure,
        worker_memory_mb=worker_memory,
    )
    original_current_m7_candidate_id: str | None = None
    preselection_m7_candidates: list[Any] | None = None
    preselection_model_candidate_id: str | None = None
    applied_model_candidate_id: str | None = None
    selected_model_cohort_shard_count: int | None = None
    if _model_selection_requested(request):
        provisional_cohort_shard_count = choose_cohort_shard_count(
            request,
            boundaries=boundaries,
            manifest_pressure=manifest_pressure,
            worker_memory_mb=worker_memory,
            factor=_carrier_working_set_factor(request),
        )
        provisional_worker_count = len(boundaries) * pk_shard_count * provisional_cohort_shard_count
        provisional_merge_memory = (
            10240
            if provisional_worker_count > 1 and _merge_output_pressure(request) >= 10 and _window_days(request.start, request.end) >= 180
            else 5120 if provisional_worker_count > 1 else None
        )
        pressure_table = pressure_table_from_manifest(request, ap_atom_boundaries, atom_manifest_pressure)
        provisional_policy = _predicted_merge_policy(
            worker_count=provisional_worker_count,
            predicted_carrier_bytes=int(pressure_table.total_estimated_carrier_bytes),
            merge_memory=provisional_merge_memory,
        )
        current_m7_candidate_id = m7_candidate_id(
            strategy=strategy,
            worker_memory_mb=worker_memory,
            shard_count=pk_shard_count,
            cohort_shard_count=provisional_cohort_shard_count,
            merge_policy=_m7_merge_policy_name(provisional_policy),
            transport_policy="s3_exchange",
        )
        original_current_m7_candidate_id = current_m7_candidate_id
        provisional_candidates = enumerate_m7_candidates(
            pressure_table,
            strategies=_model_strategies(request),
            current_candidate_id=current_m7_candidate_id,
            current_strategy=strategy,
            current_worker_memory_mb=worker_memory,
            current_shard_count=pk_shard_count,
            merge_memory_mb=provisional_merge_memory,
            current_cohort_shard_count=provisional_cohort_shard_count,
            pressure_grouped_chunk_count=ap_grouping.get("chunk_count") if isinstance(ap_grouping, dict) else None,
            byte_bounded_grouped_chunk_count=_candidate_pressure_grouped_chunk_count(
                request,
                ap_atom_boundaries=ap_atom_boundaries,
                atom_manifest_pressure=atom_manifest_pressure,
                base_strategy=base_strategy,
                worker_memory_mb=worker_memory,
            ),
            working_set_expansion_factor=_carrier_working_set_factor(request),
            worker_memory_tiers_mb=_model_worker_memory_tiers(request, current_worker_memory_mb=worker_memory),
            shard_counts=_model_pk_shard_counts(request, current_shard_count=pk_shard_count),
            cohort_shard_counts=_model_cohort_shard_counts(
                request,
                current_cohort_shard_count=provisional_cohort_shard_count,
            ),
            ap_grouping_policies=_model_ap_grouping_policies(request),
            merge_policies=_model_merge_policies(request),
            transport_policies=_model_transport_policies(request),
            memory_pressure_scale=_model_memory_pressure_scale(request),
            cohort_basis_scale=_cohort_basis_scale_for_request(request),
            carrier_law_legal=None if exactness_certificate is None else exactness_certificate.certified,
            candidate_exactness_check=candidate_exactness_check,
        )
        model_candidate = _select_m7_candidate_for_mode(
            request,
            provisional_candidates,
            current_candidate_id=current_m7_candidate_id,
        )
        preselection_m7_candidates = provisional_candidates
        preselection_model_candidate_id = None if model_candidate is None else model_candidate.candidate_id
        if model_candidate is not None and model_candidate.candidate_id != current_m7_candidate_id:
            applied_model_candidate_id = model_candidate.candidate_id
            strategy = "pressure_grouped" if model_candidate.ap_grouping == "byte_bounded" else model_candidate.strategy
            base_strategy = _boundary_atom_strategy(strategy)
            ap_atom_boundaries = _plan_boundary_atoms_for_request(request, strategy=base_strategy)
            boundary_atom_source = _boundary_atom_source_for_request(request, strategy=base_strategy)
            atom_manifest_pressure = estimate_input_pressure(request, ap_atom_boundaries)
            atom_manifest_pressure = _apply_scd2_input_pressure_manifest(request, atom_manifest_pressure)
            boundaries = ap_atom_boundaries
            manifest_pressure = atom_manifest_pressure
            if _pressure_grouping_enabled(request, strategy=strategy):
                boundaries, manifest_pressure, ap_grouping = pressure_group_boundaries(
                    request,
                    ap_atom_boundaries,
                    atom_manifest_pressure,
                    strategy=strategy,
                    base_strategy=base_strategy,
                    worker_memory_mb=model_candidate.worker_memory_mb,
                    factor=_carrier_working_set_factor(request),
                )
            else:
                ap_grouping = {
                    "enabled": False,
                    "strategy": strategy,
                    "base_strategy": base_strategy,
                    "ap_atom_count": len(ap_atom_boundaries),
                    "chunk_count": len(boundaries),
                }
            ap_grouping = {**ap_grouping, **boundary_atom_source}
            carrier_pressure = estimate_carrier_working_set_mb(request, manifest_pressure=manifest_pressure)
            worker_memory = model_candidate.worker_memory_mb
            pk_shard_count = model_candidate.shard_count
            selected_model_cohort_shard_count = model_candidate.cohort_shard_count
    task_query_names = _task_query_names(request)
    cohort_shard_count = selected_model_cohort_shard_count or choose_cohort_shard_count(
        request,
        boundaries=boundaries,
        manifest_pressure=manifest_pressure,
        worker_memory_mb=worker_memory,
        factor=_carrier_working_set_factor(request),
    )
    axis_exactness_adjustment: dict[str, Any] | None = None
    final_axes = candidate_fanout_axes(
        strategy=strategy,
        chunk_count=len(boundaries),
        shard_count=pk_shard_count,
        cohort_shard_count=cohort_shard_count,
    )
    final_axis_exactness_certificate = _fanout_certificate_for_axes(request, final_axes)
    options = request.query_options or {}
    explicit_pk_shard = options.get("pk_shard_count") is not None
    explicit_cohort_shard = options.get("cohort_shard_count") is not None
    if (
        final_axis_exactness_certificate is not None
        and not final_axis_exactness_certificate.certified
        and not uncertified_fallback
        and (pk_shard_count > 1 or cohort_shard_count > 1)
    ):
        if explicit_pk_shard or explicit_cohort_shard:
            raise ValueError(
                "selected fan-out axes failed exactness certificate: "
                + ", ".join(final_axis_exactness_certificate.reject_reasons or ("unknown_reject_reason",))
            )
        original_axes = final_axes
        original_pk_shard_count = pk_shard_count
        original_cohort_shard_count = cohort_shard_count
        fallback_candidates: list[tuple[int, int, dict[str, bool], ExactnessCertificate | None]] = []
        if original_pk_shard_count > 1:
            candidate_axes = candidate_fanout_axes(
                strategy=strategy,
                chunk_count=len(boundaries),
                shard_count=1,
                cohort_shard_count=original_cohort_shard_count,
            )
            fallback_candidates.append(
                (1, original_cohort_shard_count, candidate_axes, _fanout_certificate_for_axes(request, candidate_axes))
            )
        if original_cohort_shard_count > 1:
            candidate_axes = candidate_fanout_axes(
                strategy=strategy,
                chunk_count=len(boundaries),
                shard_count=original_pk_shard_count,
                cohort_shard_count=1,
            )
            fallback_candidates.append(
                (original_pk_shard_count, 1, candidate_axes, _fanout_certificate_for_axes(request, candidate_axes))
            )
        candidate_axes = candidate_fanout_axes(
            strategy=strategy,
            chunk_count=len(boundaries),
            shard_count=1,
            cohort_shard_count=1,
        )
        fallback_candidates.append((1, 1, candidate_axes, _fanout_certificate_for_axes(request, candidate_axes)))

        selected_fallback = next(
            (
                candidate
                for candidate in fallback_candidates
                if candidate[3] is None or candidate[3].certified
            ),
            fallback_candidates[-1],
        )
        pk_shard_count, cohort_shard_count, final_axes, replacement_certificate = selected_fallback
        axis_exactness_adjustment = {
            "reason": "selected_candidate_axis_certificate_failed",
            "from": {
                "pk_shard_count": original_pk_shard_count,
                "cohort_shard_count": original_cohort_shard_count,
                "fanout_axes": original_axes,
                "reject_reasons": list(final_axis_exactness_certificate.reject_reasons),
            },
            "to": {
                "pk_shard_count": pk_shard_count,
                "cohort_shard_count": cohort_shard_count,
                "fanout_axes": final_axes,
            },
            "fallback_attempts": [
                {
                    "pk_shard_count": candidate_pk_shard_count,
                    "cohort_shard_count": candidate_cohort_shard_count,
                    "fanout_axes": candidate_axes,
                    "certified": None if certificate is None else certificate.certified,
                    "reject_reasons": [] if certificate is None else list(certificate.reject_reasons),
                }
                for candidate_pk_shard_count, candidate_cohort_shard_count, candidate_axes, certificate
                in fallback_candidates
            ],
        }
        final_axis_exactness_certificate = replacement_certificate
        if final_axis_exactness_certificate is not None and not final_axis_exactness_certificate.certified:
            raise ValueError(
                "unsharded fan-out axes failed exactness certificate: "
                + ", ".join(final_axis_exactness_certificate.reject_reasons or ("unknown_reject_reason",))
            )
    task_specs: list[TaskSpec] = []
    for idx, boundary in enumerate(boundaries):
        for pk_shard in range(pk_shard_count):
            for cohort_shard in range(cohort_shard_count):
                shard_parts: list[str] = []
                if pk_shard_count > 1:
                    shard_parts.append(f"s{pk_shard:02d}of{pk_shard_count:02d}")
                if cohort_shard_count > 1:
                    shard_parts.append(f"c{cohort_shard:02d}of{cohort_shard_count:02d}")
                shard_suffix = "-" + "-".join(shard_parts) if shard_parts else ""
                task_boundary = BoundarySummary(
                    start=boundary.start,
                    end=boundary.end,
                    ap_period=boundary.ap_period,
                    pk_shard=pk_shard if pk_shard_count > 1 else None,
                    pk_shard_count=pk_shard_count if pk_shard_count > 1 else None,
                    cohort_shard=cohort_shard if cohort_shard_count > 1 else None,
                    cohort_shard_count=cohort_shard_count if cohort_shard_count > 1 else None,
                )
                task_specs.append(
                    TaskSpec(
                        task_id=f"w{idx:04d}-{boundary.ap_period}{shard_suffix}",
                        kind="worker",
                        query_id=request.query_id,
                        query_names=task_query_names,
                        boundary=task_boundary,
                        memory_mb=worker_memory,
                        output_prefix=f"{request.exchange_prefix.rstrip('/')}/{request.query_id}/exchange",
                    )
                )
    worker_tasks = tuple(task_specs)
    merge_tasks: tuple[TaskSpec, ...] = ()
    merge_memory: int | None = None
    if len(worker_tasks) > 1:
        options = request.query_options or {}
        explicit_merge_memory = options.get("merge_memory_mb")
        merge_memory = (
            int(explicit_merge_memory)
            if explicit_merge_memory is not None
            else 10240
            if _merge_output_pressure(request) >= 10 and _window_days(request.start, request.end) >= 180
            else 5120
        )
        merge_tasks = (
            TaskSpec(
                task_id="m0000-final",
                kind="merge",
                query_id=request.query_id,
                query_names=task_query_names,
                boundary=BoundarySummary(start=request.start, end=request.end, ap_period="final"),
                memory_mb=merge_memory,
                output_prefix=f"{request.exchange_prefix.rstrip('/')}/{request.query_id}/final",
            ),
        )
    return RuntimePlan(
        query_id=request.query_id,
        exchange_prefix=f"{request.exchange_prefix.rstrip('/')}/{request.query_id}",
        worker_tasks=worker_tasks,
        merge_tasks=merge_tasks,
        planner_reason=(
            f"time-atom-aligned {strategy} graph using transition/output pressure defaults; "
            f"base_boundary_strategy={base_strategy}; "
            f"boundary_atom_source={ap_grouping.get('boundary_atom_source')}; "
            f"layout_period_type={ap_grouping.get('layout_period_type')}; "
            f"time_atom_grouping_enabled={ap_grouping.get('enabled')}; "
            f"time_atom_grouping_chunk_count={ap_grouping.get('chunk_count')}; "
            f"time_atom_count={ap_grouping.get('ap_atom_count')}; "
            f"pk_shard_count={pk_shard_count}; cohort_shard_count={cohort_shard_count}; "
            f"carrier_replay={_uses_carrier_replay(request)}; "
            f"planner_profile={_planner_profile(request)}; worker_memory_mb={worker_memory}; "
            f"input_form={manifest_pressure.get('input_form', request.cold_tier_form)}; "
            f"input_pressure_basis={manifest_pressure.get('pressure_basis', 'n/a')}; "
            f"input_max_boundary_bytes={manifest_pressure.get('max_boundary_bytes', 'n/a')}; "
            f"input_max_boundary_projected_bytes={manifest_pressure.get('max_boundary_projected_bytes', 'n/a')}; "
            f"carrier_working_set_factor={carrier_pressure.get('factor', 'n/a')}; "
            f"carrier_sizing_byte_basis={carrier_pressure.get('sizing_byte_basis', 'n/a')}; "
            f"carrier_sizing_boundary_bytes={carrier_pressure.get('sizing_boundary_bytes', 'n/a')}; "
            f"carrier_estimated_working_set_mb={carrier_pressure.get('estimated_mb', 'n/a')}; "
            f"carrier_shard_target_mb="
            f"{_carrier_sharding_target_mb(request, worker_memory_mb=worker_memory) if _uses_carrier_replay(request) else 'n/a'}; "
            f"carrier_shard_min_boundary_mb="
            f"{_carrier_shard_min_boundary_mb(request) if _uses_carrier_replay(request) else 'n/a'}; "
            f"carrier_shard_cap={_carrier_shard_cap(request) if _uses_carrier_replay(request) else 'n/a'}; "
            f"carrier_sharding_disabled_reason={_carrier_sharding_disabled_reason(request) or 'none'}."
        ),
        planner_decision=_planner_decision(
            request,
            strategy=strategy,
            base_strategy=base_strategy,
            applied_model_candidate_id=applied_model_candidate_id,
            original_current_m7_candidate_id=original_current_m7_candidate_id,
            preselection_m7_candidates=preselection_m7_candidates,
            preselection_model_candidate_id=preselection_model_candidate_id,
            ap_atom_boundaries=ap_atom_boundaries,
            atom_manifest_pressure=atom_manifest_pressure,
            boundaries=boundaries,
            manifest_pressure=manifest_pressure,
            carrier_pressure=carrier_pressure,
            ap_grouping=ap_grouping,
            worker_memory=worker_memory,
            pk_shard_count=pk_shard_count,
            cohort_shard_count=cohort_shard_count,
            merge_memory=merge_memory,
            merge_task_count=len(merge_tasks),
            exactness_certificate=exactness_certificate,
            final_axis_exactness_certificate=final_axis_exactness_certificate,
            axis_exactness_adjustment=axis_exactness_adjustment,
            candidate_exactness_check=candidate_exactness_check,
            uncertified_single_worker_fallback=uncertified_fallback,
        ),
    )


# Compatibility API used by older tests and scripts.
@dataclass(frozen=True)
class ChunkSpecCompat:
    chunk_id: str
    chunk_start: str
    chunk_end: str
    chunk_index: int
    chunk_count: int

    def to_dict(self) -> dict[str, object]:
        return self.__dict__.copy()
