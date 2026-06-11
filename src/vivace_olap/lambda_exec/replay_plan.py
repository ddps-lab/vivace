"""Replay policy planning for AP-seeded temporal operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vivace_olap.lambda_exec.protocol import OlapQueryRequest


BOUNDARY_FAMILY_CANONICAL_QUERIES = frozenset({"q1", "q3_i", "q3_u", "q3_d", "q4"})
Q2_DIRECT_ACCUMULATOR_CAPABILITY_RULES = (
    "duration_direct_accumulator.s3_streaming_reader",
    "duration_direct_accumulator.explicit_opt_in_required",
)


@dataclass(frozen=True)
class ReplayPlan:
    enabled: bool
    policy: str
    basis_policy: str | None
    query_strategies: dict[str, str]
    coalesce_strategies: dict[str, str]
    required_observers: dict[str, tuple[str, ...]]
    materialization_points: tuple[str, ...]
    exactness_contracts: dict[str, tuple[str, ...]]
    capability_rules: dict[str, tuple[str, ...]]
    opt_outs: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "policy": self.policy,
            "basis_policy": self.basis_policy,
            "query_strategies": dict(self.query_strategies),
            "coalesce_strategies": dict(self.coalesce_strategies),
            "required_observers": {
                query_name: list(observer_ids)
                for query_name, observer_ids in self.required_observers.items()
            },
            "materialization_points": list(self.materialization_points),
            "exactness_contracts": {
                query_name: list(contracts)
                for query_name, contracts in self.exactness_contracts.items()
            },
            "capability_rules": {
                query_name: list(rules)
                for query_name, rules in self.capability_rules.items()
            },
            "opt_outs": list(self.opt_outs),
            "reason": self.reason,
        }


def carrier_replay_enabled(request: OlapQueryRequest) -> bool:
    return not _carrier_replay_opt_outs(request)


def transition_replay_enabled(request: OlapQueryRequest) -> bool:
    options = request.query_options or {}
    if options.get("transition_replay") is not True:
        return False
    return not _transition_opt_outs(request)


def _q2_options(request: OlapQueryRequest) -> dict[str, Any]:
    options = request.query_options or {}
    return options.get("q2") if isinstance(options.get("q2"), dict) else {}


def q2_only_unbucketed(request: OlapQueryRequest) -> bool:
    if tuple(request.queries) != ("q2",):
        return False
    return _q2_options(request).get("bucket_by") is None


def q2_only_bucketed_hour_of_week(request: OlapQueryRequest) -> bool:
    if tuple(request.queries) != ("q2",):
        return False
    q2_options = _q2_options(request)
    return (
        q2_options.get("bucket_by") == "hour_of_week"
        and q2_options.get("bucketed_transition_replay") is True
    )


def q2_only_duration_accumulator(request: OlapQueryRequest) -> bool:
    return q2_only_unbucketed(request) or q2_only_bucketed_hour_of_week(request)


def boundary_family_canonical_default(request: OlapQueryRequest) -> bool:
    query_names = set(request.queries)
    return bool(query_names) and query_names.issubset(BOUNDARY_FAMILY_CANONICAL_QUERIES)


def transition_replay_policy(request: OlapQueryRequest) -> str:
    options = request.query_options or {}
    if q2_only_duration_accumulator(request):
        default_policy = "multi_sink"
    elif boundary_family_canonical_default(request):
        default_policy = "boundary_basis"
    else:
        default_policy = "observable_basis"
    return str(options.get("transition_replay_policy", default_policy))


def build_replay_plan(request: OlapQueryRequest) -> ReplayPlan:
    opt_outs = list(dict.fromkeys(_transition_opt_outs(request)))
    enabled = not opt_outs
    policy = transition_replay_policy(request) if enabled else "disabled"
    basis_policy = _basis_policy(policy)
    return ReplayPlan(
        enabled=enabled,
        policy=policy,
        basis_policy=basis_policy,
        query_strategies=_query_strategies(request, policy=policy, enabled=enabled),
        coalesce_strategies=_coalesce_strategies(request, policy=policy, enabled=enabled),
        required_observers=_required_observers(request),
        materialization_points=_materialization_points(policy, enabled=enabled),
        exactness_contracts=_exactness_contracts(request, policy=policy, enabled=enabled),
        capability_rules=_capability_rules(request, policy=policy, enabled=enabled),
        opt_outs=tuple(opt_outs),
        reason=_reason(request, policy=policy, enabled=enabled, opt_outs=opt_outs),
    )


def q2_direct_accumulator_readiness() -> dict[str, Any]:
    """Describe the current claim boundary for Q2 direct accumulator work."""
    return {
        "status": "remote_smoke_exact_slow_ablation_pending",
        "default_policy": "excluded_until_remote_ablation",
        "local_capability": "local_cold_root_supported",
        "remote_capability": "s3_cold_root_streaming_reader_supported",
        "strategy": "duration_direct_accumulator",
        "completed_artifacts": [
            "aws_2024_06_remote_smoke_exact",
            "remote_smoke_e2e_s_45_835",
        ],
        "capability_rules": list(Q2_DIRECT_ACCUMULATOR_CAPABILITY_RULES),
        "claim_boundary": (
            "Q2 direct accumulator has an S3-capable streaming reader and one AWS remote "
            "smoke passed exactness, but that smoke was slow. It must not be promoted as "
            "the default remote Lambda policy until repeated exactness/performance "
            "ablation shows a cost, latency, or memory-envelope win."
        ),
        "missing_capabilities": [
            "remote_repeated_performance_matrix",
            "default_policy_decision_after_ablation",
        ],
        "next_artifacts": [
            "run repeated S3/Lambda Q2 direct accumulator ablation matrix",
            "compare against interval baseline on AWS/GCP/Azure holdout windows",
            "record P50/P95/P99 latency, GB-s, cold-start labels, and exactness",
            "document default exclusion or promotion with ablation evidence",
        ],
    }


def _carrier_replay_opt_outs(request: OlapQueryRequest) -> list[str]:
    options = request.query_options or {}
    opt_outs: list[str] = []
    if options.get("carrier_replay") is False:
        opt_outs.append("carrier_replay=false")
    if request.execution_backend != "interval":
        opt_outs.append(f"execution_backend={request.execution_backend}")
    if any(query.startswith("aq_") for query in request.queries):
        opt_outs.append("aligned_query")
    if "q2" in request.queries:
        q2_options = _q2_options(request)
        bucket_by = q2_options.get("bucket_by")
        if bucket_by is not None:
            if tuple(request.queries) != ("q2",):
                opt_outs.append("q2_bucketed_mixed_query")
            elif bucket_by != "hour_of_week":
                opt_outs.append(f"q2_bucket_by={bucket_by}")
            elif q2_options.get("bucketed_transition_replay") is False:
                opt_outs.append("q2.bucketed_transition_replay=false")
            elif q2_options.get("bucketed_transition_replay") is not True:
                opt_outs.append("q2.bucketed_transition_replay=auto_disabled")
            elif options.get("transition_replay") is not True:
                opt_outs.append("transition_replay!=true")
            else:
                explicit_policy = options.get("transition_replay_policy")
                if explicit_policy is not None and str(explicit_policy) not in {"multi_sink", "collect_all"}:
                    opt_outs.append(f"q2_bucketed_policy={explicit_policy}")
    return opt_outs


def _transition_opt_outs(request: OlapQueryRequest) -> list[str]:
    opt_outs = _carrier_replay_opt_outs(request)
    options = request.query_options or {}
    if options.get("transition_replay") is not True:
        opt_outs.append("transition_replay!=true")
    q2_options = _q2_options(request)
    if q2_options.get("bucket_by") is not None:
        explicit_policy = options.get("transition_replay_policy")
        if explicit_policy is not None and str(explicit_policy) not in {"multi_sink", "collect_all"}:
            opt_outs.append(f"q2_bucketed_policy={explicit_policy}")
    if options.get("transition_replay") is None and not (
        q2_only_duration_accumulator(request) or boundary_family_canonical_default(request)
    ):
        opt_outs.append("no_default_transition_policy")
    return opt_outs


def _basis_policy(policy: str) -> str | None:
    if policy in {"boundary_basis", "boundary"}:
        return "boundary_basis"
    if policy in {"observable_basis", "basis"}:
        return "observable_basis"
    return None


def _query_strategies(
    request: OlapQueryRequest,
    *,
    policy: str,
    enabled: bool,
) -> dict[str, str]:
    if not enabled:
        return {query_name: "legacy_interval" for query_name in request.queries}
    if policy in {"multi_sink", "collect_all"}:
        strategy = (
            "bucketed_duration_additive_partial"
            if q2_only_bucketed_hour_of_week(request)
            else "duration_additive_partial"
        )
        return {query_name: strategy for query_name in request.queries}
    if policy in {"boundary_basis", "boundary"}:
        strategies = {
            "q1": "predicate_window_from_boundary_basis",
            "q2": "duration_additive_partial",
            "q3_i": "boolean_window_from_boundary_basis",
            "q3_u": "boolean_window_from_boundary_basis",
            "q3_d": "boolean_window_from_boundary_basis",
            "q4": "count_threshold_from_boundary_basis",
        }
        return {query_name: strategies.get(query_name, "unsupported_by_boundary_basis") for query_name in request.queries}
    if policy in {"observable_basis", "basis"}:
        return {query_name: "window_from_observable_basis" for query_name in request.queries}
    if policy == "direct":
        return {query_name: "direct_transition_intervals" for query_name in request.queries}
    if policy == "streaming_python":
        strategies = {
            "q1": "streaming_predicate_window",
            "q2": "duration_direct_accumulator",
            "q3_i": "streaming_boolean_window",
            "q3_u": "streaming_boolean_window",
            "q3_d": "streaming_boolean_window",
            "q4": "streaming_count_delta_accumulator",
        }
        return {query_name: strategies.get(query_name, "streaming_transition_intervals") for query_name in request.queries}
    return {query_name: f"unknown_policy:{policy}" for query_name in request.queries}


def _coalesce_strategies(
    request: OlapQueryRequest,
    *,
    policy: str,
    enabled: bool,
) -> dict[str, str]:
    if not enabled:
        return {}
    options = request.query_options or {}
    strategies: dict[str, str] = {}
    for query_name in request.queries:
        if query_name == "q3_u":
            if options.get("q3u_presorted_coalesce") is False:
                strategies[query_name] = "canonical_group"
            elif policy in {"boundary_basis", "boundary", "direct"}:
                strategies[query_name] = "presorted_pair_or_group"
            else:
                strategies[query_name] = "canonical_group"
        elif query_name in {"q1", "q3_i", "q3_d"}:
            if policy in {"boundary_basis", "boundary"} and options.get("presorted_coalesce") is not False:
                strategies[query_name] = "presorted_group"
            else:
                strategies[query_name] = "canonical_group"
        elif query_name == "q4":
            strategies[query_name] = "group_threshold_intervals"
        elif query_name == "q2":
            strategies[query_name] = "none"
    return strategies


def _required_observers(request: OlapQueryRequest) -> dict[str, tuple[str, ...]]:
    observers: dict[str, tuple[str, ...]] = {}
    for query_name in request.queries:
        if query_name == "q1":
            observers[query_name] = ("q1.predicate",)
        elif query_name.startswith("q3_"):
            observers[query_name] = ("q3.left_predicate", "q3.right_predicate")
        elif query_name == "q4":
            observers[query_name] = ("q4.predicate", "q4.group")
        elif query_name == "q2":
            observers[query_name] = ("q2.value", "q2.group", "q2.where")
        else:
            observers[query_name] = ()
    return observers


def _materialization_points(policy: str, *, enabled: bool) -> tuple[str, ...]:
    if not enabled:
        return ("legacy_interval_timeline", "result_sinks")
    if policy in {"multi_sink", "collect_all"}:
        return ("transition_events", "duration_partials", "result_sinks")
    if policy in {"boundary_basis", "boundary"}:
        return ("transition_events", "boundary_basis", "result_sinks")
    if policy in {"observable_basis", "basis"}:
        return ("transition_events", "observable_basis", "result_sinks")
    if policy == "direct":
        return ("transition_events", "direct_window_carriers", "result_sinks")
    if policy == "streaming_python":
        return ("transition_stream", "direct_accumulators", "result_sinks")
    return ("transition_events", "result_sinks")


def _exactness_contracts(
    request: OlapQueryRequest,
    *,
    policy: str,
    enabled: bool,
) -> dict[str, tuple[str, ...]]:
    if not enabled:
        return {
            query_name: ("legacy interval execution is the reference exact path",)
            for query_name in request.queries
        }
    if policy in {"multi_sink", "collect_all"}:
        contracts: dict[str, tuple[str, ...]] = {}
        q2_contracts = [
            "duration partials sum weighted_value and duration over disjoint interval partitions",
            "final TWA is computed only after additive partials are merged",
        ]
        if q2_only_bucketed_hour_of_week(request):
            q2_contracts.append("intervals are split exactly at hourly bucket boundaries before partial aggregation")
        for query_name in request.queries:
            if query_name == "q2":
                contracts[query_name] = tuple(q2_contracts)
            elif query_name == "q1":
                contracts[query_name] = ("predicate windows are evaluated on AP-seeded transition intervals",)
            elif query_name.startswith("q3_"):
                contracts[query_name] = ("boolean windows are evaluated on the same AP-seeded transition interval base",)
            elif query_name == "q4":
                contracts[query_name] = ("count threshold is evaluated from exact window endpoints/count-delta semantics",)
            else:
                contracts[query_name] = ("multi-sink transition replay preserves the query's interval semantics",)
        return contracts
    if policy in {"boundary_basis", "boundary"}:
        contracts = {
            query_name: (
                "AP-seeded observer quotient includes every observer required by this query",
                "segments are merged only while required observer values remain constant",
            )
            for query_name in request.queries
        }
        if "q4" in contracts:
            contracts["q4"] = (
                *contracts["q4"],
                "count threshold is evaluated from exact window endpoints/count-delta semantics",
            )
        return contracts
    if policy in {"observable_basis", "basis"}:
        return {
            query_name: (
                "AP-seeded observable basis preserves query-visible state changes",
                "result sinks evaluate on materialized observable basis intervals",
            )
            for query_name in request.queries
        }
    if policy == "direct":
        return {
            query_name: ("direct transition replay evaluates predicates on AP-seeded transition intervals",)
            for query_name in request.queries
        }
    if policy == "streaming_python":
        contracts = {
            query_name: ("streaming replay maintains the same per-key transition state as interval execution",)
            for query_name in request.queries
        }
        if "q2" in contracts:
            contracts["q2"] = (
                "streaming replay maintains the same per-key transition state as interval execution",
                "Q2 direct accumulator updates weighted sum, duration, min, max, and slot count while emitting intervals",
            )
        return contracts
    return {
        query_name: (f"unknown policy exactness contract: {policy}",)
        for query_name in request.queries
    }


def _capability_rules(
    request: OlapQueryRequest,
    *,
    policy: str,
    enabled: bool,
) -> dict[str, tuple[str, ...]]:
    if not enabled:
        return {}
    rules: dict[str, tuple[str, ...]] = {}
    if policy == "streaming_python" and "q2" in request.queries:
        rules["q2"] = Q2_DIRECT_ACCUMULATOR_CAPABILITY_RULES
    return rules


def _reason(
    request: OlapQueryRequest,
    *,
    policy: str,
    enabled: bool,
    opt_outs: list[str],
) -> str:
    if not enabled:
        return "transition replay disabled: " + ", ".join(opt_outs)
    if q2_only_bucketed_hour_of_week(request):
        return "single hour-of-week bucketed Q2 uses exact split duration partials"
    if q2_only_unbucketed(request):
        return "single unbucketed Q2 uses additive duration partials"
    if boundary_family_canonical_default(request):
        return "boundary-family queries use one AP-seeded observer quotient"
    return f"explicit transition replay policy {policy}"
