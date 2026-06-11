"""Rule-based physical planner for one same-base temporal OLAP stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vivace_olap.ir import LogicalPlan, LogicalType, MaterializationPolicy, PhysicalCarrier, contracts_for_plan
from vivace_olap.ir.contracts import OperatorContract


@dataclass(frozen=True)
class PhysicalPlannerOptions:
    """Ablation knobs for the first narrow physical planner."""

    basis_carrier: PhysicalCarrier = PhysicalCarrier.BOUNDARY_BASIS
    materialize_windows: bool = False
    materialize_step_timeline: bool = False
    materialize_node_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PhysicalPlanNode:
    node_id: str
    logical_node_id: str | None
    operator: str
    carrier: PhysicalCarrier
    inputs: tuple[str, ...] = ()
    materializes: bool = False
    materialization_policy: MaterializationPolicy = MaterializationPolicy.LAZY
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhysicalPlan:
    plan_id: str
    nodes: tuple[PhysicalPlanNode, ...]
    outputs: tuple[str, ...]
    basis_node_id: str | None
    observer_ids: frozenset[str]
    required_columns: frozenset[str]
    exactness_preconditions: tuple[str, ...]
    options: PhysicalPlannerOptions

    def node(self, node_id: str) -> PhysicalPlanNode:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(node_id)


def plan_same_base_stage(
    logical_plan: LogicalPlan,
    *,
    options: PhysicalPlannerOptions | None = None,
) -> PhysicalPlan:
    """Choose physical carriers for the currently supported same-base IR family.

    This is intentionally rule-based. It describes the same carrier choices used
    by the replay code without replacing that execution path yet.
    """
    options = options or PhysicalPlannerOptions()
    contracts = contracts_for_plan(logical_plan)
    contract_by_id = {contract.node_id: contract for contract in contracts}
    basis_node = _basis_node(contracts, options)
    physical_nodes: list[PhysicalPlanNode] = []
    logical_to_physical: dict[str, str] = {}
    physical_by_logical: dict[str, PhysicalPlanNode] = {}
    if basis_node is not None:
        physical_nodes.append(basis_node)

    for logical_node in logical_plan.nodes:
        contract = contract_by_id[logical_node.node_id]
        input_physical_nodes = tuple(
            physical_by_logical[input_id]
            for input_id in logical_node.inputs
            if input_id in physical_by_logical
        )
        input_nodes = tuple(node.node_id for node in input_physical_nodes)
        if not input_nodes and basis_node is not None and options.basis_carrier in contract.valid_carriers:
            input_nodes = (basis_node.node_id,)
            input_physical_nodes = (basis_node,)
        physical_node = _physical_node_for_contract(
            contract,
            inputs=input_nodes,
            input_physical_nodes=input_physical_nodes,
            options=options,
        )
        physical_nodes.append(physical_node)
        logical_to_physical[logical_node.node_id] = physical_node.node_id
        physical_by_logical[logical_node.node_id] = physical_node

    return PhysicalPlan(
        plan_id=f"{logical_plan.plan_id}.physical",
        nodes=tuple(physical_nodes),
        outputs=tuple(logical_to_physical[node_id] for node_id in logical_plan.outputs),
        basis_node_id=basis_node.node_id if basis_node is not None else None,
        observer_ids=frozenset().union(*(contract.required_observers for contract in contracts)),
        required_columns=frozenset().union(*(contract.required_columns for contract in contracts)),
        exactness_preconditions=tuple(
            dict.fromkeys(precondition for contract in contracts for precondition in contract.exactness_preconditions)
        ),
        options=options,
    )


def _basis_node(
    contracts: tuple[OperatorContract, ...],
    options: PhysicalPlannerOptions,
) -> PhysicalPlanNode | None:
    basis_users = [contract for contract in contracts if options.basis_carrier in contract.valid_carriers]
    if not basis_users:
        return None
    return PhysicalPlanNode(
        node_id=f"stage.{options.basis_carrier.value}",
        logical_node_id=None,
        operator=options.basis_carrier.value,
        carrier=options.basis_carrier,
        materializes=True,
        materialization_policy=MaterializationPolicy.BARRIER,
        reasons=(
            "shared same-base carrier for observer-visible windows and value binding",
            "exact when required observers and carry columns are basis-visible",
        ),
    )


def _physical_node_for_contract(
    contract: OperatorContract,
    *,
    inputs: tuple[str, ...],
    input_physical_nodes: tuple[PhysicalPlanNode, ...],
    options: PhysicalPlannerOptions,
) -> PhysicalPlanNode:
    carrier, materializes, reasons = _carrier_choice(contract, input_physical_nodes, options)
    return PhysicalPlanNode(
        node_id=f"{contract.node_id}.{carrier.value}",
        logical_node_id=contract.node_id,
        operator=contract.operator,
        carrier=carrier,
        inputs=inputs,
        materializes=materializes,
        materialization_policy=contract.materialization_policy,
        reasons=reasons,
    )


def _carrier_choice(
    contract: OperatorContract,
    input_physical_nodes: tuple[PhysicalPlanNode, ...],
    options: PhysicalPlannerOptions,
) -> tuple[PhysicalCarrier, bool, tuple[str, ...]]:
    force_materialize = contract.node_id in options.materialize_node_ids
    if contract.operator in {"predicate_window", "boolean_window"}:
        if options.materialize_windows or force_materialize:
            return (
                PhysicalCarrier.WINDOW,
                True,
                ("ablation: materialize window carrier after basis evaluation",)
                if options.materialize_windows
                else (f"ablation: materialize after logical node {contract.node_id}",),
            )
        if options.basis_carrier in contract.valid_carriers:
            return (
                options.basis_carrier,
                False,
                ("evaluate predicate/boolean window lazily on shared basis",),
            )

    if contract.operator in {"bind_value", "project_window", "coalesce_window"}:
        if force_materialize and options.basis_carrier in contract.valid_carriers:
            return (
                options.basis_carrier,
                True,
                (f"ablation: materialize after logical node {contract.node_id}",),
            )
        materialized_window_input = any(
            node.carrier is PhysicalCarrier.WINDOW and node.materializes
            for node in input_physical_nodes
        )
        if options.materialize_windows and materialized_window_input:
            return (
                PhysicalCarrier.WINDOW,
                False,
                ("consume the materialized window carrier and preserve value columns for duration partials",),
            )
        if options.basis_carrier in contract.valid_carriers:
            return (
                options.basis_carrier,
                False,
                ("carry value/group columns on shared basis for downstream duration partials",),
            )

    if contract.operator == "duration_aggregate":
        return (
            PhysicalCarrier.DURATION_PARTIAL,
            True,
            ("sink: emit additive duration partial carrier",),
            )

    if contract.operator == "count_timeline":
        if options.materialize_step_timeline or force_materialize:
            return (
                PhysicalCarrier.STEP_TIMELINE,
                True,
                ("ablation: materialize complete step timeline instead of count deltas",)
                if options.materialize_step_timeline
                else (f"ablation: materialize after logical node {contract.node_id}",),
            )
        return (
            PhysicalCarrier.COUNT_DELTA,
            False,
            ("emit mergeable count-delta carrier before timeline materialization",),
        )

    if contract.operator == "threshold_window":
        return (
            PhysicalCarrier.WINDOW,
            True,
            ("sink: materialize threshold window from complete count timeline",),
        )

    fallback = contract.valid_carriers[0]
    return fallback, contract.materialization_policy is not MaterializationPolicy.LAZY, ("fallback first valid carrier",)


def physical_plan_to_dict(plan: PhysicalPlan) -> dict[str, Any]:
    return {
        "plan_id": plan.plan_id,
        "basis_node_id": plan.basis_node_id,
        "outputs": list(plan.outputs),
        "observer_ids": sorted(plan.observer_ids),
        "required_columns": sorted(plan.required_columns),
        "exactness_preconditions": list(plan.exactness_preconditions),
        "options": {
            "basis_carrier": plan.options.basis_carrier.value,
            "materialize_windows": plan.options.materialize_windows,
            "materialize_step_timeline": plan.options.materialize_step_timeline,
            "materialize_node_ids": sorted(plan.options.materialize_node_ids),
        },
        "nodes": [_node_to_dict(node) for node in plan.nodes],
    }


def basis_replay_physical_visit(physical_plan: PhysicalPlan | dict[str, Any], query_name: str) -> dict[str, Any]:
    """Map a planned physical query slice to the replay evaluator it requires.

    This helper intentionally visits the physical node operator/carrier pairs
    instead of inferring behavior from query names alone. It is still a narrow
    bridge to the current replay evaluator registry, not a full executor.
    """
    nodes = _physical_nodes_for_query(physical_plan, query_name)
    physical_node_ids = [str(_node_field_value(node, "node_id")) for node in nodes]
    carrier_sequence = [str(_node_field_value(node, "carrier")) for node in nodes]
    logical_node_ids = [str(_node_field_value(node, "logical_node_id")) for node in nodes]
    operator_carriers = _operator_carrier_sequence(nodes)

    dispatch_plan = _basis_replay_dispatch_plan_from_nodes(nodes, query_name)
    if dispatch_plan["evaluator_key"] is None:
        return {
            "status": "unsupported_physical_nodes",
            "source": "physical_plan_operator_carrier",
            "evaluator_key": None,
            "dispatch_plan": dispatch_plan,
            "sink_ids": list(dispatch_plan["sink_ids"]),
            "physical_node_ids": physical_node_ids,
            "carrier_sequence": carrier_sequence,
            "logical_node_ids": logical_node_ids,
            "operator_carriers": operator_carriers,
            "reason": "physical operator/carrier sequence did not match a basis replay evaluator",
        }
    return {
        "status": "visited",
        "source": "physical_plan_operator_carrier",
        "evaluator_key": dispatch_plan["evaluator_key"],
        "dispatch_plan": dispatch_plan,
        "sink_ids": list(dispatch_plan["sink_ids"]),
        "physical_node_ids": physical_node_ids,
        "carrier_sequence": carrier_sequence,
        "logical_node_ids": logical_node_ids,
        "operator_carriers": operator_carriers,
    }


def _physical_nodes_for_query(
    physical_plan: PhysicalPlan | dict[str, Any],
    query_name: str,
) -> list[PhysicalPlanNode | dict[str, Any]]:
    nodes = (
        list(physical_plan.nodes)
        if isinstance(physical_plan, PhysicalPlan)
        else [
            node
            for node in physical_plan.get("nodes", [])
            if isinstance(node, dict)
        ]
    )
    query_prefix = f"{query_name}."
    return [
        node
        for node in nodes
        if isinstance(_node_field_value(node, "logical_node_id"), str)
        and str(_node_field_value(node, "logical_node_id")).startswith(query_prefix)
    ]


def _basis_replay_dispatch_plan_from_nodes(
    nodes: list[PhysicalPlanNode | dict[str, Any]],
    query_name: str,
) -> dict[str, Any]:
    operator_carriers = {
        (str(_node_field_value(node, "operator")), str(_node_field_value(node, "carrier")))
        for node in nodes
    }
    if ("duration_aggregate", PhysicalCarrier.DURATION_PARTIAL.value) in operator_carriers:
        return basis_replay_expected_dispatch_plan("duration_additive_partial")
    if ("count_timeline", PhysicalCarrier.COUNT_DELTA.value) in operator_carriers:
        return basis_replay_expected_dispatch_plan("count_threshold_from_boundary_basis")
    if query_name == "q1" and ("predicate_window", PhysicalCarrier.BOUNDARY_BASIS.value) in operator_carriers:
        return basis_replay_expected_dispatch_plan("predicate_window_from_boundary_basis")
    if query_name in {"q3_i", "q3_u", "q3_d"} and (
        "boolean_window",
        PhysicalCarrier.BOUNDARY_BASIS.value,
    ) in operator_carriers:
        return basis_replay_expected_dispatch_plan("boolean_window_from_boundary_basis")
    return basis_replay_expected_dispatch_plan(None)


def basis_replay_expected_dispatch_plan(evaluator_key: str | None) -> dict[str, Any]:
    """Return the expected physical dispatch contract for a basis evaluator."""
    if evaluator_key in {"predicate_window_from_boundary_basis", "boolean_window_from_boundary_basis"}:
        return _basis_dispatch_plan(
            evaluator_key=evaluator_key,
            sink_ids=("window.from_boundary_basis",),
            required_carriers=(PhysicalCarrier.BOUNDARY_BASIS.value,),
        )
    if evaluator_key in {"duration_additive_partial", "bucketed_duration_additive_partial"}:
        return _basis_dispatch_plan(
            evaluator_key=evaluator_key,
            sink_ids=("duration_aggregate.additive_partials",),
            required_carriers=(PhysicalCarrier.BOUNDARY_BASIS.value, PhysicalCarrier.DURATION_PARTIAL.value),
        )
    if evaluator_key == "count_threshold_from_boundary_basis":
        return _basis_dispatch_plan(
            evaluator_key=evaluator_key,
            sink_ids=("count_timeline.count_delta", "threshold_window.from_count_timeline"),
            required_carriers=(
                PhysicalCarrier.BOUNDARY_BASIS.value,
                PhysicalCarrier.COUNT_DELTA.value,
                PhysicalCarrier.WINDOW.value,
            ),
        )
    return _basis_dispatch_plan(evaluator_key=None, sink_ids=(), required_carriers=())


def _basis_dispatch_plan(
    *,
    evaluator_key: str | None,
    sink_ids: tuple[str, ...],
    required_carriers: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "evaluator_key": evaluator_key,
        "sink_ids": list(sink_ids),
        "required_carriers": list(dict.fromkeys(required_carriers)),
    }


def _operator_carrier_sequence(nodes: list[PhysicalPlanNode | dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "operator": str(_node_field_value(node, "operator")),
            "carrier": str(_node_field_value(node, "carrier")),
        }
        for node in nodes
    ]


def _node_field(node: PhysicalPlanNode | dict[str, Any], field: str) -> Any:
    return getattr(node, field) if isinstance(node, PhysicalPlanNode) else node.get(field)


def _node_field_value(node: PhysicalPlanNode | dict[str, Any], field: str) -> Any:
    value = _node_field(node, field)
    return value.value if hasattr(value, "value") else value


def _node_to_dict(node: PhysicalPlanNode) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "logical_node_id": node.logical_node_id,
        "operator": node.operator,
        "carrier": node.carrier.value,
        "inputs": list(node.inputs),
        "materializes": node.materializes,
        "materialization_policy": node.materialization_policy.value,
        "reasons": list(node.reasons),
    }
