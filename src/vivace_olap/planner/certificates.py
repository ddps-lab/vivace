"""Exactness certificates for CP/AP fan-out planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vivace_olap.carriers.laws import law_for_contract
from vivace_olap.ir.contracts import contract_for_node
from vivace_olap.ir.nodes import LogicalNode, LogicalPlan
from vivace_olap.ir.types import CarrierInvariant, MergeLaw, MaterializationPolicy


@dataclass(frozen=True)
class FanoutAxes:
    time_ap: bool = True
    pk_shard: bool = False
    cohort_shard: bool = False

    @classmethod
    def from_value(cls, value: "FanoutAxes | dict[str, Any] | None") -> "FanoutAxes":
        if value is None:
            return cls()
        if isinstance(value, FanoutAxes):
            return value
        return cls(
            time_ap=bool(value.get("time_ap", value.get("time", True))),
            pk_shard=bool(value.get("pk_shard", False)),
            cohort_shard=bool(value.get("cohort_shard", False)),
        )

    def to_dict(self) -> dict[str, bool]:
        return {
            "time_ap": self.time_ap,
            "pk_shard": self.pk_shard,
            "cohort_shard": self.cohort_shard,
        }


@dataclass(frozen=True)
class NodeCertificate:
    node_id: str
    operator: str
    certified: bool
    inputs: tuple[str, ...]
    carrier_law_id: str | None
    merge_law: str | None
    output_carrier: str | None
    materialization_policy: str | None
    required_global_barrier: str | None
    input_invariants: tuple[str, ...]
    output_invariants: tuple[str, ...]
    merge_partition_invariant: str | None
    reject_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "operator": self.operator,
            "certified": self.certified,
            "inputs": list(self.inputs),
            "carrier_law_id": self.carrier_law_id,
            "merge_law": self.merge_law,
            "output_carrier": self.output_carrier,
            "materialization_policy": self.materialization_policy,
            "required_global_barrier": self.required_global_barrier,
            "input_invariants": list(self.input_invariants),
            "output_invariants": list(self.output_invariants),
            "merge_partition_invariant": self.merge_partition_invariant,
            "reject_reasons": list(self.reject_reasons),
        }


@dataclass(frozen=True)
class TerminalOutputCertificate:
    node_id: str
    operator: str
    certified: bool
    terminal_carrier: str | None
    carrier_law_id: str | None
    merge_law: str | None
    finalizer: str | None
    required_global_barrier: str | None
    unsafe_local_finalization: tuple[str, ...]
    required_invariants: tuple[str, ...]
    reject_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "operator": self.operator,
            "certified": self.certified,
            "terminal_carrier": self.terminal_carrier,
            "carrier_law_id": self.carrier_law_id,
            "merge_law": self.merge_law,
            "finalizer": self.finalizer,
            "required_global_barrier": self.required_global_barrier,
            "unsafe_local_finalization": list(self.unsafe_local_finalization),
            "required_invariants": list(self.required_invariants),
            "reject_reasons": list(self.reject_reasons),
        }


@dataclass(frozen=True)
class ExactnessCertificate:
    plan_id: str
    certified: bool
    fanout_axes: FanoutAxes
    nodes: tuple[NodeCertificate, ...]
    outputs: tuple[TerminalOutputCertificate, ...]
    reject_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "certified": self.certified,
            "fanout_axes": self.fanout_axes.to_dict(),
            "nodes": [node.to_dict() for node in self.nodes],
            "outputs": [output.to_dict() for output in self.outputs],
            "reject_reasons": list(self.reject_reasons),
        }


def _terminal_carrier(node: LogicalNode) -> str | None:
    try:
        contract = contract_for_node(node)
    except ValueError:
        return None
    if not contract.valid_carriers:
        return None
    return contract.valid_carriers[-1].value


def _required_global_barrier(node: LogicalNode) -> str | None:
    try:
        contract = contract_for_node(node)
        law = law_for_contract(contract)
    except ValueError:
        return None
    if law.required_global_barrier is not None:
        return law.required_global_barrier
    if contract.operator == "threshold_window":
        return "complete_step_timeline_before_threshold_window"
    if contract.materialization_policy is MaterializationPolicy.SINK:
        return "merge_before_sink_finalization"
    return None


def _axis_reject_reasons(
    *,
    law_unsafe_axes: tuple[str, ...],
    fanout_axes: FanoutAxes,
    required_global_barrier: str | None = None,
    global_barriers_supported: bool = False,
) -> tuple[str, ...]:
    if required_global_barrier is not None and global_barriers_supported:
        return ()
    reasons: list[str] = []
    if fanout_axes.pk_shard and "pk_shard" in law_unsafe_axes:
        reasons.append("unsafe_local_finalization:pk_shard")
    if fanout_axes.cohort_shard and "cohort_shard" in law_unsafe_axes:
        reasons.append("unsafe_local_finalization:cohort_shard")
    return tuple(reasons)


def _unique_invariants(*groups: tuple[CarrierInvariant, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(invariant.value for group in groups for invariant in group))


def _certify_node(
    node: LogicalNode,
    *,
    prior_certificates: dict[str, NodeCertificate],
    fanout_axes: FanoutAxes,
    global_barriers_supported: bool,
) -> NodeCertificate:
    try:
        contract = contract_for_node(node)
        law = law_for_contract(contract)
    except ValueError as exc:
        return NodeCertificate(
            node_id=node.node_id,
            operator=node.operator,
            certified=False,
            inputs=node.inputs,
            carrier_law_id=None,
            merge_law=None,
            output_carrier=_terminal_carrier(node),
            materialization_policy=None,
            required_global_barrier=None,
            input_invariants=(),
            output_invariants=(),
            merge_partition_invariant=None,
            reject_reasons=(f"unsupported_operator:{exc}",),
        )

    reject_reasons: list[str] = []
    required_input_invariants = _unique_invariants(contract.input_invariants, law.input_invariants)
    produced_output_invariants = _unique_invariants(contract.output_invariants, law.output_invariants)

    for input_id in node.inputs:
        input_certificate = prior_certificates.get(input_id)
        if input_certificate is None:
            reject_reasons.append(f"missing_input:{node.node_id}:{input_id}")
            continue
        if not input_certificate.certified:
            reject_reasons.append(f"uncertified_input:{node.node_id}:{input_id}")
            continue
        available = set(input_certificate.output_invariants)
        for invariant in required_input_invariants:
            if invariant not in available:
                reject_reasons.append(f"missing_required_input_invariant:{node.node_id}:{input_id}:{invariant}")

    if node.inputs:
        reject_reasons.extend(
            _axis_reject_reasons(
                law_unsafe_axes=law.unsafe_local_finalization,
                fanout_axes=fanout_axes,
                required_global_barrier=law.required_global_barrier,
                global_barriers_supported=global_barriers_supported,
            )
        )

    if law.merge_law is MergeLaw.NONE and not law.allowed_as_intermediate:
        reject_reasons.append("intermediate_fanout_certificate_not_allowed")

    if fanout_axes.time_ap and law.merge_law is not MergeLaw.NONE and law.merge_partition_invariant is None:
        reject_reasons.append("missing_time_partition_invariant")
    if law.required_global_barrier is not None and not global_barriers_supported:
        reject_reasons.append(f"required_global_barrier_not_supported:{law.required_global_barrier}")

    return NodeCertificate(
        node_id=node.node_id,
        operator=node.operator,
        certified=not reject_reasons,
        inputs=node.inputs,
        carrier_law_id=law.law_id,
        merge_law=law.merge_law.value,
        output_carrier=contract.valid_carriers[-1].value if contract.valid_carriers else None,
        materialization_policy=contract.materialization_policy.value,
        required_global_barrier=_required_global_barrier(node),
        input_invariants=required_input_invariants,
        output_invariants=produced_output_invariants,
        merge_partition_invariant=(
            law.merge_partition_invariant.value
            if law.merge_partition_invariant is not None
            else None
        ),
        reject_reasons=tuple(dict.fromkeys(reject_reasons)),
    )


def _certify_output(
    node: LogicalNode,
    *,
    fanout_axes: FanoutAxes,
    global_barriers_supported: bool,
) -> TerminalOutputCertificate:
    try:
        contract = contract_for_node(node)
        law = law_for_contract(contract)
    except ValueError as exc:
        return TerminalOutputCertificate(
            node_id=node.node_id,
            operator=node.operator,
            certified=False,
            terminal_carrier=_terminal_carrier(node),
            carrier_law_id=None,
            merge_law=None,
            finalizer=None,
            required_global_barrier=None,
            unsafe_local_finalization=(),
            required_invariants=(),
            reject_reasons=(f"unsupported_operator:{exc}",),
        )

    reject_reasons: list[str] = []
    if not law.terminal_fanout_certificate_allowed:
        reject_reasons.append("terminal_fanout_certificate_not_allowed")
    if law.merge_law is MergeLaw.NONE:
        reject_reasons.append("terminal_merge_law_none")
    if fanout_axes.time_ap and law.merge_partition_invariant is None:
        reject_reasons.append("missing_time_partition_invariant")
    if law.required_global_barrier is not None and not global_barriers_supported:
        reject_reasons.append(f"required_global_barrier_not_supported:{law.required_global_barrier}")
    reject_reasons.extend(
        _axis_reject_reasons(
            law_unsafe_axes=law.unsafe_local_finalization,
            fanout_axes=fanout_axes,
            required_global_barrier=law.required_global_barrier,
            global_barriers_supported=global_barriers_supported,
        )
    )

    required_invariants = tuple(
        invariant.value
        for invariant in (*law.input_invariants, *law.output_invariants)
    )
    if law.merge_partition_invariant is not None:
        required_invariants = (*required_invariants, law.merge_partition_invariant.value)

    return TerminalOutputCertificate(
        node_id=node.node_id,
        operator=node.operator,
        certified=not reject_reasons,
        terminal_carrier=contract.valid_carriers[-1].value if contract.valid_carriers else None,
        carrier_law_id=law.law_id,
        merge_law=law.merge_law.value,
        finalizer=law.finalize_semantics,
        required_global_barrier=_required_global_barrier(node),
        unsafe_local_finalization=law.unsafe_local_finalization,
        required_invariants=tuple(dict.fromkeys(required_invariants)),
        reject_reasons=tuple(reject_reasons),
    )


def certify_logical_plan_for_fanout(
    plan: LogicalPlan,
    *,
    fanout_axes: FanoutAxes | dict[str, Any] | None = None,
    global_barriers_supported: bool = True,
) -> ExactnessCertificate:
    axes = FanoutAxes.from_value(fanout_axes)
    node_by_id = {node.node_id: node for node in plan.nodes}
    reachable_ids: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in reachable_ids:
            return
        reachable_ids.add(node_id)
        node = node_by_id.get(node_id)
        if node is None:
            return
        for input_id in node.inputs:
            visit(input_id)

    for output_id in plan.outputs:
        visit(output_id)

    relevant_nodes = tuple(node for node in plan.nodes if node.node_id in reachable_ids)
    node_certificates: list[NodeCertificate] = []
    prior_certificates: dict[str, NodeCertificate] = {}
    for node in relevant_nodes:
        certificate = _certify_node(
            node,
            prior_certificates=prior_certificates,
            fanout_axes=axes,
            global_barriers_supported=global_barriers_supported,
        )
        node_certificates.append(certificate)
        prior_certificates[node.node_id] = certificate
    output_certificates = tuple(
        _certify_output(node, fanout_axes=axes, global_barriers_supported=global_barriers_supported)
        for node in plan.output_nodes
    )
    reject_reasons = tuple(dict.fromkeys(
        (
            reason
            for node in node_certificates
            for reason in node.reject_reasons
        ),
    ))
    reject_reasons = tuple(dict.fromkeys((
        *reject_reasons,
        *(
            reason
            for output in output_certificates
            for reason in output.reject_reasons
        ),
    )))
    return ExactnessCertificate(
        plan_id=plan.plan_id,
        certified=(
            all(node.certified for node in node_certificates)
            and all(output.certified for output in output_certificates)
            and not reject_reasons
        ),
        fanout_axes=axes,
        nodes=tuple(node_certificates),
        outputs=output_certificates,
        reject_reasons=tuple(dict.fromkeys(reject_reasons)),
    )
