"""Planner-facing summaries for executable carrier laws."""

from __future__ import annotations

from vivace_olap.carriers.laws import CarrierLaw, law_for_contract
from vivace_olap.ir.contracts import OperatorContract


def carrier_law_summary_for_contract(contract: OperatorContract) -> dict[str, object]:
    """Return a serializable carrier-law summary for planner/debug artifacts."""
    law: CarrierLaw = law_for_contract(contract)
    return {
        "node_id": contract.node_id,
        "operator": contract.operator,
        **law.to_dict(),
    }


def carrier_law_summaries_for_contracts(
    contracts: tuple[OperatorContract, ...],
) -> tuple[dict[str, object], ...]:
    return tuple(carrier_law_summary_for_contract(contract) for contract in contracts)
