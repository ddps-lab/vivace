"""Executable carrier-law metadata for same-base temporal OLAP plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import polars as pl

from vivace_olap.ir.contracts import OperatorContract
from vivace_olap.ir.types import CarrierInvariant, MergeLaw, PhysicalCarrier


@dataclass(frozen=True)
class CarrierLaw:
    """A merge/finalize law for a physical carrier family."""

    law_id: str
    merge_law: MergeLaw
    carriers: tuple[PhysicalCarrier, ...]
    input_invariants: tuple[CarrierInvariant, ...]
    output_invariants: tuple[CarrierInvariant, ...]
    merge_partition_invariant: CarrierInvariant | None
    merge_semantics: str
    finalize_semantics: str
    unsafe_local_finalization: tuple[str, ...] = ()
    terminal_fanout_certificate_allowed: bool = True
    allowed_as_intermediate: bool = True
    required_global_barrier: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "law_id": self.law_id,
            "merge_law": self.merge_law.value,
            "carriers": [carrier.value for carrier in self.carriers],
            "input_invariants": [invariant.value for invariant in self.input_invariants],
            "output_invariants": [invariant.value for invariant in self.output_invariants],
            "merge_partition_invariant": (
                self.merge_partition_invariant.value
                if self.merge_partition_invariant is not None
                else None
            ),
            "merge_semantics": self.merge_semantics,
            "finalize_semantics": self.finalize_semantics,
            "unsafe_local_finalization": list(self.unsafe_local_finalization),
            "terminal_fanout_certificate_allowed": self.terminal_fanout_certificate_allowed,
            "allowed_as_intermediate": self.allowed_as_intermediate,
            "required_global_barrier": self.required_global_barrier,
        }


INTERVAL_UNION_LAW = CarrierLaw(
    law_id="interval_union_disjoint_partitions",
    merge_law=MergeLaw.INTERVAL_UNION,
    carriers=(PhysicalCarrier.WINDOW, PhysicalCarrier.BOUNDARY_BASIS, PhysicalCarrier.OBSERVER_BASIS),
    input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    merge_partition_invariant=CarrierInvariant.DISJOINT_TIME_PARTITIONS,
    merge_semantics="sorted union plus adjacent equal-key boundary coalescing",
    finalize_semantics="coalesced interval windows",
)

BOOLEAN_SAME_BASE_LAW = CarrierLaw(
    law_id="boolean_same_base_interval_union",
    merge_law=MergeLaw.BOOLEAN_SAME_BASE,
    carriers=(PhysicalCarrier.WINDOW, PhysicalCarrier.BOUNDARY_BASIS, PhysicalCarrier.OBSERVER_BASIS),
    input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    merge_partition_invariant=CarrierInvariant.DISJOINT_TIME_PARTITIONS,
    merge_semantics="boolean windows preserve the same PK/time basis before interval union",
    finalize_semantics="coalesced boolean interval windows",
)

ADDITIVE_DURATION_PARTIALS_LAW = CarrierLaw(
    law_id="additive_duration_partials",
    merge_law=MergeLaw.ADDITIVE_DURATION_PARTIALS,
    carriers=(PhysicalCarrier.DURATION_PARTIAL,),
    input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    output_invariants=(CarrierInvariant.DISJOINT_TIME_PARTITIONS,),
    merge_partition_invariant=CarrierInvariant.DISJOINT_TIME_PARTITIONS,
    merge_semantics="sum weighted duration, duration, and slot counts; min/max value per group",
    finalize_semantics="duration aggregate rows by group",
)

COUNT_DELTAS_LAW = CarrierLaw(
    law_id="count_delta_endpoint_addition",
    merge_law=MergeLaw.COUNT_DELTAS,
    carriers=(PhysicalCarrier.COUNT_DELTA, PhysicalCarrier.STEP_TIMELINE),
    input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    output_invariants=(CarrierInvariant.COMPLETE_STEP_TIMELINE,),
    merge_partition_invariant=CarrierInvariant.DISJOINT_TIME_PARTITIONS,
    merge_semantics="sum +/- endpoint deltas by group and time",
    finalize_semantics="global cumulative sum into a complete count step timeline",
)

ALIGNED_TIMELINE_LAW = CarrierLaw(
    law_id="aligned_timeline_disjoint_partitions",
    merge_law=MergeLaw.INTERVAL_UNION,
    carriers=(PhysicalCarrier.ALIGNED,),
    input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    merge_partition_invariant=CarrierInvariant.DISJOINT_TIME_PARTITIONS,
    merge_semantics="concatenate disjoint aligned time partitions and coalesce adjacent rows only when payloads match",
    finalize_semantics="canonical aligned step timeline",
    unsafe_local_finalization=("pk_shard",),
)

THRESHOLD_FROM_COMPLETE_COUNT_TIMELINE_LAW = CarrierLaw(
    law_id="threshold_from_complete_count_timeline",
    merge_law=MergeLaw.INTERVAL_UNION,
    carriers=(PhysicalCarrier.STEP_TIMELINE, PhysicalCarrier.WINDOW),
    input_invariants=(CarrierInvariant.COMPLETE_STEP_TIMELINE,),
    output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    merge_partition_invariant=CarrierInvariant.DISJOINT_TIME_PARTITIONS,
    merge_semantics="coalesce threshold windows after global count-timeline finalization",
    finalize_semantics="thresholded group windows from a complete count timeline",
    unsafe_local_finalization=("pk_shard", "cohort_shard"),
    required_global_barrier="complete_step_timeline_before_threshold_window",
)

PASSTHROUGH_LAW = CarrierLaw(
    law_id="same_base_passthrough",
    merge_law=MergeLaw.NONE,
    carriers=(PhysicalCarrier.FULL_TIMELINE, PhysicalCarrier.BOUNDARY_BASIS, PhysicalCarrier.WINDOW),
    input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
    merge_partition_invariant=None,
    merge_semantics="no independent merge; downstream sink law determines reduction",
    finalize_semantics="same-base carrier passthrough",
    terminal_fanout_certificate_allowed=False,
    allowed_as_intermediate=True,
)


_LAWS_BY_ID: dict[str, CarrierLaw] = {
    law.law_id: law
    for law in (
        INTERVAL_UNION_LAW,
        BOOLEAN_SAME_BASE_LAW,
        ADDITIVE_DURATION_PARTIALS_LAW,
        COUNT_DELTAS_LAW,
        ALIGNED_TIMELINE_LAW,
        THRESHOLD_FROM_COMPLETE_COUNT_TIMELINE_LAW,
        PASSTHROUGH_LAW,
    )
}


def all_carrier_laws() -> tuple[CarrierLaw, ...]:
    return tuple(_LAWS_BY_ID.values())


def carrier_law_by_id(law_id: str) -> CarrierLaw:
    try:
        return _LAWS_BY_ID[law_id]
    except KeyError as exc:
        raise ValueError(f"Unknown carrier law '{law_id}'") from exc


def law_for_contract(contract: OperatorContract) -> CarrierLaw:
    """Return the executable law that corresponds to an operator contract."""
    if contract.operator == "threshold_window":
        return THRESHOLD_FROM_COMPLETE_COUNT_TIMELINE_LAW
    if PhysicalCarrier.ALIGNED in contract.valid_carriers:
        return ALIGNED_TIMELINE_LAW
    if contract.merge_law is MergeLaw.INTERVAL_UNION:
        return INTERVAL_UNION_LAW
    if contract.merge_law is MergeLaw.BOOLEAN_SAME_BASE:
        return BOOLEAN_SAME_BASE_LAW
    if contract.merge_law is MergeLaw.ADDITIVE_DURATION_PARTIALS:
        return ADDITIVE_DURATION_PARTIALS_LAW
    if contract.merge_law is MergeLaw.COUNT_DELTAS:
        return COUNT_DELTAS_LAW
    if contract.merge_law is MergeLaw.NONE:
        return PASSTHROUGH_LAW
    raise ValueError(f"Unsupported merge law for contract '{contract.node_id}': {contract.merge_law}")


def assert_local_finalization_allowed(
    law: CarrierLaw,
    *,
    pk_sharded: bool = False,
    cohort_sharded: bool = False,
) -> None:
    """Reject local finalization when a law requires a globally complete carrier."""
    active_partitioning = {
        "pk_shard": pk_sharded,
        "cohort_shard": cohort_sharded,
    }
    violations = [
        name for name in law.unsafe_local_finalization
        if active_partitioning.get(name, False)
    ]
    if violations:
        raise ValueError(
            f"{law.law_id} requires global finalization before local output; "
            f"unsafe_partitioning={violations}"
        )


def merge_duration_partial_frames(
    frames: Iterable[pl.DataFrame],
    *,
    value_column: str,
    group_columns: list[str],
) -> pl.DataFrame:
    """Merge duration partial carriers using the additive-duration law."""
    partials = [frame for frame in frames if frame.height > 0]
    min_column = f"min_{value_column}"
    max_column = f"max_{value_column}"
    if not partials:
        schema: dict[str, type[pl.datatypes.DataType]] = {
            "_weighted_sum": pl.Float64,
            "total_duration_s": pl.Float64,
            "slot_count": pl.UInt32,
            min_column: pl.Float64,
            max_column: pl.Float64,
        }
        return pl.DataFrame(schema={**{column: pl.String for column in group_columns}, **schema})
    combined = pl.concat(partials, how="vertical")
    aggregations = [
        pl.col("_weighted_sum").sum().alias("_weighted_sum"),
        pl.col("total_duration_s").sum().alias("total_duration_s"),
        pl.col("slot_count").sum().alias("slot_count"),
        pl.col(min_column).min().alias(min_column),
        pl.col(max_column).max().alias(max_column),
    ]
    if not group_columns:
        return combined.select(aggregations)
    return combined.group_by(group_columns).agg(aggregations).sort(group_columns)
