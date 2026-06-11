"""Contract inference for the first typed temporal OLAP IR layer."""

from __future__ import annotations

from dataclasses import dataclass

from vivace_olap.ir.expr import observer_ids, required_columns
from vivace_olap.ir.nodes import LogicalNode, LogicalPlan
from vivace_olap.ir.types import (
    CarrierInvariant,
    CoalesceLaw,
    LogicalType,
    MaterializationPolicy,
    MergeLaw,
    PhysicalCarrier,
)


@dataclass(frozen=True)
class OperatorContract:
    node_id: str
    operator: str
    output_type: LogicalType
    required_columns: frozenset[str]
    required_observers: frozenset[str]
    preserves_same_base: bool
    merge_law: MergeLaw
    coalesce_law: CoalesceLaw
    materialization_policy: MaterializationPolicy
    valid_carriers: tuple[PhysicalCarrier, ...]
    exactness_preconditions: tuple[str, ...]
    carrier_preconditions: tuple[str, ...] = ()
    input_invariants: tuple[CarrierInvariant, ...] = ()
    output_invariants: tuple[CarrierInvariant, ...] = ()


def contract_for_node(node: LogicalNode) -> OperatorContract:
    columns = set(required_columns(node.predicate))
    if node.value_column:
        columns.add(node.value_column)
    columns.update(node.group_columns)
    columns.update(column for column in node.columns if column not in {"From", "To"})

    if node.operator == "predicate_window":
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=observer_ids(node.predicate),
            preserves_same_base=True,
            merge_law=MergeLaw.INTERVAL_UNION,
            coalesce_law=CoalesceLaw.ADJACENT_EQUAL_KEY_INTERVALS,
            materialization_policy=MaterializationPolicy.LAZY,
            valid_carriers=(
                PhysicalCarrier.FULL_TIMELINE,
                PhysicalCarrier.BOUNDARY_BASIS,
                PhysicalCarrier.WINDOW,
            ),
            exactness_preconditions=("predicate columns are event-aligned in the transition stream",),
            output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
        )
    if node.operator == "boolean_window":
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=observer_ids(node.predicate),
            preserves_same_base=True,
            merge_law=MergeLaw.BOOLEAN_SAME_BASE,
            coalesce_law=CoalesceLaw.ADJACENT_EQUAL_KEY_INTERVALS,
            materialization_policy=MaterializationPolicy.LAZY,
            valid_carriers=(
                PhysicalCarrier.FULL_TIMELINE,
                PhysicalCarrier.BOUNDARY_BASIS,
                PhysicalCarrier.WINDOW,
            ),
            exactness_preconditions=("all boolean inputs share the same PK base and event partition",),
            input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
            output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
        )
    if node.operator == "bind_value":
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=frozenset(),
            preserves_same_base=True,
            merge_law=MergeLaw.NONE,
            coalesce_law=CoalesceLaw.NONE,
            materialization_policy=MaterializationPolicy.LAZY,
            valid_carriers=(
                PhysicalCarrier.FULL_TIMELINE,
                PhysicalCarrier.BOUNDARY_BASIS,
                PhysicalCarrier.WINDOW,
            ),
            exactness_preconditions=("bound value is carried by the input interval state",),
            carrier_preconditions=(
                "window carrier requires an actual upstream materialized window input",
            ),
            input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
            output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
        )
    if node.operator == "project_window":
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=frozenset(),
            preserves_same_base=True,
            merge_law=MergeLaw.INTERVAL_UNION,
            coalesce_law=CoalesceLaw.NONE,
            materialization_policy=MaterializationPolicy.LAZY,
            valid_carriers=(
                PhysicalCarrier.FULL_TIMELINE,
                PhysicalCarrier.BOUNDARY_BASIS,
                PhysicalCarrier.WINDOW,
            ),
            exactness_preconditions=("projected columns are carried by the input interval state",),
            input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
            output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
        )
    if node.operator == "coalesce_window":
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=frozenset(),
            preserves_same_base=True,
            merge_law=MergeLaw.INTERVAL_UNION,
            coalesce_law=CoalesceLaw.ADJACENT_EQUAL_KEY_INTERVALS,
            materialization_policy=MaterializationPolicy.LAZY,
            valid_carriers=(
                PhysicalCarrier.FULL_TIMELINE,
                PhysicalCarrier.BOUNDARY_BASIS,
                PhysicalCarrier.WINDOW,
            ),
            exactness_preconditions=("input windows are exact and key-time sorted before adjacent coalescing",),
            input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
            output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
        )
    if node.operator == "duration_aggregate":
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=frozenset(),
            preserves_same_base=False,
            merge_law=MergeLaw.ADDITIVE_DURATION_PARTIALS,
            coalesce_law=CoalesceLaw.NONE,
            materialization_policy=MaterializationPolicy.SINK,
            valid_carriers=(PhysicalCarrier.DURATION_PARTIAL,),
            exactness_preconditions=("duration partials are additive over disjoint time partitions",),
            input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
            output_invariants=(CarrierInvariant.DISJOINT_TIME_PARTITIONS,),
        )
    if node.operator == "count_timeline":
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=frozenset(),
            preserves_same_base=False,
            merge_law=MergeLaw.COUNT_DELTAS,
            coalesce_law=CoalesceLaw.STEP_TIMELINE_SEGMENTS,
            materialization_policy=MaterializationPolicy.LAZY,
            valid_carriers=(
                PhysicalCarrier.COUNT_DELTA,
                PhysicalCarrier.STEP_TIMELINE,
            ),
            exactness_preconditions=("input windows have exact start/end endpoints per entity",),
            input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
            output_invariants=(CarrierInvariant.COMPLETE_STEP_TIMELINE,),
        )
    if node.operator == "threshold_window":
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=frozenset(),
            preserves_same_base=False,
            merge_law=MergeLaw.INTERVAL_UNION,
            coalesce_law=CoalesceLaw.GROUP_THRESHOLD_INTERVALS,
            materialization_policy=MaterializationPolicy.SINK,
            valid_carriers=(
                PhysicalCarrier.STEP_TIMELINE,
                PhysicalCarrier.WINDOW,
            ),
            exactness_preconditions=("step timeline is sorted and complete before thresholding",),
            input_invariants=(CarrierInvariant.COMPLETE_STEP_TIMELINE,),
            output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
        )
    if node.operator in {
        "aligned_compare_window",
        "aligned_count_timeline",
        "aligned_winner_timeline",
        "aligned_top_k_timeline",
    }:
        return OperatorContract(
            node_id=node.node_id,
            operator=node.operator,
            output_type=node.output_type,
            required_columns=frozenset(columns),
            required_observers=frozenset(),
            preserves_same_base=False,
            merge_law=MergeLaw.INTERVAL_UNION,
            coalesce_law=CoalesceLaw.STEP_TIMELINE_SEGMENTS,
            materialization_policy=MaterializationPolicy.SINK,
            valid_carriers=(PhysicalCarrier.ALIGNED,),
            exactness_preconditions=(
                "aligned result partitions cover disjoint time ranges",
                "cohort membership is fixed for the request before fan-out",
            ),
            input_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
            output_invariants=(CarrierInvariant.KEY_TIME_SORTED_NON_OVERLAPPING,),
        )
    raise ValueError(f"Unsupported IR operator: {node.operator}")


def contracts_for_plan(plan: LogicalPlan) -> tuple[OperatorContract, ...]:
    return tuple(contract_for_node(node) for node in plan.nodes)
