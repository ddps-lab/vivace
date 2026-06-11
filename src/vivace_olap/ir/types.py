"""Logical result types and physical carrier names for temporal OLAP plans."""

from __future__ import annotations

from enum import Enum


class LogicalType(str, Enum):
    TRANSITION_STREAM = "transition_stream"
    WINDOW = "window"
    VALUE_WINDOW = "value_window"
    STEP_TIMELINE = "step_timeline"
    PARTIAL_AGGREGATE = "partial_aggregate"
    ALIGNED_WINDOW = "aligned_window"
    RANKED_STEP = "ranked_step"
    RESULT_FRAME = "result_frame"


class PhysicalCarrier(str, Enum):
    FULL_TIMELINE = "full_timeline"
    BOUNDARY_BASIS = "boundary_basis"
    OBSERVER_BASIS = "observer_basis"
    WINDOW = "window"
    COUNT_DELTA = "count_delta"
    STEP_TIMELINE = "step_timeline"
    DURATION_PARTIAL = "duration_partial"
    ALIGNED = "aligned"
    SPILLED = "spilled"


class MergeLaw(str, Enum):
    NONE = "none"
    INTERVAL_UNION = "interval_union"
    BOOLEAN_SAME_BASE = "boolean_same_base"
    ADDITIVE_DURATION_PARTIALS = "additive_duration_partials"
    COUNT_DELTAS = "count_deltas"


class CoalesceLaw(str, Enum):
    NONE = "none"
    ADJACENT_EQUAL_KEY_INTERVALS = "adjacent_equal_key_intervals"
    STEP_TIMELINE_SEGMENTS = "step_timeline_segments"
    GROUP_THRESHOLD_INTERVALS = "group_threshold_intervals"


class CarrierInvariant(str, Enum):
    KEY_TIME_SORTED_NON_OVERLAPPING = "key_time_sorted_non_overlapping"
    COMPLETE_STEP_TIMELINE = "complete_step_timeline"
    DISJOINT_TIME_PARTITIONS = "disjoint_time_partitions"


class MaterializationPolicy(str, Enum):
    LAZY = "lazy"
    BARRIER = "barrier"
    SINK = "sink"
