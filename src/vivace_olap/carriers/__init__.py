"""Physical carrier helpers for composable temporal OLAP execution."""

from vivace_olap.carriers.boundary_basis import boundary_basis_lazy
from vivace_olap.carriers.count_delta import (
    coalesce_step_timeline_lazy,
    count_delta_events_from_intervals,
    count_delta_events_lazy,
    count_step_timeline_lazy,
    count_timeline_from_delta_events,
    count_timeline_from_delta_events_lazy,
)
from vivace_olap.carriers.duration_partials import (
    duration_partials_from_intervals,
    duration_partials_lazy,
)
from vivace_olap.carriers.invariants import assert_key_time_sorted_non_overlapping
from vivace_olap.carriers.laws import (
    CarrierLaw,
    all_carrier_laws,
    assert_local_finalization_allowed,
    carrier_law_by_id,
    law_for_contract,
    merge_duration_partial_frames,
)
from vivace_olap.carriers.sinks import (
    CountTimelineSink,
    DurationAggregateSink,
    ThresholdWindowSink,
    WindowFilterSink,
)

__all__ = [
    "boundary_basis_lazy",
    "coalesce_step_timeline_lazy",
    "count_delta_events_from_intervals",
    "count_delta_events_lazy",
    "count_step_timeline_lazy",
    "count_timeline_from_delta_events",
    "count_timeline_from_delta_events_lazy",
    "duration_partials_from_intervals",
    "duration_partials_lazy",
    "assert_key_time_sorted_non_overlapping",
    "CarrierLaw",
    "all_carrier_laws",
    "assert_local_finalization_allowed",
    "carrier_law_by_id",
    "law_for_contract",
    "merge_duration_partial_frames",
    "CountTimelineSink",
    "DurationAggregateSink",
    "ThresholdWindowSink",
    "WindowFilterSink",
]
