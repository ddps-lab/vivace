"""Workload suite registry for serverless OLAP experiments."""

from vivace_olap.workloads.definitions import (
    ExecutionSpec,
    GuardSpec,
    WorkloadSpec,
    WorkloadSuite,
    WindowSpec,
)
from vivace_olap.workloads.registry import (
    get_workload,
    load_all_suites,
    load_workloads,
    workloads_for_suite,
    workloads_for_trigger,
)

__all__ = [
    "ExecutionSpec",
    "GuardSpec",
    "WindowSpec",
    "WorkloadSpec",
    "WorkloadSuite",
    "get_workload",
    "load_all_suites",
    "load_workloads",
    "workloads_for_suite",
    "workloads_for_trigger",
]
