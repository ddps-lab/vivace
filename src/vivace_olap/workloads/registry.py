"""Workload manifest discovery and filtering."""

from __future__ import annotations

from pathlib import Path

from vivace_olap.workloads.definitions import WorkloadSpec, WorkloadSuite


MANIFEST_ROOT = Path(__file__).resolve().parent / "manifests"


def iter_manifest_paths(root: Path = MANIFEST_ROOT) -> tuple[Path, ...]:
    return tuple(sorted(root.glob("*.yaml")))


def load_suite(path_or_id: str | Path) -> WorkloadSuite:
    candidate = Path(path_or_id)
    if candidate.exists():
        return WorkloadSuite.from_file(candidate)
    path = MANIFEST_ROOT / f"{path_or_id}.yaml"
    if not path.exists():
        available = ", ".join(path.stem for path in iter_manifest_paths())
        raise KeyError(f"Unknown workload suite '{path_or_id}'. Available: {available}")
    return WorkloadSuite.from_file(path)


def load_all_suites(root: Path = MANIFEST_ROOT) -> tuple[WorkloadSuite, ...]:
    suites = tuple(WorkloadSuite.from_file(path) for path in iter_manifest_paths(root))
    seen: set[str] = set()
    duplicate_suites: set[str] = set()
    seen_workloads: set[str] = set()
    duplicate_workloads: set[str] = set()
    for suite in suites:
        if suite.id in seen:
            duplicate_suites.add(suite.id)
        seen.add(suite.id)
        for workload in suite.workloads:
            if workload.id in seen_workloads:
                duplicate_workloads.add(workload.id)
            seen_workloads.add(workload.id)
    if duplicate_suites:
        raise ValueError(f"Duplicate workload suite ids: {sorted(duplicate_suites)}")
    if duplicate_workloads:
        raise ValueError(f"Duplicate workload ids: {sorted(duplicate_workloads)}")
    return suites


def load_workloads(*, include_disabled: bool = False) -> tuple[WorkloadSpec, ...]:
    workloads = tuple(workload for suite in load_all_suites() for workload in suite.workloads)
    if include_disabled:
        return workloads
    return tuple(workload for workload in workloads if workload.enabled)


def get_workload(workload_id: str, *, include_disabled: bool = True) -> WorkloadSpec:
    for workload in load_workloads(include_disabled=include_disabled):
        if workload.id == workload_id:
            return workload
    raise KeyError(f"Unknown workload '{workload_id}'")


def workloads_for_suite(suite_id: str, *, include_disabled: bool = False) -> tuple[WorkloadSpec, ...]:
    suite = load_suite(suite_id)
    if include_disabled:
        return suite.workloads
    return tuple(workload for workload in suite.workloads if workload.enabled)


def workloads_for_trigger(trigger: str, *, include_disabled: bool = False) -> tuple[WorkloadSpec, ...]:
    return tuple(
        workload
        for workload in load_workloads(include_disabled=include_disabled)
        if trigger in workload.triggers
    )
