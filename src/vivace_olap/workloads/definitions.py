"""Manifest-backed workload specifications.

WorkloadSpec intentionally sits above QuerySpec. QuerySpec defines predicate
parameters for one dataset; WorkloadSpec defines a paper or regression unit:
what claim it exercises, when it should run, which execution target is allowed,
and which budget guard prevents accidental heavyweight runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from vivace_olap.ir import logical_plan_from_dict


VALID_ENGINES = {"vivace_olap", "mobilitydb", "duckdb_sql", "external"}
VALID_TARGETS = {
    "synthetic_unit",
    "contract_validation",
    "planner_plan_only",
    "coordinator_local",
    "remote_coordinator",
    "remote_worker",
    "remote_merge",
    "manual_sql",
    "external_baseline",
}
VALID_RUN_POLICIES = {
    "always",
    "olap_core_change",
    "local_smoke",
    "paper_quick",
    "paper_freeze",
    "contract_validation",
    "lambda_final",
    "manual",
}
REMOTE_TARGETS = {"remote_coordinator", "remote_worker", "remote_merge"}


def _as_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list")
    return tuple(str(item) for item in value)


def _as_dict(value: Any, *, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a mapping")
    return dict(value)


def _require_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing required string field: {key}")
    return value.strip()


@dataclass(frozen=True)
class WindowSpec:
    start: str
    end: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "WindowSpec | None":
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise ValueError("window must be a mapping")
        return cls(start=_require_string(payload, "start"), end=_require_string(payload, "end"))


@dataclass(frozen=True)
class ExecutionSpec:
    engine: str
    target: str
    backend: str | None = None
    mode: str | None = None
    chunking_strategy: str | None = None
    memory_mb: int | None = None
    max_workers: int | None = None
    compare_reference: bool = False
    data_mode: str | None = None
    entrypoint: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, default_engine: str) -> "ExecutionSpec":
        data = _as_dict(payload, field_name="execution")
        engine = str(data.get("engine", default_engine))
        target = _require_string(data, "target")
        if engine not in VALID_ENGINES:
            raise ValueError(f"Unsupported engine '{engine}'. Available: {sorted(VALID_ENGINES)}")
        if target not in VALID_TARGETS:
            raise ValueError(f"Unsupported execution target '{target}'. Available: {sorted(VALID_TARGETS)}")
        if target in REMOTE_TARGETS and engine != "vivace_olap":
            raise ValueError("remote_* targets are reserved for the vivace_olap Lambda runtime")
        return cls(
            engine=engine,
            target=target,
            backend=data.get("backend"),
            mode=data.get("mode"),
            chunking_strategy=data.get("chunking_strategy"),
            memory_mb=int(data["memory_mb"]) if data.get("memory_mb") is not None else None,
            max_workers=int(data["max_workers"]) if data.get("max_workers") is not None else None,
            compare_reference=bool(data.get("compare_reference", False)),
            data_mode=data.get("data_mode"),
            entrypoint=data.get("entrypoint"),
            options=_as_dict(data.get("options"), field_name="execution.options"),
        )

    @property
    def is_remote(self) -> bool:
        return self.target in REMOTE_TARGETS


@dataclass(frozen=True)
class GuardSpec:
    require_explicit_remote: bool = False
    require_explicit_external: bool = False
    require_local_cache: bool = False
    allow_s3_reference: bool = False
    max_runtime_s: int | None = None
    max_invokes: int | None = None
    max_lambda_gb_s: float | None = None
    max_spill_bytes: int | None = None
    max_estimated_cost_usd: float | None = None
    notes: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "GuardSpec":
        data = _as_dict(payload, field_name="guards")
        return cls(
            require_explicit_remote=bool(data.get("require_explicit_remote", False)),
            require_explicit_external=bool(data.get("require_explicit_external", False)),
            require_local_cache=bool(data.get("require_local_cache", False)),
            allow_s3_reference=bool(data.get("allow_s3_reference", False)),
            max_runtime_s=int(data["max_runtime_s"]) if data.get("max_runtime_s") is not None else None,
            max_invokes=int(data["max_invokes"]) if data.get("max_invokes") is not None else None,
            max_lambda_gb_s=float(data["max_lambda_gb_s"]) if data.get("max_lambda_gb_s") is not None else None,
            max_spill_bytes=int(data["max_spill_bytes"]) if data.get("max_spill_bytes") is not None else None,
            max_estimated_cost_usd=float(data["max_estimated_cost_usd"]) if data.get("max_estimated_cost_usd") is not None else None,
            notes=data.get("notes"),
        )


@dataclass(frozen=True)
class WorkloadSpec:
    id: str
    title: str
    suite_id: str
    family: str
    domain: str
    engine: str
    dataset: str
    queries: tuple[str, ...]
    claims: tuple[str, ...]
    triggers: tuple[str, ...]
    execution: ExecutionSpec
    guards: GuardSpec
    window: WindowSpec | None = None
    query_spec: str | None = None
    threshold_profile: str | None = None
    query_options: dict[str, Any] = field(default_factory=dict)
    logical_plan: dict[str, Any] | None = None
    labels: tuple[str, ...] = ()
    enabled: bool = True
    notes: str | None = None
    source_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, suite_id: str, source_path: Path | None = None) -> "WorkloadSpec":
        if not isinstance(payload, dict):
            raise ValueError("workload entries must be mappings")
        engine = str(payload.get("engine", "vivace_olap"))
        execution = ExecutionSpec.from_dict(payload.get("execution", {}), default_engine=engine)
        raw_logical_plan = payload.get("logical_plan")
        workload = cls(
            id=_require_string(payload, "id"),
            title=_require_string(payload, "title"),
            suite_id=suite_id,
            family=_require_string(payload, "family"),
            domain=str(payload.get("domain", "spotlake")),
            engine=engine,
            dataset=_require_string(payload, "dataset"),
            queries=_as_tuple(payload.get("queries"), field_name="queries"),
            claims=_as_tuple(payload.get("claims"), field_name="claims"),
            triggers=_as_tuple(payload.get("triggers"), field_name="triggers"),
            execution=execution,
            guards=GuardSpec.from_dict(payload.get("guards")),
            window=WindowSpec.from_dict(payload.get("window")),
            query_spec=payload.get("query_spec"),
            threshold_profile=payload.get("threshold_profile"),
            query_options=_as_dict(payload.get("query_options"), field_name="query_options"),
            logical_plan=None if raw_logical_plan is None else _as_dict(raw_logical_plan, field_name="logical_plan"),
            labels=_as_tuple(payload.get("labels"), field_name="labels"),
            enabled=bool(payload.get("enabled", True)),
            notes=payload.get("notes"),
            source_path=source_path,
        )
        workload.validate()
        return workload

    def validate(self) -> None:
        if self.engine not in VALID_ENGINES:
            raise ValueError(f"{self.id}: unsupported engine '{self.engine}'")
        if self.execution.engine != self.engine:
            raise ValueError(f"{self.id}: top-level engine and execution.engine disagree")
        if self.logical_plan is not None:
            if self.queries:
                raise ValueError(f"{self.id}: logical_plan workloads must leave queries empty")
            logical_plan_from_dict(self.logical_plan)
        elif not self.queries:
            raise ValueError(f"{self.id}: queries must not be empty")
        if not self.claims:
            raise ValueError(f"{self.id}: claims must not be empty")
        if not self.triggers:
            raise ValueError(f"{self.id}: triggers must not be empty")
        invalid_triggers = sorted(set(self.triggers) - VALID_RUN_POLICIES)
        if invalid_triggers:
            raise ValueError(f"{self.id}: unsupported triggers {invalid_triggers}")
        if self.execution.is_remote and not self.guards.require_explicit_remote:
            raise ValueError(f"{self.id}: remote workloads must set guards.require_explicit_remote=true")
        if self.execution.target == "external_baseline" and not self.guards.require_explicit_external:
            raise ValueError(f"{self.id}: external baselines must set guards.require_explicit_external=true")

    @property
    def is_remote(self) -> bool:
        return self.execution.is_remote

    @property
    def is_external(self) -> bool:
        return self.execution.target == "external_baseline"


@dataclass(frozen=True)
class WorkloadSuite:
    id: str
    description: str
    run_policy: str
    workloads: tuple[WorkloadSpec, ...]
    source_path: Path | None = None

    @classmethod
    def from_file(cls, path: Path) -> "WorkloadSuite":
        payload = yaml.safe_load(path.read_text()) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: suite manifest must be a mapping")
        if int(payload.get("schema_version", 1)) != 1:
            raise ValueError(f"{path}: unsupported workload manifest schema_version")
        suite_payload = _as_dict(payload.get("suite"), field_name="suite")
        suite_id = _require_string(suite_payload, "id")
        run_policy = _require_string(suite_payload, "run_policy")
        if run_policy not in VALID_RUN_POLICIES:
            raise ValueError(f"{path}: unsupported suite run_policy '{run_policy}'")
        workloads = tuple(
            WorkloadSpec.from_dict(item, suite_id=suite_id, source_path=path)
            for item in payload.get("workloads", [])
        )
        if not workloads:
            raise ValueError(f"{path}: suite must define at least one workload")
        return cls(
            id=suite_id,
            description=str(suite_payload.get("description", "")),
            run_policy=run_policy,
            workloads=workloads,
            source_path=path,
        )
