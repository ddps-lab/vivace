"""Configuration schema for the benchmark measurement campaign."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_QUERIES = (
    "q1",
    "q2",
    "q3_i",
    "q3_u",
    "q3_d",
    "q4",
    "aq_compare",
    "aq_count",
    "aq_winner",
    "aq_topk",
)

VALID_FORM_IDS = {"scd2", "icp"}
VALID_ENGINE_IDS = {"vivace_async_dag_remote", "athena"}
VALID_RUNTIME_MODES = {"async_dag_remote", "athena_remote"}


def _as_mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a mapping")
    return dict(value)


def _as_list(value: Any, *, field_name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list")
    return list(value)


def _require_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing required string field: {key}")
    return value.strip()


def _optional_path(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string when provided")
    return value.strip()


@dataclass(frozen=True)
class WindowSpec:
    start: str
    end: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WindowSpec":
        data = _as_mapping(payload, field_name="window")
        return cls(start=_require_string(data, "start"), end=_require_string(data, "end"))


@dataclass(frozen=True)
class CampaignExecutionSpec:
    repeats: int
    warmup_repeats: int
    memory_tier_mb: int
    bfit_mib: int
    region: str
    timeout_s: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CampaignExecutionSpec":
        data = _as_mapping(payload, field_name="execution")
        return cls(
            repeats=int(data.get("repeats", 5)),
            warmup_repeats=int(data.get("warmup_repeats", 1)),
            memory_tier_mb=int(data.get("memory_tier_mb", 5120)),
            bfit_mib=int(data.get("bfit_mib", 64)),
            region=str(data.get("region", "us-west-2")),
            timeout_s=int(data.get("timeout_s", 300)),
        )

    def validate(self) -> None:
        if self.repeats <= 0:
            raise ValueError("execution.repeats must be positive")
        if self.warmup_repeats < 0:
            raise ValueError("execution.warmup_repeats must be non-negative")
        if self.memory_tier_mb <= 0:
            raise ValueError("execution.memory_tier_mb must be positive")
        if self.bfit_mib <= 0:
            raise ValueError("execution.bfit_mib must be positive")
        if self.timeout_s <= 0:
            raise ValueError("execution.timeout_s must be positive")


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    title: str
    window: WindowSpec
    bundle_path: str
    query_options_path: str | None = None
    query_options_status: str = "ready"
    source_notes: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DatasetSpec":
        data = _as_mapping(payload, field_name="datasets[]")
        known = {
            "id",
            "title",
            "window",
            "bundle_path",
            "query_options_path",
            "query_options_status",
            "source_notes",
        }
        return cls(
            id=_require_string(data, "id"),
            title=_require_string(data, "title"),
            window=WindowSpec.from_dict(_as_mapping(data.get("window"), field_name="dataset.window")),
            bundle_path=_require_string(data, "bundle_path"),
            query_options_path=_optional_path(data, "query_options_path"),
            query_options_status=str(data.get("query_options_status", "ready")),
            source_notes=data.get("source_notes"),
            extra={key: value for key, value in data.items() if key not in known},
        )


@dataclass(frozen=True)
class FormSpec:
    id: str
    title: str
    cold_tier_form: str
    description: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FormSpec":
        data = _as_mapping(payload, field_name="forms[]")
        form_id = _require_string(data, "id")
        if form_id not in VALID_FORM_IDS:
            raise ValueError(f"Unsupported form id '{form_id}'. Available: {sorted(VALID_FORM_IDS)}")
        return cls(
            id=form_id,
            title=str(data.get("title", form_id)),
            cold_tier_form=str(data.get("cold_tier_form", form_id)),
            description=data.get("description"),
        )


@dataclass(frozen=True)
class EngineSpec:
    id: str
    title: str
    runtime_mode: str
    entrypoint: str
    reads_forms: tuple[str, ...]
    timeout_s: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EngineSpec":
        data = _as_mapping(payload, field_name="engines[]")
        engine_id = _require_string(data, "id")
        if engine_id not in VALID_ENGINE_IDS:
            raise ValueError(f"Unsupported engine id '{engine_id}'. Available: {sorted(VALID_ENGINE_IDS)}")
        runtime_mode = _require_string(data, "runtime_mode")
        if runtime_mode not in VALID_RUNTIME_MODES:
            raise ValueError(f"Unsupported runtime mode '{runtime_mode}'. Available: {sorted(VALID_RUNTIME_MODES)}")
        reads_forms = tuple(str(item) for item in _as_list(data.get("reads_forms"), field_name="engines[].reads_forms"))
        known = {"id", "title", "runtime_mode", "entrypoint", "reads_forms", "timeout_s"}
        return cls(
            id=engine_id,
            title=str(data.get("title", engine_id)),
            runtime_mode=runtime_mode,
            entrypoint=_require_string(data, "entrypoint"),
            reads_forms=reads_forms,
            timeout_s=int(data["timeout_s"]) if data.get("timeout_s") is not None else None,
            extra={key: value for key, value in data.items() if key not in known},
        )


@dataclass(frozen=True)
class CostModelSpec:
    athena_scan_usd_per_tib: float = 5.0
    athena_min_scan_mib: float = 10.0
    notes: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "CostModelSpec":
        data = _as_mapping(payload, field_name="cost_model")
        return cls(
            athena_scan_usd_per_tib=float(data.get("athena_scan_usd_per_tib", 5.0)),
            athena_min_scan_mib=float(data.get("athena_min_scan_mib", 10.0)),
            notes=data.get("notes"),
        )


@dataclass(frozen=True)
class CampaignSpec:
    version: int
    campaign_id: str
    output_root: str
    registry_path: str
    execution: CampaignExecutionSpec
    datasets: tuple[DatasetSpec, ...]
    forms: tuple[FormSpec, ...]
    engines: tuple[EngineSpec, ...]
    queries: tuple[str, ...]
    cost_model: CostModelSpec = field(default_factory=CostModelSpec)
    description: str | None = None
    source_path: Path | None = None
    allow_partial_queries: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, source_path: Path | None = None) -> "CampaignSpec":
        data = _as_mapping(payload, field_name="campaign")
        spec = cls(
            version=int(data.get("version", 1)),
            campaign_id=_require_string(data, "campaign_id"),
            output_root=_require_string(data, "output_root"),
            registry_path=_require_string(data, "registry_path"),
            execution=CampaignExecutionSpec.from_dict(_as_mapping(data.get("execution"), field_name="execution")),
            datasets=tuple(DatasetSpec.from_dict(item) for item in _as_list(data.get("datasets"), field_name="datasets")),
            forms=tuple(FormSpec.from_dict(item) for item in _as_list(data.get("forms"), field_name="forms")),
            engines=tuple(EngineSpec.from_dict(item) for item in _as_list(data.get("engines"), field_name="engines")),
            queries=tuple(str(item) for item in _as_list(data.get("queries", list(DEFAULT_QUERIES)), field_name="queries")),
            cost_model=CostModelSpec.from_dict(data.get("cost_model")),
            description=data.get("description"),
            source_path=source_path,
            allow_partial_queries=bool(data.get("allow_partial_queries", False)),
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        self.execution.validate()
        if self.version != 1:
            raise ValueError(f"Unsupported campaign spec version {self.version}")
        if not self.datasets:
            raise ValueError("campaign must include at least one dataset")
        if not self.forms:
            raise ValueError("campaign must include at least one form")
        if not self.engines:
            raise ValueError("campaign must include at least one engine")
        if not self.queries:
            raise ValueError("campaign must include at least one query")
        dataset_ids = [dataset.id for dataset in self.datasets]
        form_ids = [form.id for form in self.forms]
        engine_ids = [engine.id for engine in self.engines]
        for label, values in (("dataset", dataset_ids), ("form", form_ids), ("engine", engine_ids)):
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate {label} ids in campaign spec")
        form_set = set(form_ids)
        for engine in self.engines:
            missing = set(engine.reads_forms) - form_set
            if missing:
                raise ValueError(f"{engine.id} reads unknown forms: {sorted(missing)}")
        missing_queries = set(DEFAULT_QUERIES) - set(self.queries)
        if missing_queries and not self.allow_partial_queries:
            raise ValueError(f"campaign queries missing required entries: {sorted(missing_queries)}")

    def resolved_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("source_path", None)
        return data

    def config_hash(self) -> str:
        encoded = json.dumps(self.resolved_dict(), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def relative_or_absolute_output_root(self) -> Path:
        return Path(self.output_root)

    def relative_or_absolute_registry_path(self) -> Path:
        return Path(self.registry_path)

    @property
    def measured_attempt_count(self) -> int:
        engine_form_count = sum(len(engine.reads_forms) for engine in self.engines)
        return len(self.datasets) * engine_form_count * len(self.queries) * self.execution.repeats

    @property
    def warmup_attempt_count(self) -> int:
        engine_form_count = sum(len(engine.reads_forms) for engine in self.engines)
        return len(self.datasets) * engine_form_count * len(self.queries) * self.execution.warmup_repeats

    @property
    def total_attempt_count(self) -> int:
        return self.measured_attempt_count + self.warmup_attempt_count


def load_campaign_spec(path: Path | str) -> CampaignSpec:
    source_path = Path(path)
    payload = yaml.safe_load(source_path.read_text()) or {}
    return CampaignSpec.from_dict(payload, source_path=source_path)
