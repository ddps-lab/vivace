"""Protocol objects for the VIVACE serverless temporal OLAP runtime.

The public protocol is a coordinator-oriented metadata envelope: clients invoke
one coordinator Lambda and receive either inline parquet for small results or a
final-result handle for larger outputs. The legacy ExecutionRequest/
ExecutionResponse names are kept as aliases because local evaluation scripts and
older tests still import them, but the wire schema is version 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from vivace_olap.ir import logical_plan_from_dict

QUERY_NAMES = ("q1", "q2", "q3_i", "q3_u", "q3_d", "q4")
Q5_QUERY_NAMES = ("q5",)
ALIGNED_QUERY_NAMES = ("aq_compare", "aq_count", "aq_winner", "aq_topk")
SUPPORTED_QUERY_NAMES = QUERY_NAMES + Q5_QUERY_NAMES + ALIGNED_QUERY_NAMES
EXECUTION_BACKENDS = ("interval", "manual_sql", "dense_snapshot")
RETURN_MODES = ("auto", "handle", "inline")
TASK_KINDS = ("worker", "merge")
DEFAULT_INLINE_PAYLOAD_LIMIT_BYTES = 6 * 1024 * 1024
PROTOCOL_VERSION = 2


def _normalize_list(values: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    if values is None:
        return ("all",)
    filtered = tuple(str(value) for value in values if value)
    return filtered or ("all",)


def _normalize_queries(
    queries: list[str] | tuple[str, ...] | None,
    *,
    default_queries: tuple[str, ...] = QUERY_NAMES,
) -> tuple[str, ...]:
    if queries is None:
        return default_queries
    if not queries:
        return default_queries
    requested: list[str] = []
    seen: set[str] = set()
    for name in queries:
        query_name = str(name).lower()
        if query_name not in SUPPORTED_QUERY_NAMES:
            available = ", ".join(SUPPORTED_QUERY_NAMES)
            raise ValueError(f"Unknown query '{name}'. Available: {available}")
        if query_name not in seen:
            requested.append(query_name)
            seen.add(query_name)
    return tuple(requested)


def _normalize_request_queries(payload: dict[str, Any]) -> tuple[str, ...]:
    if payload.get("logical_plan") is None:
        return _normalize_queries(payload.get("queries"))
    return _normalize_queries(payload.get("queries"), default_queries=())


def _normalize_task_query_names(payload: dict[str, Any]) -> tuple[str, ...]:
    if "query_names" in payload:
        raw = payload.get("query_names")
    else:
        raw = payload.get("queries")
    if raw is None:
        return QUERY_NAMES
    if not raw:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("task query_names must be a list")
    return tuple(str(name) for name in raw)


def _validated_logical_plan_payload(payload: Any) -> dict[str, Any] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("logical_plan must be a JSON object")
    logical_plan_from_dict(payload)
    return payload


def _compact_transport_payload(payload: dict[str, Any]) -> dict[str, Any]:
    compact = dict(payload)
    if "inline_payload" in compact:
        compact.pop("inline_payload")
        compact["inline_payload_omitted"] = True
    return compact


@dataclass(frozen=True)
class ExchangeRef:
    uri: str
    rows: int
    bytes: int
    schema_hash: str
    format: str = "parquet"
    query_name: str | None = None
    task_id: str | None = None
    attempt: int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExchangeRef":
        return cls(
            uri=str(payload["uri"]),
            rows=int(payload.get("rows", 0)),
            bytes=int(payload.get("bytes", payload.get("serialized_bytes", 0))),
            schema_hash=str(payload.get("schema_hash", "unknown")),
            format=str(payload.get("format", "parquet")),
            query_name=payload.get("query_name"),
            task_id=payload.get("task_id"),
            attempt=int(payload["attempt"]) if payload.get("attempt") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "uri": self.uri,
            "rows": self.rows,
            "bytes": self.bytes,
            "schema_hash": self.schema_hash,
            "format": self.format,
        }
        if self.query_name is not None:
            payload["query_name"] = self.query_name
        if self.task_id is not None:
            payload["task_id"] = self.task_id
        if self.attempt is not None:
            payload["attempt"] = self.attempt
        return payload


@dataclass(frozen=True)
class FinalResultRef:
    s3_uri: str
    rows: int
    bytes: int
    schema_hash: str
    format: str = "parquet"
    local_uri: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FinalResultRef":
        return cls(
            s3_uri=str(payload.get("s3_uri") or payload.get("uri")),
            rows=int(payload.get("rows", 0)),
            bytes=int(payload.get("bytes", payload.get("serialized_bytes", 0))),
            schema_hash=str(payload.get("schema_hash", "unknown")),
            format=str(payload.get("format", "parquet")),
            local_uri=payload.get("local_uri"),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "s3_uri": self.s3_uri,
            "rows": self.rows,
            "bytes": self.bytes,
            "schema_hash": self.schema_hash,
            "format": self.format,
        }
        if self.local_uri is not None:
            payload["local_uri"] = self.local_uri
        return payload


@dataclass(frozen=True)
class BoundarySummary:
    start: str
    end: str
    ap_period: str | None = None
    pk_shard: int | None = None
    pk_shard_count: int | None = None
    cohort_shard: int | None = None
    cohort_shard_count: int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "BoundarySummary | None":
        if payload is None:
            return None
        return cls(
            start=str(payload["start"]),
            end=str(payload["end"]),
            ap_period=payload.get("ap_period"),
            pk_shard=int(payload["pk_shard"]) if payload.get("pk_shard") is not None else None,
            pk_shard_count=int(payload["pk_shard_count"]) if payload.get("pk_shard_count") is not None else None,
            cohort_shard=int(payload["cohort_shard"]) if payload.get("cohort_shard") is not None else None,
            cohort_shard_count=int(payload["cohort_shard_count"]) if payload.get("cohort_shard_count") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "ap_period": self.ap_period,
            "pk_shard": self.pk_shard,
            "pk_shard_count": self.pk_shard_count,
            "cohort_shard": self.cohort_shard,
            "cohort_shard_count": self.cohort_shard_count,
        }


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    kind: Literal["worker", "merge"]
    query_id: str
    query_names: tuple[str, ...]
    boundary: BoundarySummary
    memory_mb: int
    inputs: tuple[ExchangeRef, ...] = ()
    output_prefix: str | None = None
    attempt: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskSpec":
        return cls(
            task_id=str(payload["task_id"]),
            kind=payload.get("kind", "worker"),
            query_id=str(payload["query_id"]),
            query_names=_normalize_task_query_names(payload),
            boundary=BoundarySummary.from_dict(payload.get("boundary")) or BoundarySummary(
                start=str(payload.get("chunk_start")), end=str(payload.get("chunk_end"))
            ),
            memory_mb=int(payload.get("memory_mb", 3072)),
            inputs=tuple(ExchangeRef.from_dict(item) for item in payload.get("inputs", [])),
            output_prefix=payload.get("output_prefix"),
            attempt=int(payload.get("attempt", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "query_id": self.query_id,
            "query_names": list(self.query_names),
            "boundary": self.boundary.to_dict(),
            "memory_mb": self.memory_mb,
            "inputs": [item.to_dict() for item in self.inputs],
            "output_prefix": self.output_prefix,
            "attempt": self.attempt,
        }


@dataclass(frozen=True)
class RuntimePlan:
    query_id: str
    exchange_prefix: str
    worker_tasks: tuple[TaskSpec, ...]
    merge_tasks: tuple[TaskSpec, ...] = ()
    planner_reason: str = "input-aware time-atom task graph"
    planner_decision: dict[str, Any] = field(default_factory=dict)
    coordinator_memory_mb: int = 3072
    worker_memory_tiers_mb: tuple[int, ...] = (1024, 1769, 3072, 5120, 10240)
    merge_memory_tiers_mb: tuple[int, ...] = (5120, 10240)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RuntimePlan":
        return cls(
            query_id=str(payload["query_id"]),
            exchange_prefix=str(payload["exchange_prefix"]),
            worker_tasks=tuple(TaskSpec.from_dict(item) for item in payload.get("worker_tasks", [])),
            merge_tasks=tuple(TaskSpec.from_dict(item) for item in payload.get("merge_tasks", [])),
            planner_reason=str(payload.get("planner_reason", "input-aware time-atom task graph")),
            planner_decision=dict(payload.get("planner_decision", {})),
            coordinator_memory_mb=int(payload.get("coordinator_memory_mb", 3072)),
            worker_memory_tiers_mb=tuple(int(v) for v in payload.get("worker_memory_tiers_mb", (1024, 1769, 3072, 5120, 10240))),
            merge_memory_tiers_mb=tuple(int(v) for v in payload.get("merge_memory_tiers_mb", (5120, 10240))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "exchange_prefix": self.exchange_prefix,
            "worker_tasks": [task.to_dict() for task in self.worker_tasks],
            "merge_tasks": [task.to_dict() for task in self.merge_tasks],
            "planner_reason": self.planner_reason,
            "planner_decision": self.planner_decision,
            "coordinator_memory_mb": self.coordinator_memory_mb,
            "worker_memory_tiers_mb": list(self.worker_memory_tiers_mb),
            "merge_memory_tiers_mb": list(self.merge_memory_tiers_mb),
        }


@dataclass(frozen=True)
class RuntimeMetrics:
    end_to_end_s: float
    worker_count: int = 0
    merge_count: int = 0
    result_rows: dict[str, int] = field(default_factory=dict)
    exchange_bytes: int = 0
    final_bytes: int = 0
    response_bytes: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RuntimeMetrics":
        return cls(
            end_to_end_s=float(payload.get("end_to_end_s", 0.0)),
            worker_count=int(payload.get("worker_count", 0)),
            merge_count=int(payload.get("merge_count", 0)),
            result_rows=dict(payload.get("result_rows", {})),
            exchange_bytes=int(payload.get("exchange_bytes", 0)),
            final_bytes=int(payload.get("final_bytes", 0)),
            response_bytes=int(payload.get("response_bytes", 0)),
            extra={k: v for k, v in payload.items() if k not in {"end_to_end_s", "worker_count", "merge_count", "result_rows", "exchange_bytes", "final_bytes", "response_bytes"}},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.extra,
            "end_to_end_s": self.end_to_end_s,
            "worker_count": self.worker_count,
            "merge_count": self.merge_count,
            "result_rows": self.result_rows,
            "exchange_bytes": self.exchange_bytes,
            "final_bytes": self.final_bytes,
            "response_bytes": self.response_bytes,
        }


@dataclass(frozen=True)
class ChunkSpec:
    chunk_id: str
    chunk_start: str
    chunk_end: str
    chunk_index: int
    chunk_count: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ChunkSpec | None":
        if payload is None:
            return None
        return cls(
            chunk_id=str(payload["chunk_id"]),
            chunk_start=str(payload["chunk_start"]),
            chunk_end=str(payload["chunk_end"]),
            chunk_index=int(payload["chunk_index"]),
            chunk_count=int(payload["chunk_count"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "chunk_start": self.chunk_start,
            "chunk_end": self.chunk_end,
            "chunk_index": self.chunk_index,
            "chunk_count": self.chunk_count,
        }


@dataclass(frozen=True)
class OlapQueryRequest:
    start: str
    end: str
    protocol_version: int = PROTOCOL_VERSION
    mode: str = "coordinator"
    execution_backend: str = "interval"
    query_id: str = "serverless-olap"
    dataset: str = "aws"
    cold_root_override: str | None = None
    query_spec: str | None = None
    query_options: dict[str, Any] | None = None
    logical_plan: dict[str, Any] | None = None
    queries: tuple[str, ...] = field(default_factory=lambda: QUERY_NAMES)
    instance_types: tuple[str, ...] = field(default_factory=lambda: ("all",))
    regions: tuple[str, ...] = field(default_factory=lambda: ("all",))
    return_mode: Literal["auto", "handle", "inline"] = "auto"
    exchange_prefix: str = "serverless_olap/dev"
    exchange_bucket: str | None = None
    local_exchange_dir: str | None = None
    inline_payload_limit_bytes: int = DEFAULT_INLINE_PAYLOAD_LIMIT_BYTES
    memory_budget_mb: int | None = None
    use_anchor_points: bool = True
    chunk: ChunkSpec | None = None
    task: TaskSpec | None = None
    runtime_plan: RuntimePlan | None = None
    chunking_strategy: str | None = None
    max_workers: int | None = None
    cohort_manifest_s3_uri: str | None = None
    worker_function_names: dict[str, str] | None = None
    merge_function_names: dict[str, str] | None = None
    cold_tier_form: Literal[
        "cdc",
        "interval",
        "interval_duration",
        "interval_open",
        "interval_partitioned",
        "scd2",
        "scd2_duration",
    ] = "cdc"

    def __post_init__(self) -> None:
        if self.mode not in {"single", "worker", "coordinator", "merge"}:
            raise ValueError(f"Unsupported mode '{self.mode}'")
        if self.execution_backend not in EXECUTION_BACKENDS:
            available = ", ".join(EXECUTION_BACKENDS)
            raise ValueError(f"Unsupported execution_backend '{self.execution_backend}'. Available: {available}")
        if self.cold_tier_form not in {
            "cdc",
            "interval",
            "interval_duration",
            "interval_open",
            "interval_partitioned",
            "scd2",
            "scd2_duration",
        }:
            raise ValueError(
                f"Unsupported cold_tier_form '{self.cold_tier_form}'. "
                "Must be one of cdc | interval | interval_duration | interval_open | "
                "interval_partitioned | scd2 | scd2_duration"
            )
        if self.protocol_version not in {1, PROTOCOL_VERSION}:
            raise ValueError(f"Only protocol_version=1 or {PROTOCOL_VERSION} is supported")
        if self.return_mode not in RETURN_MODES:
            raise ValueError("return_mode must be one of: auto, handle, inline")
        if self.logical_plan is not None:
            _validated_logical_plan_payload(self.logical_plan)
            if self.queries:
                raise ValueError("logical_plan requests are mutually exclusive with named queries")
        elif not self.queries:
            raise ValueError("named query requests require at least one query")
        if self.inline_payload_limit_bytes <= 0:
            raise ValueError("inline_payload_limit_bytes must be > 0")
        if self.mode == "worker" and self.chunk is None and self.task is None:
            raise ValueError("worker mode requires a chunk or task spec")
        if self.mode == "merge" and self.task is None:
            raise ValueError("merge mode requires a task spec")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OlapQueryRequest":
        exchange_prefix = payload.get("exchange_prefix") or payload.get("spill_prefix") or "serverless_olap/dev"
        exchange_bucket = payload.get("exchange_bucket", payload.get("spill_bucket"))
        local_exchange_dir = payload.get("local_exchange_dir", payload.get("local_spill_dir"))
        return cls(
            protocol_version=int(payload.get("protocol_version", PROTOCOL_VERSION)),
            mode=payload.get("mode", "coordinator"),
            execution_backend=payload.get("execution_backend", "interval"),
            query_id=payload.get("query_id", "serverless-olap"),
            dataset=payload.get("dataset", "aws"),
            cold_root_override=payload.get("cold_root_override"),
            query_spec=payload.get("query_spec"),
            query_options=payload.get("query_options"),
            logical_plan=_validated_logical_plan_payload(payload.get("logical_plan")),
            queries=_normalize_request_queries(payload),
            start=payload["start"],
            end=payload["end"],
            instance_types=_normalize_list(payload.get("instance_types")),
            regions=_normalize_list(payload.get("regions")),
            return_mode=payload.get("return_mode", "auto"),
            exchange_prefix=exchange_prefix,
            exchange_bucket=exchange_bucket,
            local_exchange_dir=local_exchange_dir,
            inline_payload_limit_bytes=int(payload.get("inline_payload_limit_bytes", DEFAULT_INLINE_PAYLOAD_LIMIT_BYTES)),
            memory_budget_mb=int(payload["memory_budget_mb"]) if payload.get("memory_budget_mb") is not None else None,
            use_anchor_points=bool(payload.get("use_anchor_points", True)),
            chunk=ChunkSpec.from_dict(payload.get("chunk")),
            task=TaskSpec.from_dict(payload["task"]) if payload.get("task") is not None else None,
            runtime_plan=RuntimePlan.from_dict(payload["runtime_plan"]) if payload.get("runtime_plan") is not None else None,
            chunking_strategy=payload.get("chunking_strategy"),
            max_workers=int(payload["max_workers"]) if payload.get("max_workers") is not None else None,
            cohort_manifest_s3_uri=payload.get("cohort_manifest_s3_uri"),
            worker_function_names=payload.get("worker_function_names"),
            merge_function_names=payload.get("merge_function_names"),
            cold_tier_form=payload.get("cold_tier_form", "cdc"),
        )

    @classmethod
    def from_event(cls, event: dict[str, Any]) -> "OlapQueryRequest":
        if "body" in event and isinstance(event["body"], str):
            import json
            return cls.from_dict(json.loads(event["body"]))
        return cls.from_dict(event)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "protocol_version": self.protocol_version,
            "mode": self.mode,
            "execution_backend": self.execution_backend,
            "query_id": self.query_id,
            "dataset": self.dataset,
            "cold_root_override": self.cold_root_override,
            "query_spec": self.query_spec,
            "query_options": self.query_options,
            "logical_plan": self.logical_plan,
            "queries": list(self.queries),
            "start": self.start,
            "end": self.end,
            "instance_types": list(self.instance_types),
            "regions": list(self.regions),
            "return_mode": self.return_mode,
            "exchange_prefix": self.exchange_prefix,
            "exchange_bucket": self.exchange_bucket,
            "local_exchange_dir": self.local_exchange_dir,
            "spill_prefix": self.exchange_prefix,
            "spill_bucket": self.exchange_bucket,
            "local_spill_dir": self.local_exchange_dir,
            "inline_payload_limit_bytes": self.inline_payload_limit_bytes,
            "memory_budget_mb": self.memory_budget_mb,
            "use_anchor_points": self.use_anchor_points,
            "chunking_strategy": self.chunking_strategy,
            "max_workers": self.max_workers,
            "cohort_manifest_s3_uri": self.cohort_manifest_s3_uri,
            "worker_function_names": self.worker_function_names,
            "merge_function_names": self.merge_function_names,
            "cold_tier_form": self.cold_tier_form,
        }
        if self.chunk is not None:
            payload["chunk"] = self.chunk.to_dict()
        if self.task is not None:
            payload["task"] = self.task.to_dict()
        if self.runtime_plan is not None:
            payload["runtime_plan"] = self.runtime_plan.to_dict()
        return payload

    @property
    def normalized_instance_types(self) -> list[str] | None:
        return None if self.instance_types == ("all",) else list(self.instance_types)

    @property
    def normalized_regions(self) -> list[str] | None:
        return None if self.regions == ("all",) else list(self.regions)

    @property
    def execution_start(self) -> str:
        if self.task is not None:
            return self.task.boundary.start
        return self.chunk.chunk_start if self.chunk is not None else self.start

    @property
    def execution_end(self) -> str:
        if self.task is not None:
            return self.task.boundary.end
        return self.chunk.chunk_end if self.chunk is not None else self.end

    @property
    def chunk_id(self) -> str:
        if self.task is not None:
            return self.task.task_id
        return self.chunk.chunk_id if self.chunk is not None else "single"

    @property
    def spill_prefix(self) -> str:
        return self.exchange_prefix

    @property
    def spill_bucket(self) -> str | None:
        return self.exchange_bucket

    @property
    def local_spill_dir(self) -> str | None:
        return self.local_exchange_dir

    def with_chunk(self, chunk: ChunkSpec) -> "OlapQueryRequest":
        payload = self.to_dict()
        payload["mode"] = "worker"
        payload["chunk"] = chunk.to_dict()
        payload.pop("task", None)
        return OlapQueryRequest.from_dict(payload)

    def with_task(self, task: TaskSpec, *, mode: str | None = None) -> "OlapQueryRequest":
        payload = self.to_dict()
        payload["mode"] = mode or task.kind
        payload["task"] = task.to_dict()
        payload["chunk"] = ChunkSpec(
            chunk_id=task.task_id,
            chunk_start=task.boundary.start,
            chunk_end=task.boundary.end,
            chunk_index=0,
            chunk_count=1,
        ).to_dict()
        return OlapQueryRequest.from_dict(payload)


@dataclass(frozen=True)
class TaskResult:
    protocol_version: int
    status: str
    query_id: str
    task_id: str
    kind: str
    outputs: dict[str, ExchangeRef]
    metrics: dict[str, Any]
    error: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskResult":
        outputs = {
            name: ExchangeRef.from_dict(ref)
            for name, ref in payload.get("outputs", {}).items()
        }
        return cls(
            protocol_version=int(payload.get("protocol_version", PROTOCOL_VERSION)),
            status=str(payload["status"]),
            query_id=str(payload["query_id"]),
            task_id=str(payload["task_id"]),
            kind=str(payload.get("kind", "worker")),
            outputs=outputs,
            metrics=dict(payload.get("metrics", {})),
            error=payload.get("error"),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "protocol_version": self.protocol_version,
            "status": self.status,
            "query_id": self.query_id,
            "task_id": self.task_id,
            "kind": self.kind,
            "outputs": {name: ref.to_dict() for name, ref in self.outputs.items()},
            "metrics": self.metrics,
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class ExecutionResponse:
    protocol_version: int
    status: str
    query_id: str
    mode: str
    execution_backend: str
    dataset: str
    query_spec: str | None
    window_start: str
    window_end: str
    metrics: dict[str, Any]
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    final_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    runtime_plan: dict[str, Any] | None = None
    chunk_id: str | None = None
    error: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExecutionResponse":
        return cls(
            protocol_version=int(payload.get("protocol_version", PROTOCOL_VERSION)),
            status=payload["status"],
            query_id=payload["query_id"],
            mode=payload.get("mode", "coordinator"),
            execution_backend=payload.get("execution_backend", "interval"),
            dataset=payload.get("dataset", "unknown"),
            query_spec=payload.get("query_spec"),
            window_start=payload.get("window_start", payload.get("start", "")),
            window_end=payload.get("window_end", payload.get("end", "")),
            chunk_id=payload.get("chunk_id"),
            metrics=payload.get("metrics", {}),
            results=payload.get("results", {}),
            final_results=payload.get("final_results", {}),
            artifacts=payload.get("artifacts", {}),
            runtime_plan=payload.get("runtime_plan"),
            error=payload.get("error"),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "protocol_version": self.protocol_version,
            "status": self.status,
            "query_id": self.query_id,
            "mode": self.mode,
            "execution_backend": self.execution_backend,
            "dataset": self.dataset,
            "query_spec": self.query_spec,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "metrics": self.metrics,
            "results": self.results,
            "final_results": self.final_results,
            "artifacts": self.artifacts,
        }
        if self.runtime_plan is not None:
            payload["runtime_plan"] = self.runtime_plan
        if self.chunk_id is not None:
            payload["chunk_id"] = self.chunk_id
        if self.error is not None:
            payload["error"] = self.error
        return payload

    def compact_dict(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload["results"] = {
            query_name: _compact_transport_payload(result)
            for query_name, result in self.results.items()
        }
        return payload


ExecutionRequest = OlapQueryRequest
