"""Ordinary tables executed by native Polars LazyFrames.

Python binds sources and compiles query syntax; scan, filter, join, aggregate,
and ordering run in Polars, with no temporal representation required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

from .algebra import NotAdmitted


@dataclass(frozen=True)
class RelationalQuery:
    sql: str
    parameters: tuple = ()
    label: str = ""

    def __post_init__(self):
        if not isinstance(self.sql, str) or not self.sql.strip():
            raise NotAdmitted("ROW_SQL", "Supply a nonempty SQL query")
        if not isinstance(self.label, str):
            raise NotAdmitted("ROW_SQL", "Query label must be text")
        if not isinstance(self.parameters, tuple) or any(
            type(v) not in (str, int, float, bool, type(None))
            or (type(v) is float and not math.isfinite(v))
            for v in self.parameters
        ):
            raise NotAdmitted("ROW_PARAMETERS", "Use positional JSON scalar parameters")

    @classmethod
    def from_document(cls, document):
        if set(document) - {"source", "sql", "parameters", "label"}:
            raise NotAdmitted("SOURCE_SYNTAX", "Unknown ordinary-query fields")
        if document.get("source") != "rows" or "sql" not in document:
            raise NotAdmitted("SOURCE_SYNTAX", "Declare rows and SQL")
        parameters = document.get("parameters", [])
        if not isinstance(parameters, (list, tuple)):
            raise NotAdmitted("ROW_PARAMETERS", "Parameters must be positional")
        return cls(document["sql"], tuple(parameters), document.get("label", ""))

    def document(self):
        result = {"source": "rows", "sql": self.sql}
        if self.parameters:
            result["parameters"] = list(self.parameters)
        if self.label:
            result["label"] = self.label
        return result

    @cached_property
    def fingerprint(self):
        # Labels are presentation-only, as in the temporal Query IR.
        payload = json.dumps([self.sql, self.parameters], ensure_ascii=False, separators=(",", ":"))
        return sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class TableSource:
    format: str
    paths: tuple[str, ...]
    options: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        if self.format not in {"parquet", "csv"} or not self.paths:
            raise NotAdmitted("ROW_SOURCE", "Use explicit parquet or csv files")
        if any(not isinstance(p, str) or not p for p in self.paths):
            raise NotAdmitted("ROW_SOURCE", "Source paths must be nonempty strings")
        if any(p.startswith("s3://") for p in self.paths):
            if self.format != "parquet" or not all(p.startswith("s3://") for p in self.paths):
                raise NotAdmitted("ROW_SOURCE", "Remote sources use an explicit S3 Parquet list")
        else:
            normalized = tuple(str(Path(p).expanduser().resolve()) for p in self.paths)
            if any(not Path(p).is_file() for p in normalized):
                raise NotAdmitted("ROW_SOURCE", "Source file does not exist")
            object.__setattr__(self, "paths", normalized)

    @classmethod
    def parquet(cls, *paths, **options):
        return cls("parquet", tuple(str(p) for p in paths), tuple(sorted(options.items())))

    @classmethod
    def csv(cls, *paths, **options):
        return cls("csv", tuple(str(p) for p in paths), tuple(sorted(options.items())))

    @classmethod
    def from_spec(cls, spec):
        if isinstance(spec, cls):
            return spec
        if isinstance(spec, (str, Path)):
            return cls.csv(spec) if str(spec).lower().endswith(".csv") else cls.parquet(spec)
        if isinstance(spec, dict):
            if set(spec) - {"format", "paths", "options"}:
                raise NotAdmitted("ROW_SOURCE", "Unknown table source fields")
            paths = spec.get("paths", ())
            options = spec.get("options", {})
            if not isinstance(paths, (list, tuple)) or not isinstance(options, dict):
                raise NotAdmitted("ROW_SOURCE", "Source paths/options have the wrong shape")
            return cls(spec.get("format", "parquet"), tuple(paths), tuple(sorted(options.items())))
        return spec  # Explicit Arrow/Polars table supplied by the caller.

    def document(self):
        return {"format": self.format, "paths": list(self.paths), "options": dict(self.options)}


@dataclass(frozen=True)
class PreparedRelationalQuery:
    query: RelationalQuery
    owner: object = field(repr=False, compare=False)
    frame: Any = field(repr=False, compare=False)
    compiled_sql: str
    compilation_seconds: float


@dataclass
class RelationalResult:
    table: Any
    metrics: dict
    backend: str = "polars_lazy"
    result_kind: str = "rows"


class RelationalExecutor:
    """Explicit table catalog and prepared, native Polars execution plans.

    A catalog is an immutable input snapshot. Preparing retains a LazyFrame
    and source metadata, never a materialized query result. Polars
    thread count is process-wide: configure POLARS_MAX_THREADS before startup.
    Streaming is an execution option, not a hard memory limit.
    """

    def __init__(self, tables: Mapping[str, Any] | None = None, *, collect_engine="streaming"):
        import polars as pl

        if collect_engine not in ("streaming", "in-memory", "auto"):
            raise ValueError("collect_engine must be streaming, in-memory, or auto")
        started = perf_counter()
        self.collect_engine = collect_engine
        tables = tables or {}
        if any(not isinstance(name, str) or not name for name in tables):
            raise NotAdmitted("ROW_SOURCE", "Tables need distinct nonempty names")
        self.sources = {name: TableSource.from_spec(source) for name, source in tables.items()}
        self._owner = object()
        frames = {}
        for name, source in self.sources.items():
            if isinstance(source, TableSource):
                scan = pl.scan_parquet if source.format == "parquet" else pl.scan_csv
                frames[name] = scan(list(source.paths), **dict(source.options))
            elif isinstance(source, pl.LazyFrame):
                frames[name] = source
            elif isinstance(source, pl.DataFrame):
                frames[name] = source.lazy()
            else:
                frames[name] = pl.from_arrow(source).lazy()
        self._schemas = {name: frame.collect_schema() for name, frame in frames.items()}
        self._local_versions = {path: self._version(path)
                                for source in self.sources.values() if isinstance(source, TableSource)
                                for path in source.paths if not path.startswith("s3://")}
        self._context = pl.SQLContext(frames, register_globals=False, eager=False)
        self.setup_seconds = perf_counter() - started
        self.configuration = {"threads": pl.thread_pool_size(), "collect_engine": collect_engine,
                              "polars_version": pl.__version__}

    def prepare(self, query):
        from .relational_sql import compile_sql

        if self._context is None:
            raise RuntimeError("Execution context is closed")
        if isinstance(query, dict):
            query = RelationalQuery.from_document(query)
        if not isinstance(query, RelationalQuery):
            raise NotAdmitted("ROW_QUERY", "Expected an ordinary SQL query")
        started = perf_counter()
        sql = compile_sql(query, self._schemas)
        frame = self._context.execute(sql)
        frame.collect_schema()  # Bind/type-check without collecting data.
        return PreparedRelationalQuery(query, self._owner, frame, sql, perf_counter() - started)

    def _prepared(self, query):
        if self._context is None:
            raise RuntimeError("Execution context is closed")
        prepared = query if isinstance(query, PreparedRelationalQuery) else self.prepare(query)
        if prepared.owner is not self._owner:
            raise NotAdmitted("PLAN_CONTEXT", "Prepare the query in this table context")
        return prepared

    @staticmethod
    def _version(path):
        stat = Path(path).stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ino

    def execute(self, query):
        started = perf_counter()
        prepared = self._prepared(query)
        if any(self._version(path) != version for path, version in self._local_versions.items()):
            raise NotAdmitted("SOURCE_CHANGED", "Reopen the table catalog after changing its input files")
        query_id = prepared.query.fingerprint
        began = perf_counter()
        table = prepared.frame.collect(engine=self.collect_engine)
        finished = perf_counter()
        return RelationalResult(table, {
            "runtime_mode": "local_reference", "backend": "polars_lazy",
            "numeric_semantics": "polars_sql_null_sum_int128", "temporal_lowering": False,
            "query_id": query_id, "result_rows": table.height,
            "execution_and_fetch_seconds": finished - began,
            "dispatch_seconds": began - started, "elapsed_seconds": finished - started,
        })

    def explain(self, query):
        prepared = self._prepared(query)
        return {"backend": "polars_lazy", "temporal_lowering": False,
                "tables": list(self.sources), "configuration": self.configuration,
                "compiled_sql": prepared.compiled_sql,
                "compilation_seconds": prepared.compilation_seconds,
                "physical_plan": prepared.frame.explain(optimized=True, engine=self.collect_engine)}

    def close(self):
        self._context = None
        self.sources.clear()
        self._schemas.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
