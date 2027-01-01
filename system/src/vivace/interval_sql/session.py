"""Public client for interval SQL. No parser or SQL text is sent to workers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Callable

from vivace.observation_exec.algebra import NotAdmitted, Query, Record, Row, canonical
from vivace.observation_exec.language import source_document

from .binding import History, Relation, fail, instant, number, window_bounds
from .compiler import Compiler, ScalarInputs
from .presentation import output_columns, apply_order


def _bounds(declared, supplied, default):
    if declared is None:
        return window_bounds(default if supplied is None else supplied)
    if supplied is not None and window_bounds(supplied) != declared:
        fail("SQL VALID_TIME conflicts with the supplied window= argument")
    return declared


def _stamp(value):
    micros = instant(value) * 1_000_000
    if micros.denominator != 1:
        fail("The catalog uses microsecond windows")
    try:
        return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=int(micros))).isoformat()
    except OverflowError:
        fail("The requested window is outside the catalog timestamp range")


def _row(row, table):
    if isinstance(row, Row):
        return row

    def value(key, typ):
        if key not in row:
            fail(f"Missing input column {key}")
        v = row[key]
        if typ == "number":
            return number(v) if v is not None else None
        if v is not None and not isinstance(v, {"string": str, "bool": bool}[typ]):
            fail(f"Expected {typ} for {key}")
        return v

    if "valid_from" not in row or "valid_to" not in row:
        fail("Input rows need valid_from and valid_to")
    key = value(table.key, "string")
    if key is None:
        fail("History identities cannot be NULL")
    return Row(key, value(table.group, "string") if table.group else "*",
               instant(row["valid_from"]), instant(row["valid_to"]),
               value(table.value, "number") if table.value else None,
               tuple((col, value(col, typ)) for col, typ in table.attributes.items()))


def _check_source(store, doc):
    """A stored copy or join contract has fixed time cuts. Never ignore a new window."""
    if "source_set" not in doc:
        return
    source = store.documents.get(("layout_source", doc["source_set"]))
    if source is None:
        fail(f"Unregistered source set {doc['source_set']}")
    window = tuple(map(instant, doc["window"]))
    if source["family"] == "join":
        if not doc["query"].inputs:
            fail("A join contract needs both input histories")
        for side in ("left_source", "right_source"):
            bounds = source["contract"][side]
            if (instant(bounds["start"]), instant(bounds["end"])) != window:
                fail("Choose a registered join contract covering exactly this time window")
    elif source["family"] == "physical_copies":
        for item in source["layouts"]:
            epoch = instant(next(iter(item["sources"].values()))["epoch"])
            cuts = item["spec"].cuts
            if (epoch + cuts[0], epoch + cuts[-1]) != window:
                fail("Choose a registered copy covering exactly this time window")
    elif doc["query"].inputs:
        fail("This source set does not register a join")


@dataclass(frozen=True)
class Prepared:
    """The logical query and SQL result contract, independent of the execution objective."""

    relation: Relation
    query: Query
    window: tuple | None = None

    @property
    def columns(self):
        return tuple(label for label, _ in output_columns(self.relation)
                     if label not in self.relation.hidden_order)

    def explain(self):
        return source_document(self.query)

    def format(self, records):
        """Return exact numeric results, implicit validity periods and SQL column names."""
        if self.relation.timeline:
            if self.query.ops and self.query.ops[-1].kind == "rank":
                # A winner can keep its rank while its score changes. Hidden
                # scores must not fragment the requested identity's history.
                keep = {self.relation.identity}
                for col in self.relation.columns:
                    keep.update(col.expr.fields())
                records = [Record(r.start, r.end, {k:v for k,v in r.data.items() if k in keep})
                           for r in records]
            rows = [(a, b, dict(fields)) for a, b, fields in canonical(records)]
            rows.sort(key=lambda r: (r[0], r[2].get("rank", 0)))
        else:
            rows = [(None, None, r.data) for r in records]
            if self.query.ops and self.query.ops[-1].kind == "rank":
                rows.sort(key=lambda r: r[2]["rank"])
        result = []
        columns = output_columns(self.relation)
        for a, b, data in rows:
            bounds = {"valid_from": a, "valid_to": b}
            result.append({label: bounds[col] if isinstance(col, str) else col.eval(data)
                           for label, col in columns})
        return apply_order(result, self.relation.ordering, self.relation.hidden_order)

    def document(self, *, window=None, objective="latency", source_set=None, name="sql", label=""):
        """Bind to a registered source set or resolve monthly files from the catalog."""
        table = self.relation.history
        arms = {"cost": "cost_first", "latency": "planner"}
        if objective not in arms:
            fail("Choose latency or cost")
        start, end = _bounds(self.window, window, table.window)
        doc = dict(query=replace(self.query, label=label), name=name, arm=arms[objective],
                   window=(_stamp(start), _stamp(end)))
        if table.dataset:
            if source_set is not None or self.query.inputs:
                fail("Monthly bindings are resolved from one dataset and window")
            doc.update(dataset=table.dataset, binding=dict(
                group_column=table.group, value_column=table.value,
                extra_columns={k: k for k, _ in self.query.input_types}))
        else:
            if self.query.inputs and not source_set:
                fail("Register the ordered pair of histories with its joint catalog source set")
            doc["source_set"] = source_set or table.source_set or self.relation.source
        return doc


@dataclass(frozen=True)
class Planned:
    prepared: Prepared
    result: object

    def graph(self, profile, *, pin, versions, job_id, runtime_mode="async_dag_remote"):
        """Build the certified graph. This call performs no remote invocation."""
        from vivace.planner_fast.submit import graph_of
        return graph_of(self.result.candidate, profile, pin=pin, versions=versions, job_id=job_id,
                        runtime_mode=runtime_mode)

    def explain(self):
        selected, candidate = self.result.row, self.result.candidate
        memory = (candidate.estimate or {}).get("node_memory_mb", {})
        return dict(logical=self.prepared.explain(), layout=candidate.ownership,
                    node_memory_mib=dict(memory), predicted_seconds=selected.seconds,
                    predicted_usd=selected.usd)

    def run_local_dag(self, directory):
        """Execute a selected plan over local Parquet files with the durable worker protocol."""
        from uuid import uuid4
        from vivace.observation_exec.local_durable import execute_local
        from vivace.observation_exec.runtime_options import planner_identity
        memory = self.result.candidate.estimate["node_memory_mb"]
        graph = self.graph({"control_validation": "binding"}, pin={"planner_identity": planner_identity()},
                           versions={str(m): "1" for m in set(memory.values())},
                           job_id="obs-sql-" + uuid4().hex, runtime_mode="local_dag")
        message, receipt = execute_local(graph, directory)
        return self.prepared.format(message.records), receipt


@dataclass(frozen=True)
class ScalarProgram:
    """Run independent scalar inputs once, then bind exact results to the final SELECT.

    At prepare time the inputs are Prepared queries. At plan time they are
    Planned jobs. The second graph depends on real results of the first jobs.
    """

    inputs: tuple[Prepared | Planned, ...]
    template: ScalarInputs
    plan_outer: Callable | None = None
    window: tuple | None = None

    def explain(self):
        return {"scalar_inputs": [p.explain() for p in self.inputs],
                "outer_template": self.template.tree.sql(dialect="duckdb"),
                "parameter_order": self.template.slots}

    def bind(self, results):
        """Bind one SQL result table per input, preserving NULL for an empty result."""
        values = []
        for p, rows in zip(self.inputs, results, strict=True):
            name, = (p.prepared if isinstance(p, Planned) else p).columns
            if len(rows) > 1 or rows and set(rows[0]) != {name}:
                fail(f"Expected at most one row with the single column {name}")
            values.append(rows[0][name] if rows else None)
        rel = self.template.bind(values)
        outer = Prepared(rel, rel.logical(), self.window)
        return self.plan_outer(outer) if self.plan_outer else outer

    def run_local_dag(self, directory):
        if not self.plan_outer:
            fail("Use plan() before running the catalog jobs")
        root = Path(directory)
        runs = [p.run_local_dag(root / f"scalar-{i}") for i, p in enumerate(self.inputs)]
        outer = self.bind([rows for rows, _ in runs])
        rows, receipt = outer.run_local_dag(root / "outer")
        return rows, dict(scalar_inputs=[r for _, r in runs], outer=receipt)


class SQLSession:
    """Named histories and optional local data or a registered planner catalog."""

    def __init__(self, tables=None, *, rows=None, store=None, settings=None, locations=None,
                 join_sources=None, executor=None):
        self.tables = {}
        self.rows = {}
        self.store, self.settings, self.locations = store, settings, locations
        self.join_sources = {tuple(t.casefold() for t in pair): src for pair, src in (join_sources or {}).items()}
        self.executor = executor
        for name, history in (tables or {}).items():
            self.register(name, (rows or {}).get(name), history=history)

    @classmethod
    def from_catalog(cls, directory, tables, *, checkout=None, join_sources=None, executor=None):
        """Open a trusted Vivace registration directory containing settings/ and cat/."""
        from vivace.planner_fast import environment, facts, settings
        root = Path(directory)
        setup = settings.Settings.load(root / "settings", checkout=checkout)
        locations = environment.install(setup.locations)
        store = facts.FileStore.load(root / "cat", data_path=locations.data)
        return cls(tables, store=store, settings=setup, locations=locations,
                   join_sources=join_sources, executor=executor)

    def register(self, name, rows=None, *, history=None, **schema):
        """Register a catalog schema or in-memory rows for local execution."""
        name = name.casefold()
        if name in self.tables:
            fail(f"History {name} is already registered")
        if history is not None and schema:
            fail("Pass a History or column names")
        table = history or History(**schema)
        if rows is not None:
            if hasattr(rows, "iter_rows"):
                rows = rows.iter_rows(named=True)
            self.rows[name] = [_row(r, table) for r in rows]
        self.tables[name] = table

    def prepare(self, sql, parameters=None):
        """Bind one SELECT, optionally prefixed by VALID_TIME FROM start TO end."""
        relation, window = Compiler.compile(sql, self.tables, parameters)
        if isinstance(relation, ScalarInputs):
            inputs = tuple(Prepared(r, r.logical(), window) for r in relation.inputs)
            return ScalarProgram(inputs, relation, window=window)
        return Prepared(relation, relation.logical(), window)

    def plan(self, sql, parameters=None, *, window=None, objective="latency", name="sql", label=""):
        """Run the standard metadata-based plan and resource selector."""
        if self.store is None or self.settings is None:
            fail("Planning needs a registered catalog and planner settings")
        prepared = self.prepare(sql, parameters)
        if isinstance(prepared, ScalarProgram):
            window = _bounds(prepared.window, window, self.tables[prepared.template.source].window)
            options = dict(window=window, objective=objective)
            children = tuple(self._plan(p, name=f"{name}_scalar_{i}", **options)
                             for i, p in enumerate(prepared.inputs))
            return replace(prepared, inputs=children, window=window,
                           plan_outer=partial(self._plan, name=name, label=label, **options))
        return self._plan(prepared, window=window, objective=objective, name=name, label=label)

    def _plan(self, prepared, *, window, objective, name, label=""):
        from vivace.planner_fast.entry import plan
        sources = (prepared.relation.source, *(i.name for i in prepared.query.inputs))
        doc = prepared.document(window=window, objective=objective,
                                source_set=self.join_sources.get(sources), name=name, label=label)
        _check_source(self.store, doc)
        try:
            result = plan(doc, self.store, self.settings, locations=self.locations)
        except NotAdmitted as exc:
            if exc.code not in {"BROADCAST_QUERY", "KEY_EXCHANGE"} or not prepared.query.inputs:
                raise
            raise NotAdmitted("SQL_JOIN_PLAN",
                "The SQL is valid, but the registered distributed join cannot run this combination. "
                "Supported range plans include a period aggregate per left identity, a snapshot "
                "aggregate or a distinct identity count. Check that the join uses the registered key. "
                f"Planner detail: {exc}") from exc
        if result.candidate is None:
            start, end = doc["window"]
            census = result.planner.census
            reason = ("No candidate passed memory admission" if census.get("candidates")
                      and not census.get("admitted") else "No supported plan passed the resource checks")
            raise NotAdmitted("SQL_NO_PLAN", f"{reason} for [{start}, {end}). "
                              "Try a shorter window or a catalog with more key partitions")
        return Planned(prepared, result)

    def sql(self, sql, parameters=None, *, window=None, objective="latency"):
        """Run the SQL against the attached executor or the in-process exact kernels."""
        if self.executor is not None:
            selected = self.plan(sql, parameters, window=window, objective=objective)
            if isinstance(selected, ScalarProgram):
                inputs = [p.prepared.format(self.executor(p)) for p in selected.inputs]
                selected = selected.bind(inputs)
            return selected.prepared.format(self.executor(selected))
        if self.store is not None or self.settings is not None:
            fail("Supply an executor for the registered catalog, or use plan()")
        if objective != "latency":
            fail("A resource objective requires a metadata catalog")
        prepared = self.prepare(sql, parameters)
        return self.execute_local(prepared, window=window)

    def execute_local(self, prepared, *, window=None, layout=None):
        """Validate and run a temporal plan with exact rational arithmetic."""
        from vivace.observation_exec import kernels, planner
        if isinstance(prepared, ScalarProgram):
            if prepared.plan_outer:
                fail("Use run_local_dag for planned catalog inputs")
            window = _bounds(prepared.window, window, self.tables[prepared.template.source].window)
            results = [self.execute_local(p, window=window) for p in prepared.inputs]
            prepared = prepared.bind(results)
        start, end = _bounds(prepared.window, window, prepared.relation.history.window)
        sources = [prepared.relation.source, *(i.name for i in prepared.query.inputs)]
        for source in sources:
            if source not in self.rows:
                fail(f"No local rows for {source}")
        rows = self.rows[sources[0]]
        inputs = {k: self.rows[k] for k in sources[1:]}
        if layout is None:
            layout = replace(planner.layout(["*"], (start, end)), universal_key_unit="*", inputs=tuple(inputs))
        if layout.cuts[0] != start or layout.cuts[-1] != end:
            fail("The execution layout must cover exactly the requested window")
        layout.validate()
        kernels.validate_history(rows, layout)
        plan = planner.compile_query(prepared.query, layout)
        if not plan.plans:
            fail(f"No exact plan for this layout: {plan.diagnostics[:1]}")
        records, _ = kernels.execute(plan, planner.preferred_plan(plan.plans), rows, inputs=inputs)
        return prepared.format(records)
