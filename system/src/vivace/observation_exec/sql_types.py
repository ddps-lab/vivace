"""Typed relational plans above the existing temporal and Polars backends.

Plans describe query syntax, never per-row Python callbacks. Temporal columns
are separate native interval tables keyed by a relation's row identity, so an
ordinary join keeps SQL bag cardinality even when one cell has many intervals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from typing import Any
import json

from .algebra import Expr, NotAdmitted


@dataclass(frozen=True)
class HistoryTable:
    source: Any = field(compare=False, repr=False)
    key: tuple[str, ...]
    start: str
    end: str
    values: tuple[str, ...]
    window: tuple[Any, Any]
    attributes: tuple[str, ...] = ()
    period: str | None = None

    def __post_init__(self):
        if not self.key or not self.values or len(self.window) != 2:
            raise NotAdmitted("SQL_HISTORY", "Declare entity keys, temporal values, bounds and a query window")
        names = (*self.key, *self.values, *self.attributes, self.start, self.end)
        if len(names) != len(set(names)) or any(not isinstance(n,str) or not n or n.startswith('__v_') for n in names):
            raise NotAdmitted("SQL_HISTORY", "History fields must have distinct nonreserved names")
        if self.period is not None and (not isinstance(self.period,str) or not self.period or self.period in names or self.period.startswith('__v_')):
            raise NotAdmitted('SQL_HISTORY','The optional validity-period column needs a distinct nonreserved name')


@dataclass(frozen=True)
class ValueType:
    kind: str = "scalar"  # scalar | temporal | periods
    dtype: Any = None
    origin: str | None = None
    observation: Expr | None = None
    dependencies: tuple[tuple[str, Expr], ...] = ()
    time_dtype: Any = None


@dataclass(frozen=True)
class SQLExpr:
    op: str
    args: tuple = ()
    type: ValueType = field(default_factory=ValueType)


@dataclass(frozen=True)
class NamedAggregate:
    name: str
    function: str
    argument: SQLExpr
    type: ValueType
    origin: str


@dataclass(frozen=True)
class RelationPlan:
    id: str
    kind: str
    inputs: tuple[RelationPlan, ...]
    columns: tuple[tuple[str, ValueType], ...]
    arguments: Any = field(default_factory=dict, compare=False, repr=False)

    @property
    def schema(self):
        return dict(self.columns)


@dataclass(frozen=True)
class PreparedSQLQuery:
    sql: str
    root: RelationPlan
    owner: object = field(repr=False, compare=False)
    requirements: dict = field(repr=False, compare=False)
    kernels: dict = field(repr=False, compare=False)
    compilation_seconds: float = 0.0
    policy: str = 'vivace'

    @cached_property
    def fingerprint(self):
        return sha256(self.sql.encode()).hexdigest()


@dataclass
class TemporalValue:
    frame: Any  # Native columns: __v_id, __v_a, __v_b, __v_n, __v_d
    kind: str = "temporal"
    dtype: Any = None
    time_dtype: Any = None
    time_scale: int = 1


@dataclass
class TemporalFamily:
    origin: str
    full: TemporalValue | None
    observations: dict


@dataclass
class DeferredTemporal:
    family: TemporalFamily
    observation: Expr
    kind: str
    dtype: Any


@dataclass
class RelationData:
    rows: Any  # Polars DataFrame; one row per SQL tuple, including duplicates.
    temporal: dict[str, TemporalValue] = field(default_factory=dict)


def explain_plan(root):
    nodes = {}
    def visit(node):
        if node.id in nodes:
            return
        for child in node.inputs:
            visit(child)
        entry = {"id":node.id,"operator":node.kind,"inputs":[c.id for c in node.inputs],
                 "columns":{name:{"kind":t.kind,"dtype":str(t.dtype),"origin":t.origin}
                            for name,t in node.columns}}
        if node.kind == 'aggregate':
            entry['group_keys'] = [name for name,_ in node.arguments['groups']]
            entry['aggregates'] = [{"name":a.name,"function":a.function,"origin":a.origin}
                                   for a in node.arguments['aggregates']]
        nodes[node.id] = entry
    visit(root)
    return {"root":root.id,"nodes":list(nodes.values()),"shared_nodes":
            [n for n in nodes if sum(n in e['inputs'] for e in nodes.values()) > 1]}
