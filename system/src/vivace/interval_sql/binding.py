"""Names and types at the SQL boundary. Physical identifiers stay in the catalog."""

from __future__ import annotations

from dataclasses import dataclass, field as default, replace
from datetime import date, datetime, timezone
from decimal import Decimal
from fractions import Fraction
import re
from typing import Mapping

from sqlglot import exp

from vivace.observation_exec.algebra import (
    Expr, Input, NotAdmitted, Op, Query, field, infer,
)


def fail(detail):
    raise NotAdmitted("INTERVAL_SQL", detail)


def only(node, *allowed):
    """Reject unimplemented modifiers, even on otherwise supported expressions."""
    extra = [k for k, v in node.args.items()
             if k not in allowed and v is not None and v is not False and v != []]
    if extra:
        fail(f"Unsupported {node.key} option {', '.join(extra)} in {node.sql()}")


def name(identifier):
    if not isinstance(identifier, exp.Identifier):
        fail("Expected a column, alias or table name")
    return identifier.name.casefold()


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Fraction)):
        fail("Expected an exact number or finite decimal")
    try:
        return Fraction(str(value))
    except (ValueError, OverflowError, ZeroDivisionError):
        fail("Use finite numeric values")


def instant(value):
    """UTC seconds. Preserve sub-second precision, including dates before 1970."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            fail(f"Invalid ISO date or timestamp {value!r}")
    if isinstance(value, date):
        if not isinstance(value, datetime):
            value = datetime.combine(value, datetime.min.time())
        delta = value.replace(tzinfo=value.tzinfo or timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return Fraction(delta.days * 86400 + delta.seconds) + Fraction(delta.microseconds, 1_000_000)
    return number(value)


def window_bounds(window):
    """Normalize a statement's half-open period independently of its tables."""
    if not isinstance(window, (list, tuple)) or len(window) != 2:
        fail("Use VALID_TIME FROM start TO end, window=(start, end), or a registered default window")
    # datetime.fromisoformat silently truncates sub-microsecond fractions.
    if any(isinstance(v, str) and re.search(r"[.,]\d{6}0*[1-9]", v) for v in window):
        fail("Window timestamps require microsecond precision")
    start, end = map(instant, window)
    if start >= end:
        fail("The window must have start < end")
    return start, end


@dataclass(frozen=True)
class History:
    """SQL names of one registered history. Attributes are additional typed columns.

    A source_set identifies a catalog layout. A monthly dataset also needs the
    physical Parquet column names; it binds only the attributes the query uses.
    """

    key: str = "key"
    value: str | None = "value"
    group: str | None = None
    attributes: Mapping[str, str] = default(default_factory=dict)
    source_set: str | None = None
    dataset: str | None = None
    window: tuple | None = None
    change_time: str = "time"

    def __post_init__(self):
        names = list(self.names)
        if len(names) != len(set(names)) or any(not n for n in names):
            fail("History column names must be nonempty and unique")
        if any(n in {"valid_time", "valid_from", "valid_to", "change_time"} for n in names):
            fail("History columns cannot shadow SQL temporal names")
        if self.dataset and (self.source_set or not self.group or not self.value):
            fail("A monthly dataset needs group/value columns and selects its own source set")
        if not set(self.attributes.values()) <= {"number", "string", "bool"}:
            fail("Attribute types are number, bool or string")

    @property
    def bindings(self):
        pairs = [(self.key, "key")]
        if self.value is not None:
            pairs.append((self.value, "value"))
        if self.group:
            pairs.append((self.group, "group"))
        return pairs + [(a, a) for a in self.attributes]

    @property
    def names(self):
        return tuple(n.casefold() for n, _ in self.bindings)


@dataclass(frozen=True)
class Column:
    name: str
    expr: Expr
    table: str = ""


@dataclass(frozen=True)
class Relation:
    """A typed history pipeline plus SQL names. Projections can be inlined."""

    source: str
    history: History
    columns: tuple[Column, ...]
    ops: tuple[Op, ...] = ()
    inputs: tuple[Input, ...] = ()
    timeline: bool = True
    identity: str = "key"
    endpoints: tuple[tuple[int, str, str], ...] = ()
    ordering: tuple[tuple[str, bool, bool], ...] = ()
    hidden_order: tuple[str, ...] = ()

    @classmethod
    def table(cls, table, history):
        return cls(table, history, tuple(Column(sql, field(ir), table) for sql, ir in history.bindings))

    def alias(self, table):
        return replace(self, columns=tuple(replace(c, table=table) for c in self.columns))

    def append(self, op, **updates):
        return replace(self, ops=self.ops + (op,), **updates)

    def resolve(self, node):
        only(node, "this", "table")
        column = name(node.this)
        if column in {"valid_from", "valid_to"}:
            fail("Select valid_from or valid_to on the final interval result. "
                 "Use VALID_TIME FROM start TO end or window=(start, end) for time filtering")
        found = [c for c in self.columns if c.name.casefold() == column
                 and (not node.table or c.table == node.table.casefold())]
        if len(found) != 1:
            reason = "Ambiguous" if found else "Unknown"
            fail(f"{reason} column {node.sql()}. Available columns: " +
                 ", ".join(f"{c.table}.{c.name}" if c.table else c.name for c in self.columns))
        return found[0].expr

    def direct(self, node):
        if not isinstance(node, exp.Column):
            fail(f"Expected a column in {node.sql()}")
        value = self.resolve(node)
        if value.op != "field":
            fail(f"Expected a stored column in {node.sql()}")
        return value.args[0]

    def logical(self):
        attrs = self.history.attributes
        if self.history.dataset:
            # Monthly files register value/group and may provide even more
            # columns. Carrying dead columns changes the selected reader.
            used = set()
            for op in self.ops:
                if op.expression:
                    used.update(op.expression.fields())
                for _, item in op.assignments:
                    used.update(item.fields())
                used.update(op.columns)
                used.update(getattr(op, "fields", ()))
            used.update(f for col in self.columns for f in col.expr.fields())
            attrs = {k: v for k, v in attrs.items() if k in used}
        query = Query(self.ops, input_types=tuple(attrs.items()), inputs=self.inputs)
        schemas, _ = infer(query)
        if any(not c.expr.fields() <= schemas[-1].fields for c in self.columns):
            fail("A projected column is unavailable after aggregation")
        return query
