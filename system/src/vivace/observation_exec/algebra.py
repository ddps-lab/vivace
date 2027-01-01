"""Small typed algebra and registered sufficient statistics, using exact rationals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as F
from typing import Any
from functools import cached_property


class NotAdmitted(ValueError):
    def __init__(self, code: str, detail: str):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


def keeps_repr(cls):
    """Cache the representation of immutable objects shared across candidate plans."""
    produce, number = cls.__repr__, cls.__hash__

    def __repr__(self):
        held = self.__dict__
        text = held.get("_repr_text")
        if text is None:
            text = held["_repr_text"] = produce(self)
        return text

    def __hash__(self):         # The planner groups plans by interface.
        held = self.__dict__
        value = held.get("_hash_value")
        if value is None:
            value = held["_hash_value"] = number(self)
        return value

    def __getstate__(self):     # the hash of a string is another one in another process
        state = dict(self.__dict__)
        state.pop("_repr_text", None)
        state.pop("_hash_value", None)
        return state

    cls.__repr__, cls.__hash__, cls.__getstate__ = __repr__, __hash__, __getstate__
    return cls


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()

    @cached_property
    def _cached_hash(self):
        return hash((self.op, self.args))

    def __hash__(self):
        return self._cached_hash

    @cached_property
    def equality_membership(self):
        """Recognize a disjunction of same-field equalities without changing the IR."""

        def collect(e):
            if e.op == "lit" and e.args[0] is False:
                return None, set()
            if (
                e.op == "eq"
                and e.args[0].op == "field"
                and e.args[1].op == "lit"
                and e.args[1].args[0] is not None
            ):
                return e.args[0].args[0], {e.args[1].args[0]}
            if e.op != "or":
                return None
            left, right = (collect(a) for a in e.args)
            if (
                left is None
                or right is None
                or (
                    left[0] is not None and right[0] is not None and left[0] != right[0]
                )
            ):
                return None
            return left[0] or right[0], left[1] | right[1]

        found = collect(self) if self.op == "or" else None
        return (
            (found[0], frozenset(found[1]))
            if found is not None and found[0] is not None
            else None
        )

    @cached_property
    def _field_names(self):
        if self.op == "field":
            return frozenset({self.args[0]})
        return frozenset().union(
            *(a._field_names for a in self.args if isinstance(a, Expr))
        )

    def fields(self):
        return set(self._field_names)

    def eval(self, row):
        if self.op == "or" and self.equality_membership is not None:
            name, values = self.equality_membership
            value = row[name]
            return None if value is None else value in values
        if self.op == "field":
            return row[self.args[0]]
        if self.op == "lit":
            return self.args[0]
        a = [x.eval(row) for x in self.args]
        if self.op == "known":
            return a[0] is not None
        if self.op == "and":
            return False if False in a else (None if None in a else True)
        if self.op == "or":
            return True if True in a else (None if None in a else False)
        if self.op == "not":
            return None if a[0] is None else not a[0]
        if any(x is None for x in a):
            return None
        if self.op == "div":
            return None if a[1] == 0 else F(a[0]) / F(a[1])
        operations = {
            "add": lambda: a[0] + a[1],
            "sub": lambda: a[0] - a[1],
            "mul": lambda: a[0] * a[1],
            "le": lambda: a[0] <= a[1],
            "lt": lambda: a[0] < a[1],
            "ge": lambda: a[0] >= a[1],
            "gt": lambda: a[0] > a[1],
            "eq": lambda: a[0] == a[1],
            "ne": lambda: a[0] != a[1],
        }
        return operations[self.op]()


def field(name="value"):
    return Expr("field", (name,))


def lit(value):
    if value is None or isinstance(value, (bool, str)):
        return Expr("lit", (value,))
    return Expr("lit", (F(str(value)) if isinstance(value, float) else F(value),))


def expr(op, *args):
    return Expr(op, args)


ARITIES = {
    "known": 1,
    "not": 1,
    **{
        op: 2
        for op in (
            "add",
            "sub",
            "mul",
            "div",
            "le",
            "lt",
            "ge",
            "gt",
            "eq",
            "ne",
            "and",
            "or",
        )
    },
}


def check_expr(e: Expr, fields, value_type="number", field_types=None):
    if e.op in ("field", "lit"):
        if len(e.args) != 1:
            raise NotAdmitted("EXPRESSION", repr(e))
    elif e.op not in ARITIES or len(e.args) != ARITIES[e.op]:
        raise NotAdmitted("EXPRESSION", repr(e))
    if not e.fields() <= fields:
        raise NotAdmitted("MISSING_FIELD", str(e.fields() - fields))
    if e.op == "field":
        return (field_types or {}).get(
            e.args[0],
            value_type
            if e.args[0] == "value"
            else ("number" if e.args[0] == "rank" else "string"),
        )
    if e.op == "lit":
        v = e.args[0]
        if v is None:
            return "number"
        if isinstance(v, bool):
            return "bool"
        if isinstance(v, (F, int)):
            return "number"
        if isinstance(v, str):
            return "string"
        raise NotAdmitted("LITERAL_TYPE", repr(v))
    if not all(isinstance(a, Expr) for a in e.args):
        raise NotAdmitted("EXPRESSION", "Operands must be expressions")
    types = [check_expr(a, fields, value_type, field_types) for a in e.args]
    if e.op == "known":
        return "bool"
    if e.op in ("and", "or", "not"):
        if any(t != "bool" for t in types):
            raise NotAdmitted("BOOLEAN_TYPE", repr(e))
        return "bool"
    if e.op in ("eq", "ne") and len(set(types)) == 1:
        return "bool"
    if any(t not in ("number", "bool") for t in types):
        raise NotAdmitted("NUMERIC_TYPE", repr(e))
    return "bool" if e.op in ("le", "lt", "ge", "gt", "eq", "ne") else "number"


@dataclass(frozen=True)
class Op:
    kind: str
    aggregate: str = ""
    by: str = "all"
    expression: Expr | None = None
    k: int = 1
    descending: bool = True
    columns: tuple[str, ...] = ()
    assignments: tuple[tuple[str, Expr], ...] = ()
    domain: str = "existing"


@dataclass(frozen=True)
class Transition(Op):
    """Discontinuities of an explicitly selected payload projection."""

    kind: str = "transition"
    fields: tuple[str, ...] = ()
    time: str = "time"
    prefix: str = "prev_"


@dataclass(frozen=True)
class Input:
    """A declared relation the pipeline may join with inside one ownership cell.

    A raw input (empty ``source``) names a co-located stored relation: a
    ``timeline`` carries half-open intervals, a ``value`` relation carries
    point events whose time is an ordinary numeric field. A derived input
    names another input as ``source`` and applies pointwise steps and
    non-aggregating joins to it; its kind follows its source.
    """

    name: str
    kind: str = "timeline"
    source: str = ""
    ops: tuple[Op, ...] = ()
    input_types: tuple[tuple[str, str], ...] = ()
    # Raw value inputs name the numeric field holding each event's time; it
    # decides ownership (which cell holds the event) and window membership.
    time: str = ""


HISTORY = "history"


def raw_input(query, name):
    """Follow derived sources to the raw input a name ultimately reads."""
    declared = {inp.name: inp for inp in query.inputs}
    seen = set()
    while name in declared and declared[name].source:
        if name in seen:
            raise NotAdmitted("INPUT_CYCLE", "Inputs reference each other cyclically")
        seen.add(name)
        name = declared[name].source
    return declared.get(name)


@dataclass(frozen=True)
class Query:
    # A pipeline is the unary abstract syntax tree in topological order.
    ops: tuple[Op, ...]
    label: str = ""  # For display only; compiler never reads it.
    input_types: tuple[tuple[str, str], ...] = ()
    # Co-located join inputs; empty for the unary language.
    inputs: tuple[Input, ...] = ()


@dataclass(frozen=True)
class Schema:
    kind: str = "timeline"
    identity: str = "key"
    fields: frozenset = frozenset(("key", "group", "value"))
    consumed: frozenset = frozenset()
    value_type: str = "number"
    extra_types: tuple[tuple[str, str], ...] = ()
    events: bool = False

    @property
    def types(self):
        return {
            "key": "string",
            "group": "string",
            "value": self.value_type,
            "rank": "number",
            **dict(self.extra_types),
        }


@dataclass(frozen=True)
class StateComponent:
    """Meaning of one registered state coordinate, shared by exact/native paths."""

    moment: str
    merge: str
    scale_power: int = 0


STATE_COMPONENTS = {
    "s": StateComponent("s", "add", 1),
    "q": StateComponent("q", "add", 2),
    "n": StateComponent("n", "add"),
    "rows": StateComponent("rows", "add"),
    "p": StateComponent("p", "or"),
    "min": StateComponent("lo", "min", 1),
    "max": StateComponent("hi", "max", 1),
    "first_time": StateComponent("lo", "min", 1),
    "last_time": StateComponent("hi", "max", 1),
}


def support_moments(start, end):
    """Clock extrema of a present half-open fragment, independent of its value."""
    if start is None or end is None or start >= end:
        raise NotAdmitted("SUPPORT_INTERVAL", "Support bounds require a positive timeline span")
    return {"lo": F(start), "hi": F(end), "n": F(end - start),
            "rows": F(end - start), "p": True}


def contribution_moments(value, weight, required=None):
    """One contribution: unit mass for rows/events, duration mass for a fold.

    A NULL value contributes to row mass/presence, but not known-value mass.
    The caller supplies the context's mass; business-weight registration is
    deliberately separate from these existing input contracts.
    """
    required = {"s", "q", "n", "rows", "lo", "hi", "p"} if required is None else set(required)
    w = F(weight)
    result = {
        "n": w if value is not None else F(0),
        "rows": w,
        "p": True,
    }
    if required & {"s", "q", "lo", "hi"}:
        v = F(value) if value is not None else F(0)
        if "s" in required:
            result["s"] = v * w
        if "q" in required:
            result["q"] = v * v * w
        for atom in ("lo", "hi"):
            if atom in required:
                result[atom] = v if value is not None else None
    return result


@dataclass(frozen=True)
class AggregateContract:
    fields: tuple[str, ...]
    outputs: tuple[tuple[str, Expr], ...]
    observed_mass: str = "n"
    temporal_support: bool = False

    @cached_property
    def moments(self):
        return tuple(STATE_COMPONENTS[f].moment for f in self.fields)

    def lift(self, value, weight, *, start=None, end=None):
        moments = (support_moments(start, end) if self.temporal_support
                   else contribution_moments(value, weight, self.moments))
        return tuple(moments[STATE_COMPONENTS[f].moment] for f in self.fields)

    def combine(self, states):
        states = list(states)
        result = []
        for i, name in enumerate(self.fields):
            values = [s[i] for s in states]
            law = STATE_COMPONENTS[name].merge
            if law == "or":
                result.append(any(values))
            elif law in ("min", "max"):
                values = [v for v in values if v is not None]
                result.append((min(values) if law == "min" else max(values)) if values else None)
            else:
                result.append(sum(values, F(0)))
        return tuple(result)

    def state_moments(self, state):
        moments = {STATE_COMPONENTS[f].moment: v for f, v in zip(self.fields, state)}
        # A min/max full state needs only the value. Under the registered
        # positive row/duration mass, its definedness witnesses known mass.
        if "n" not in moments and any(v in moments for v in ("lo", "hi")):
            moments["n"] = F(any(moments.get(v) is not None for v in ("lo", "hi")))
        return moments

    def finish(self, state):
        moments = self.state_moments(state)
        if self.temporal_support:
            return {name: moments[STATE_COMPONENTS[name].moment] if moments["n"] else None
                    for name, _ in self.outputs}
        value = dict(self.outputs)["value"]
        if value.op == "guard":
            guard, value = value.args
            if guard.op != "positive":
                raise NotAdmitted("AGGREGATE_GUARD", repr(guard))
            if guard.args[0].eval(moments) <= 0:
                return None
        return value.eval(moments)

    @property
    def observed_test(self):
        if self.observed_mass in self.fields:
            return self.observed_mass, "positive"
        # Extrema encode knownness without retaining an exact count.
        return next(f for f in self.fields if STATE_COMPONENTS[f].merge in ("min", "max")), "known"

    def is_observed(self, state):
        name, predicate = self.observed_test
        value = state[self.fields.index(name)]
        return value > 0 if predicate == "positive" else value is not None


_known_mass = Expr("positive", (field("n"),))
_average = expr("div", field("s"), field("n"))
AGGREGATE_CONTRACTS = {
    "count": AggregateContract(("n",), (("value", field("n")),)),
    "count_all": AggregateContract(("rows",), (("value", field("rows")),), "rows"),
    "sum": AggregateContract(("s", "n"), (("value", Expr("guard", (_known_mass, field("s")))),)),
    "mean": AggregateContract(("s", "n"), (("value", _average),)),
    "variance": AggregateContract(
        ("s", "q", "n"),
        (("value", expr("sub", expr("div", field("q"), field("n")), expr("mul", _average, _average))),),
    ),
    "min": AggregateContract(("min",), (("value", Expr("guard", (_known_mass, field("lo")))),)),
    "max": AggregateContract(("max",), (("value", Expr("guard", (_known_mass, field("hi")))),)),
    "stats": AggregateContract(
        ("s", "n", "min", "max"),
        (("value", _average), ("weight", field("n")),
         ("min_value", Expr("guard", (_known_mass, field("lo")))),
         ("max_value", Expr("guard", (_known_mass, field("hi"))))),
    ),
    "support_bounds": AggregateContract(
        ("first_time", "last_time"),
        (("first_time", Expr("guard", (_known_mass, field("lo")))),
         ("last_time", Expr("guard", (_known_mass, field("hi"))))),
        temporal_support=True,
    ),
}


@dataclass(frozen=True)
class Aggregate:
    name: str
    fields: tuple[str, ...]

    @property
    def contract(self):
        contract = AGGREGATE_CONTRACTS.get(self.name)
        if contract is None or contract.fields != self.fields:
            raise NotAdmitted("UNREGISTERED_AGGREGATE", self.name)
        return contract

    def lift(self, value, weight, **span):
        return self.contract.lift(value, weight, **span)

    def combine(self, states):
        return self.contract.combine(states)

    def finish(self, state):
        return self.contract.finish(state)


AGGREGATES = {
    a.name: a
    for a in (Aggregate(name, contract.fields) for name, contract in AGGREGATE_CONTRACTS.items())
}


def base_schema(input_types, kind="timeline"):
    names = [n for n, t in input_types]
    if len(set(names)) != len(names) or any(
        n in ("key", "group", "value", "rank") or n.startswith(("$", "__"))
        for n in names
    ):
        raise NotAdmitted(
            "INPUT_SCHEMA", "Extra inputs must have distinct nonreserved names"
        )
    if any(t not in ("number", "bool", "string") for n, t in input_types):
        raise NotAdmitted("INPUT_SCHEMA", "Unknown input field type")
    if kind not in ("timeline", "value"):
        raise NotAdmitted("INPUT_KIND", "Declare a timeline or a value (event) input")
    return Schema(
        kind,
        fields=Schema().fields | {n for n, t in input_types},
        extra_types=tuple(input_types),
    )


INPUT_STEP_KINDS = frozenset(("map", "select", "extend", "project", "aligned_join"))


def join_variant(left_kind, right_kind, aggregate):
    """Classify a co-located join by its operand kinds.

    intersect: timeline x timeline -> timeline, interval intersection.
    bin: timeline x value events -> timeline, events aggregated into the
    left row's maximal interval (a period-complete aggregate).
    attach: value events x timeline -> value events, each event gains the
    payload of the matching interval containing its time.
    """
    if left_kind == "timeline" and right_kind == "timeline":
        if aggregate:
            raise NotAdmitted("JOIN_AGGREGATE", "Interval intersection has no aggregate")
        return "intersect"
    if left_kind == "timeline" and right_kind == "value":
        if not aggregate:
            raise NotAdmitted(
                "JOIN_AGGREGATE", "Binning events into intervals declares an aggregate"
            )
        return "bin"
    if left_kind == "value" and right_kind == "timeline":
        if aggregate:
            raise NotAdmitted("JOIN_AGGREGATE", "Attaching interval payload has no aggregate")
        return "attach"
    raise NotAdmitted("JOIN_KIND", "Two event relations have no temporal alignment")


def join_parts(op):
    """Decode the join operator's declared names."""
    if op.kind != "aligned_join" or len(op.columns) < 4:
        raise NotAdmitted(
            "JOIN_FIELDS", "Declare input, left key, right key and output identity"
        )
    name, left_key, right_key, identity = op.columns[:4]
    time_field = op.columns[4] if len(op.columns) > 4 else None
    aliases = []
    for alias, e in op.assignments:
        if not isinstance(e, Expr) or e.op != "field" or len(e.args) != 1:
            raise NotAdmitted("JOIN_FIELDS", "Import right fields by name only")
        aliases.append((alias, e.args[0]))
    return name, left_key, right_key, identity, time_field, tuple(aliases)


def input_schemas(query):
    """Final schemas of every declared input, in dependency order.

    ``history`` denotes the pipeline's own raw source. Derived inputs use only
    pointwise steps and non-aggregating joins, so each is complete inside any
    ownership cell that holds its sources.
    """
    declared = {}
    for inp in query.inputs:
        if not isinstance(inp, Input) or not inp.name or inp.name == HISTORY or inp.name in declared:
            raise NotAdmitted("INPUT_NAME", "Inputs need distinct names other than history")
        declared[inp.name] = inp
    env = {HISTORY: base_schema(query.input_types)}
    pending = dict(declared)
    while pending:
        progressed = False
        for name, inp in list(pending.items()):
            source = inp.source or None
            if source is not None and source not in env:
                if source not in declared:
                    raise NotAdmitted("INPUT_SOURCE", "Unknown input source: " + source)
                continue
            references = {op.columns[0] for op in inp.ops if op.kind == "aligned_join" and op.columns}
            if not references <= set(env):
                if not references <= set(declared) | {HISTORY}:
                    raise NotAdmitted("JOIN_INPUT", "Unknown join input in " + name)
                continue
            if source is None:
                if inp.ops:
                    raise NotAdmitted("INPUT_PIPELINE", "A raw input declares no steps")
                env[name] = base_schema(inp.input_types, inp.kind)
                if inp.kind == "value" and (
                    not inp.time or env[name].types.get(inp.time) != "number"
                ):
                    raise NotAdmitted(
                        "INPUT_TIME", "An event input names its numeric time field"
                    )
                if inp.kind == "timeline" and inp.time:
                    raise NotAdmitted("INPUT_TIME", "A timeline input has no event time field")
            else:
                if inp.input_types or inp.time:
                    raise NotAdmitted("INPUT_PIPELINE", "A derived input inherits its source schema")
                for op in inp.ops:
                    if op.kind not in INPUT_STEP_KINDS or (
                        op.kind == "aligned_join" and op.aggregate
                    ):
                        raise NotAdmitted(
                            "INPUT_PIPELINE",
                            "Derived inputs admit pointwise steps and non-aggregating joins",
                        )
                env[name] = infer_ops(inp.ops, env[source], env, times=input_times(query))[0][-1]
            del pending[name]
            progressed = True
        if not progressed:
            raise NotAdmitted("INPUT_CYCLE", "Inputs reference each other cyclically")
    return env


def raw_inputs_of(query, name):
    """Raw stored inputs (other than history) an input name transitively reads."""
    declared = {inp.name: inp for inp in query.inputs}
    result, stack, seen = set(), [name], set()
    while stack:
        current = stack.pop()
        if current in seen or current == HISTORY:
            continue
        seen.add(current)
        inp = declared.get(current)
        if inp is None:
            raise NotAdmitted("JOIN_INPUT", "Undeclared join input: " + str(current))
        if not inp.source:
            result.add(current)
            continue
        stack.append(inp.source)
        stack.extend(op.columns[0] for op in inp.ops if op.kind == "aligned_join" and op.columns)
    return frozenset(result)


def input_times(query):
    """Event time field of every input, following derived sources to raw ones."""
    result = {}
    for inp in query.inputs:
        root = raw_input(query, inp.name)
        result[inp.name] = root.time if root is not None and root.kind == "value" else None
    return result


def infer(query, *, co_located_joins=frozenset(), key_partitioned=True):
    env = input_schemas(query)
    return infer_ops(query.ops, env[HISTORY], env, times=input_times(query),
                     co_located_joins=co_located_joins, key_partitioned=key_partitioned)


def infer_ops(ops, start, env=None, times=None, *, co_located_joins=frozenset(), key_partitioned=True):
    env = env or {}
    times = times or {}
    schemas, required = [start], []
    for position, op in enumerate(ops):
        before = schemas[-1]
        axes = set()
        if op.kind in ("map", "select"):
            if op.expression is None:
                raise NotAdmitted("EXPRESSION", "Missing expression")
            result_type = check_expr(
                op.expression, before.fields, before.value_type, before.types
            )
            if op.kind == "select" and result_type != "bool":
                raise NotAdmitted(
                    "BOOLEAN_TYPE", "Selection needs a Boolean expression"
                )
            if op.kind == "map" and result_type not in ("number", "bool"):
                raise NotAdmitted(
                    "VALUE_TYPE", "This fragment maps numeric/Boolean values"
                )
            after = Schema(
                before.kind,
                before.identity,
                before.fields | ({"value"} if op.kind == "map" else set()),
                before.consumed,
                result_type if op.kind == "map" else before.value_type,
                before.extra_types,
            )
        elif op.kind == "extend":
            names = [name for name, e in op.assignments]
            if len(names) != len(set(names)) or any(
                n in before.fields or n.startswith(("$", "__")) for n in names
            ):
                raise NotAdmitted("ALIAS", "Extend requires fresh, distinct names")
            types = tuple(
                (name, check_expr(e, before.fields, before.value_type, before.types))
                for name, e in op.assignments
            )
            after = Schema(
                before.kind,
                before.identity,
                before.fields | set(names),
                before.consumed,
                before.value_type,
                before.extra_types + types,
            )
        elif op.kind == "project":
            cols = frozenset(op.columns)
            if not cols <= before.fields or (
                before.identity != "all" and before.identity not in cols
            ):
                raise NotAdmitted(
                    "PROJECTION", "Preserve the identity and request existing columns"
                )
            after = Schema(
                before.kind,
                before.identity,
                cols,
                before.consumed,
                before.value_type,
                tuple((n, t) for n, t in before.extra_types if n in cols),
            )
        elif op.kind in ("at", "fold", "reduce"):
            if op.domain not in ("existing", "observed"):
                raise NotAdmitted("DOMAIN", op.domain)
            expected = "value" if op.kind == "reduce" else "timeline"
            if before.kind != expected:
                raise NotAdmitted(
                    "KIND_MISMATCH", f"{op.kind} needs {expected}, got {before.kind}"
                )
            if op.aggregate not in AGGREGATES:
                raise NotAdmitted("UNREGISTERED_AGGREGATE", op.aggregate)
            if op.aggregate == "support_bounds" and op.kind != "fold":
                raise NotAdmitted("SUPPORT_CONTEXT", "Support bounds aggregate a timeline over a period")
            if op.aggregate not in ("count_all", "support_bounds") and "value" not in before.fields:
                raise NotAdmitted("MISSING_FIELD", "Aggregate input requires value")
            if op.by not in ("key", "group", "all") or (
                op.by != "all" and op.by not in before.fields
            ):
                raise NotAdmitted("GROUP_FIELD", op.by)
            if op.by != "key":
                axes.add("K")
            if op.kind == "fold" or (op.kind == "reduce" and before.events):
                axes.add("T")
            after = Schema(
                "timeline" if op.kind == "at" else "value",
                op.by,
                frozenset(("value",))
                | (frozenset((op.by,)) if op.by != "all" else frozenset()),
                before.consumed | axes,
            )
            if op.aggregate == "stats":
                names = ("weight", "min_value", "max_value")
                after = Schema(
                    after.kind,
                    after.identity,
                    after.fields | set(names),
                    after.consumed,
                    extra_types=tuple((n, "number") for n in names),
                )
            elif op.aggregate == "support_bounds":
                names = ("first_time", "last_time")
                after = Schema(after.kind, after.identity,
                               (after.fields - {"value"}) | set(names), after.consumed,
                               extra_types=tuple((n, "number") for n in names))
        elif op.kind == "transition":
            if before.kind != "timeline":
                raise NotAdmitted("TRANSITION_INPUT", "Transition requires a timeline")
            if before.identity != 'all' and before.types[before.identity] != 'string':
                raise NotAdmitted('TRANSITION_IDENTITY', 'Event keys require a string timeline identity')
            fields = getattr(op, "fields", ())
            if (not isinstance(fields, tuple) or not fields
                    or any(not isinstance(f, str) for f in fields)
                    or len(set(fields)) != len(fields)
                    or not set(fields) <= before.fields - {"key", before.identity}):
                raise NotAdmitted("TRANSITION_FIELDS", "Declare distinct existing payload fields")
            if not isinstance(op.time, str) or not isinstance(op.prefix, str):
                raise NotAdmitted("TRANSITION_NAMES", "Time and prefix must be strings")
            names = ("key", op.time, *fields, *(op.prefix + f for f in fields))
            fresh = (op.time, *(op.prefix + f for f in fields))
            if (len(names) != len(set(names)) or set(fresh) & before.fields
                    or any(not n or n.startswith(("$", "__")) for n in names)):
                raise NotAdmitted("TRANSITION_NAMES", "Transition output names must be fresh and distinct")
            types = ((op.time, "number"), *tuple((f, before.types[f]) for f in fields),
                     *tuple((op.prefix + f, before.types[f]) for f in fields))
            after = Schema("value", "key", frozenset(names), before.consumed,
                           dict(types).get('value', before.value_type),
                           tuple((n,t) for n,t in types if n != 'value'), events=True)
        elif op.kind == "gate":
            if before.kind != "timeline" or op.by not in {"key", "group", "all"}:
                raise NotAdmitted(
                    "GATE_INPUT", "Period existence gate needs a keyed timeline"
                )
            if op.by != "all" and op.by not in before.fields:
                raise NotAdmitted("GATE_KEY", "Gate key must be present")
            if (
                op.expression is None
                or check_expr(
                    op.expression, before.fields, before.value_type, before.types
                )
                != "bool"
            ):
                raise NotAdmitted(
                    "GATE_PREDICATE", "Existence gate needs a Boolean predicate"
                )
            axes = {"T"} | ({"K"} if op.by != "key" else set())
            after = Schema(
                before.kind,
                before.identity,
                before.fields,
                before.consumed | axes,
                before.value_type,
                before.extra_types,
            )
        elif op.kind == "lookup":
            if before.events:
                raise NotAdmitted("TRANSITION_LOOKUP", "Reduce events before fixed lookup")
            if before.kind != "timeline" or "value" not in before.fields:
                raise NotAdmitted(
                    "LOOKUP_INPUT", "Reference lookup needs a value timeline"
                )
            if (
                op.expression is None
                or check_expr(
                    op.expression, before.fields, before.value_type, before.types
                )
                != "bool"
            ):
                raise NotAdmitted(
                    "LOOKUP_REFERENCE", "Select the unique reference with a predicate"
                )
            if (
                len(op.columns) != 1
                or op.columns[0] in before.fields
                or op.columns[0].startswith(("$", "__"))
            ):
                raise NotAdmitted(
                    "LOOKUP_FIELD", "Declare one fresh reference value field"
                )
            axes = {"K"}
            after = Schema(
                before.kind,
                before.identity,
                before.fields | set(op.columns),
                before.consumed | axes,
                before.value_type,
                before.extra_types + ((op.columns[0], before.value_type),),
            )
        elif op.kind == "rank":
            if before.events:
                raise NotAdmitted("TRANSITION_RANK", "Reduce events to one score per identity before ranking")
            if "value" not in before.fields:
                raise NotAdmitted("MISSING_FIELD", "Rank requires value")
            if not isinstance(op.k, int) or isinstance(op.k, bool) or op.k < 1:
                raise NotAdmitted("RANK_K", str(op.k))
            if not isinstance(op.descending, bool):
                raise NotAdmitted("RANK_ORDER", "Use a Boolean descending flag")
            axes = {"K"}
            after = Schema(
                before.kind,
                before.identity,
                before.fields | {"rank"},
                before.consumed | axes,
                before.value_type,
                before.extra_types,
            )
        elif op.kind == "aligned_join":
            name, left_key, right_key, identity, time_field, aliases = join_parts(op)
            # Physical inference may prove an immutable-field co-partition.
            # Ordinary logical inference retains the global K requirement.
            if (left_key != "key" or right_key != "key" or not key_partitioned) and position not in co_located_joins:
                axes.add("K")
            if name not in env:
                raise NotAdmitted("JOIN_INPUT", "Undeclared join input: " + name)
            right = env[name]
            variant = join_variant(before.kind, right.kind, op.aggregate)
            if left_key not in before.fields or right_key not in right.fields:
                raise NotAdmitted("JOIN_KEY", "Join keys must be fields of both relations")
            if before.types[left_key] != right.types[right_key]:
                raise NotAdmitted("JOIN_KEY", "Join keys must share one type")
            if variant == "intersect":
                if time_field is not None:
                    raise NotAdmitted("JOIN_TIME", "Interval intersection declares no event time")
            else:
                owner = right if variant == "bin" else before
                if time_field is None or time_field not in owner.fields or owner.types[time_field] != "number":
                    raise NotAdmitted("JOIN_TIME", "Declare the numeric event time field")
                if variant == "bin" and times.get(name) not in (None, time_field):
                    raise NotAdmitted(
                        "JOIN_TIME", "Declared event time differs from the input's time field"
                    )
            names = [alias for alias, source in aliases]
            if len(names) != len(set(names)) or any(
                n in before.fields or n in ("key", "group", "value", "rank") or n.startswith(("$", "__"))
                for n in names
            ):
                raise NotAdmitted("ALIAS", "Join imports need fresh, distinct names")
            if any(source not in right.fields for alias, source in aliases):
                raise NotAdmitted("JOIN_FIELDS", "Imported fields must exist on the join input")
            if variant == "bin":
                if op.aggregate not in AGGREGATES:
                    raise NotAdmitted("UNREGISTERED_AGGREGATE", op.aggregate)
                if op.aggregate == "support_bounds":
                    raise NotAdmitted("SUPPORT_CONTEXT", "Support bounds require period_aggregate")
                if op.domain not in ("existing", "observed"):
                    raise NotAdmitted("DOMAIN", op.domain)
                if len(aliases) != 1:
                    raise NotAdmitted("JOIN_FIELDS", "Bin one aggregated event field under one alias")
                source_type = right.types[aliases[0][1]]
                if op.aggregate != "count_all" and source_type not in ("number", "bool"):
                    raise NotAdmitted("NUMERIC_TYPE", "Aggregate a numeric or Boolean event field")
                types = ((aliases[0][0], "number"),)
                axes.add("T")
            else:
                types = tuple((alias, right.types[source]) for alias, source in aliases)
            fields = before.fields | set(names)
            if identity not in fields:
                raise NotAdmitted("JOIN_IDENTITY", "Output identity must be an output field")
            after = Schema(
                before.kind,
                identity,
                fields,
                before.consumed | axes,
                before.value_type,
                before.extra_types + types,
            )
        else:
            raise NotAdmitted("UNSUPPORTED_OPERATOR", op.kind)
        if before.events and op.kind in ("map", "select", "extend", "project", "aligned_join"):
            after = replace(after, events=True)
        required.append(frozenset(axes))
        schemas.append(after)
    return tuple(schemas), tuple(required)


@keeps_repr
@dataclass(frozen=True)
class Summary:
    at: int  # Input prefix, before lifting this aggregate.
    end: int  # Complete prefix represented after decoding.
    representation: str = "full"
    threshold: F | None = None
    comparison: str = ""
    observation: object | None = None
    functional: object | None = None

    def merge_laws(self, query):
        """Coordinate laws for both rational and columnar partial consumers."""
        if self.observation:
            return self.observation.projection.merge_laws
        if self.representation == "residual":
            return ("add", "or", "or")
        if self.representation == "capped":
            return ("add", "or")
        return tuple(STATE_COMPONENTS[f].merge for f in AGGREGATES[query.ops[self.at].aggregate].fields)

    def fields(self, query):
        if self.functional:
            return self.functional.fields
        if self.observation:
            return self.observation.projection.fields
        if self.representation == "residual":
            return ("z", "seen", "p")
        if self.representation == "capped":
            return ("capped_count", "p")
        op = query.ops[self.at]
        return (
            ("candidate_identity", "complete_score", "payload")
            if op.kind == "rank"
            else AGGREGATES[op.aggregate].fields
        )  # aligned_join bins carry the registered aggregate's fields

    def lift(self, query, value, weight, *, start=None, end=None):
        op = query.ops[self.at]
        if self.observation:
            projection = self.observation.projection
            moments = (support_moments(start, end) if op.aggregate == "support_bounds"
                       else contribution_moments(value, weight, projection.required_moments))
            return projection.encode(moments)
        if self.representation == "residual":
            n = F(weight) if value is not None else F(0)
            return (
                (F(value) - self.threshold) * n if value is not None else F(0),
                n > 0,
                True,
            )
        if self.representation == "capped":
            n = F(weight) if op.aggregate == "count_all" or value is not None else F(0)
            return (min(n, self.threshold), True)
        return AGGREGATES[op.aggregate].lift(value, weight, start=start, end=end)

    def combine(self, query, states):
        states = list(states)
        if self.functional:
            return self.functional.combine(states)
        if self.observation:
            return self.observation.projection.merge(states)
        if self.representation == "residual":
            return (
                sum((s[0] for s in states), F(0)),
                any(s[1] for s in states),
                any(s[2] for s in states),
            )
        if self.representation == "capped":
            return (
                min(sum((s[0] for s in states), F(0)), self.threshold),
                any(s[1] for s in states),
            )
        return AGGREGATES[query.ops[self.at].aggregate].combine(states)

    def finish(self, query, state):
        if self.representation == "residual":
            return (
                Expr(self.comparison, (field(), lit(0))).eval({"value": state[0]})
                if state[1]
                else None
            )
        if self.representation == "capped":
            return state[0] >= self.threshold
        return AGGREGATES[query.ops[self.at].aggregate].finish(state)


@dataclass(frozen=True)
class Row:
    key: str
    group: str
    start: F
    end: F
    value: F | None
    attributes: tuple[tuple[str, Any], ...] = ()
    owner_unit: str | None = None


@dataclass
class Record:
    start: F | None
    end: F | None
    data: dict[str, Any]


def jsonable(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, (tuple, list, set, frozenset)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    return value


def canonical(records):
    """Semantic equality: maximal equal-payload intervals, exact values and NULLs."""
    groups = {}
    for r in records:
        payload = tuple(sorted(r.data.items()))
        groups.setdefault(payload, []).append((r.start, r.end))
    result = []
    for payload, spans in groups.items():
        if spans[0][0] is None:
            # Values are bags; don't silently discard duplicate contributions.
            result.extend((None, None, payload) for _ in spans)
            continue
        merged = []
        for a, b in sorted(spans):
            if merged and a == merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        result.extend((a, b, payload) for a, b in merged)
    return tuple(sorted(result, key=repr))
