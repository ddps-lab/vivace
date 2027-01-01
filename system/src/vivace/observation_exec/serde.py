"""Closed JSON transport for plans; no executable pickle or arbitrary class loading."""

from dataclasses import fields, is_dataclass
from fractions import Fraction

from .algebra import Expr, Op, Transition, Query, Input, Summary, Row, NotAdmitted
from .analysis import ObservationProgram
from .symbolic import Projection
from .functional import FunctionalProgram
from .observation_partition import FiniteMeanProgram
from .planner import Layout, Tile, Interface, Action, Plan
from .co_partition import CoPartition
from .key_exchange import RangeCoPartition
from .broadcast_join import BroadcastCoPartition
from .key_ranges import KeyRangeOwnership
from .key_buckets import KeyBuckets
from .relational import RelationalQuery

CLASSES = {
    c.__name__: c
    for c in (
        Expr,
        Op,
        Transition,
        Query,
        Input,
        Summary,
        Row,
        ObservationProgram,
        Projection,
        FunctionalProgram,
        FiniteMeanProgram,
        Layout,
        CoPartition,
        RangeCoPartition,
        BroadcastCoPartition,
        KeyRangeOwnership,
        KeyBuckets,
        Tile,
        Interface,
        Action,
        Plan,
        RelationalQuery,
    )
}


_SCALARS = frozenset((str, int, float, bool, type(None)))


def _is_none(item):
    return item is None


def _is_empty(item):
    return not item


def _is_leading(item):
    return item == "leading"


# Omit fields that take their defaults to keep the message representation compact.
_OMITTED = (
    (Layout, "universal_key_unit", _is_none),
    (Layout, "native_bucket_partition", _is_none),
    (Layout, "native_hash_partition", _is_none),
    (Layout, "co_partition", _is_none),
    (Layout, "key_range_ownership", _is_none),
    (Layout, "key_buckets", _is_none),
    (KeyRangeOwnership, "prefix_rule", _is_leading),
    (Summary, "functional", _is_none),
    (Layout, "contribution_partition", _is_empty),
    (Row, "owner_unit", _is_none),
    (Query, "inputs", _is_empty),
    (Layout, "inputs", _is_empty),
    (Interface, "deferred", _is_empty),
)
# Exact class -> ((field name, omission test or None), ...), filled on first use. A graph encode visits about a
# million values; reading the field list and walking the omission rules once per class, instead of once per field
# of every instance, is the larger part of its time.
_FIELD_PLANS = {}


def _field_plan(kind):
    """The fields of a dataclass in declaration order, each with its omission test; None for a value an earlier
    branch of encode() takes (a dataclass that is also a Fraction, a set or a tuple) or that is a class itself."""
    if not isinstance(kind, type) or issubclass(kind, (type, Fraction, frozenset, tuple)):
        return None
    plan = []
    for f in fields(kind):
        tests = [test for owner, name, test in _OMITTED if name == f.name and issubclass(kind, owner)]
        plan.append((f.name, tests[0] if tests else None))
    return tuple(plan)


def _encode_fields(kind, value, plan):
    out = {"$type": kind.__name__}
    for name, omitted in plan:
        item = getattr(value, name)
        if omitted is not None and omitted(item):
            continue
        out[name] = encode(item)
    return out


def encode_replacing(value, encoded):
    """The wire form of a dataclass instance some of whose fields are given already encoded (`encoded`: field
    name -> wire value). A graph builder that holds the wire form of a node's children uses it to encode the
    node without encoding the children's subtrees again; the result equals encode(value)."""
    kind = type(value)
    plan = _FIELD_PLANS.get(kind) or _field_plan(kind)
    if plan is None or not is_dataclass(value):
        raise NotAdmitted("WIRE_TYPE", "Fields can be replaced in a plain dataclass instance only")
    out = {"$type": kind.__name__}
    for name, omitted in plan:
        if name in encoded:
            out[name] = encoded[name]
            continue
        item = getattr(value, name)
        if omitted is not None and omitted(item):
            continue
        out[name] = encode(item)
    return out


def encode(value):
    # Exact built-in types take the same branch as the checks below, which they
    # would reach anyway: none is a Fraction, frozenset or dataclass. Skipping
    # the checks matters because isinstance against the ABC-registered
    # Fraction is slow and a graph encode visits about a million values.
    kind = type(value)
    if kind in _SCALARS:
        return value
    if kind is tuple:
        return {"$tuple": [encode(x) for x in value]}
    if kind is list:
        return [encode(x) for x in value]
    if kind is dict:
        return {k: encode(v) for k, v in value.items()}
    plan = _FIELD_PLANS.get(kind)
    if plan is not None:
        return _encode_fields(kind, value, plan)
    if isinstance(value, Fraction):
        return {"$fraction": [str(value.numerator), str(value.denominator)]}
    if isinstance(value, frozenset):
        return {"$set": [encode(x) for x in sorted(value, key=repr)]}
    if isinstance(value, tuple):
        return {"$tuple": [encode(x) for x in value]}
    if is_dataclass(value):
        plan = _field_plan(kind)
        if plan is not None:
            _FIELD_PLANS[kind] = plan
            return _encode_fields(kind, value, plan)
        return {"$type": kind.__name__, **{f.name: encode(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, list):
        return [encode(x) for x in value]
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    return value


def encode_cells(cells):
    """Encode a message's covered cells as rectangles in key and time."""
    times_of = {}
    for cell in cells:
        if (type(cell) is not tuple or len(cell) != 2 or type(cell[0]) is not str
                or type(cell[1]) is not int or cell[1] < 0):
            return encode(cells)
        times_of.setdefault(cell[0], []).append(cell[1])
    units_of = {}
    for unit, times in times_of.items():
        units_of.setdefault(tuple(sorted(times)), []).append(unit)
    rectangles = []
    for times, units in sorted(units_of.items()):
        runs = []
        for t in times:
            if runs and runs[-1][1] == t:
                runs[-1][1] = t + 1
            else:
                runs.append([t, t + 1])
        rectangles.append([sorted(units), runs])
    return {"$cells": rectangles}


def decode(value):
    if isinstance(value, list):
        return [decode(x) for x in value]
    if not isinstance(value, dict):
        return value
    if "$cells" in value:
        return frozenset((unit, t) for units, runs in value["$cells"] for unit in units
                         for first, stop in runs for t in range(first, stop))
    if "$fraction" in value:
        return Fraction(*map(int, value["$fraction"]))
    if "$tuple" in value:
        return tuple(decode(x) for x in value["$tuple"])
    if "$set" in value:
        return frozenset(decode(x) for x in value["$set"])
    if "$type" in value:
        name = value["$type"]
        if name not in CLASSES:
            raise NotAdmitted("WIRE_TYPE", name)
        return CLASSES[name](**{k: decode(v) for k, v in value.items() if k != "$type"})
    return {k: decode(v) for k, v in value.items()}
