"""Exact kernels for typed plans over owned interval inputs and state messages."""

from __future__ import annotations
from dataclasses import dataclass, replace
from hashlib import sha256
from collections import defaultdict
from heapq import heappush, heappop
from .algebra import AGGREGATES, STATE_COMPONENTS

from .algebra import (
    F,
    Record,
    NotAdmitted,
    HISTORY,
    infer,
    canonical,
    input_schemas,
    join_parts,
    join_variant,
    raw_inputs_of,
)
from .planner import (
    Interface,
    projection,
    missing_axes,
    summary_axes,
    contextual_infer,
    deferred_axes,
    merge_consumed,
)


def segments(records):
    events = defaultdict(list)
    for i, r in enumerate(records):
        events[r.start].append((i, r))
        events[r.end].append((i, None))
    points = sorted(events)
    active = {}
    for a, b in zip(points, points[1:]):
        for i, r in events[a]:
            if r is None:
                active.pop(i, None)
            else:
                active[i] = r
        if active:
            yield a, b, list(active.values())


def identity(record, by):
    return "*" if by == "all" else record.data[by]


def lookup_reference(records, op):
    result = []
    for a, b, active in segments(records):
        references = [r for r in active if op.expression.eval(r.data) is True]
        if len(references) > 1:
            raise NotAdmitted(
                "REFERENCE_IDENTITY", "Reference is not unique at this time"
            )
        if not references or references[0].data["value"] is None:
            continue
        value = references[0].data["value"]
        result.extend(Record(a, b, {**r.data, op.columns[0]: value}) for r in active)
    return compact(result)


def named(by, value):
    return {} if by == "all" else {by: value}


def compact(records):
    return [Record(a, b, dict(payload)) for a, b, payload in canonical(records)]


def encode_moments(summary, query, m):
    if summary.observation:
        return summary.observation.projection.encode(m)
    aggregate = AGGREGATES[query.ops[summary.at].aggregate]
    return tuple(m[STATE_COMPONENTS[f].moment] for f in aggregate.fields)


def snapshot_partials(query, summary, records, time_domain):
    op = query.ops[summary.at]
    groups = defaultdict(list)
    for r in records:
        groups[identity(r, op.by)].append(r)
    if op.by == "all":
        groups.setdefault("*", [])
    out = []
    for group, rs in groups.items():
        events = defaultdict(list)
        for r in rs:
            events[r.start].append((1, r.data.get("value")))
            events[r.end].append((-1, r.data.get("value")))
        if op.by == "all":
            for a, b in time_domain:
                events[a]
                events[b]
        points = sorted(events)
        m = {
            "s": F(0),
            "q": F(0),
            "n": F(0),
            "rows": F(0),
            "lo": None,
            "hi": None,
            "p": False,
        }
        counts = {}
        low = []
        high = []
        if summary.observation:
            pr = summary.observation.projection
            needed = (
                {v for row in pr.basis for v, c in zip(pr.names, row) if c}
                | set(pr.supports)
                | set(pr.atoms)
            )
        else:
            needed = set(AGGREGATES[op.aggregate].fields)
        needs_extrema = bool(needed & {"lo", "hi", "min", "max"})
        need_s = "s" in needed
        need_q = "q" in needed
        for a, b in zip(points, points[1:]):
            for sign, value in events[a]:
                m["rows"] += sign
                if value is None:
                    continue
                value = F(value)
                m["n"] += sign
                if need_s:
                    m["s"] += sign * value
                if need_q:
                    m["q"] += sign * value * value
                if needs_extrema:
                    old = counts.get(value, 0)
                    new = old + sign
                    if new < 0:
                        raise NotAdmitted(
                            "RETRACTION", "Value removed before being active"
                        )
                    if new:
                        counts[value] = new
                    else:
                        counts.pop(value, None)
                    if sign > 0 and old == 0:
                        heappush(low, value)
                        heappush(high, -value)
            if m["n"] < 0 or m["rows"] < 0:
                raise NotAdmitted("RETRACTION", "Negative active multiplicity")
            if needs_extrema:
                while low and low[0] not in counts:
                    heappop(low)
                while high and -high[0] not in counts:
                    heappop(high)
                if len(low) > 2 * len(counts) + 32:
                    low = []
                    high = []
                    for v in counts:
                        heappush(low, v)
                        heappush(high, -v)
                m["lo"] = low[0] if low else None
                m["hi"] = -high[0] if high else None
            m["p"] = m["rows"] > 0
            if not m["p"] and op.by != "all":
                continue
            if op.by == "all" and not any(x <= a < b <= y for x, y in time_domain):
                continue
            state = encode_moments(summary, query, m)
            out.append(Record(a, b, {**named(op.by, group), "__state__": state}))
    return compact(out)


def rank_rows(records, kind, id_field, k, descending, with_rank=False):
    result = []
    spans = [(None, None, records)] if kind == "value" else segments(records)
    for a, b, active in spans:
        active = [r for r in active if r.data["value"] is not None]
        ids = [identity(r, id_field) for r in active]
        if len(ids) != len(set(ids)):
            raise NotAdmitted(
                "CANDIDATE_IDENTITY",
                "Candidate scores must be complete and uniquely owned",
            )
        active.sort(
            key=lambda r: (
                (-1 if descending else 1) * r.data["value"],
                str(identity(r, id_field)),
            )
        )
        for position, r in enumerate(active[:k], 1):
            data = dict(r.data)
            if with_rank:
                data["rank"] = F(position)
            result.append(Record(a, b, data))
    return compact(result)


def bin_partials(query, summary, records, events):
    """Aggregate co-located events into each maximal left interval piece.

    Every piece is emitted, including pieces without events, because a piece
    is one cut of a maximal interval and its neighbours in other cells must
    combine with it by adjacency. The output is not coalesced: two adjacent
    pieces with equal state are distinct contributions, not one interval.
    """
    op = query.ops[summary.at]
    name, left_key, right_key, identity, time_field, aliases = join_parts(op)
    alias, source = aliases[0]
    index = defaultdict(list)
    for e in events:
        key = e.data[right_key]
        if key is not None:
            index[key].append((e.data[time_field], e.data[source]))
    out = []
    for piece in compact(records):
        states = [
            summary.lift(query, value, F(1))
            for t, value in index.get(piece.data[left_key], ())
            if piece.start <= t < piece.end
        ]
        out.append(
            Record(piece.start, piece.end, {**piece.data, "__state__": summary.combine(query, states)})
        )
    return out


def bin_merge(query, summary, records):
    """Combine adjacent pieces of one maximal interval; reject overlap."""
    groups = defaultdict(list)
    for r in records:
        payload = tuple(sorted((k, v) for k, v in r.data.items() if k != "__state__"))
        groups[payload].append(r)
    for payload, pieces in groups.items():
        pieces.sort(key=lambda r: (r.start, r.end))
        current = None
        for r in pieces:
            if current is not None and r.start < current.end:
                raise NotAdmitted("BIN_OVERLAP", "Overlapping pieces of one binned interval")
            if current is not None and r.start == current.end:
                current = Record(
                    current.start,
                    r.end,
                    {**current.data, "__state__": summary.combine(query, [current.data["__state__"], r.data["__state__"]])},
                )
                continue
            if current is not None:
                yield current
            current = Record(r.start, r.end, dict(r.data))
        if current is not None:
            yield current


def bin_finish(query, summary, records):
    op = query.ops[summary.at]
    alias = op.assignments[0][0]
    out = []
    for r in records:
        data = {k: v for k, v in r.data.items() if k != "__state__"}
        if summary.observation:
            value = summary.observation.evaluate(r.data["__state__"], data)
            if value is not None:
                out.append(Record(r.start, r.end, value))
            continue
        if op.domain == "observed" and not AGGREGATES[op.aggregate].contract.is_observed(r.data["__state__"]):
            continue
        data[alias] = summary.finish(query, r.data["__state__"])
        out.append(Record(r.start, r.end, data))
    return compact(out)


def apply_pointwise(op, records):
    """Pointwise step over records, keeping every field (derived inputs)."""
    if op.kind == "map":
        return [
            Record(r.start, r.end, {**r.data, "value": op.expression.eval(r.data)})
            for r in records
        ]
    if op.kind == "select":
        return [r for r in records if op.expression.eval(r.data) is True]
    if op.kind == "extend":
        return [
            Record(
                r.start,
                r.end,
                {**r.data, **{n: e.eval(r.data) for n, e in op.assignments}},
            )
            for r in records
        ]
    if op.kind == "project":
        return [Record(r.start, r.end, {k: r.data[k] for k in op.columns}) for r in records]
    raise NotAdmitted("UNSUPPORTED_OPERATOR", op.kind)


def join_records(op, variant, left, right):
    """Cell-local join meaning for interval intersection and event attachment."""
    name, left_key, right_key, identity, time_field, aliases = join_parts(op)
    index = defaultdict(list)
    for r in right:
        key = r.data[right_key]
        if key is not None:
            index[key].append(r)
    out = []
    if variant == "intersect":
        for l in left:
            for r in index.get(l.data[left_key], ()):
                a, b = max(l.start, r.start), min(l.end, r.end)
                if a < b:
                    out.append(
                        Record(a, b, {**l.data, **{alias: r.data[f] for alias, f in aliases}})
                    )
        return compact(out)
    if variant == "attach":
        for l in left:
            t = l.data[time_field]
            if t is None:
                continue
            for r in index.get(l.data[left_key], ()):
                if r.start <= t < r.end:
                    out.append(
                        Record(None, None, {**l.data, **{alias: r.data[f] for alias, f in aliases}})
                    )
        return out
    raise NotAdmitted("JOIN_KIND", variant)


def input_relation(compilation, name, cells, resolve):
    """Records of a declared input inside the given cells, with its kind.

    Raw inputs come from the binding; derived inputs replay their pointwise
    steps and non-aggregating joins over the same cells.
    """
    if resolve is None:
        raise NotAdmitted("JOIN_INPUT", "No co-located input binding for " + name)
    query = compilation.query
    kinds = input_schemas(query)
    declared = {inp.name: inp for inp in query.inputs}
    if name == HISTORY or not declared[name].source:
        return kinds[name].kind, list(resolve(name, cells))
    inp = declared[name]
    kind, records = input_relation(compilation, inp.source, cells, resolve)
    for op in inp.ops:
        if op.kind == "aligned_join":
            right_kind, right = input_relation(compilation, op.columns[0], cells, resolve)
            records = join_records(op, join_variant(kind, right_kind, op.aggregate), records, right)
        else:
            records = apply_pointwise(op, records)
    return kind, records


def lift(query, summary, records, schemas, time_domain=None, events=None):
    op = query.ops[summary.at]
    before = schemas[summary.at]
    if summary.functional:
        return summary.functional.lift_records(records, time_domain or ())
    if op.kind == "aligned_join":
        return bin_partials(query, summary, records, events or ())
    if op.kind == "rank":
        return rank_rows(records, before.kind, before.identity, op.k, op.descending)
    if op.kind == "at":
        return snapshot_partials(query, summary, records, time_domain)
    result = []
    if not records and op.by == "all":
        if summary.observation:
            state = summary.observation.projection.encode(
                {
                    "s": F(0),
                    "q": F(0),
                    "n": F(0),
                    "rows": F(0),
                    "lo": None,
                    "hi": None,
                    "p": False,
                }
            )
        else:
            state = summary.combine(query, [])
        spans = time_domain if op.kind == "at" else [(None, None)]
        return [Record(a, b, {"__state__": state}) for a, b in spans]
    spans = [(None, None, records)]
    for a, b, active in spans:
        groups = {}
        for r in active:
            weight = r.end - r.start if op.kind == "fold" else F(1)
            groups.setdefault(identity(r, op.by), []).append(
                summary.lift(query, r.data.get("value"), weight, start=r.start, end=r.end)
            )
        for key, states in groups.items():
            result.append(
                Record(
                    a,
                    b,
                    {**named(op.by, key), "__state__": summary.combine(query, states)},
                )
            )
    return compact(result)


def merge_partial(query, summary, records, schemas):
    op = query.ops[summary.at]
    if op.kind == "rank":
        before = schemas[summary.at]
        return rank_rows(records, before.kind, before.identity, op.k, op.descending)
    if op.kind == "aligned_join":
        return list(bin_merge(query, summary, records))
    return compact(iter_merged_partials(query, summary, records, schemas))


def iter_merged_partials(query, summary, records, schemas):
    """Emit exact merged spans; adjacent coalescing can wait for the consumer."""
    op = query.ops[summary.at]
    if op.kind == "aligned_join":
        yield from bin_merge(query, summary, records)
        return
    after = schemas[summary.end]
    if after.kind == "timeline":
        grouped = defaultdict(list)
        for r in records:
            grouped[identity(r, op.by)].append(r)
        spans = (part for rows in grouped.values() for part in segments(rows))
    else:
        spans = [(None, None, records)]
    for a, b, active in spans:
        groups = {}
        for r in active:
            groups.setdefault(identity(r, op.by), []).append(r.data["__state__"])
        for key, states in groups.items():
            yield Record(
                a,
                b,
                {**named(op.by, key), "__state__": summary.combine(query, states)},
            )


def finish(query, summary, records, schemas):
    op = query.ops[summary.at]
    before = schemas[summary.at]
    if summary.functional:
        program = summary.functional
        result = []
        for r in records:
            state = r.data["__state__"]
            value = program.value(state)
            if program.by != "all" and (
                not state[2] or (program.outer_domain == "observed" and value is None)
            ):
                continue
            result.append(
                Record(
                    None,
                    None,
                    {**named(program.by, identity(r, program.by)), "value": value},
                )
            )
        return compact(result)
    if op.kind == "rank":
        return rank_rows(
            records, before.kind, before.identity, op.k, op.descending, with_rank=True
        )
    if op.kind == "aligned_join":
        return bin_finish(query, summary, records)
    if summary.observation:
        out = []
        for r in records:
            value = summary.observation.evaluate(
                r.data["__state__"], named(op.by, identity(r, op.by))
            )
            if value is not None:
                out.append(Record(r.start, r.end, value))
        return compact(out)
    if op.aggregate == "support_bounds":
        return compact([
            Record(r.start, r.end, {**named(op.by, identity(r, op.by)),
                                    **summary.finish(query, r.data["__state__"])})
            for r in records
            if op.domain != "observed" or op.by == "all"
            or AGGREGATES[op.aggregate].contract.is_observed(r.data["__state__"])
        ])
    if op.aggregate == "stats":
        result = []
        for r in records:
            s = dict(zip(AGGREGATES["stats"].fields, r.data["__state__"]))
            if op.domain == "observed" and op.by != "all" and s["n"] == 0:
                continue
            result.append(
                Record(
                    r.start,
                    r.end,
                    {
                        **named(op.by, identity(r, op.by)),
                        "value": s["s"] / s["n"] if s["n"] else None,
                        "weight": s["n"],
                        "min_value": s["min"],
                        "max_value": s["max"],
                    },
                )
            )
        return compact(result)
    result = []
    for r in records:
        value = summary.finish(query, r.data["__state__"])
        if (
            op.domain == "observed"
            and op.by != "all"
            and (
                value is None or (op.aggregate in ("count", "count_all") and value == 0)
            )
        ):
            continue
        result.append(
            Record(r.start, r.end, {**named(op.by, identity(r, op.by)), "value": value})
        )
    return compact(result)


@dataclass
class Message:
    owner: str
    cells: frozenset
    query_id: str
    snapshot: str
    interface: Interface
    records: list[Record]
    # Witness identities of deferred gates found in this message's cells,
    # keyed by gate position; unioned along the plan, applied where the
    # gate's axes are complete.
    witnesses: dict = None

    def __post_init__(self):
        if self.witnesses is None:
            self.witnesses = {}


def gate_witnesses(op, records):
    """Identities with a True witness row; ``{"*"}`` for an ungrouped gate."""
    return frozenset(
        identity(r, op.by) for r in records if op.expression.eval(r.data) is True
    )


def apply_gate(op, records, allowed):
    if op.by == "all":
        return compact(records) if "*" in allowed else []
    return compact(r for r in records if identity(r, op.by) in allowed)


def merge_witnesses(messages):
    merged = {}
    for m in messages:
        for position, keys in (m.witnesses or {}).items():
            merged[position] = merged.get(position, frozenset()) | frozenset(keys)
    return merged


def query_id(query):
    used = {op.aggregate for op in query.ops}
    used.update(op.aggregate for inp in query.inputs for op in inp.ops)
    registry = tuple(
        (name, aggregate.fields) for name, aggregate in sorted(AGGREGATES.items())
        # Preserve v2 identities for queries that do not use new contracts.
        if name != "support_bounds" or name in used
    )
    identity = ("observation-semantics-v2", registry, query.ops, query.input_types)
    if query.inputs:
        identity += (query.inputs,)
    return sha256(repr(identity).encode()).hexdigest()


def validate_messages(plan, messages, query, layout):
    expected = {c.node: c for c in plan.children}
    if len(messages) != len(expected) or {m.owner for m in messages} != set(expected):
        raise NotAdmitted(
            "COMPLETION_SET", "Missing or duplicate committed child message"
        )
    seen = set()
    schemas, _ = contextual_infer(query, layout)
    interfaces = {c.interface for c in plan.children}
    if len(interfaces) != 1:
        raise NotAdmitted("INTERFACE", "Incompatible child types")
    interface = next(iter(interfaces))
    at = interface.summary.at if interface.summary else interface.prefix
    outputs = set()
    _, needs = contextual_infer(query, layout)
    consumed = merge_consumed(
        query, interface, schemas, needs, [c.cells for c in plan.children], layout
    )
    for m in messages:
        if m.query_id != query_id(query) or m.snapshot != layout.snapshot:
            raise NotAdmitted("VERSION", "Query/snapshot identity differs")
        if (
            m.interface != expected[m.owner].interface
            or m.cells != expected[m.owner].cells
        ):
            raise NotAdmitted("COVERAGE", "Child output does not match its manifest")
        if interface.summary and query.ops[interface.summary.at].kind != "rank":
            width = len(interface.summary.fields(query))
            if any(
                "__state__" not in r.data or len(r.data["__state__"]) != width
                for r in m.records
            ):
                raise NotAdmitted(
                    "STATE_SCHEMA",
                    "Partial state width differs from its declared encoding",
                )
        if seen & m.cells:
            raise NotAdmitted("OWNERSHIP", "Contribution counted twice")
        seen.update(m.cells)
        projected = projection(m.cells, consumed)
        if outputs & projected:
            raise NotAdmitted(
                "OUTPUT_OWNERSHIP", "A completed output would be counted twice"
            )
        outputs.update(projected)
    if seen != plan.cells:
        raise NotAdmitted("COVERAGE", "Children do not cover the parent")
    return interface


def row_unit(row, layout, relation='history'):
    return layout.unit_of(row.key, row.owner_unit,
                          values={'group': row.group, 'value': row.value, **dict(row.attributes)},
                          relation=relation)


def validate_history(rows, layout, relation='history'):
    histories = defaultdict(list)
    owners = {}
    for r in rows:
        names = [n for n, v in r.attributes]
        if any(
            v is not None and not isinstance(v, (F, int, str, bool))
            for n, v in r.attributes
        ):
            raise NotAdmitted(
                "INPUT_ATTRIBUTE",
                "Extra numeric inputs require exact integers or Fraction values",
            )
        if len(set(names)) != len(names) or any(
            n in ("key", "group", "value", "rank") or n.startswith(("$", "__"))
            for n in names
        ):
            raise NotAdmitted(
                "INPUT_SCHEMA", "Extra inputs must have distinct nonreserved names"
            )
        if not isinstance(r.group, str):
            raise NotAdmitted("GROUP_DOMAIN", "Use a known string group identifier")
        if any(
            not isinstance(t, (F, int)) or isinstance(t, bool) for t in (r.start, r.end)
        ):
            raise NotAdmitted("TIME_DOMAIN", "Use exact rational time endpoints")
        unit = row_unit(r, layout, relation)
        if unit not in layout.keys or r.start >= r.end:
            raise NotAdmitted("INPUT", "Unknown key or nonpositive interval")
        if layout.co_partition is not None:
            field = dict(layout.co_partition.fields)[relation]
            value = {'key': r.key, 'group': r.group, 'value': r.value, **dict(r.attributes)}[field]
            if owners.setdefault(r.key, value) != value:
                raise NotAdmitted('CO_PARTITION', 'Partition field changes within an identity')
        if r.value is not None and (
            not isinstance(r.value, (int, F)) or isinstance(r.value, bool)
        ):
            raise NotAdmitted("NUMERIC_DOMAIN", "Use integers/Fraction, or None")
        histories[r.key].append(r)
    for key, history in histories.items():
        history = sorted(history, key=lambda r: r.start)
        if any(a.end > b.start for a, b in zip(history, history[1:])):
            raise NotAdmitted("INPUT_OVERLAP", key)


def validate_events(rows, layout, relation='history'):
    """Point events: start is the event time, end equals it, no overlap rule."""
    for r in rows:
        names = [n for n, v in r.attributes]
        if len(set(names)) != len(names) or any(
            n in ("key", "group", "value", "rank") or n.startswith(("$", "__"))
            for n in names
        ):
            raise NotAdmitted(
                "INPUT_SCHEMA", "Extra inputs must have distinct nonreserved names"
            )
        if not isinstance(r.group, str):
            raise NotAdmitted("GROUP_DOMAIN", "Use a known string group identifier")
        if (
            not isinstance(r.start, (F, int))
            or isinstance(r.start, bool)
            or r.end != r.start
        ):
            raise NotAdmitted("TIME_DOMAIN", "An event row carries one exact time")
        if row_unit(r, layout, relation) not in layout.keys:
            raise NotAdmitted("INPUT", "Unknown key")
        if r.value is not None and (
            not isinstance(r.value, (int, F)) or isinstance(r.value, bool)
        ):
            raise NotAdmitted("NUMERIC_DOMAIN", "Use integers/Fraction, or None")


def owned_events(rows, cells, layout, time_field, relation='history'):
    """Events owned by the cell whose time cut contains their time."""
    result = []
    periods = defaultdict(list)
    for unit, t in cells:
        periods[unit].append(t)
    for row in rows:
        for t in periods[row_unit(row, layout, relation)]:
            a, b = layout.cuts[t : t + 2]
            if a <= row.start < b:
                result.append(
                    Record(
                        None,
                        None,
                        {
                            "key": row.key,
                            "group": row.group,
                            "value": row.value,
                            time_field: row.start,
                            **dict(row.attributes),
                        },
                    )
                )
    return result


def row_binding(compilation, rows, inputs=None):
    """Bind row lists to the query's raw inputs for in-process execution."""
    layout = compilation.layout
    inputs = inputs or {}
    declared = {inp.name: inp for inp in compilation.query.inputs}
    for name, inp in declared.items():
        if inp.source:
            continue
        if name not in inputs:
            raise NotAdmitted("JOIN_INPUT", "Missing rows for input " + name)
        (validate_events if inp.kind == "value" else validate_history)(inputs[name], layout, name)

    def resolve(name, cells):
        if name == HISTORY:
            return owned_records(rows, cells, layout)
        inp = declared[name]
        if inp.kind == "value":
            return owned_events(inputs[name], cells, layout, inp.time, name)
        return owned_records(inputs[name], cells, layout, name)

    return resolve


def owned_records(rows, cells, layout, relation='history'):
    result = []
    periods = defaultdict(list)
    for unit, t in cells:
        periods[unit].append(t)
    for row in rows:
        for t in sorted(periods[row_unit(row, layout, relation)]):
            a, b = layout.cuts[t : t + 2]
            x, y = max(a, row.start), min(b, row.end)
            if x < y:
                result.append(
                    Record(
                        x,
                        y,
                        {
                            "key": row.key,
                            "group": row.group,
                            "value": row.value,
                            **dict(row.attributes),
                        },
                    )
                )
    return compact(result)


def validate_ready(records, schema, required=None):
    for r in records:
        if not set(required or ()) <= set(r.data) or not set(r.data) <= set(
            schema.fields
        ):
            raise NotAdmitted(
                "OUTPUT_SCHEMA", "A retained output field is missing or unexpected"
            )
        for name, value in r.data.items():
            if value is None:
                continue
            kind = schema.types[name]
            valid = (
                isinstance(value, str)
                if kind == "string"
                else isinstance(value, bool)
                if kind == "bool"
                else isinstance(value, (int, F)) and not isinstance(value, bool)
            )
            if not valid:
                raise NotAdmitted(
                    "OUTPUT_TYPE",
                    f"{name}: expected {kind}, got {type(value).__name__}",
                )
        if schema.kind == "timeline" and (
            r.start is None or r.end is None or r.start >= r.end
        ):
            raise NotAdmitted("OUTPUT_TIME", "Invalid interval result")
        if schema.kind == "value" and (r.start is not None or r.end is not None):
            raise NotAdmitted(
                "OUTPUT_TIME", "Value result has an unexpected time domain"
            )


def execute_node(
    compilation, node, *, rows=(), messages=(), initial=None, inputs=None, initial_witnesses=None,
    transition_boundary=False
):
    query, layout = compilation.query, compilation.layout
    schemas, needs = contextual_infer(query, layout)
    witnesses = dict(initial_witnesses or {})
    if initial is not None:
        interface, records = initial
    elif node.children:
        interface = validate_messages(node, list(messages), query, layout)
        witnesses = merge_witnesses(messages)
        records = [r for m in messages for r in m.records]
        first_consumer = next((a for a in node.actions if a.rule != "MERGE"), None)
        fused_finalize = (
            interface.summary is not None
            and query.ops[interface.summary.at].kind != "rank"
            and first_consumer is not None
            and first_consumer.rule == "FINALIZE"
            and first_consumer.summary == interface.summary
            and not missing_axes(node.cells, summary_axes(interface.summary, needs), layout)
        )
        records = (
            (iter_merged_partials if fused_finalize else merge_partial)(
                query, interface.summary, records, schemas
            )
            if interface.summary
            else compact(records)
        )
    else:
        validate_history(rows, layout)
        interface = Interface(0)
        records = owned_records(rows, node.cells, layout)
        from .transitions import local_transition, raw_left_limits
        if local_transition(node):
            from .transition_readers import changed_left_records
            records = compact(changed_left_records(compilation, node, records,
                                                   raw_left_limits(rows, node.cells, layout)))
            transition_boundary = True
    if interface.summary is None:
        needed = compilation.analysis.live[interface.prefix]
        records = [
            Record(r.start, r.end, {k: r.data[k] for k in needed}) for r in records
        ]
        validate_ready(records, schemas[interface.prefix], needed)
    for action in node.actions:
        if action.rule in ("READ", "MERGE"):
            continue
        if action.rule == "DEFER":
            op = query.ops[action.at]
            if interface.summary or interface.prefix != action.at or op.kind != "gate":
                raise NotAdmitted("PARTIAL_CONSUMER", "Deferred gate input must be ready")
            witnesses[action.at] = witnesses.get(action.at, frozenset()) | gate_witnesses(op, records)
            interface = Interface(action.at + 1, deferred=interface.deferred + (action.at,))
            continue
        if action.rule == "WITNESS":
            from .side_witness import published

            op = query.ops[action.at]
            if interface.summary or interface.prefix != action.at or op.kind != "gate":
                raise NotAdmitted("PARTIAL_CONSUMER", "Witness membership input must be ready")
            records = apply_gate(op, records, published(compilation, action.at))
            interface = Interface(action.at + 1, deferred=interface.deferred)
            continue
        if action.rule == "APPLY":
            op = query.ops[action.at]
            if action.at not in interface.deferred or op.kind != "gate":
                raise NotAdmitted("PARTIAL_CONSUMER", "No deferred gate to apply")
            if missing_axes(node.cells, needs[action.at], layout):
                raise NotAdmitted("INCOMPLETE_SCOPE", "Gate period/contribution scope is incomplete")
            allowed = witnesses.pop(action.at, frozenset())
            if interface.summary is not None:
                records = [r for r in records if op.by == "all" and "*" in allowed or (op.by != "all" and identity(r, op.by) in allowed)]
            else:
                records = apply_gate(op, records, allowed)
            interface = replace(interface, deferred=tuple(d for d in interface.deferred if d != action.at))
            continue
        if action.rule == "POINTWISE":
            if interface.summary or interface.prefix != action.at:
                raise NotAdmitted("PARTIAL_CONSUMER", "Pointwise input is incomplete")
            op = query.ops[action.at]
            needed = compilation.analysis.live[action.at + 1]
            if op.kind == "map" and "value" in needed:
                records = [
                    Record(
                        r.start, r.end, {**r.data, "value": op.expression.eval(r.data)}
                    )
                    for r in records
                ]
            elif op.kind == "select":
                records = [r for r in records if op.expression.eval(r.data) is True]
            elif op.kind == "extend":
                records = [
                    Record(
                        r.start,
                        r.end,
                        {
                            **r.data,
                            **{
                                n: e.eval(r.data)
                                for n, e in op.assignments
                                if n in needed
                            },
                        },
                    )
                    for r in records
                ]
            elif op.kind == "project":
                records = [
                    Record(r.start, r.end, {k: r.data[k] for k in needed})
                    for r in records
                ]
            interface = Interface(action.at + 1, deferred=interface.deferred)
        elif action.rule == "TRANSITION":
            from .transitions import require_boundary, events
            if interface.summary or interface.prefix != action.at:
                raise NotAdmitted("PARTIAL_CONSUMER", "Transition needs a ready timeline")
            require_boundary(compilation, node, action.at, transition_boundary)
            records = events(compact(records), query.ops[action.at], layout, node.cells, schemas[action.at].identity)
            interface = Interface(action.at + 1, deferred=interface.deferred)
        elif action.rule == "COMPLETE":
            if interface != Interface(action.at) or query.ops[action.at].kind not in (
                "lookup",
                "gate",
                "aligned_join",
            ):
                raise NotAdmitted(
                    "PARTIAL_CONSUMER", "Completion consumer input must be ready"
                )
            if missing_axes(node.cells, needs[action.at], layout):
                raise NotAdmitted(
                    "INCOMPLETE_SCOPE",
                    "Reference key scope is incomplete"
                    if query.ops[action.at].kind == "lookup"
                    else "Gate period/contribution scope is incomplete",
                )
            op = query.ops[action.at]
            if op.kind == "aligned_join":
                if op.aggregate or not raw_inputs_of(query, op.columns[0]) <= set(layout.inputs):
                    raise NotAdmitted("JOIN_SCOPE", "Join operands are not co-located here")
                right_kind, right = input_relation(compilation, op.columns[0], node.cells, inputs)
                records = join_records(
                    op,
                    join_variant(schemas[action.at].kind, right_kind, op.aggregate),
                    records,
                    right,
                )
            elif op.kind == "lookup":
                records = lookup_reference(records, op)
            else:
                allowed = {
                    identity(r, op.by)
                    for r in records
                    if op.expression.eval(r.data) is True
                }
                records = compact(r for r in records if identity(r, op.by) in allowed)
            interface = Interface(action.at + 1, deferred=interface.deferred)
        elif action.rule == "LIFT":
            # A deferred gate carries witnesses alongside a ready relation.
            # The planner has checked that this aggregate can precede APPLY.
            if interface != Interface(action.at, deferred=interface.deferred):
                raise NotAdmitted("PARTIAL_CONSUMER", "Aggregate input is incomplete")
            if action.summary not in compilation.analysis.summaries[action.at]:
                raise NotAdmitted(
                    "UNCERTIFIED_STATE", "Summary is not derived from the query"
                )
            times = sorted({t for key, t in node.cells}) or list(
                range(len(layout.cuts) - 1)
            )
            events = None
            binned = None
            if query.ops[action.at].kind == "aligned_join":
                op = query.ops[action.at]
                if not raw_inputs_of(query, op.columns[0]) <= set(layout.inputs):
                    raise NotAdmitted("JOIN_SCOPE", "Join operands are not co-located here")
                # A columnar binding may bin the events itself (same states,
                # Polars kernel); otherwise the events are resolved as records.
                columnar = getattr(inputs, "bin", None)
                if columnar is not None:
                    binned = columnar(compilation, action.summary, records, node.cells)
                if binned is None:
                    right_kind, events = input_relation(compilation, op.columns[0], node.cells, inputs)
                    if join_variant(schemas[action.at].kind, right_kind, op.aggregate) != "bin":
                        raise NotAdmitted("JOIN_KIND", "Only event binning lifts a partial state")
            records = binned if binned is not None else lift(
                query,
                action.summary,
                records,
                schemas,
                [(layout.cuts[t], layout.cuts[t + 1]) for t in times],
                events=events,
            )
            interface = Interface(action.summary.end, action.summary, deferred=interface.deferred)
        elif action.rule == "FINALIZE":
            if interface.summary != action.summary:
                raise NotAdmitted("INTERFACE", "Wrong finalizer")
            if missing_axes(node.cells, summary_axes(action.summary, needs), layout):
                raise NotAdmitted(
                    "INCOMPLETE_SCOPE", "Required ownership is incomplete"
                )
            records = finish(query, action.summary, records, schemas)
            interface = Interface(action.summary.end, deferred=interface.deferred)
        else:
            raise NotAdmitted("RULE", action.rule)
        if interface.summary is None:
            needed = compilation.analysis.live[interface.prefix]
            records = [
                Record(r.start, r.end, {k: r.data[k] for k in needed}) for r in records
            ]
    if interface != node.interface:
        raise NotAdmitted("INTERFACE", "Output type differs from the plan")
    if interface.summary is None:
        needed = compilation.analysis.live[interface.prefix]
        records = [
            Record(r.start, r.end, {k: r.data[k] for k in needed}) for r in records
        ]
    records = compact(records)
    if interface.summary is None:
        validate_ready(
            records,
            schemas[interface.prefix],
            compilation.analysis.live[interface.prefix],
        )
    return Message(
        node.node, node.cells, query_id(query), layout.snapshot, interface, records, witnesses
    )


def execute(compilation, plan, rows, intercept=None, inputs=None):
    from .side_witness import complete_witnesses

    compilation = complete_witnesses(
        compilation, plan, lambda at, side, p: execute(side, p, rows, inputs=inputs)[0]
    )
    metrics = []
    resolve = row_binding(compilation, rows, inputs) if compilation.query.inputs else None

    def visit(node):
        children = [visit(c) for c in node.children]
        if intercept and children:
            children = intercept(node, children)
        message = execute_node(
            compilation, node, rows=rows, messages=children, inputs=resolve
        )
        metrics.append(
            {
                "node": node.node,
                "rows": len(message.records),
                "prefix": message.interface.prefix,
                "representation": message.interface.summary.representation
                if message.interface.summary
                else "ready",
            }
        )
        return message

    result = visit(plan)
    if (
        result.interface != Interface(len(compilation.query.ops))
        or result.cells != compilation.layout.universe
    ):
        raise NotAdmitted("FINAL_OUTPUT", "Plan did not complete the requested output")
    return result.records, metrics
