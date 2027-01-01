"""Monolithic semantic evaluator: no ownership, summaries, or compiler rules."""

from collections import defaultdict
from .algebra import F, Record, NotAdmitted, HISTORY, canonical, join_parts, AGGREGATES


def scalar_aggregate(name, pairs):
    if name == "count_all":
        return sum((w for v, w in pairs), F(0))
    known = [(F(v), w) for v, w in pairs if v is not None]
    weight = sum((w for v, w in known), F(0))
    if name == "count":
        return weight
    if not known:
        return None
    if name == "min":
        return min(v for v, w in known)
    if name == "max":
        return max(v for v, w in known)
    total = sum((v * w for v, w in known), F(0))
    if name == "sum":
        return total
    mean = total / weight
    if name in ("mean", "stats"):
        return mean
    if name == "variance":
        return sum(((v - mean) ** 2 * w for v, w in known), F(0)) / weight
    raise ValueError(name)


def window_records(rows, start, end, kind="timeline", time_field=None):
    if kind == "value":
        return [
            Record(
                None,
                None,
                {
                    "key": r.key,
                    "group": r.group,
                    "value": r.value,
                    time_field: r.start,
                    **dict(r.attributes),
                },
            )
            for r in rows
            if start <= r.start < end
        ]
    return [
        Record(
            max(start, r.start),
            min(end, r.end),
            {"key": r.key, "group": r.group, "value": r.value, **dict(r.attributes)},
        )
        for r in rows
        if r.start < end and r.end > start
    ]


def join_relations(op, kind, left, right):
    """Whole-window join meaning: no ownership, no partial state."""
    name, left_key, right_key, identity, time_field, aliases = join_parts(op)
    index = defaultdict(list)
    for r in right:
        if r.data[right_key] is not None:
            index[r.data[right_key]].append(r)
    out = []
    if kind == "timeline" and right and right[0].start is not None:
        for l in left:
            for r in index.get(l.data[left_key], ()):
                a, b = max(l.start, r.start), min(l.end, r.end)
                if a < b:
                    out.append(Record(a, b, {**l.data, **{alias: r.data[f] for alias, f in aliases}}))
        return out
    if kind == "timeline":
        alias, source = aliases[0]
        # One maximal interval per identity/payload is the aggregation unit.
        maximal = [Record(a, b, dict(payload)) for a, b, payload in canonical(left)]
        for l in maximal:
            pairs = [
                (r.data[source], F(1))
                for r in index.get(l.data[left_key], ())
                if l.start <= r.data[time_field] < l.end
            ]
            mass = scalar_aggregate("count_all" if op.aggregate == "count_all" else "count", pairs)
            if op.domain == "observed" and mass == 0:
                continue
            out.append(Record(l.start, l.end, {**l.data, alias: scalar_aggregate(op.aggregate, pairs)}))
        return out
    for l in left:
        t = l.data[time_field]
        if t is None:
            continue
        for r in index.get(l.data[left_key], ()):
            if r.start <= t < r.end:
                out.append(Record(None, None, {**l.data, **{alias: r.data[f] for alias, f in aliases}}))
    return out


def evaluate(query, rows, start, end, inputs=None):
    """Evaluate over the whole window. ``inputs`` maps raw input names to rows;
    events are rows whose start is the event time."""
    inputs = inputs or {}
    declared = {inp.name: inp for inp in query.inputs}

    def relation(name):
        if name == HISTORY:
            return "timeline", window_records(rows, start, end)
        inp = declared[name]
        if not inp.source:
            return inp.kind, window_records(inputs[name], start, end, inp.kind, inp.time)
        kind, records = relation(inp.source)
        return kind, pipeline(inp.ops, kind, records)[1]

    def pipeline(ops, kind, records):
        id_field = "key"
        for op in ops:
            if op.kind == "aligned_join":
                right_kind, right = relation(op.columns[0])
                records = join_relations(op, kind, records, right)
                id_field = op.columns[3]
                continue
            kind, id_field, records = step(op, kind, id_field, records)
        return kind, records

    def step(op, kind, id_field, records):
        if op.kind == "map":
            return kind, id_field, [
                Record(r.start, r.end, {**r.data, "value": op.expression.eval(r.data)})
                for r in records
            ]
        if op.kind == "select":
            return kind, id_field, [r for r in records if op.expression.eval(r.data) is True]
        if op.kind == "extend":
            return kind, id_field, [
                Record(
                    r.start,
                    r.end,
                    {**r.data, **{n: e.eval(r.data) for n, e in op.assignments}},
                )
                for r in records
            ]
        if op.kind == "project":
            return kind, id_field, [
                Record(r.start, r.end, {k: r.data[k] for k in op.columns})
                for r in records
            ]
        raise NotAdmitted("UNSUPPORTED_OPERATOR", op.kind)

    records = window_records(rows, start, end)
    kind, id_field = "timeline", "key"
    for op in query.ops:
        if op.kind == "transition":
            # Independent endpoint join, without sorting or the runtime lag kernel.
            key_of = lambda r: r.data[id_field] if id_field != 'all' else '*'
            active_ends = {}
            for r in sorted(records, key=lambda r: (key_of(r), r.start, r.end)):
                key = key_of(r)
                if key in active_ends and r.start < active_ends[key]:
                    raise NotAdmitted('TRANSITION_OVERLAP', 'Transition projection must be single-valued')
                active_ends[key] = r.end
            by_end = {(key_of(r), r.end): r for r in records}
            changed = []
            for row in records:
                previous = by_end.get((key_of(row), row.start))
                if (start < row.start < end and previous is not None
                        and tuple(previous.data[f] for f in op.fields) != tuple(row.data[f] for f in op.fields)):
                    changed.append(Record(None, None, {'key': key_of(row), op.time: row.start,
                        **{f: row.data[f] for f in op.fields},
                        **{op.prefix + f: previous.data[f] for f in op.fields}}))
            records, kind, id_field = changed, "value", "key"
            continue
        if op.kind == "aligned_join":
            right_kind, right = relation(op.columns[0])
            records = join_relations(op, kind, records, right)
            id_field = op.columns[3]
            continue
        if op.kind == "map":
            records = [
                Record(r.start, r.end, {**r.data, "value": op.expression.eval(r.data)})
                for r in records
            ]
            continue
        if op.kind == "select":
            records = [r for r in records if op.expression.eval(r.data) is True]
            continue
        if op.kind == "extend":
            records = [
                Record(
                    r.start,
                    r.end,
                    {**r.data, **{n: e.eval(r.data) for n, e in op.assignments}},
                )
                for r in records
            ]
            continue
        if op.kind == "project":
            records = [
                Record(r.start, r.end, {k: r.data[k] for k in op.columns})
                for r in records
            ]
            continue
        if op.kind == "gate":
            # Evaluate witnesses over the whole input relation at this stage.
            witnesses = {
                r.data[op.by] if op.by != "all" else "*"
                for r in records
                if op.expression.eval(r.data) is True
            }
            records = [
                r
                for r in records
                if (r.data[op.by] if op.by != "all" else "*") in witnesses
            ]
            continue
        temporal = kind == "timeline" and op.kind in ("at", "rank", "lookup")
        if temporal:
            points = sorted(
                {start, end} | {x for r in records for x in (r.start, r.end)}
            )
            sections = [
                (a, b, [r for r in records if r.start <= a < r.end])
                for a, b in zip(points, points[1:])
            ]
        else:
            sections = [(None, None, records)]
        out = []
        for a, b, active in sections:
            if op.kind == "lookup":
                reference = [r for r in active if op.expression.eval(r.data) is True]
                if len(reference) > 1:
                    raise NotAdmitted("REFERENCE_IDENTITY", "Reference must be unique")
                if reference and reference[0].data["value"] is not None:
                    out.extend(
                        Record(
                            a, b, {**r.data, op.columns[0]: reference[0].data["value"]}
                        )
                        for r in active
                    )
            elif op.kind == "rank":
                valid = [r for r in active if r.data["value"] is not None]

                def key(r):
                    score = -r.data["value"] if op.descending else r.data["value"]
                    return score, str(r.data[id_field]) if id_field != "all" else "*"

                for rank, r in enumerate(sorted(valid, key=key)[: op.k], 1):
                    out.append(Record(a, b, {**r.data, "rank": F(rank)}))
            else:
                groups = defaultdict(list)
                support = defaultdict(list)
                if op.by == "all":
                    groups["*"] = []
                for r in active:
                    g = r.data[op.by] if op.by != "all" else "*"
                    w = r.end - r.start if op.kind == "fold" else F(1)
                    groups[g].append((r.data.get("value"), w))
                    if op.aggregate == "support_bounds":
                        support[g].append((r.start, r.end))
                for g, pairs in groups.items():
                    if op.aggregate == "support_bounds":
                        spans = support[g]
                        if op.domain == "observed" and op.by != "all" and not spans:
                            continue
                        out.append(Record(a, b, {
                            **({op.by: g} if op.by != "all" else {}),
                            "first_time": min(x for x, _ in spans) if spans else None,
                            "last_time": max(y for _, y in spans) if spans else None,
                        }))
                        continue
                    if (
                        op.domain == "observed"
                        and op.by != "all"
                        and scalar_aggregate(
                            "count_all" if op.aggregate == "count_all" else "count",
                            pairs,
                        )
                        == 0
                    ):
                        continue
                    payload = {op.by: g} if op.by != "all" else {}
                    if op.aggregate == "stats":
                        out.append(
                            Record(
                                a,
                                b,
                                {
                                    **payload,
                                    "value": scalar_aggregate("mean", pairs),
                                    "weight": scalar_aggregate("count", pairs),
                                    "min_value": scalar_aggregate("min", pairs),
                                    "max_value": scalar_aggregate("max", pairs),
                                },
                            )
                        )
                    else:
                        out.append(
                            Record(
                                a,
                                b,
                                {
                                    **payload,
                                    "value": scalar_aggregate(op.aggregate, pairs),
                                },
                            )
                        )
        records = out
        if op.kind not in ("rank", "lookup"):
            kind = "timeline" if op.kind == "at" else "value"
            id_field = op.by
    return records
