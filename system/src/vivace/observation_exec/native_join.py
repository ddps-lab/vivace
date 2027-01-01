"""Polars kernels for co-located joins over bound native tables.

Relations are flat tables with the codec's ``records`` field descriptions.
Kernels join on equal key text, clip or contain by exact scaled integer time,
and return tables in the same form so the leaf can continue its lowering.
Event bins emit registered or observation-derived aggregate states for each
maximal left interval piece. Native adjacency merge and completion use the
same coordinate laws as the exact reference in kernels.py.
Anything outside the exact integer range raises Unavailable, and the leaf
falls back to the rational kernels with the same inputs.
"""

from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl

from .algebra import (
    AGGREGATES,
    STATE_COMPONENTS,
    HISTORY,
    NotAdmitted,
    Record,
    expr,
    field,
    lit,
    infer,
    infer_ops,
    input_schemas,
    input_times,
    join_parts,
    join_variant,
)
from .codec import decode_records
from .coalesce import coalesce
from .fast import Column, Unavailable, bindings, evaluate, numeric
from .native import to_utc, largest

EVENT_FORMAT = "native_events"
TIME_SCALE = 1_000_000


def flat(table, env, fields, temporal):
    """Materialize bound fields into physical columns with descriptors."""
    names = (["$from", "$to"] if temporal else []) + sorted(fields)
    columns, descriptors = [], {}
    for i, name in enumerate(names):
        if name not in env:
            raise NotAdmitted("SOURCE_SCHEMA", "Required field is absent: " + name)
        value = env[name]
        physical = f"_j{i}"
        if value.kind == "number":
            expression = value.expression.cast(
                pl.Int64 if value.bound < 2**63 else pl.Int128
            )
            descriptors[name] = {"kind": "scaled", "column": physical, "scale": str(value.scale)}
        elif value.kind in ("string", "bool"):
            expression = value.expression
            descriptors[name] = {"kind": value.kind, "column": physical}
        else:
            raise Unavailable("Join field kind")
        columns.append(expression.alias(physical))
    frame = table.select(columns)
    return frame, {
        "fields": descriptors,
        "rows": frame.height,
        "temporal": temporal,
        "state_width": 0,
        "has_state": False,
    }


def _scaled(description, name):
    d = description["fields"][name]
    if d["kind"] != "scaled":
        raise Unavailable("Exact integer time required")
    return pl.col(d["column"]).cast(pl.Int128), int(d["scale"])


def _aligned_times(pairs):
    """Bring scaled time columns to one scale; pairs = [(expr, scale), ...]."""
    scale = lcm(*(s for e, s in pairs))
    if scale >= 2**126:
        raise Unavailable("Time scale exceeds Int128")
    return [e * (scale // s) for e, s in pairs], scale


def _key(table, description, name):
    d = description["fields"][name]
    if d["kind"] == "literal":
        return pl.lit(d["value"])
    if d["kind"] == "null":
        return pl.lit(None, dtype=pl.String)
    if d["kind"] == "json_struct":
        return pl.col(d["column"]).struct.json_encode()
    if d["kind"] in ("string", "bool", "scaled"):
        return pl.col(d["column"])
    raise Unavailable("Join key kind")


def _key_pair(left, ld, lk, right, rd, rk):
    a, b = ld["fields"][lk], rd["fields"][rk]
    if a["kind"] == "scaled" or b["kind"] == "scaled":
        if a.get("scale") != b.get("scale") or a["kind"] != b["kind"]:
            raise Unavailable("Numeric join keys need one scale")
    return _key(left, ld, lk), _key(right, rd, rk)


def _imports(rd, aliases, taken):
    """Right-side columns to import under fresh physical names."""
    selected, fields = [], {}
    for i, (alias, source) in enumerate(aliases):
        d = rd["fields"][source]
        physical = f"_imp{i}"
        if d["kind"] in ("literal", "null"):
            fields[alias] = dict(d)
            continue
        selected.append(pl.col(d["column"]).alias(physical))
        fields[alias] = {**d, "column": physical}
    return selected, fields


def intersect(left, ld, right, rd, op, identity_field, *, coalesce_output=True):
    """Interval intersection of two timelines on equal keys, then coalesce.

    `coalesce_output=False` returns the intersection's pieces as they are, a
    split form of the same relation, for a consumer that gives the same
    result for any split (coalesce.split_invariant_chain)."""
    name, lk, rk, identity, time_field, aliases = join_parts(op)
    lkey, rkey = _key_pair(left, ld, lk, right, rd, rk)
    lf, lfs = _scaled(ld, "$from")
    lt, lts = _scaled(ld, "$to")
    rf, rfs = _scaled(rd, "$from")
    rt, rts = _scaled(rd, "$to")
    (lf, lt, rf, rt), scale = _aligned_times([(lf, lfs), (lt, lts), (rf, rfs), (rt, rts)])
    imported, fields = _imports(rd, aliases, set(ld["fields"]))
    L = left.lazy().with_columns(lkey.alias("_lkey"))
    R = right.lazy().select(rkey.alias("_rkey"), rf.alias("_rf"), rt.alias("_rt"), *imported)
    joined = (
        L.join(R, left_on="_lkey", right_on="_rkey", how="inner")
        .with_columns(
            pl.max_horizontal(lf, pl.col("_rf")).alias("_nf"),
            pl.min_horizontal(lt, pl.col("_rt")).alias("_nt"),
        )
        .filter(pl.col("_nf") < pl.col("_nt"))
        .drop("_lkey", "_rf", "_rt")
    )
    fields = {**ld["fields"], **fields}
    fields["$from"] = {"kind": "scaled", "column": "_nf", "scale": str(scale)}
    fields["$to"] = {"kind": "scaled", "column": "_nt", "scale": str(scale)}
    keep = {d["column"] for d in fields.values() if "column" in d}
    joined = joined.select([c for c in joined.collect_schema().names() if c in keep]).collect(engine="streaming")
    description = {**ld, "fields": fields, "rows": joined.height}
    if not coalesce_output:
        return joined, description
    return _coalesced(joined, description, identity)


def _coalesced(table, description, identity):
    """Canonical timeline: adjacent equal identity/payload pieces merge."""
    if not table.height:
        return table, description
    fields = description["fields"]
    keys = [fields[identity]["column"]] if identity != "all" and "column" in fields[identity] else []
    payload = [
        d["column"]
        for name, d in fields.items()
        if name not in ("$from", "$to", identity) and "column" in d
    ]
    if not keys:
        table = table.with_columns(pl.lit("*").alias("_world"))
        keys = ["_world"]
    result = coalesce(
        table, keys, payload, from_column=fields["$from"]["column"], to_column=fields["$to"]["column"]
    )
    if "_world" in result.columns:
        result = result.drop("_world")
    return result, {**description, "rows": result.height}


def attach(left, ld, right, rd, op):
    """Each event gains the payload of the same-key interval containing it."""
    name, lk, rk, identity, time_field, aliases = join_parts(op)
    lkey, rkey = _key_pair(left, ld, lk, right, rd, rk)
    t, ts = _scaled(ld, time_field)
    rf, rfs = _scaled(rd, "$from")
    rt, rts = _scaled(rd, "$to")
    (t, rf, rt), scale = _aligned_times([(t, ts), (rf, rfs), (rt, rts)])
    imported, fields = _imports(rd, aliases, set(ld["fields"]))
    # One streaming query: the key join's candidate pairs are filtered to the
    # containing interval as they are produced, never materialized.
    L = left.lazy().with_columns(lkey.alias("_lkey"))
    R = right.lazy().select(rkey.alias("_rkey"), rf.alias("_rf"), rt.alias("_rt"), *imported)
    joined = (
        L.join(R, left_on="_lkey", right_on="_rkey", how="inner")
        .filter((pl.col("_rf") <= t) & (t < pl.col("_rt")))
        .drop("_lkey", "_rf", "_rt")
    )
    fields = {**ld["fields"], **fields}
    keep = {d["column"] for d in fields.values() if "column" in d}
    joined = joined.select([c for c in joined.collect_schema().names() if c in keep]).collect(engine="streaming")
    return joined, {**ld, "fields": fields, "rows": joined.height}


STATE_SCALE = {name: component.scale_power for name, component in STATE_COMPONENTS.items()}


def project_bin_state(table, description, fields, summary):
    """Encode a binned moment table in its declared observation coordinates.

    Left payload/time columns remain the maximal-interval identity. Encoding
    changes the aggregate coordinates; it does not coalesce equal pieces.
    """
    pr = summary.observation.projection
    env = {}
    for i, name in enumerate(fields):
        d = description["fields"][f"$s{i}"]
        column = table[d["column"]]
        bound = max(abs(int(column.min() or 0)), abs(int(column.max() or 0)))
        moment = STATE_COMPONENTS[name].moment
        env[moment] = (Column(pl.col(d["column"]), "bool", 1, 1) if d["kind"] == "bool"
                       else numeric(pl.col(d["column"]), int(d["scale"]), bound))
    coordinates = []
    for row in pr.basis:
        value = lit(0)
        for name, coefficient in zip(pr.names, row):
            if coefficient:
                value = expr("add", value, expr("mul", lit(coefficient), field(name)))
        col = evaluate(value, env)
        if pr.cap is not None:
            scale = lcm(col.scale, pr.cap.denominator)
            factor = scale // col.scale
            cap = pr.cap.numerator * (scale // pr.cap.denominator)
            if max(scale, abs(cap), col.bound * factor, factor) >= 2**126:
                raise Unavailable("Capped coordinate exceeds Int128")
            x = col.expression * pl.lit(factor, dtype=pl.Int128)
            col = numeric(pl.when(x > cap).then(pl.lit(cap, dtype=pl.Int128)).otherwise(x), scale,
                          max(col.bound * factor, abs(cap)))
        coordinates.append(col)
    for atom in pr.atoms:
        col = env[atom]
        cuts = dict(pr.atom_cuts).get(atom, ())
        if cuts:
            representatives = [cuts[0]-1, *cuts, cuts[-1]+1,
                               *((a+b)/2 for a,b in zip(cuts,cuts[1:]))]
            scale = lcm(col.scale, *(v.denominator for v in representatives))
            factor = scale // col.scale
            bound = max(col.bound * factor, *(abs(int(v*scale)) for v in representatives))
            if max(scale, factor, bound) >= 2**126:
                raise Unavailable("Ordered coordinate exceeds Int128")
            x = col.expression.cast(pl.Int128) * pl.lit(factor,dtype=pl.Int128)
            encoded = pl.lit(int((cuts[-1]+1)*scale),dtype=pl.Int128)
            for j in reversed(range(len(cuts))):
                cut = int(cuts[j]*scale)
                lower = int((cuts[j]-1 if j == 0 else (cuts[j-1]+cuts[j])/2)*scale)
                encoded = pl.when(x < cut).then(pl.lit(lower,dtype=pl.Int128)).when(x == cut).then(pl.lit(cut,dtype=pl.Int128)).otherwise(encoded)
            col = numeric(pl.when(x.is_not_null()).then(encoded).otherwise(None), scale, bound)
        coordinates.append(col)
    coordinates.extend(Column(env[name].expression > 0, "bool", 1, 1) for name in pr.supports)
    if pr.presence:
        coordinates.append(env["p"])
    keep = {name: d for name,d in description["fields"].items() if not name.startswith("$s")}
    columns = []
    for i,col in enumerate(coordinates):
        physical = f"_obs{i}"
        columns.append(col.expression.alias(physical))
        keep[f"$s{i}"] = ({"kind":"bool","column":physical} if col.kind == "bool" else
                           {"kind":"scaled","column":physical,"scale":str(col.scale)})
    result = table.with_columns(columns)
    physical = list(dict.fromkeys(d['column'] for d in keep.values() if 'column' in d))
    return result.select(physical), {**description, "fields":keep, "state_width":len(coordinates)}


def bin_table(left, ld, events, ed, op, summary, query):
    """Partial aggregate state of same-key events inside each left piece.

    Returns the left payload/time and the summary's coordinate columns.
    Numeric coordinates are exact scaled integers and supports are Boolean.
    Left pieces are already maximal (coalesced) so the merge law can combine
    adjacent pieces across cells by equal identity/payload; pieces without
    events carry the zero state so their neighbours can find them.
    """
    name, lk, rk, identity, time_field, aliases = join_parts(op)
    alias, source = aliases[0]
    if summary.functional:
        raise Unavailable("Event bin requires its interval-adjacency state")
    # A moment can have context-specific field names (value min / first_time
    # both lower to lo). Event bins retain the original canonical value names.
    moment_fields = {}
    for name, component in STATE_COMPONENTS.items():
        moment_fields.setdefault(component.moment, name)
    fields = (tuple(name for moment, name in moment_fields.items()
                    if moment in summary.observation.projection.required_moments)
              if summary.observation else AGGREGATES[op.aggregate].contract.fields)
    lkey, rkey = _key_pair(left, ld, lk, events, ed, rk)
    times = [(left, ld, "$from"), (left, ld, "$to"), (events, ed, time_field)]
    (lf, lt, t), scale = _aligned_times([_scaled(d, name) for _, d, name in times])
    d = ed["fields"][source]
    if d["kind"] == "scaled":
        value_scale = int(d["scale"])
        bound = int(largest(events[d["column"]]))
    elif d["kind"] in ("bool", "null"):
        value_scale, bound = 1, int(d["kind"] == "bool")
    elif not set(fields) & {"s", "q", "min", "max"}:
        value_scale, bound = 1, 0
    else:
        raise Unavailable("Aggregate input kind")
    total = (bound ** (2 if "q" in fields else 1)) * max(1, events.height)
    if bound and total >= 2**126:
        raise Unavailable("Aggregate bound exceeds Int128")
    # Times and state sums stay Int64 when they fit; the state columns are
    # widened to Int128 below either way.
    time_bound = max(int(abs(table[desc["fields"][name]["column"]].cast(pl.Int128)).max() or 0)
                     * (scale // int(desc["fields"][name]["scale"])) for table, desc, name in times)
    time_type = pl.Int64 if time_bound < 2**62 else pl.Int128
    value_type = pl.Int64 if total < 2**62 else pl.Int128
    lf, lt, t = (e.cast(time_type) for e in (lf, lt, t))
    if d["kind"] in ("scaled", "bool"):
        value = pl.col(d["column"]).cast(value_type)
    elif d["kind"] == "null":
        value = pl.lit(None, dtype=value_type)
    else:
        # COUNT(*) and knownness can consume nonnumeric event attributes.
        value = pl.when(pl.col(d["column"]).is_not_null()).then(pl.lit(0, dtype=value_type)).otherwise(None)
    L = left.with_columns(lkey.alias("_lkey"), pl.arange(0, left.height, eager=True).alias("_lrow"))
    aggregations = {
        "n": pl.col("_v").is_not_null().cast(pl.Int64).sum(),
        "rows": pl.len().cast(pl.Int64),
        "s": pl.col("_v").fill_null(0).sum(),
        "q": (pl.col("_v").fill_null(0) * pl.col("_v").fill_null(0)).sum(),
        "min": pl.col("_v").min(),
        "max": pl.col("_v").max(),
        "p": pl.len() > 0,
    }
    # One streaming query: the (small) left pieces are the build side, every
    # event probes it once, and only the per-piece aggregates materialize.
    bins = L.lazy().select("_lrow", "_lkey", lf.alias("_lf"), lt.alias("_lt"))
    grouped = (
        events.lazy().select(rkey.alias("_lkey"), t.alias("_t"), value.alias("_v"))
        .join(bins, on="_lkey", how="inner")
        .filter((pl.col("_t") >= pl.col("_lf")) & (pl.col("_t") < pl.col("_lt")))
        .group_by("_lrow").agg([aggregations[f].alias(f"_s{i}") for i, f in enumerate(fields)])
        .collect(engine="streaming")
    )
    merged = L.join(grouped, on="_lrow", how="left").sort("_lrow").drop("_lkey", "_lrow")
    columns = []
    state_fields = {}
    for i, f in enumerate(fields):
        column = f"_s{i}"
        expression = pl.col(column).cast(pl.Boolean if f == "p" else pl.Int128)
        if f not in ("min", "max"):
            expression = expression.fill_null(False if f == "p" else 0)
        columns.append(expression.alias(column))
        state_fields[f"$s{i}"] = ({"kind":"bool","column":column} if f == "p" else
                                  {"kind": "scaled", "column": column, "scale": str(value_scale ** STATE_SCALE[f])})
    table = merged.with_columns(columns)
    description = {
        **ld,
        "fields": {**ld["fields"], **state_fields},
        "rows": table.height,
        "temporal": True,
        "state_width": len(fields),
        "has_state": True,
        "encoding": "intervals",
    }
    return project_bin_state(table, description, fields, summary) if summary.observation else (table, description)


def bin_states(left, ld, events, ed, op, summary, query):
    """Exact records of ``bin_table`` for the rational continuation."""
    table, description = bin_table(left, ld, events, ed, op, summary, query)
    return decode_records(table, description)


def _payload_column(table, d, name, types):
    kind = d["kind"]
    if kind == "literal":
        return pl.lit(d["value"]), ("bool" if isinstance(d["value"], bool) else "string")
    if kind == "null":
        typ = types.get(name, "string")
        return pl.lit(None, dtype={"string": pl.String, "bool": pl.Boolean, "number": pl.Int128}[typ]), typ
    if kind == "json_struct":
        return pl.col(d["column"]).struct.json_encode(), "string"
    if kind in ("string", "bool"):
        return pl.col(d["column"]), kind
    if kind == "scaled":
        return pl.col(d["column"]).cast(pl.Int128), ("scaled", int(d["scale"]))
    raise Unavailable("Payload field kind " + kind)


def merge_bin_pairs(compilation, summary, pairs):
    """Combine adjacent equal-payload pieces of bin partial tables.

    ``pairs`` are (table, records description) of every child. Coordinates are
    brought to common exact scales, rows are sorted by payload and start, and
    pieces whose start equals the previous end of the same payload combine
    with the registered aggregate law (sums, min, max). Overlapping pieces of
    one payload are rejected. Returns (table, description) in the same
    state-table form, so the result can be forwarded or finished.
    """
    query = compilation.query
    op = query.ops[summary.at]
    fields = summary.fields(query)
    laws = summary.merge_laws(query)
    types = infer(query)[0][summary.at].types
    live = [(t, d) for t, d in pairs if t.height]
    if not live:
        first = pairs[0][1] if pairs else None
        empty = pl.DataFrame()
        return empty, {"fields": {}, "rows": 0, "temporal": True, "state_width": len(fields), "has_state": True, "encoding": "intervals"}
    payload_names = sorted(n for n in live[0][1]["fields"] if not n.startswith("$"))
    time_scale = 1
    state_scales = [1] * len(fields)
    payload_kinds = {}
    for table, d in live:
        if sorted(n for n in d["fields"] if not n.startswith("$")) != payload_names:
            raise Unavailable("Children carry different payload fields")
        if d.get("encoding") == "state_changes":
            raise Unavailable("Event-encoded partial keeps the general merge")
        if not d.get("temporal") or not d.get("has_state") or int(d.get("state_width", 0)) != len(fields):
            raise Unavailable("Partial state shape differs from the bin representation")
        for name in ("$from", "$to"):
            if d["fields"][name]["kind"] != "scaled":
                raise Unavailable("Exact integer time required")
            time_scale = lcm(time_scale, int(d["fields"][name]["scale"]))
        for i in range(len(fields)):
            sd = d["fields"][f"$s{i}"]
            if laws[i] == "or":
                if sd["kind"] not in ("bool", "literal"):
                    raise Unavailable("Support coordinate needs Boolean encoding")
                continue
            if sd["kind"] == "null":
                continue
            if sd["kind"] != "scaled":
                raise Unavailable("State coordinates need exact scaled integers")
            scale = int(sd["scale"])
            if scale <= 0:
                raise NotAdmitted("STATE_SCHEMA", "Nonpositive coordinate scale")
            state_scales[i] = lcm(state_scales[i], scale)
        for name in payload_names:
            _, kind = _payload_column(table, d["fields"][name], name, types)
            previous = payload_kinds.setdefault(name, kind)
            if previous != kind:
                if {previous, kind} <= {"string", "bool"} or isinstance(previous, tuple) != isinstance(kind, tuple):
                    raise Unavailable("Payload encodings differ across children")
                if isinstance(kind, tuple) and previous != kind:
                    raise Unavailable("Payload scales differ across children")
    if time_scale >= 2**126 or any(sc >= 2**126 for sc in state_scales):
        raise Unavailable("Common scale exceeds Int128")
    frames = []
    for table, d in live:
        columns = []
        for j, name in enumerate(payload_names):
            expression, kind = _payload_column(table, d["fields"][name], name, types)
            columns.append(expression.alias(f"_p{j}"))
        for name, alias in (("$from", "_from"), ("$to", "_to")):
            factor = time_scale // int(d["fields"][name]["scale"])
            columns.append((pl.col(d["fields"][name]["column"]).cast(pl.Int128) * factor).alias(alias))
        for i in range(len(fields)):
            sd = d["fields"][f"$s{i}"]
            if laws[i] == "or":
                from .partial_columnar import _flag
                columns.append(_flag(table, sd).cast(pl.Boolean).alias(f"_c{i}"))
                continue
            if sd["kind"] == "null":
                if laws[i] not in ("min", "max"):
                    raise NotAdmitted("STATE_SCHEMA", "Additive coordinate is NULL")
                columns.append(pl.lit(None, dtype=pl.Int128).alias(f"_c{i}"))
                continue
            factor = state_scales[i] // int(sd["scale"])
            values = table[sd["column"]]
            if not values.dtype.is_integer():
                raise Unavailable("State coordinate is not an integer")
            if laws[i] == "add" and values.null_count():
                raise NotAdmitted("STATE_SCHEMA", "Additive coordinate is NULL")
            bound = max(abs(int(values.min() or 0)),abs(int(values.max() or 0)))
            if max(factor,bound*factor) >= 2**126:
                raise Unavailable("Rescaled bin state exceeds Int128")
            columns.append((pl.col(sd["column"]).cast(pl.Int128) * factor).alias(f"_c{i}"))
        frames.append(table.select(columns))
    table = pl.concat(frames, how="vertical")
    payload = [f"_p{j}" for j in range(len(payload_names))]
    ordered = table.sort([*payload, "_from", "_to"])
    previous = pl.col("_to").shift(1).over(payload) if payload else pl.col("_to").shift(1)
    ordered = ordered.with_columns(previous.alias("_prev"))
    if ordered.select((pl.col("_from") < pl.col("_prev")).fill_null(False).any()).item():
        raise NotAdmitted("BIN_OVERLAP", "Overlapping pieces of one binned interval")
    island = (pl.col("_from") != pl.col("_prev")).fill_null(True).cast(pl.Int64)
    island = island.cum_sum().over(payload) if payload else island.cum_sum()
    ordered = ordered.with_columns(island.alias("_island"))
    aggregations = [pl.col("_from").min().alias("_from"), pl.col("_to").max().alias("_to")]
    for i, law in enumerate(laws):
        col = pl.col(f"_c{i}")
        if law == "min":
            aggregations.append(col.min().alias(f"_c{i}"))
        elif law == "max":
            aggregations.append(col.max().alias(f"_c{i}"))
        elif law == "or":
            aggregations.append(col.any().alias(f"_c{i}"))
        else:
            if ordered.height * (int(largest(ordered[f"_c{i}"])) + 1) >= 2**126:
                raise Unavailable("Additive accumulator bound exceeds Int128")
            value = col.sum()
            cap = summary.observation.projection.cap if summary.observation else None
            if cap is not None:
                threshold = cap * state_scales[i]
                if threshold.denominator != 1 or abs(threshold.numerator) >= 2**126:
                    raise Unavailable("Capped merged coordinate scale")
                value = value.clip(upper_bound=pl.lit(threshold.numerator,dtype=pl.Int128))
            aggregations.append(value.alias(f"_c{i}"))
    merged = ordered.group_by([*payload, "_island"], maintain_order=True).agg(aggregations).drop("_island")
    description_fields = {}
    for j, name in enumerate(payload_names):
        kind = payload_kinds[name]
        if isinstance(kind, tuple):
            description_fields[name] = {"kind": "scaled", "column": f"_p{j}", "scale": str(kind[1])}
        else:
            description_fields[name] = {"kind": kind, "column": f"_p{j}"}
    description_fields["$from"] = {"kind": "scaled", "column": "_from", "scale": str(time_scale)}
    description_fields["$to"] = {"kind": "scaled", "column": "_to", "scale": str(time_scale)}
    for i in range(len(fields)):
        description_fields[f"$s{i}"] = ({"kind":"bool","column":f"_c{i}"} if laws[i] == "or" else
                                         {"kind": "scaled", "column": f"_c{i}", "scale": str(state_scales[i])})
    return merged, {
        "fields": description_fields,
        "rows": merged.height,
        "temporal": True,
        "state_width": len(fields),
        "has_state": True,
        "encoding": "intervals",
    }


def finish_bin_table(compilation, summary, table, description):
    """Columnar FINALIZE of a bin state table into a ready timeline."""
    from .ready_merge import ColumnarReady

    query = compilation.query
    op = query.ops[summary.at]
    alias = op.assignments[0][0]
    fields = AGGREGATES[op.aggregate].fields
    live = compilation.analysis.live[summary.end]
    if not table.height:
        out_fields = {}
        empty = pl.DataFrame()
        return ColumnarReady(empty, {"fields": out_fields, "rows": 0, "temporal": True, "state_width": 0, "has_state": False, "encoding": "intervals"})
    if summary.observation:
        from .partial_columnar import decode_observer

        pr = summary.observation.projection
        dimensions = len(pr.basis) + len(pr.atoms)
        time_scale = lcm(*(int(description['fields'][name]['scale']) for name in ('$from','$to')))
        columns = []
        for name, physical in (('$from','_t'),('$to','_to')):
            d = description['fields'][name]
            columns.append((pl.col(d['column']).cast(pl.Int128)*(time_scale//int(d['scale']))).alias(physical))
        scales, bounds = [], []
        for i in range(len(pr.fields)):
            d = description['fields'][f'$s{i}']
            columns.append(pl.col(d['column']).alias(f'_s{i}'))
            if i < dimensions:
                scales.append(int(d['scale']))
                values = table[d['column']]
                bounds.append(max(abs(int(values.min() or 0)),abs(int(values.max() or 0))))
        metadata = bindings(table, description)
        metadata = {name: value for name,value in metadata.items() if not name.startswith('$')}
        active = table.with_columns(columns)
        result, header = decode_observer(compilation,summary,active,scales,time_scale,bounds,metadata=metadata)
        return ColumnarReady(result,header['records'])
    index = {f: i for i, f in enumerate(fields)}
    scales = {f: int(description["fields"][f"$s{i}"]["scale"]) for i, f in enumerate(fields)}
    col = lambda f: pl.col(description["fields"][f"$s{index[f]}"]["column"])
    observed_field, observed_test = AGGREGATES[op.aggregate].contract.observed_test
    observed = col(observed_field) > 0 if observed_test == "positive" else col(observed_field).is_not_null()
    columns, out_fields = [], {}
    if op.aggregate in ("count", "count_all"):
        columns.append(col(observed_field).alias("_alias"))
        out_fields[alias] = {"kind": "scaled", "column": "_alias", "scale": "1"}
    elif op.aggregate == "sum":
        columns.append(pl.when(col("n") > 0).then(col("s")).otherwise(None).alias("_alias"))
        out_fields[alias] = {"kind": "scaled", "column": "_alias", "scale": str(scales["s"])}
    elif op.aggregate in ("mean", "stats"):
        # value = (s / scale_s) / n = s / (n * scale_s), exact per row.
        columns.append(pl.when(col("n") > 0).then(col("s")).otherwise(None).cast(pl.String).alias("_alias_n"))
        columns.append(pl.when(col("n") > 0).then(col("n") * pl.lit(scales["s"], dtype=pl.Int128)).otherwise(None).cast(pl.String).alias("_alias_d"))
        out_fields[alias] = {"kind": "fraction", "numerator": "_alias_n", "denominator": "_alias_d"}
    elif op.aggregate in ("min", "max"):
        columns.append(col(op.aggregate).alias("_alias"))
        out_fields[alias] = {"kind": "scaled", "column": "_alias", "scale": str(scales[op.aggregate])}
    else:
        raise Unavailable("Columnar finish for " + op.aggregate)
    keep = {}
    for name, d in description["fields"].items():
        if name.startswith("$s"):
            continue
        if name in ("$from", "$to") or name in live:
            keep[name] = dict(d)
    result = table.with_columns(columns)
    if op.domain == "observed":
        result = result.filter(observed)
    physical = [d["column"] for d in keep.values() if "column" in d] + [c for c in ("_alias", "_alias_n", "_alias_d") if c in result.columns]
    result = result.select(physical)
    out = {**keep, **out_fields}
    return ColumnarReady(result, {"fields": out, "rows": result.height, "temporal": True, "state_width": 0, "has_state": False, "encoding": "intervals"})


def try_bin_merge(compilation, node, store, references, *, trace):
    """Columnar merge (and finish) of children carrying bin partial states."""
    from .kernels import Message, validate_messages, execute_node, query_id
    from .planner import Interface, contextual_infer, missing_axes, summary_axes
    from .ready_merge import ColumnarReady
    from .serde import decode

    from .codec import header_witnesses
    from .kernels import merge_witnesses

    if not node.children:
        return None
    child = node.children[0].interface
    summary = child.summary
    rest = [a for a in node.actions if a.rule != "MERGE"]
    # Merge the bin carrier, then hand its completed relation to the existing
    # generic leaf lowering for any remaining pointwise/aggregate chain.
    final_index = next((i for i,a in enumerate(rest) if a.rule == "FINALIZE" and a.summary == summary),None)
    prefix = rest if final_index is None else rest[:final_index+1]
    suffix = () if final_index is None else tuple(rest[final_index+1:])
    applies = [a for a in prefix if a.rule == "APPLY"]
    finalizes = [a for a in prefix if a.rule == "FINALIZE"]
    if (
        summary is None
        or any(c.interface != child for c in node.children)
        or len(applies) + len(finalizes) != len(prefix)
        or len(finalizes) > 1
        or (finalizes and finalizes[0].summary != summary)
        or (not rest and node.interface != child)
    ):
        return None
    query, layout = compilation.query, compilation.layout
    op = query.ops[summary.at]
    if op.kind != "aligned_join":
        return None
    schemas, needs = contextual_infer(query, layout)
    if finalizes and missing_axes(node.cells, summary_axes(summary, needs), layout):
        return None
    if any(missing_axes(node.cells, needs[a.at], layout) for a in applies):
        return None
    if len(references) != len(node.children):
        raise NotAdmitted("COMPLETION_SET", "Missing partial contributor")
    began = perf_counter()
    pairs = store.read_tables(references)
    skeletons = [
        Message(h["owner"], decode(h["cells"]), h["query_id"], h["snapshot"], decode(h["interface"]), [], header_witnesses(h))
        for _, h in pairs
    ]
    validate_messages(node, skeletons, query, layout)
    witnesses = merge_witnesses(skeletons)
    try:
        merged, description = merge_bin_pairs(compilation, summary, [(t, h["records"]) for t, h in pairs])
        for action in applies:
            gate = query.ops[action.at]
            allowed = witnesses.pop(action.at, frozenset())
            if merged.height:
                if gate.by == "all":
                    merged = merged if "*" in allowed else merged.clear()
                else:
                    d = description["fields"].get(gate.by)
                    if d is None or d["kind"] not in ("string", "bool", "scaled"):
                        raise Unavailable("Deferred gate identity is not a plain column")
                    merged = merged.filter(pl.col(d["column"]).is_in(sorted(allowed)))
            description = {**description, "rows": merged.height}
        trace.update(native_bin_merge_seconds=perf_counter() - began, native_bin_merged_rows=merged.height)
        if not finalizes:
            trace["native_bin_actual"] = "columnar_bin_merge"
            return ColumnarReady(merged, description, witnesses)
        ready = finish_bin_table(compilation, summary, merged, description)
        ready.witnesses = witnesses
        if suffix:
            from .fast import try_leaf

            continuation = replace(node,children=(),actions=suffix)
            result = try_leaf(compilation,continuation,ready.table,{'records':ready.description},
                              initial_prefix=summary.end,columnar_ready=True,trace=trace,witnesses=witnesses)
            if result is not None:
                trace['native_bin_actual'] = 'columnar_bin_merge_finish_and_continuation'
            return result
        if node.interface.summary is None:
            trace["native_bin_actual"] = "columnar_bin_merge_and_finish"
            return ready
    except Unavailable as error:
        trace["native_bin_fallback_reason"] = str(error)
        return None
    return None


def read_event_source(source, *, s3_client=None, required_fields=None):
    """Read one verified event object owned by a time cell and bind its fields.

    Events are point rows: the time column becomes the declared numeric time
    field (seconds from the epoch, exact), and value/extra columns bind with
    the same exact decimal embedding as interval sources. Rows outside
    ``[start, end)`` belong to another cell and are dropped here.
    """
    from .native_objects import source_table

    began = perf_counter()
    required = set(required_fields or ("key", "group", "value"))
    time_field = source["time_field"]
    with TemporaryDirectory(prefix="vivace-events-") as tmp:
        path = Path(source["local_path"])
        digest = sha256()
        size = 0
        if s3_client is not None:
            bucket, key = source["s3_uri"].removeprefix("s3://").split("/", 1)
            response = s3_client.get_object(Bucket=bucket, Key=key)
            path = Path(tmp) / "events.parquet"
            body = response["Body"]
            try:
                with path.open("wb") as output:
                    for chunk in body.iter_chunks(chunk_size=1024 * 1024):
                        digest.update(chunk)
                        size += len(chunk)
                        output.write(chunk)
            finally:
                body.close()
        else:
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                    size += len(chunk)
        if size != source["bytes"] or digest.hexdigest() != source["sha256"]:
            raise NotAdmitted("NATIVE_DIGEST", "Event object differs from the storage manifest")
        extra = [
            source.get("extra_columns", {}).get(n, n)
            for n in required - {"key", "group", "value", time_field}
        ]
        columns = list(
            dict.fromkeys(
                [
                    *source["key_columns"],
                    source["time_column"],
                    *([source["value_column"]] if "value" in required and source.get("value_column") else []),
                    *([source["group_column"]] if source.get("group_column") else []),
                    *extra,
                ]
            )
        )
        frame = pl.read_parquet(path, columns=columns)
    time = pl.col(source["time_column"])
    dtype = frame.schema[source["time_column"]]
    if dtype == pl.Date:
        time = time.cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
    elif isinstance(dtype, pl.Datetime):
        time = time.cast(pl.Datetime("us"))
        time = time.dt.replace_time_zone("UTC") if dtype.time_zone is None else time.dt.convert_time_zone("UTC")
    else:
        raise NotAdmitted("NATIVE_SCHEMA", "Event time must be a date or datetime column")
    start, end = to_utc(source["start"]), to_utc(source["end"])
    frame = (
        frame.with_columns(time.alias("From"))
        .filter((pl.col("From") >= pl.lit(start)) & (pl.col("From") < pl.lit(end)))
        .with_columns(pl.col("From").alias("To"))
    )
    if not source.get("group_column"):
        frame = frame.with_columns(pl.lit(str(source.get("group_literal_value", "*"))).alias("_group_literal"))
    binding = {
        "pk_columns": list(source["key_columns"]),
        "group_column": source.get("group_column") or "_group_literal",
        "value_column": source.get("value_column") or source["time_column"],
        "extra_columns": source.get("extra_columns", {}),
        "epoch": source["epoch"],
    }
    if "value" in required and not source.get("value_column"):
        raise NotAdmitted("SOURCE_SCHEMA", "Event value column is not declared")
    table, header = source_table(frame, binding, required - {time_field})
    fields = header["records"]["fields"]
    fields[time_field] = fields.pop("$from")
    fields.pop("$to", None)
    table = table.drop("_to")
    header["records"].update(temporal=False, fields=fields)
    return table, header, {
        "native_rows": frame.height,
        "native_source_bytes": size,
        "native_source_gets": 1 if s3_client is not None else 0,
        "native_read_seconds": perf_counter() - began,
        "native_source_rows_catalog": source.get("rows_before_admission"),
    }


def read_input_object(inp, descriptor, compilation, *, s3_client=None):
    """Read one tile's object of a raw join input after checking its declaration."""
    if descriptor is None:
        raise NotAdmitted("JOIN_INPUT", "Source lacks co-located input " + inp.name)
    from .input_forms import select_source_form
    descriptor = select_source_form(compilation, descriptor)
    live = compilation.analysis.input_live[inp.name][0]
    if inp.kind == "value":
        if descriptor.get("format") != EVENT_FORMAT:
            raise NotAdmitted("NATIVE_MANIFEST", "Event input needs a native event object")
        if descriptor.get("time_field") != inp.time:
            raise NotAdmitted("NATIVE_MANIFEST", "Event time field differs from the declaration")
        return read_event_source(descriptor, s3_client=s3_client, required_fields=live)
    from .native_objects import read_source

    if descriptor.get("format") not in ("native_icp", "native_scd2"):
        raise NotAdmitted("NATIVE_MANIFEST", "Timeline input needs a native interval object")
    return read_source(descriptor, s3_client=s3_client, required_fields=live)


def unify_tables(pairs, types):
    """One table for several tiles' tables of the same relation.

    Field descriptors may differ per tile (literal vs column, decimal scale,
    struct vs text keys); every field is materialized to one physical
    encoding: text for keys/strings, Boolean, or Int128 at the common scale.
    """
    live = [(t, d) for t, d in pairs if t.height]
    if not live:
        table, description = pairs[0]
        return table.clear(), {**description, "rows": 0}
    names = sorted(set().union(*(set(d["fields"]) for _, d in live)))
    scales = {}
    for _, d in live:
        if set(d["fields"]) != set(names):
            raise Unavailable("Tile relations carry different fields")
        for name in names:
            desc = d["fields"][name]
            if desc["kind"] == "scaled":
                scales[name] = lcm(scales.get(name, 1), int(desc["scale"]))
            elif desc["kind"] == "fraction":
                raise Unavailable("Per-row rational denominators")
    if any(sc >= 2**126 for sc in scales.values()):
        raise Unavailable("Common scale exceeds Int128")
    # A scaled field stays Int64 when every tile's values fit at the common
    # scale; consumers widen to Int128 where they compute.
    widths = {}
    for name, scale in scales.items():
        bound = 0
        for table, d in live:
            desc = d["fields"][name]
            if desc["kind"] == "scaled" and table.height:
                column = table[desc["column"]]
                bound = max(bound, max(abs(int(column.min() or 0)), abs(int(column.max() or 0)))
                            * (scale // int(desc["scale"])))
        widths[name] = pl.Int64 if bound < 2**62 else pl.Int128
    kinds = {}
    frames = []
    for table, d in live:
        columns = []
        for j, name in enumerate(names):
            desc = d["fields"][name]
            physical = f"_u{j}"
            if desc["kind"] == "scaled":
                factor = scales[name] // int(desc["scale"])
                columns.append((pl.col(desc["column"]).cast(widths[name]) * factor).alias(physical))
                kinds[name] = "scaled"
            else:
                expression, kind = _payload_column(table, desc, name, types)
                if name in scales:
                    columns.append(pl.lit(None, dtype=widths[name]).alias(physical))
                    kinds[name] = "scaled"
                else:
                    columns.append(expression.alias(physical))
                    kinds[name] = kind if kinds.get(name) in (None, kind) else kinds[name]
        frames.append(table.select(columns))
    table = pl.concat(frames, how="vertical_relaxed")
    fields = {}
    for j, name in enumerate(names):
        if kinds[name] == "scaled":
            fields[name] = {"kind": "scaled", "column": f"_u{j}", "scale": str(scales.get(name, 1))}
        else:
            fields[name] = {"kind": kinds[name], "column": f"_u{j}"}
    first = live[0][1]
    return table, {
        "fields": fields,
        "rows": table.height,
        "temporal": bool(first.get("temporal")),
        "state_width": 0,
        "has_state": False,
        "encoding": "intervals",
    }


class NativeInputs:
    """Co-located join inputs of one node: raw reads and derived pipelines.

    ``raw(name)`` returns (table, records description, kind) of a raw input
    for the node's cells: one tile's object at a leaf, the unified tables of
    every covered tile at a merged node. ``primary`` is the raw history the
    same way. Derived inputs replay their steps on those tables.
    """

    def __init__(self, compilation, raw, primary, *, s3_client=None):
        self.compilation = compilation
        self.raw = raw
        self.s3_client = s3_client
        self.query = compilation.query
        self.schemas = input_schemas(self.query)
        self.times = input_times(self.query)
        self.declared = {inp.name: inp for inp in self.query.inputs}
        self.primary = primary
        self.cache = {}
        self.metrics = {}

    def relation(self, name):
        if name in self.cache:
            return self.cache[name]
        if name == HISTORY:
            table, description = self.primary() if callable(self.primary) else self.primary
            result = (table, description, "timeline")
        else:
            inp = self.declared[name]
            result = self._derived(inp) if inp.source else self._raw(inp)
        self.cache[name] = result
        return result

    def resolve(self, name, cells):
        table, description, kind = self.relation(name)
        return decode_records(table, description["records"] if "records" in description else description)

    __call__ = resolve

    def bin(self, compilation, summary, records, cells):
        """Bin exact records with the Polars kernel; None means use the records path."""
        return bin_records(self, compilation, summary, records)

    def _raw(self, inp):
        began = perf_counter()
        table, description, metrics = self.raw(inp)
        self.metrics[inp.name] = {**metrics, "native_input_seconds": perf_counter() - began}
        return table, description, inp.kind

    def _derived(self, inp):
        table, description, kind = self.relation(inp.source)
        description = description["records"] if "records" in description else description
        schemas, _ = infer_ops(inp.ops, self.schemas[inp.source], self.schemas, times=self.times)
        live = self.compilation.analysis.input_live[inp.name]
        temporal = kind == "timeline"
        env = bindings(table, description, schemas[0].types)
        filters = []
        for i, op in enumerate(inp.ops):
            if op.kind == "select":
                filters.append(evaluate(op.expression, env).expression)
            elif op.kind == "map":
                env["value"] = evaluate(op.expression, env)
            elif op.kind == "extend":
                env.update({n: evaluate(e, env) for n, e in op.assignments})
            elif op.kind == "project":
                env = {n: env[n] for n in (*op.columns, "$from", "$to") if n in env}
            elif op.kind == "aligned_join":
                for predicate in filters:
                    table = table.filter(predicate)
                filters = []
                table, description = flat(table, env, live[i], temporal)
                right, rd, right_kind = self.relation(op.columns[0])
                rd = rd["records"] if "records" in rd else rd
                variant = join_variant(kind, right_kind, op.aggregate)
                if variant == "intersect":
                    table, description = intersect(table, description, right, rd, op, op.columns[3])
                elif variant == "attach":
                    table, description = attach(table, description, right, rd, op)
                else:
                    raise NotAdmitted("INPUT_PIPELINE", "Derived inputs do not aggregate")
                env = bindings(table, description, schemas[i + 1].types)
            else:
                raise NotAdmitted("INPUT_PIPELINE", op.kind)
        for predicate in filters:
            table = table.filter(predicate)
        table, description = flat(table, env, live[-1], temporal)
        if temporal:
            table, description = _coalesced(table, description, schemas[-1].identity)
        return table, description, kind


def bin_records(inputs, compilation, summary, records):
    """Polars bin of already-exact left records against the bound events.

    The left records are canonicalized, encoded to a table, and binned with
    the same kernel as the columnar leaf. Used after an earlier aggregate
    has already been finalized in the exact kernels, and by merged nodes.
    """
    from .codec import encode_records
    from .kernels import compact

    op = compilation.query.ops[summary.at]
    try:
        events, ed, kind = inputs.relation(op.columns[0])
        ed = ed["records"] if "records" in ed else ed
        if kind != "value":
            return None
        left = compact(records)
        if not left:
            return []
        table, description = encode_records(left)
        if not description["temporal"] or description["has_state"]:
            return None
        return bin_states(table, description, events, ed, op, summary, compilation.query)
    except Unavailable:
        return None


def primary_join_variant(compilation, prefix, inputs):
    """The variant (join_variant) of the primary pipeline's join at `prefix`, with its right relation."""
    if inputs is None:
        raise Unavailable("No co-located input tables")
    op = compilation.query.ops[prefix]
    right, rd, right_kind = inputs.relation(op.columns[0])
    rd = rd["records"] if "records" in rd else rd
    left_kind = infer_ops(compilation.query.ops[:prefix], inputs.schemas[HISTORY], inputs.schemas, times=inputs.times)[0][-1].kind
    return join_variant(left_kind, right_kind, op.aggregate), right, rd


def complete_join(compilation, node, table, description, prefix, inputs, *, coalesce_output=True):
    """Run a non-aggregating join of the primary pipeline at this leaf."""
    op = compilation.query.ops[prefix]
    variant, right, rd = primary_join_variant(compilation, prefix, inputs)
    if variant == "intersect":
        return intersect(table, description, right, rd, op, op.columns[3], coalesce_output=coalesce_output)
    if variant == "attach":
        return attach(table, description, right, rd, op)
    raise Unavailable("Aggregating join is a lift")


def bin_lift(compilation, node, table, description, action, inputs):
    """State table of the bin LIFT at this node (see ``bin_table``)."""
    if inputs is None:
        raise Unavailable("No co-located input tables")
    op = compilation.query.ops[action.at]
    events, ed, kind = inputs.relation(op.columns[0])
    ed = ed["records"] if "records" in ed else ed
    if kind != "value":
        raise Unavailable("Bins consume an event relation")
    return bin_table(table, description, events, ed, op, action.summary, compilation.query)


def execute_join_tables(compilation, node, table, description, inputs, *, columnar_ready=False):
    """Execute a certified, already-bound history with its complete join inputs.

    Runtime exchange validates the immutable inputs and ownership before this
    boundary. Reuse the same join/continuation kernels as native source leaves;
    callers can keep the result columnar through the next exchange.
    """
    from .fast import try_leaf
    from .kernels import execute_node
    from .planner import Interface
    from .ready_merge import ColumnarReady

    if isinstance(inputs, dict):
        declared = {inp.name for inp in compilation.query.inputs if not inp.source}
        if set(inputs) != declared:
            raise NotAdmitted('JOIN_INPUT', 'Bound input tables must cover every declared raw relation')

        def raw(inp):
            frame, fields = inputs[inp.name]
            return frame, fields, {}

        bound = NativeInputs(compilation, raw, (table, description))
    elif (isinstance(inputs, NativeInputs) and inputs.compilation.query == compilation.query
          and inputs.compilation.layout == compilation.layout):
        bound = inputs
    else:
        raise NotAdmitted('JOIN_INPUT', 'Use complete bound inputs for this query')
    began = perf_counter()
    trace = {}
    result = try_leaf(compilation, node, table, {'records': description},
                      columnar_ready=columnar_ready, initial_prefix=0,
                      event_kernel='projected', trace=trace, join_inputs=bound)
    if result is None:
        result = execute_node(compilation, node,
            initial=(Interface(0), decode_records(table, description)), inputs=bound)
    return result, dict(native_kernel_seconds=perf_counter() - began,
                        native_kernel_trace=trace, native_join_inputs=bound.metrics,
                        native_join_columnar=isinstance(result, ColumnarReady))


def execute_join_source(compilation, node, source, *, s3_client=None, columnar_ready=False):
    """Leaf execution for queries with co-located inputs.

    The history object is read without prefix pushdown because derived inputs
    may replay the raw history; every pointwise step then runs in the exact
    columnar leaf or, on Unavailable, in the rational kernels.
    """
    from .native_objects import read_source, validate_source_task
    from .fast import try_leaf
    from .kernels import execute_node
    from .planner import Interface

    validate_source_task(compilation, node, source)
    analysis = compilation.analysis
    live = set(analysis.live[0]) | set(analysis.input_live.get(HISTORY, (frozenset(),))[0])
    table, header, metrics = read_source(source, s3_client=s3_client, required_fields=live)

    def raw(inp):
        t, h, m = read_input_object(
            inp, source.get("join_inputs", {}).get(inp.name), compilation, s3_client=s3_client
        )
        return t, h["records"], m

    inputs = NativeInputs(compilation, raw, (table, header["records"]), s3_client=s3_client)
    began = perf_counter()
    trace = {}
    result = try_leaf(
        compilation,
        node,
        table,
        header,
        columnar_ready=columnar_ready,
        initial_prefix=0,
        event_kernel=source.get("event_kernel", "projected"),
        trace=trace,
        join_inputs=inputs,
    )
    if result is None:
        result = execute_node(
            compilation,
            node,
            initial=(Interface(0), decode_records(table, header["records"])),
            inputs=inputs,
        )
    metrics["native_kernel_seconds"] = perf_counter() - began
    metrics["native_kernel_trace"] = trace
    metrics["native_join_inputs"] = inputs.metrics
    return result, metrics


def needs_join_inputs(query, node):
    """Whether a merged node executes a join step itself.

    Only a COMPLETE or LIFT action at an ``aligned_join`` op reads the
    co-located inputs; MERGE/APPLY/FINALIZE of bin partials do not, so those
    nodes get no ``join_sources`` and read no tile objects.
    """
    return bool(query.inputs) and any(
        a.rule in ("COMPLETE", "LIFT")
        and a.at < len(query.ops)
        and query.ops[a.at].kind == "aligned_join"
        for a in node.actions
    )


def union_binding(compilation, sources, *, s3_client=None):
    """Join inputs for a node owning the union of the given tiles' cells.

    Every tile whose object the node covers is read and the tables are
    unified into one relation per raw input (history included), so merged
    nodes complete joins with the same columnar kernels as leaves.
    """
    from .native_objects import read_source

    declared = {inp.name: inp for inp in compilation.query.inputs}
    types = {name: input_schemas(compilation.query)[name].types for name in [HISTORY, *declared]}
    ordered = list(sources.items())

    def history():
        live = set(compilation.analysis.live[0]) | set(
            compilation.analysis.input_live.get(HISTORY, (frozenset(),))[0]
        )
        pairs = []
        for tile, source in ordered:
            from .input_forms import select_source_form
            source = select_source_form(compilation, source)
            table, header, _ = read_source(source, s3_client=s3_client, required_fields=live)
            pairs.append((table, header["records"]))
        return unify_tables(pairs, types[HISTORY])

    def raw(inp):
        pairs, metrics = [], {"native_rows": 0, "native_source_bytes": 0, "native_read_seconds": 0.0}
        for tile, source in ordered:
            table, header, m = read_input_object(
                inp, source.get("join_inputs", {}).get(inp.name), compilation, s3_client=s3_client
            )
            pairs.append((table, header["records"]))
            for key in metrics:
                metrics[key] += m.get(key, 0)
        table, description = unify_tables(pairs, types[inp.name])
        return table, description, {**metrics, "native_union_tiles": len(ordered)}

    return NativeInputs(compilation, raw, history, s3_client=s3_client)


def serial_worker_chain(compilation, plan, sources, *, s3_client=None, progress=None, merge_options=None,
                        _return_table=False, _store=None, _job=None, _scope='',
                        _return_reference=False, _witness_output=False):
    """Run every plan node in-process through the worker entrypoint.

    Leaves read their tile objects, merged nodes run the same columnar merge
    chain as the deployed worker, and objects pass through a temporary local
    store. This is the serial reference for join queries: the final message
    is decoded once for comparison, everything else stays columnar.
    """
    import uuid
    from contextlib import nullcontext
    from tempfile import TemporaryDirectory

    from .codec import ObjectStore
    from .task_exec import worker
    from .runtime_common import leaf_nodes
    from .kernels import query_id
    from .serde import encode
    from .side_witness import side_plans, is_witness_union

    tiles = {t.name: t for t in compilation.layout.tiles}
    metrics = []
    # Keep side results and shard fragments in one durable store until the
    # consuming round finishes. No global witness frame is copied/decoded.
    context = TemporaryDirectory(prefix="vivace-serial-") if _store is None else nullcontext(_store.root)
    with context as root:
        store = ObjectStore(Path(root)) if _store is None else _store
        if s3_client is not None:
            store.client = s3_client
        job = _job or uuid.uuid4().hex
        committed = {}
        side_inputs = {}
        for at, (side, side_plan) in side_plans(compilation, plan).items():
            reference, measured = serial_worker_chain(
                side, side_plan, sources, s3_client=s3_client, progress=progress,
                _store=store, _job=job, _scope=f'{_scope}witness{at}/',
                _return_reference=True, _witness_output=True)
            side_inputs[str(at)] = reference
            metrics.extend({**m, 'witness_gate': at, 'witness_plan': side_plan.fingerprint} for m in measured)

        def visit(node, depth):
            for child in node.children:
                visit(child, depth + 1)
            shallow = replace(
                node, children=tuple(replace(c, children=(), actions=()) for c in node.children)
            )
            if node.children:
                inputs = [committed[c.node] for c in node.children]
                covered = [name for name, tile in tiles.items() if tile.cells <= node.cells]
                join_sources = (
                    {name: sources[name] for name in covered}
                    if needs_join_inputs(compilation.query, node) else None
                )
            else:
                inputs = [sources[s] for s in node.sources]
                join_sources = None
            task = {
                "job_id": job,
                "stage_id": f"stage-{_scope}{depth}",
                "task_id": node.node,
                "query_id": query_id(compilation.query),
                "query": encode(compilation.query),
                "layout": encode(compilation.layout),
                "node": encode(shallow),
                "observation_aware": bool(plan.compression),
                "observer_mode": compilation.analysis.observer_mode,
                "vectorized": True,
                "inputs": inputs,
                "output_name": f"jobs/{job}/outputs/{_scope}{node.node}",
            }
            from .transition_readers import task_boundary
            task.update(task_boundary(compilation, node, sources))
            if _witness_output and node is plan and is_witness_union(compilation, plan):
                task['publish_witness_slices'] = True
            if merge_options and node.node in merge_options:
                task.update(merge_options[node.node])
            if join_sources:
                task["join_sources"] = join_sources
            consumed = {str(a.at) for a in node.actions if a.rule == "WITNESS"
                        and a.at not in compilation.witness_sets}
            if consumed:
                task["side_inputs"] = {at: side_inputs[at] for at in sorted(consumed)}
            result = worker(root, None, object_store=store, task_document=task,
                            **({'witness_sets': compilation.witness_sets} if compilation.witness_sets else {}))
            committed[node.node] = result["output"]
            metrics.append({"owner": node.node, **result["metrics"]})
            if progress:
                progress(metrics[-1])

        visit(plan, 0)
        message = (committed[plan.node] if _return_reference else
                   (store.read_table if _return_table else store.read_message)(committed[plan.node]))
    return message, metrics
