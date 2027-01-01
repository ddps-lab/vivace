"""Vectorized exact-integer leaf kernels for native columnar input objects."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from math import lcm
from time import perf_counter
import polars as pl

from .algebra import Record, AGGREGATES, STATE_COMPONENTS, NotAdmitted
from .planner import Interface
from .kernels import encode_moments, execute_node
from .native import largest


class Unavailable(Exception):
    pass


@dataclass
class Column:
    expression: pl.Expr
    kind: str
    scale: int = 1
    bound: int = 0
    struct: str | None = None       # the struct column whose JSON text the expression is

    def numerator(self):
        if self.kind not in ("number", "bool"):
            raise Unavailable("Nonnumeric expression")
        return self.expression.cast(pl.Int128)


def numeric(e, scale, bound):
    if bound >= 2**126 or scale >= 2**126:
        raise Unavailable("Exact integer bound exceeds Int128")
    return Column(e, "number", scale, bound)


def evaluate(e, env):
    if e.op == "or" and e.equality_membership is not None:
        name, values = e.equality_membership
        if env[name].kind == "string" and all(isinstance(v, str) for v in values):
            return Column(env[name].expression.is_in(list(values)), "bool", 1, 1)
    if e.op == "field":
        return env[e.args[0]]
    if e.op == "lit":
        v = e.args[0]
        if isinstance(v, bool):
            return Column(pl.lit(v), "bool", 1, 1)
        if isinstance(v, str):
            return Column(pl.lit(v), "string")
        if v is None:
            return numeric(pl.lit(None, dtype=pl.Int128), 1, 0)
        v = F(v)
        if abs(v.numerator) >= 2**126 or v.denominator >= 2**126:
            raise Unavailable("Large constant")
        return numeric(
            pl.lit(v.numerator, dtype=pl.Int128), v.denominator, abs(v.numerator)
        )
    cols = [evaluate(a, env) for a in e.args]
    if e.op == "known":
        return Column(cols[0].expression.is_not_null(), "bool", 1, 1)
    if e.op == "not":
        return Column(~cols[0].expression, "bool", 1, 1)
    if e.op in ("and", "or"):
        a, b = cols
        return Column(
            a.expression & b.expression
            if e.op == "and"
            else a.expression | b.expression,
            "bool",
            1,
            1,
        )
    a, b = cols
    if a.kind == "string" or b.kind == "string":
        if e.op not in ("eq", "ne"):
            raise Unavailable("String comparison")
        return Column(
            a.expression == b.expression
            if e.op == "eq"
            else a.expression != b.expression,
            "bool",
            1,
            1,
        )
    bound = a.bound * b.scale + b.bound * a.scale
    if bound >= 2**126:
        raise Unavailable("Comparison/addition bound")
    if e.op in ("le", "lt", "ge", "gt", "eq", "ne"):
        x = a.numerator() * b.scale
        y = b.numerator() * a.scale
        return Column(
            {
                "le": x <= y,
                "lt": x < y,
                "ge": x >= y,
                "gt": x > y,
                "eq": x == y,
                "ne": x != y,
            }[e.op],
            "bool",
            1,
            1,
        )
    if e.op in ("add", "sub"):
        value = (
            a.numerator() * b.scale
            + (1 if e.op == "add" else -1) * b.numerator() * a.scale
        )
        return numeric(value, a.scale * b.scale, bound)
    if e.op == "mul":
        return numeric(
            a.numerator() * b.numerator(), a.scale * b.scale, a.bound * b.bound
        )
    if e.op == "div" and e.args[1].op == "lit":
        divisor = F(e.args[1].args[0])
        if not divisor:
            return numeric(pl.lit(None, dtype=pl.Int128), 1, 0)
        sign = 1 if divisor > 0 else -1
        return numeric(
            sign * a.numerator() * divisor.denominator,
            a.scale * abs(divisor.numerator),
            a.bound * divisor.denominator,
        )
    raise Unavailable("Nonconstant division")


def bindings(table, description, types=None):
    env = {}
    for name, d in description["fields"].items():
        kind = d["kind"]
        if kind == "literal":
            env[name] = Column(
                pl.lit(d["value"]),
                "bool" if isinstance(d["value"], bool) else "string",
                1,
                1 if isinstance(d["value"], bool) else 0,
            )
        elif kind == "null":
            typ = (types or {}).get(name, "number")
            env[name] = Column(
                pl.lit(
                    None,
                    dtype={
                        "number": pl.Int128,
                        "bool": pl.Boolean,
                        "string": pl.String,
                    }[typ],
                ),
                typ,
                1,
                0,
            )
        elif kind == "scaled":
            bound = largest(table[d["column"]])
            env[name] = numeric(pl.col(d["column"]), int(d["scale"]), bound)
        elif kind in ("string", "bool"):
            env[name] = Column(pl.col(d["column"]), kind, 1, 1 if kind == "bool" else 0)
        elif kind == "json_struct":
            env[name] = Column(pl.col(d["column"]).struct.json_encode(), "string", struct=d["column"])
        else:
            raise Unavailable("Per-row rational denominators")
    return env


def _plain_at_ready(compilation, summary, active, scales, time_scale, *, coalesce_output=True):
    """Columnar FINALIZE of a full-representation snapshot aggregate.

    ``active`` holds one Int128 column per registered field (``_s{i}`` in
    ``AGGREGATES[op.aggregate].fields`` order) per (group, span). The decoder
    is the registered ``finish``: count → n, count_all → rows, sum → s when
    n > 0, mean → s/n as an exact fraction, min/max → the extremum (NULL
    without a known value), stats → mean, weight n and both extrema;
    observed-domain groups without a known value are dropped.
    `coalesce_output=False` leaves adjacent rows of equal payload unmerged, as
    in `decode_observer`.
    """
    query, layout = compilation.query, compilation.layout
    op = query.ops[summary.at]
    fields = AGGREGATES[op.aggregate].fields
    index = {f: i for i, f in enumerate(fields)}
    if op.aggregate not in ("count", "count_all", "sum", "mean", "min", "max", "stats"):
        raise Unavailable("Plain snapshot finalize supports count/count_all/sum/mean/min/max/stats")
    col = lambda f: pl.col(f"_s{index[f]}")
    scaled = lambda f, column: {"kind": "scaled", "column": column, "scale": str(scales[index[f]])}
    columns = [pl.col("_t"), pl.col("_to")]
    out = {
        "$from": {"kind": "scaled", "column": "_t", "scale": str(time_scale)},
        "$to": {"kind": "scaled", "column": "_to", "scale": str(time_scale)},
    }
    value = None
    if op.aggregate == "count":
        value = col("n"); observed = col("n") > 0; out["value"] = scaled("n", "_value")
    elif op.aggregate == "count_all":
        value = col("rows"); observed = col("rows") > 0; out["value"] = scaled("rows", "_value")
    elif op.aggregate == "sum":
        value = pl.when(col("n") > 0).then(col("s")).otherwise(None); observed = col("n") > 0
        out["value"] = scaled("s", "_value")
    elif op.aggregate in ("min", "max"):
        value = col(op.aggregate); observed = value.is_not_null()
        out["value"] = scaled(op.aggregate, "_value")
    else:
        observed = col("n") > 0
    if value is not None:
        columns.append(value.alias("_value"))
    else:
        s_scale, n_scale = scales[index["s"]], scales[index["n"]]
        columns.append(pl.when(col("n") > 0).then(col("s") * pl.lit(n_scale, dtype=pl.Int128)).otherwise(None).cast(pl.String).alias("_value_n"))
        columns.append(pl.when(col("n") > 0).then(col("n") * pl.lit(s_scale, dtype=pl.Int128)).otherwise(None).cast(pl.String).alias("_value_d"))
        out["value"] = {"kind": "fraction", "numerator": "_value_n", "denominator": "_value_d"}
    if op.aggregate == "stats":
        columns.extend([col("n").alias("_weight"), col("min").alias("_min_value"), col("max").alias("_max_value")])
        out.update(weight=scaled("n", "_weight"), min_value=scaled("min", "_min_value"),
                   max_value=scaled("max", "_max_value"))
    if op.by != "all":
        columns.append(pl.col("_g").alias("_identity"))
        out[op.by] = {"kind": "string", "column": "_identity"}
    table = active
    if op.domain == "observed" and op.by != "all":
        table = table.filter(observed)
    table = table.select(columns)
    live = compilation.analysis.live[summary.end]
    fields_out = {n: d for n, d in out.items() if n in ("$from", "$to") or n in live}
    keep = [d["column"] for d in fields_out.values() if "column" in d] + [c for c in ("_value_n", "_value_d") if c in table.columns and "value" in live]
    table = table.select(keep)
    keys = ["_identity"] if op.by != "all" and "_identity" in table.columns else []
    temporary = not keys
    if temporary:
        table = table.with_columns(pl.lit("*").alias("_world"))
        keys = ["_world"]
    payload = [c for c in table.columns if c not in (*keys, "_t", "_to")]
    from .partial_columnar import coalesce_exact

    if coalesce_output:
        table = coalesce_exact(table, keys, payload, fields_out, from_column="_t", to_column="_to")
    if temporary:
        table = table.drop("_world")
    return table, {"records": {"fields": fields_out, "rows": table.height, "temporal": True, "state_width": 0, "has_state": False, "encoding": "intervals"}}


def _after(prefix, witnesses):
    """Interface at a prefix with the still-deferred gates."""
    return Interface(prefix, deferred=tuple(sorted(witnesses)))


def _resolver(join_inputs):
    # The binding object is callable (name, cells) -> records and may also
    # bin exact records columnar; hand the object itself to the kernels.
    return join_inputs


def _empty(compilation, node, prefix, witnesses, reason, trace, partial_frames=None):
    from .empty_leaf import complete_empty

    result = complete_empty(compilation, node, prefix=prefix, witnesses=witnesses or {},
                            partial_frames=partial_frames)
    if trace is not None:
        trace.update(actual_kernel=reason, python_record_rows=len(result.records))
        if partial_frames is not None:
            trace['columnar_partial_batch'] = True
    return result


def try_leaf(
    compilation,
    node,
    table,
    header,
    *,
    columnar_ready=False,
    initial_prefix=0,
    event_kernel="projected",
    trace=None,
    partial_frames=None,
    join_inputs=None,
    witnesses=None,
):
    """Return a Message, or None for the exact general backend."""
    from .algebra import infer
    if (table.height and initial_prefix and any(op.kind == 'transition' for op in compilation.query.ops)
            and infer(compilation.query)[0][initial_prefix].events and not node.children):
        from .scalar_kernels import continue_scalar
        from .ready_merge import ColumnarReady
        from .kernels import Message, query_id
        from .codec import decode_records
        ready = ColumnarReady(table, header['records'], witnesses or {})
        result = continue_scalar(compilation, node, ready, trace=trace)
        if result is None or columnar_ready:
            return result
        return Message(node.node, node.cells, query_id(compilation.query), compilation.layout.snapshot,
                       node.interface, decode_records(result.table, result.description), result.witnesses)
    if trace is not None:
        trace.update(requested_kernel=event_kernel, actual_kernel="native_pointwise")
    try:
        if node.children:
            raise Unavailable('nonleaf_input')
        if event_kernel not in {'projected', 'moments', 'moments_matched'}:
            raise Unavailable('Unknown native event kernel')
        if not table.height:
            return _empty(compilation, node, initial_prefix, witnesses, 'empty_input', trace, partial_frames)
        result = _leaf(
            compilation,
            node,
            table,
            header,
            columnar_ready=columnar_ready,
            initial_prefix=initial_prefix,
            event_kernel=event_kernel,
            trace=trace,
            partial_frames=partial_frames,
            join_inputs=join_inputs,
            witnesses=dict(witnesses or {}),
        )
        return result
    except Unavailable as error:
        if trace is not None:
            trace.update(actual_kernel="general_exact", fallback_reason=str(error))
        return None


def key_texts(keys):
    """The JSON text of each row's key struct, made once per run of equal keys. The rows of a history are ordered by
    key: a million windows of one leaf had 40,000 runs, and their texts one row at a time took an eighth of its time."""
    fields = keys.struct.unnest()
    new = fields.select(pl.any_horizontal(pl.col(c).ne_missing(pl.col(c).shift()) for c in fields.columns).alias("new"))["new"]
    new = new | (pl.int_range(0, new.len(), eager=True) == 0)
    encoded = lambda values: values.to_frame("k").select(pl.col("k").struct.json_encode()).to_series()
    if 4 * new.sum() > new.len():
        return encoded(keys)
    return encoded(keys.filter(new)).gather(new.cum_sum() - 1)


def _ready_table(table, env, required, schema, *, sorted_by=(), coalesce_output=True):
    """Materialize the demanded columns after selection, then coalesce once.

    `coalesce_output=False` leaves the selected rows as they are, for a
    consumer that gives the same result for any split of their intervals."""
    from vivace.core.comparison import canonicalize_step_timeline

    columns, fields = [], {}
    for i, name in enumerate(["$from", "$to", *sorted(required)]):
        value = env[name]
        column = f"_ready_{i}"
        expression = value.expression
        if value.kind == "number":
            expression = expression.cast(pl.Int64 if value.bound < 2**63 else pl.Int128)
            desc = {"kind": "scaled", "column": column, "scale": str(value.scale)}
        elif value.kind in ("string", "bool"):
            desc = {"kind": value.kind, "column": column}
            if value.struct is not None and isinstance(table, pl.DataFrame) and table.height >= 65_536:
                expression = pl.lit(key_texts(table[value.struct]))
        else:
            raise Unavailable("Ready field kind")
        fields[name] = desc
        columns.append(expression.alias(column))
    result = table.select(columns)
    if isinstance(result, pl.LazyFrame):
        result = result.collect()
    start, end = (fields[n]["column"] for n in ("$from", "$to"))
    scales = [int(fields[n]["scale"]) for n in ("$from", "$to")]
    if scales[0] != scales[1]:
        raise Unavailable("Different time scales")
    keys = [fields[schema.identity]["column"]] if schema.identity != "all" else []
    if not keys:
        result = result.with_columns(pl.lit("*").alias("_world"))
        keys = ["_world"]
    payload = [fields[n]["column"] for n in sorted(required) if n != schema.identity]
    if result.height and coalesce_output:
        from .coalesce import coalesce

        known = [*keys, start] if tuple(sorted_by) == (schema.identity, "$from") else ()
        result = coalesce(result, keys, payload, from_column=start, to_column=end, known_sorted_by=known)
    if schema.identity == "all":
        result = result.drop("_world")
    return result, {
        "fields": fields,
        "rows": result.height,
        "temporal": True,
        "state_width": 0,
        "has_state": False,
        "encoding": "intervals",
    }


def _leaf(
    compilation,
    node,
    table,
    header,
    *,
    columnar_ready=False,
    initial_prefix=0,
    event_kernel="projected",
    trace=None,
    partial_frames=None,
    join_inputs=None,
    witnesses=None,
):
    if event_kernel not in {"projected", "moments", "moments_matched"}:
        raise Unavailable("Unknown native event kernel")
    witnesses = dict(witnesses or {})
    query, layout = compilation.query, compilation.layout
    from .algebra import infer

    types = infer(query)[0][initial_prefix].types
    env = bindings(table, header["records"], types)
    sorted_by = header["records"].get("sorted_by", ())
    for name in compilation.analysis.live[initial_prefix]:
        if name not in env:
            raise NotAdmitted(
                "SOURCE_SCHEMA", "Required source field is absent: " + name
            )
        if (
            header["records"]["fields"][name]["kind"] != "null"
            and env[name].kind != types[name]
        ):
            raise NotAdmitted("SOURCE_SCHEMA", "Source field type differs: " + name)
    filters = []
    first = None
    for index, action in enumerate(node.actions):
        if action.rule == "READ":
            continue
        if action.rule in ("LIFT", "COMPLETE", "TRANSITION"):
            first = (index, action)
            break
        if action.rule == "DEFER":
            op = query.ops[action.at]
            for predicate in filters:
                table = table.filter(predicate)
            filters = []
            witness = evaluate(op.expression, env).expression.fill_null(False)
            if op.by == "all":
                found = frozenset({"*"}) if table.select(witness.any()).item() else frozenset()
            else:
                found = frozenset(
                    table.filter(witness).select(env[op.by].expression.alias("_w")).unique()["_w"].to_list()
                )
            witnesses[action.at] = witnesses.get(action.at, frozenset()) | found
            continue
        if action.rule == "WITNESS":
            from .side_witness import published

            op = query.ops[action.at]
            if env[op.by].kind != "string":
                raise Unavailable("Witness membership of a non-string identity")
            filters.append(env[op.by].expression.is_in(sorted(published(compilation, action.at))))
            continue
        if action.rule == "APPLY":
            op = query.ops[action.at]
            from .planner import contextual_infer, missing_axes

            if missing_axes(node.cells, contextual_infer(query, layout)[1][action.at], layout):
                raise NotAdmitted("INCOMPLETE_SCOPE", "Gate period/contribution scope is incomplete")
            allowed = witnesses.pop(action.at, frozenset())
            if op.by == "all":
                filters.append(pl.lit("*" in allowed))
            else:
                filters.append(env[op.by].expression.is_in(sorted(allowed)))
            continue
        if action.rule != "POINTWISE":
            raise Unavailable("Unexpected leaf action")
        op = query.ops[action.at]
        if op.kind == "select":
            filters.append(evaluate(op.expression, env).expression)
        elif op.kind == "map" and "value" in compilation.analysis.live[action.at + 1]:
            sorted_by = ()
            env["value"] = evaluate(op.expression, env)
        elif op.kind == "extend":
            sorted_by = ()
            env.update(
                {
                    name: evaluate(e, env)
                    for name, e in op.assignments
                    if name in compilation.analysis.live[action.at + 1]
                }
            )
        elif op.kind == "project":
            env = {name: env[name] for name in (*op.columns, "$from", "$to")}
    if (
        first is None
        or first[1].rule in ("COMPLETE", "TRANSITION")
        or query.ops[first[1].at].kind == "rank"
    ):
        from .algebra import infer
        from .codec import decode_records
        from .kernels import Message, query_id
        from .ready_merge import ColumnarReady

        # Fuse filtering with the demanded projection to avoid a full-width
        # filtered copy while the caller still holds the original input.
        selected = table.lazy()
        for predicate in filters:
            selected = selected.filter(predicate)
        prefix = first[1].at if first else node.interface.prefix
        # An interval join or a period gate whose consumers read no row
        # boundaries: its input and its output keep their pieces. The join
        # intersects pieces into pieces, and the gate keeps every row of a key
        # that has a witness row, so both pass a split form on. Each
        # coalescing pass orders the relation by key and start to merge
        # adjacent equal rows (none of the 0.91M input rows and 2.44M joined
        # rows of an h16 R6 key reducer: 0.89 s of its 1.44 s kernel; 0.46 s
        # of the 0.62 s kernel of an R2 first-stage task before its gate).
        split_free = first is not None and first[1].rule == "TRANSITION"
        if (first is not None and first[1].rule == "COMPLETE"
                and query.ops[prefix].kind in ("aligned_join", "gate")):
            from .coalesce import split_invariant_chain

            split_free = split_invariant_chain(query, prefix + 1, node.actions[first[0] + 1 :])
            if split_free and query.ops[prefix].kind == "aligned_join":
                from .native_join import primary_join_variant

                split_free = (join_inputs is not None
                              and primary_join_variant(compilation, prefix, join_inputs)[0] == "intersect")
        reduced, description = _ready_table(
            selected, env, compilation.analysis.live[prefix], infer(query)[0][prefix], sorted_by=sorted_by,
            coalesce_output=not split_free,
        )
        if not reduced.height and first is not None:
            return _empty(compilation, replace(node, actions=node.actions[first[0]:]),
                          prefix, witnesses, 'empty_after_filter', trace, partial_frames)
        if not reduced.height and trace is not None:
            trace['actual_kernel'] = 'empty_after_filter'
        if first is not None and first[1].rule == 'TRANSITION':
            from .transitions import from_ready
            return from_ready(compilation, node, reduced, description, first[0], first[1],
                              boundary_provided=header.get('transition_boundary', False),
                              columnar_ready=columnar_ready, trace=trace, join_inputs=_resolver(join_inputs))
        if first is not None and query.ops[prefix].kind=='rank':
            from .native_rank import complete_rank
            ranked=complete_rank(compilation,node,reduced,description,first[0],first[1],trace)
            if ranked is not None:
                return ranked
        if (
            first is not None
            and first[1].rule == "COMPLETE"
            and query.ops[prefix].kind == "gate"
        ):
            from .planner import contextual_infer, missing_axes

            if missing_axes(node.cells, contextual_infer(query, layout)[1][prefix], layout):
                raise NotAdmitted("INCOMPLETE_SCOPE", "Gate period/contribution scope is incomplete")
            op = query.ops[prefix]
            current = bindings(reduced, description, infer(query)[0][prefix].types)
            witness = evaluate(op.expression, current).expression
            if op.by == "all":
                kept = reduced if reduced.select(witness.fill_null(False).any()).item() else reduced.clear()
            else:
                column = description["fields"][op.by]
                if column["kind"] == "literal":
                    kept = reduced if reduced.select(witness.fill_null(False).any()).item() else reduced.clear()
                else:
                    keys = reduced.filter(witness.fill_null(False)).select(column["column"]).unique()
                    kept = reduced.join(keys, on=column["column"], how="semi")
            remaining = replace(node, actions=node.actions[first[0] + 1 :])
            if trace is not None:
                trace["native_gate"] = {"position": prefix, "rows": kept.height, "coalesced": not split_free}
            if kept.height:
                return _leaf(
                    compilation,
                    remaining,
                    kept,
                    {"records": {**description, "rows": kept.height}},
                    columnar_ready=columnar_ready,
                    initial_prefix=prefix + 1,
                    event_kernel=event_kernel,
                    trace=trace,
                    join_inputs=join_inputs,
                    witnesses=witnesses,
                )
            return _empty(compilation, remaining, prefix + 1, witnesses, 'empty_after_filter', trace, partial_frames)
        if (
            first is not None
            and first[1].rule == "COMPLETE"
            and query.ops[prefix].kind == "aligned_join"
        ):
            from .native_join import complete_join

            joined, after = complete_join(
                compilation, node, reduced, description, prefix, join_inputs, coalesce_output=not split_free
            )
            remaining = replace(node, actions=node.actions[first[0] + 1 :])
            if trace is not None:
                trace["native_join"] = {"position": prefix, "rows": joined.height, "coalesced": not split_free}
            if joined.height:
                return _leaf(
                    compilation,
                    remaining,
                    joined,
                    {"records": after},
                    columnar_ready=columnar_ready,
                    initial_prefix=prefix + 1,
                    event_kernel=event_kernel,
                    trace=trace,
                    join_inputs=join_inputs,
                    witnesses=witnesses,
                )
            return _empty(compilation, remaining, prefix + 1, witnesses, 'empty_after_filter', trace, partial_frames)
        if (
            first is not None
            and first[1].rule == "COMPLETE"
            and query.ops[prefix].kind == "lookup"
        ):
            from .planner import contextual_infer, missing_axes

            if missing_axes(
                node.cells, contextual_infer(query, layout)[1][prefix], layout
            ):
                raise NotAdmitted(
                    "INCOMPLETE_SCOPE", "Reference key scope is incomplete"
                )
            op = query.ops[prefix]
            current = bindings(reduced, description, infer(query)[0][prefix].types)
            refs = reduced.filter(evaluate(op.expression, current).expression)
            a, b, v = (
                description["fields"][name]["column"]
                for name in ("$from", "$to", "value")
            )
            if (
                refs.height
                and refs.sort(a).select((pl.col(a) < pl.col(b).shift(1)).any()).item()
            ):
                raise NotAdmitted(
                    "REFERENCE_IDENTITY", "Reference is not unique at this time"
                )
            refs = refs.filter(pl.col(v).is_not_null()).select(
                pl.col(a).alias("__ref_a"),
                pl.col(b).alias("__ref_b"),
                pl.col(v).alias("__ref_v"),
            )
            joined = (
                reduced.join_where(
                    refs, pl.col(a) < pl.col("__ref_b"), pl.col(b) > pl.col("__ref_a")
                )
                .with_columns(
                    pl.max_horizontal(a, "__ref_a").alias(a),
                    pl.min_horizontal(b, "__ref_b").alias(b),
                )
                .drop("__ref_a", "__ref_b")
            )
            after = {
                **description,
                "rows": joined.height,
                "fields": {
                    **description["fields"],
                    op.columns[0]: {
                        **description["fields"]["value"],
                        "column": "__ref_v",
                    },
                },
            }
            remaining = replace(node, actions=node.actions[first[0] + 1 :])
            if joined.height:
                return _leaf(
                    compilation,
                    remaining,
                    joined,
                    {"records": after},
                    columnar_ready=columnar_ready,
                    initial_prefix=prefix + 1,
                    event_kernel=event_kernel,
                    trace=trace,
                    join_inputs=join_inputs,
                    witnesses=witnesses,
                )
            return _empty(compilation, remaining, prefix + 1, witnesses, 'empty_after_filter', trace, partial_frames)
        if first is None and columnar_ready:
            return ColumnarReady(reduced, description, witnesses)
        records = decode_records(reduced, description)
        if first is None:
            return Message(
                node.node,
                node.cells,
                query_id(query),
                layout.snapshot,
                node.interface,
                records,
                witnesses,
            )
        return execute_node(
            compilation,
            replace(node, actions=node.actions[first[0] :]),
            initial=(_after(prefix, witnesses), records),
            inputs=_resolver(join_inputs),
            initial_witnesses=witnesses,
        )
    index, action = first
    summary = action.summary
    op = query.ops[action.at]
    if op.kind == "aligned_join":
        from .algebra import infer
        from .codec import decode_records
        from .kernels import Message, query_id
        from .native_join import bin_lift, finish_bin_table
        from .planner import contextual_infer, missing_axes, summary_axes
        from .ready_merge import ColumnarReady

        for predicate in filters:
            table = table.filter(predicate)
        reduced, description = _ready_table(
            table, env, compilation.analysis.live[action.at], infer(query)[0][action.at], sorted_by=sorted_by
        )
        state, state_description = bin_lift(compilation, node, reduced, description, action, join_inputs)
        remaining = node.actions[index + 1 :]
        if trace is not None:
            trace.update(actual_kernel="native_bin", native_bin_pieces=state.height)
        if not remaining:
            # The leaf ends at its LIFT: the state table is the message.
            if columnar_ready:
                return ColumnarReady(state, state_description, witnesses)
            return Message(node.node, node.cells, query_id(query), layout.snapshot,
                           Interface(summary.end, summary, deferred=tuple(sorted(witnesses))),
                           decode_records(state, state_description), witnesses)
        finalize_only = (
            len(remaining) == 1 and remaining[0].rule == "FINALIZE" and remaining[0].summary == summary
            and node.interface.summary is None
        )
        if finalize_only:
            needs = contextual_infer(query, layout)[1]
            if missing_axes(node.cells, summary_axes(summary, needs), layout):
                raise NotAdmitted("INCOMPLETE_SCOPE", "Required ownership is incomplete")
            ready = finish_bin_table(compilation, summary, state, state_description)
            ready.witnesses = witnesses
            if trace is not None:
                trace["actual_kernel"] = "native_bin_finish"
            if columnar_ready:
                return ready
            return Message(node.node, node.cells, query_id(query), layout.snapshot,
                           node.interface, decode_records(ready.table, ready.description), witnesses)
        return execute_node(
            compilation,
            replace(node, actions=remaining),
            initial=(Interface(summary.end, summary, deferred=tuple(sorted(witnesses))),
                     decode_records(state, state_description)),
            inputs=_resolver(join_inputs),
            initial_witnesses=witnesses,
        )
    if op.kind not in ("at", "fold"):
        raise Unavailable("Leaf aggregate kind")
    if summary not in compilation.analysis.summaries[action.at]:
        raise NotAdmitted(
            "UNCERTIFIED_STATE", "Leaf summary differs from query analysis"
        )
    for predicate in filters:
        table = table.filter(predicate)
    if not table.height:
        return _empty(compilation, replace(node, actions=node.actions[index:]),
                      action.at, witnesses, 'empty_after_filter', trace, partial_frames)
    # Active extrema are range extrema of the projected event kernel; the moment
    # kernels carry no ordered atoms, so every other route keeps the heap backend.
    extrema = (
        op.kind == "at"
        and op.aggregate in ("min", "max", "stats")
        and not summary.functional
        and (summary.observation is None or bool(summary.observation.projection.atoms))
    )
    if extrema and event_kernel != "projected":
        raise Unavailable("Active extrema use heap backend")
    value = env.get("value", numeric(pl.lit(None, dtype=pl.Int128), 1, 0))
    t0, t1 = env["$from"], env["$to"]
    # Dense scalar-domain aggregates also emit empty observation intervals at
    # public window cuts. Those cuts need exact representation even when no
    # source row starts or ends there.
    time_scale = lcm(t0.scale, t1.scale, *(t.denominator for t in layout.cuts))
    time_bound = max(
        t0.bound * (time_scale // t0.scale),
        t1.bound * (time_scale // t1.scale),
        *(abs(int(t * time_scale)) for t in layout.cuts),
    )
    if time_scale >= 2**126 or time_bound >= 2**126:
        raise Unavailable("Time coordinates exceed the exact integer range")
    time_dtype = pl.Int64 if time_bound < 2**63 else pl.Int128

    def time_column(column):
        factor = time_scale // column.scale
        if factor == 1:
            return column.expression.cast(time_dtype)
        return (column.numerator() * factor).cast(time_dtype)

    start, end = time_column(t0), time_column(t1)
    if op.aggregate == "support_bounds":
        # Clock extrema use the time scale, independent of payload and NULLs.
        value = numeric(pl.lit(1, dtype=pl.Int128), time_scale, time_bound)
    at_bound = (
        max(1, value.bound) ** (2 if op.aggregate == "variance" else 1) * table.height
    )
    arithmetic_dtype = pl.Int64 if op.kind == "at" and at_bound < 2**63 else pl.Int128
    value_dtype = arithmetic_dtype
    if summary.functional:
        value_dtype = arithmetic_dtype = pl.Int128
    elif event_kernel == "moments_matched":
        arithmetic_dtype = pl.Int128
    if value.kind not in ("number", "bool"):
        raise Unavailable("Nonnumeric aggregate input")
    group = pl.lit("*") if op.by == "all" else env[op.by].expression
    table = table.select(
        group.alias("_g"),
        start.alias("_a"),
        end.alias("_b"),
        value.expression.cast(value_dtype).alias("_v"),
    )
    if trace is not None:
        trace['source_value_dtype'] = str(table.schema['_v'])
    if summary.functional:
        if trace is not None:
            trace.update(actual_kernel="functional", arithmetic_dtype=str(arithmetic_dtype))
        domain = [
            (layout.cuts[t], layout.cuts[t + 1])
            for t in sorted({t for k, t in node.cells})
        ]
        if not domain:
            domain = [(layout.cuts[0], layout.cuts[-1])]
        records = summary.functional.lift_table(table, value.scale, time_scale, domain)
        return execute_node(
            compilation,
            replace(node, actions=node.actions[index + 1 :]),
            initial=(Interface(summary.end, summary, deferred=tuple(sorted(witnesses))), records),
            inputs=_resolver(join_inputs),
            initial_witnesses=witnesses,
        )
    native_pr = summary.observation.projection if summary.observation else None
    if native_pr is None and set(AGGREGATES[op.aggregate].fields) <= {"s", "n", "rows", "min", "max"}:
        from .symbolic import Projection

        # The full state in registered field order: additive moments, then the
        # extrema as ordered atoms (e.g. stats = s, n, lo, hi).
        fields = AGGREGATES[op.aggregate].fields
        names = tuple(f for f in fields if f not in ("min", "max"))
        ordered = tuple(f for f in fields if f in ("min", "max"))
        if fields == names + ordered:
            native_pr = Projection(
                names,
                tuple(tuple(F(a == b) for b in names) for a in names),
                tuple("lo" if f == "min" else "hi" for f in ordered),
                (),
                presence=False,
            )
    if native_pr is not None:
        if op.kind == "at" and event_kernel == "projected":
            from .projected_events import projected_event_records

            spans = tuple(
                (layout.cuts[t], layout.cuts[t + 1])
                for t in sorted({t for _, t in node.cells})
            )
            remaining = node.actions[index + 1 :]
            finalize_here = (
                remaining
                and remaining[0].rule == "FINALIZE"
                and remaining[0].summary == summary
                and partial_frames is None
            )
            if finalize_here:
                from .partial_columnar import decode_observer, split_invariant_consumer
                from .planner import contextual_infer, missing_axes, summary_axes

                whole = not split_invariant_consumer(compilation, summary, remaining[1:])
                needs = contextual_infer(query, layout)[1]
                if missing_axes(node.cells, summary_axes(summary, needs), layout):
                    raise NotAdmitted("INCOMPLETE_SCOPE", "Required ownership is incomplete")
                frame = projected_event_records(
                    table, native_pr, value_scale=value.scale, value_bound=value.bound,
                    time_scale=time_scale, spans=spans, by=op.by, trace=trace, partial_frames="frame",
                )
                if frame is not None:
                    try:
                        active, bounds, scales = frame
                        if summary.observation is not None:
                            ready, header = decode_observer(
                                compilation, summary, active, scales, time_scale, bounds, coalesce_output=whole
                            )
                        else:
                            ready, header = _plain_at_ready(
                                compilation, summary, active, scales, time_scale, coalesce_output=whole
                            )
                    except Unavailable as error:
                        ready = None
                        if trace is not None:
                            trace["projected_finalize_fallback"] = str(error)
                    if ready is not None:
                        from .ready_merge import ColumnarReady

                        if trace is not None:
                            trace["actual_kernel"] = "projected_finalize"
                        after = replace(node, actions=remaining[1:])
                        if not remaining[1:]:
                            if columnar_ready:
                                return ColumnarReady(ready, header["records"], witnesses)
                            from .codec import decode_records as _decode
                            from .kernels import Message, query_id
                            return Message(node.node, node.cells, query_id(query), layout.snapshot,
                                           node.interface, _decode(ready, header["records"]), witnesses)
                        if ready.height:
                            try:
                                return _leaf(
                                    compilation, after, ready, header, columnar_ready=columnar_ready,
                                    initial_prefix=summary.end, event_kernel=event_kernel, trace=trace,
                                    join_inputs=join_inputs, witnesses=dict(witnesses),
                                )
                            except Unavailable as error:
                                # The finalized relation is exact; continue the
                                # suffix in the rational kernels from here.
                                if trace is not None:
                                    trace["projected_finalize_suffix_fallback"] = str(error)
                                from .codec import decode_records as _decode

                                return execute_node(
                                    compilation, after,
                                    initial=(_after(summary.end, witnesses), _decode(ready, header["records"])),
                                    inputs=_resolver(join_inputs), initial_witnesses=witnesses,
                                )
                        return execute_node(
                            compilation, after, initial=(_after(summary.end, witnesses), []),
                            inputs=_resolver(join_inputs), initial_witnesses=witnesses,
                        )
            if columnar_ready and partial_frames is None and not node.actions[index + 1 :]:
                # The partial ends at its LIFT: leave as a state table so the
                # parent merges it columnar, without Python records.
                frame = projected_event_records(
                    table, native_pr, value_scale=value.scale, value_bound=value.bound,
                    time_scale=time_scale, spans=spans, by=op.by, trace=trace, partial_frames="table",
                )
                if frame is not None:
                    from .ready_merge import ColumnarReady

                    state, description = frame
                    if trace is not None:
                        trace.update(actual_kernel="projected_state_table", python_record_rows=0,
                                     post_native_coalescing_rows=state.height)
                    return ColumnarReady(state, description, witnesses)
            records = projected_event_records(
                table,
                native_pr,
                value_scale=value.scale,
                value_bound=value.bound,
                time_scale=time_scale,
                spans=spans,
                by=op.by,
                trace=trace,
                partial_frames=partial_frames if not node.actions[index + 1 :] else None,
            )
            if records is not None:
                if trace is not None:
                    trace['actual_kernel'] = "projected"
                return execute_node(
                    compilation,
                    replace(node, actions=node.actions[index + 1 :]),
                    initial=(Interface(summary.end, summary, deferred=tuple(sorted(witnesses))), records),
                    inputs=_resolver(join_inputs),
                    initial_witnesses=witnesses,
                )
    if extrema:
        raise Unavailable("Active extrema use heap backend")
    if summary.observation:
        pr = summary.observation.projection
        needed = (
            {v for row in pr.basis for v, c in zip(pr.names, row) if c}
            | set(pr.supports)
            | set(pr.atoms)
        )
    else:
        needed = {STATE_COMPONENTS[name].moment for name in AGGREGATES[op.aggregate].fields}
    needed |= {"n", "rows"}
    if trace is not None:
        trace.update(actual_kernel="moments", arithmetic_dtype=str(arithmetic_dtype),
                     source_rows=table.height, native_state_coalescing=False)
    if "min" in needed:
        needed.add("lo")
    if "max" in needed:
        needed.add("hi")
    weight = (
        pl.lit(1, dtype=arithmetic_dtype)
        if op.kind == "at"
        else (pl.col("_b").cast(pl.Int128) - pl.col("_a").cast(pl.Int128))
    )
    if op.kind == "at":
        max_weight = 1
    elif time_dtype == pl.Int64 and time_bound < 2**62:
        # Both endpoints lie within 2**62, so their difference fits Int64.
        max_weight = table.select((pl.col("_b") - pl.col("_a")).max()).item()
    else:
        max_weight = table.select(weight.max()).item()
    bound = (table.height * max_weight if op.aggregate == "support_bounds" else
        max(1, value.bound) ** (2 if "q" in needed else 1) * table.height * max_weight
    )
    if bound >= 2**126:
        raise Unavailable("Aggregate bound exceeds Int128")
    working = {
        "n": pl.when(pl.col("_v").is_not_null()).then(weight).otherwise(0),
        "rows": weight,
    }
    if "s" in needed:
        working["s"] = pl.col("_v").fill_null(0) * weight
    if "q" in needed:
        working["q"] = pl.col("_v").fill_null(0) * pl.col("_v").fill_null(0) * weight
    if op.kind == "at":
        phase_started = perf_counter()
        if trace is not None:
            trace.update(source_event_rows=2*table.height, accumulator_columns=list(working))
        enters = table.select(
            "_g", pl.col("_a").alias("_t"), *[e.alias(k) for k, e in working.items()]
        )
        exits = table.select(
            "_g",
            pl.col("_b").alias("_t"),
            *[
                (e * pl.lit(-1, dtype=arithmetic_dtype)).alias(k)
                for k, e in working.items()
            ],
        )
        events = pl.concat([enters, exits])
        if op.by == "all":
            times = {layout.cuts[t] * time_scale for unit, t in node.cells} | {
                layout.cuts[t + 1] * time_scale for unit, t in node.cells
            }
            extra = pl.DataFrame(
                {
                    "_g": ["*"] * len(times),
                    "_t": [int(t) for t in sorted(times)],
                    **{k: [0] * len(times) for k in working},
                },
                schema=events.schema,
            )
            events = pl.concat([events, extra])
        events = events.group_by("_g", "_t").agg(
            [pl.col(k).sum() for k in working]
        ).sort("_g", "_t")
        if trace is not None:
            trace['moment_event_sort_seconds'] = perf_counter()-phase_started
            trace['accumulator_dtypes'] = {k:str(events.schema[k]) for k in working}
        phase_started = perf_counter()
        reduced = events.with_columns(
            [pl.col(k).cum_sum().over("_g").alias(k) for k in working]
        )
        reduced = reduced.with_columns(
            pl.col("_t").shift(-1).over("_g").alias("_to")
        ).filter(pl.col("_to").is_not_null())
        if op.by != "all":
            reduced = reduced.filter(pl.col("rows") > 0)
        else:
            spans = {
                (layout.cuts[t] * time_scale, layout.cuts[t + 1] * time_scale)
                for unit, t in node.cells
            }
            reduced = reduced.filter(
                pl.any_horizontal(
                    [
                        (pl.col("_t") >= int(a)) & (pl.col("_to") <= int(b))
                        for a, b in spans
                    ]
                )
            )
        weight_scale = 1
        if trace is not None:
            trace.update(endpoint_rows=events.height, pre_coalescing_rows=reduced.height,
                         moment_sweep_seconds=perf_counter()-phase_started)
    else:
        from vivace.carriers.duration_partials import weighted_moments_lazy

        moments = tuple(working) + tuple(k for k in ("lo", "hi") if k in needed)
        # One group (`by: all`) is a plain aggregation of the nonempty table:
        # no group key is hashed per row.
        group_columns = [] if op.by == "all" else ["_g"]
        # Every per-row product is bounded by |value| (squared for q) times the
        # longest weight; when that fits Int64 the products are formed in
        # Int64 and widened to Int128 only for the group sums, whose bound was
        # checked above. The result is the same exact integer either way.
        per_row = max(1, value.bound) ** (2 if "q" in needed else 1) * max(1, int(max_weight))
        narrow = per_row < 2**63 and time_dtype == pl.Int64 and value.bound < 2**63
        if op.aggregate == "support_bounds":
            reduced = table.lazy().group_by("_g").agg(
                weight.sum().alias("n"), weight.sum().alias("rows"),
                *([pl.col("_a").min().alias("lo")] if "lo" in needed else []),
                *([pl.col("_b").max().alias("hi")] if "hi" in needed else []),
            )
            narrow = False
        elif narrow:
            reduced = weighted_moments_lazy(
                table.lazy().with_columns(pl.col("_v").cast(pl.Int64)),
                value_column="_v",
                weight=pl.col("_b") - pl.col("_a"),
                group_columns=group_columns,
                moments=moments,
                sum_dtype=pl.Int128,
            )
        else:
            reduced = weighted_moments_lazy(
                table.lazy(),
                value_column="_v",
                weight=weight,
                group_columns=group_columns,
                moments=moments,
            )
        if op.by == "all" and op.aggregate != "support_bounds":
            reduced = reduced.select(pl.lit("*").alias("_g"), pl.all())
        reduced = reduced.sort("_g").collect(engine="streaming")
        if trace is not None:
            trace["arithmetic_dtype"] = "Int64->Int128" if narrow else str(arithmetic_dtype)
        weight_scale = time_scale
        if columnar_ready and partial_frames is None:
            from .scalar_kernels import try_fold
            columnar = try_fold(compilation, node, index, reduced, value.scale, weight_scale,
                                trace=trace, witnesses=witnesses)
            if columnar is not None:
                return columnar
        if partial_frames is not None and not node.actions[index + 1 :]:
            # The batch accumulator merges reduced moment frames columnar and
            # builds records once at finish; the empty message marks the batch.
            from .kernels import Message, query_id

            partial_frames.append(
                {"kind": "fold_moments", "frame": reduced, "value_scale": value.scale, "weight_scale": weight_scale,
                 "moments": list(working), "order": [k for k in ("lo", "hi") if k in needed],
                 "by": op.by}
            )
            if trace is not None:
                trace.update(python_record_rows=0, columnar_partial_batch=True)
            return Message(node.node, node.cells, query_id(query), layout.snapshot,
                           Interface(summary.end, summary, deferred=tuple(sorted(witnesses))), [], witnesses)
    if op.kind == "at" and event_kernel == "moments_matched" and native_pr is not None:
        from .projected_events import moment_wire_records
        records = moment_wire_records(reduced, native_pr, value_scale=value.scale,
                                      time_scale=time_scale, by=op.by, trace=trace)
        if records is not None:
            if trace is not None:
                trace['actual_kernel'] = "moments_matched"
            return execute_node(compilation, replace(node, actions=node.actions[index + 1:]),
                                initial=(Interface(summary.end, summary, deferred=tuple(sorted(witnesses))), records),
                                inputs=_resolver(join_inputs), initial_witnesses=witnesses)
    phase_started = perf_counter()
    records = []
    for row in reduced.iter_rows(named=True):
        m = {
            "s": F(row.get("s", 0), value.scale * weight_scale),
            "q": F(row.get("q", 0), value.scale**2 * weight_scale),
            "n": F(row["n"], weight_scale),
            "rows": F(row["rows"], weight_scale),
            "lo": F(row["lo"], value.scale) if row.get("lo") is not None else None,
            "hi": F(row["hi"], value.scale) if row.get("hi") is not None else None,
            "p": row["rows"] > 0,
        }
        records.append(
            Record(
                F(row["_t"], time_scale) if op.kind == "at" else None,
                F(row["_to"], time_scale) if op.kind == "at" else None,
                {
                    **({op.by: row["_g"]} if op.by != "all" else {}),
                    "__state__": encode_moments(summary, query, m),
                },
            )
        )
    initial = (Interface(summary.end, summary, deferred=tuple(sorted(witnesses))), records)
    if trace is not None:
        trace.update(python_record_rows=len(records), post_native_coalescing_rows=None,
                     python_record_seconds=perf_counter()-phase_started)
    return execute_node(
        compilation, replace(node, actions=node.actions[index + 1 :]), initial=initial,
        inputs=_resolver(join_inputs), initial_witnesses=witnesses,
    )
