"""Columnar merge of full fold/at moment partials before the certified FINALIZE.

A root whose children carry the *full* representation of one registered
aggregate (count, count_all, sum, mean, variance, min, max, stats) receives one
state tuple per (group, time span) from every child. The general executor
decodes every child row into Python Fractions, then combines them group by
group. Here the same combine law runs on the columnar partial tables: additive
coordinates are rescaled to a common exact integer scale and summed with
Int128 arithmetic, order coordinates take min/max, and only the merged rows
become records for the unchanged `finish` decoder and the remaining actions.

Preconditions are checked structurally; anything outside them returns None so
the general exact path runs. The merged records are the same multiset the
general path would produce after `merge_partial`, so every continuation result
is preserved.
"""
from dataclasses import replace
from fractions import Fraction as F
from math import lcm
from time import perf_counter

import polars as pl

from .algebra import AGGREGATES, STATE_COMPONENTS, NotAdmitted, Record, expr, field, lit
from .fast import Unavailable
from .kernels import Message, validate_messages, execute_node, named, query_id
from .planner import Interface, contextual_infer, missing_axes, summary_axes
from .serde import decode

ADDITIVE = {"s", "n", "q", "rows"}
# Order coordinates: registered aggregate fields and observer atoms.
ORDER = {"min": "lo", "max": "hi", "lo": "lo", "hi": "hi"}


def _scaled_column(table, desc):
    kind = desc.get("kind")
    if kind == "null":
        return None, 1
    if kind != "scaled":
        raise Unavailable("Partial coordinate needs exact scaled integers")
    scale = int(desc["scale"])
    if scale <= 0 or scale >= 2**126:
        raise Unavailable("Unrepresentable coordinate scale")
    column = table[desc["column"]]
    if not column.dtype.is_integer():
        raise Unavailable("Partial coordinate column is not integral")
    return column.cast(pl.Int128), scale


def _bound(column):
    if column is None or column.null_count() == column.len():
        return 0
    return max(abs(int(column.min())), abs(int(column.max())))


def _linear_column(poly, projection, env, scales):
    """A linear polynomial over basis coordinates and order atoms as an exact scaled column."""
    from .symbolic import coordinates, is_linear
    from .fast import evaluate

    if not is_linear(poly):
        raise Unavailable("Nonlinear observer output keeps the exact finalize")
    constant = sum(c for powers, c in poly if not powers)
    basis_terms = tuple((powers, c) for powers, c in poly if powers and powers[0] not in projection.atoms)
    atom_terms = tuple((powers, c) for powers, c in poly if powers and powers[0] in projection.atoms)
    result = lit(constant)
    for i, c in enumerate(coordinates(basis_terms, projection.names, projection.basis) if basis_terms else ()):
        if c:
            result = expr("add", result, expr("mul", lit(c), field(f"b{i}")))
    for powers, c in atom_terms:
        result = expr("add", result, expr("mul", lit(c), field(powers[0])))
    return evaluate(result, env)


def try_scalar_finalize(compilation, summary, merged_frame, kinds, scales, by, trace):
    """Columnar FINALIZE of a fold observer program: exact fractions for ratios,
    scaled integers for constant-denominator outputs, guards as NULL masks."""
    from .fast import Column, evaluate, numeric
    from .ready_merge import ColumnarReady

    program = summary.observation
    if program is None or summary.representation != "observation":
        return None
    projection = program.projection
    if projection.cap is not None or projection.supports:
        return None
    query = compilation.query
    op = query.ops[summary.at]
    schemas, _ = contextual_infer(query, compilation.layout)
    schema = schemas[summary.end]
    if schema.kind == "timeline":
        return None
    env = {}
    names = [n for n, _ in kinds]
    for name, kind in kinds:
        if kind == "additive":
            env[name] = numeric(pl.col(f"__{name}"), scales[name], _bound(merged_frame[f"__{name}"]))
        elif kind in ("lo", "hi"):
            env[name] = numeric(pl.col(f"__{name}"), scales[name], _bound(merged_frame[f"__{name}"]))
        else:
            env[name] = Column(pl.col(f"__{name}"), "bool", 1, 1)
    # Alias atoms by their projection names (lo/hi) for polynomial terms.
    for atom in projection.atoms:
        if atom not in env:
            return None
    if by != "all":
        env[by] = Column(pl.col("__group"), "string")

    def positive(e):
        name = e.args[0].args[0]
        if name == "n" and projection.atoms:
            return pl.col(f"__{projection.atoms[0]}").is_not_null()
        return _linear_column(((( (name,), F(1)),)), projection, env, scales).expression > 0

    def lower(e):
        """Return (kind, payload): ('scaled', Column) | ('fraction', (num Column, den Column)) | ('bool'|'string', Column); guards wrap masks."""
        if e.op == "guard":
            mask = positive(e.args[0]) if e.args[0].op == "positive" else None
            if mask is None:
                raise Unavailable("Unsupported guard")
            kind, payload = lower(e.args[1])
            if kind == "fraction":
                num, den = payload
                return kind, (replace(num, expression=pl.when(mask).then(num.expression).otherwise(None)), den)
            return kind, replace(payload, expression=pl.when(mask).then(payload.expression).otherwise(None))
        if e.op == "ratio":
            numerator, denominator = e.args
            num = _linear_column(numerator, projection, env, scales)
            if any(p for p, c in denominator):
                den = _linear_column(denominator, projection, env, scales)
                return "fraction", (num, den)
            constant = sum(c for p, c in denominator)
            if constant.denominator != 1 or constant <= 0:
                raise Unavailable("Non-integral constant denominator")
            return "scaled", replace(num, scale=num.scale * int(constant))
        if e.op == "poly":
            return "scaled", _linear_column(e.args[0], projection, env, scales)
        if e.op == "field":
            col = env.get(e.args[0])
            if col is None:
                raise Unavailable("Unbound output field")
            return col.kind if col.kind != "number" else "scaled", col
        if e.op == "lit":
            v = e.args[0]
            if isinstance(v, bool):
                return "bool", Column(pl.lit(v), "bool", 1, 1)
            if isinstance(v, str):
                return "string", Column(pl.lit(v), "string", 1, 0)
            return "scaled", numeric(pl.lit(int(F(v).numerator), dtype=pl.Int128), int(F(v).denominator), abs(int(F(v).numerator)))
        raise Unavailable("Observer output op " + e.op)

    def predicate_mask(e):
        if e.op == "all_guards":
            masks = [predicate_mask(a).fill_null(False) for a in e.args]
            return pl.all_horizontal(masks) if masks else pl.lit(True)
        if e.op == 'guard':
            # An undefined numeric result makes its comparison unknown.
            # Preserve that NULL through NOT/OR before the final WHERE mask.
            return pl.when(predicate_mask(e.args[0]).fill_null(False)).then(predicate_mask(e.args[1])).otherwise(None)
        if e.op == "positive":
            return positive(e)
        if e.op in ('eq', 'ne', 'lt', 'le', 'gt', 'ge'):
            left_kind, left = lower(e.args[0])
            right_kind, right = lower(e.args[1])
            if left_kind not in ('scaled', 'string', 'bool') or right_kind not in ('scaled', 'string', 'bool'):
                raise Unavailable('Varying-denominator predicate keeps exact scalar evaluation')
            return evaluate(expr(e.op, field('_left'), field('_right')), {'_left': left, '_right': right}).expression
        if e.op in ('and', 'or'):
            left, right = predicate_mask(e.args[0]), predicate_mask(e.args[1])
            return left & right if e.op == 'and' else left | right
        if e.op == 'not':
            return ~predicate_mask(e.args[0])
        raise Unavailable("Unsupported observer predicate " + e.op)

    try:
        if not hasattr(program, "predicates"):
            # Moments-encoded finite mean programs carry no predicate list;
            # the exact fold path evaluates them.
            raise Unavailable("Observer program without predicates")
        admitted = pl.lit(True)
        for e in program.predicates:
            admitted = admitted & predicate_mask(e).fill_null(False)
        columns, fields = [], {}
        live = sorted(compilation.analysis.live[summary.end])
        outputs = dict(program.outputs)
        for index, name in enumerate(live):
            if name not in outputs:
                raise Unavailable("Output missing from the observer program")
            kind, payload = lower(outputs[name])
            physical = f"_out{index}"
            if kind == "fraction":
                num, den = payload
                # value = (num/s_num) / (den/s_den) = (num*s_den) / (den*s_num)
                if num.bound * den.scale >= 2**126 or den.bound * num.scale >= 2**126:
                    raise Unavailable("Fraction output exceeds Int128")
                n_expr = (num.numerator() * pl.lit(den.scale, dtype=pl.Int128))
                d_expr = (den.numerator() * pl.lit(num.scale, dtype=pl.Int128))
                zero = d_expr == 0
                columns.append(pl.when(zero).then(None).otherwise(n_expr).cast(pl.String).alias(physical + "_n"))
                columns.append(pl.when(zero).then(None).otherwise(d_expr).cast(pl.String).alias(physical + "_d"))
                fields[name] = {"kind": "fraction", "numerator": physical + "_n", "denominator": physical + "_d"}
            elif kind == "scaled":
                columns.append(payload.numerator().alias(physical))
                fields[name] = {"kind": "scaled", "column": physical, "scale": str(payload.scale)}
            else:
                columns.append(payload.expression.alias(physical))
                fields[name] = {"kind": kind, "column": physical}
        present = pl.col("__present") if projection.presence else pl.lit(True)
        table = merged_frame.filter((present & admitted).fill_null(False)).select(columns)
        if schema.identity != "all" and fields[schema.identity]["kind"] == "string":
            from .scalar_kernels import repeats
            if repeats(table[fields[schema.identity]["column"]]):
                raise NotAdmitted("OUTPUT_IDENTITY", "Finalized scalar identity is duplicated")
        # Observed-domain groups with no known value are dropped by the exact decoder.
        if op.domain == "observed" and op.by != "all" and "value" in fields:
            f = fields["value"]
            probe = pl.col(f["numerator"]) if f["kind"] == "fraction" else pl.col(f["column"])
            table = table.filter(probe.is_not_null())
    except Unavailable as error:
        trace["native_fold_finalize_fallback_reason"] = str(error)
        return None
    description = {"fields": fields, "rows": table.height, "temporal": False, "state_width": 0, "has_state": False, "encoding": "intervals"}
    trace["native_fold_actual"] = "columnar_moment_merge_and_finalize"
    return ColumnarReady(table, description)


def _coordinate_kinds(summary, op):
    """(name, kind) per state coordinate: additive, lo, hi or flag; None if unsupported."""
    if summary.representation == "full":
        if op.aggregate not in AGGREGATES:
            return None
        kind = {"add":"additive", "min":"lo", "max":"hi", "or":"flag"}
        return [(f, kind[STATE_COMPONENTS[f].merge]) for f in AGGREGATES[op.aggregate].contract.fields]
    if summary.representation == "observation" and summary.observation is not None:
        projection = summary.observation.projection
        kind = {"add":"additive", "min":"lo", "max":"hi", "or":"flag"}
        return [(f,kind[law]) for f,law in zip(projection.fields,projection.merge_laws)]
    return None


def try_fold_merge(compilation, node, store, references, *, trace):
    if not node.children:
        return None
    summary = node.children[0].interface.summary
    consumer = next(((i, a) for i, a in enumerate(node.actions) if a.rule != "MERGE"), None)
    # Either a pure MERGE node that forwards the merged partial state, or a
    # node whose first consumer is the certified FINALIZE of that state.
    if (
        summary is None
        or summary.functional
        or (consumer is not None and (consumer[1].rule != "FINALIZE" or consumer[1].summary != summary))
        or (consumer is None and node.interface != node.children[0].interface)
        or any(c.interface != node.children[0].interface for c in node.children)
    ):
        return None
    query, layout = compilation.query, compilation.layout
    op = query.ops[summary.at]
    if op.kind not in ("fold", "at", "reduce"):
        return None
    kinds = _coordinate_kinds(summary, op)
    if kinds is None:
        return None
    cap = summary.observation.projection.cap if summary.observation is not None else None
    schemas, needs = contextual_infer(query, layout)
    if schemas[summary.end].kind == "timeline":
        # Snapshot aggregates merge per time span; the general segment merge
        # remains authoritative for interval-valued partial states.
        return None
    if consumer is not None and missing_axes(node.cells, summary_axes(summary, needs), layout):
        return None
    if len(references) != len(node.children):
        raise NotAdmitted("COMPLETION_SET", "Missing partial contributor")
    began = perf_counter()
    pairs = store.read_tables(references)
    trace["native_fold_read_seconds"] = perf_counter() - began
    headers = [h for _, h in pairs]
    skeletons = [
        Message(h["owner"], decode(h["cells"]), h["query_id"], h["snapshot"], decode(h["interface"]), [])
        for h in headers
    ]
    validate_messages(node, skeletons, query, layout)
    witnesses = {}
    if op.kind == 'reduce':
        from .codec import header_witnesses
        from .kernels import merge_witnesses
        for message,header in zip(skeletons,headers):
            message.witnesses=header_witnesses(header)
        witnesses=merge_witnesses(skeletons)
    by = op.by
    names = [n for n, _ in kinds]
    try:
        scales = {name: 1 for name in names}
        parts = []
        for table, header in pairs:
            desc = header["records"]
            if table.height == 0:
                continue
            if desc.get("temporal") or desc.get("encoding") == "state_changes":
                raise Unavailable("Temporal or event-encoded partial keeps the general merge")
            if int(desc.get("state_width", 0)) != len(kinds) or not desc.get("has_state"):
                raise Unavailable("State width differs from the registered representation")
            columns, own = {}, {}
            for i, (name, kind) in enumerate(kinds):
                field_desc = desc["fields"][f"$s{i}"]
                if kind == "flag":
                    if field_desc["kind"] == "literal" and isinstance(field_desc["value"], bool):
                        columns[name] = pl.Series(f"__{name}", [field_desc["value"]] * table.height, dtype=pl.Boolean)
                    elif field_desc["kind"] == "bool":
                        columns[name] = table[field_desc["column"]].cast(pl.Boolean).fill_null(False).alias(f"__{name}")
                    else:
                        raise Unavailable("Flag coordinate needs Boolean encoding")
                    own[name] = 1
                    continue
                column, scale = _scaled_column(table, field_desc)
                columns[name] = column
                own[name] = scale
                scales[name] = lcm(scales[name], scale)
                if scales[name].bit_length() > 120:
                    raise Unavailable("Common scale exceeds Int128")
            if by != "all":
                group_desc = desc["fields"].get(by)
                if group_desc is None:
                    raise Unavailable("Partial rows lack the grouping identity")
                if group_desc["kind"] == "literal":
                    group = pl.Series("__group", [str(group_desc["value"])] * table.height, dtype=pl.String)
                elif group_desc["kind"] == "string":
                    group = table[group_desc["column"]].cast(pl.String).alias("__group")
                else:
                    raise Unavailable("Unsupported group representation")
                if group.null_count():
                    raise NotAdmitted("GROUP_DOMAIN", "Partial group identity is NULL")
            else:
                group = pl.Series("__group", ["*"] * table.height, dtype=pl.String)
            parts.append((group, columns, own))
        merged = []
        if parts:
            frames = []
            for group, columns, own in parts:
                series = [group]
                for name, kind in kinds:
                    column = columns[name]
                    if kind == "flag":
                        series.append(column)
                        continue
                    if column is None:
                        series.append(pl.Series(f"__{name}", [None] * group.len(), dtype=pl.Int128))
                        continue
                    factor = scales[name] // own[name]
                    if factor > 1:
                        if _bound(column) * factor >= 2**126:
                            raise Unavailable("Rescaled coordinate exceeds Int128")
                        column = (
                            pl.DataFrame({"v": column})
                            .select(pl.col("v") * pl.lit(factor, dtype=pl.Int128))["v"]
                        )
                    series.append(column.alias(f"__{name}"))
                frames.append(pl.DataFrame(series))
            table = pl.concat(frames, how="vertical")
            aggregations = []
            for name, kind in kinds:
                col = pl.col(f"__{name}")
                if kind == "additive":
                    if table[f"__{name}"].null_count():
                        raise NotAdmitted("STATE_SCHEMA", "Additive coordinate is NULL")
                    if table.height * (_bound(table[f"__{name}"]) + 1) >= 2**126:
                        raise Unavailable("Additive accumulator bound exceeds Int128")
                    aggregations.append(col.sum().alias(f"__{name}"))
                elif kind == "lo":
                    aggregations.append(col.min().alias(f"__{name}"))
                elif kind == "hi":
                    aggregations.append(col.max().alias(f"__{name}"))
                else:
                    aggregations.append(col.any().alias(f"__{name}"))
            merged_frame = table.group_by("__group", maintain_order=True).agg(aggregations)
            if consumer is not None and node.interface.summary is None:
                columnar = try_scalar_finalize(compilation, summary, merged_frame, kinds, scales, by, trace)
                if columnar is not None and node.actions[consumer[0] + 1:]:
                    from .scalar_kernels import continue_scalar
                    columnar = continue_scalar(compilation, replace(node, children=(), actions=node.actions[consumer[0] + 1:]),
                                               columnar, trace=trace)
                if columnar is not None:
                    trace.update(native_fold_merge_seconds=perf_counter() - began, native_fold_merged_rows=merged_frame.height)
                    if op.kind == 'reduce':
                        # Newly admitted scalar roots retain the public Message
                        # codec and canonical order of the existing executor.
                        from .kernels import compact
                        return Message(node.node,node.cells,query_id(query),layout.snapshot,
                                       node.interface,compact(columnar.records),witnesses)
                    return columnar
            groups = merged_frame["__group"].to_list()
            columns = {name: merged_frame[f"__{name}"].to_list() for name in names}
            for row, key in enumerate(groups):
                state = []
                for name, kind in kinds:
                    value = columns[name][row]
                    if kind == "flag":
                        state.append(bool(value))
                    elif value is None:
                        state.append(None)
                    else:
                        value = F(int(value), scales[name])
                        if kind == "additive" and cap is not None:
                            value = min(value, cap)
                        state.append(value)
                merged.append(Record(None, None, {**named(by, key), "__state__": tuple(state)}))
        trace.update(native_fold_merge_seconds=perf_counter() - began, native_fold_merged_rows=len(merged))
    except Unavailable as error:
        trace["native_fold_fallback_reason"] = str(error)
        return None
    if consumer is None:
        trace["native_fold_actual"] = "columnar_moment_merge"
        return Message(node.node, node.cells, query_id(query), layout.snapshot, node.interface, merged)
    suffix = replace(node, children=(), actions=node.actions[consumer[0]:])
    if len(suffix.actions)>1:
        trace['native_fold_suffix_general_exact']=True
    result = execute_node(compilation, suffix, initial=(Interface(summary.end, summary), merged),
                          initial_witnesses=witnesses)
    trace["native_fold_actual"] = "columnar_moment_merge_then_finalize"
    return result
