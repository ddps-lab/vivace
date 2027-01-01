"""Columnar realization of the certified MERGE-READY/coalescing rule."""

from dataclasses import dataclass
from dataclasses import replace
from math import lcm
import polars as pl
from vivace.core.comparison import canonicalize_step_timeline
from .algebra import infer, NotAdmitted
from .codec import decode_records
from .kernels import Message, validate_messages, execute_node
from .read_bundle import combine
from .fast import bindings, Unavailable
from .serde import decode
from .native import largest


LAST_UNAVAILABLE = None


@dataclass
class ColumnarReady:
    table: pl.DataFrame
    description: dict
    witnesses: dict = None

    def __post_init__(self):
        if self.witnesses is None:
            self.witnesses = {}

    @property
    def records(self):
        """Exact row view for callers of kernels that previously returned Message.

        Worker transport consumes ``table`` directly. Only an explicit row
        access pays for decoding this compatibility view.
        """
        return decode_records(self.table, self.description)


def scope_spans(cells, cuts):
    if not cells:
        # The empty-input identity producer still has the public time window.
        return [(cuts[0], cuts[-1])]
    spans = []
    for t in sorted({t for k, t in cells}):
        a, b = cuts[t : t + 2]
        if spans and spans[-1][1] == a:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


def check_scope(table, description, spans):
    if not table.height:
        return
    ds = [description["fields"].get(n, {}) for n in ("$from", "$to")]
    if any(d.get("kind") != "scaled" for d in ds):
        raise Unavailable("Time scope needs rational fallback")
    scale = lcm(
        *(int(d["scale"]) for d in ds), *(v.denominator for span in spans for v in span)
    )
    if scale >= 2**126 or any(abs(v * scale) >= 2**126 for span in spans for v in span):
        raise Unavailable("Large scope coordinates")
    native_time = all(-(2**63) <= v * scale < 2**63 for span in spans for v in span)
    columns = []
    for d in ds:
        multiplier = scale // int(d["scale"])
        if native_time and multiplier == 1 and table.schema[d["column"]] == pl.Int64:
            columns.append(pl.col(d["column"]))
            continue
        if (largest(table[d["column"]])) * multiplier >= 2**126:
            raise Unavailable("Large scope coordinates")
        columns.append(pl.col(d["column"]).cast(pl.Int128) * multiplier)
    start, end = columns
    inside = pl.any_horizontal(
        [(start >= int(a * scale)) & (end <= int(b * scale)) for a, b in spans]
    )
    if not table.select(((start < end) & inside).fill_null(False).all()).item():
        raise NotAdmitted(
            "OUTPUT_SCOPE", "Ready interval exceeds its certified time coverage"
        )


def overlapping(ordered, keys, start, end):
    """Test overlap for intervals of one identity in a frame ordered by key and start time."""
    same = pl.all_horizontal([pl.col(k).eq_missing(pl.col(k).shift(1)) for k in keys]) if keys else pl.lit(True)
    return bool(ordered.select((same & (pl.col(start) < pl.col(end).shift(1))).fill_null(False).any()).item())


def _merge_key_runs(table, key, start, end):
    """Merge a payload-free timeline with repeated string identities.

    A run is an adjacent block of rows of the same key. Sort only the run
    heads. The expanded order is usable exactly when intervals within each
    key are still disjoint and ordered. Otherwise another run can interleave
    this one, and the full sort must decide whether there is an overlap.
    """
    from .coalesce import coalesce

    names = table[key]
    if (names.dtype != pl.String or names.null_count() or table.height >= 2**32
            or table.schema[start] != pl.Int64 or table.schema[end] != pl.Int64):
        return None
    if names.is_sorted():
        if overlapping(table, [key], start, end):
            return None
        return coalesce(table, [key], from_column=start, to_column=end, known_sorted_by=(key, start))

    runs = names.rle().struct.unnest()
    # Limit the extra index columns to inputs where the sort shrinks substantially.
    if runs.height * 3 > table.height:
        return None
    length, pos = pl.col("len"), pl.col("pos")
    runs = runs.with_columns(pos=length.cum_sum() - length)
    runs = runs.with_columns(head=table[start].gather(runs["pos"])).sort("value", "head")
    runs = runs.with_columns(code=pl.col("value").rle_id())
    indices = runs.select(
        row=pl.int_ranges(pos, pos + length, dtype=pl.UInt32),
        key=pl.col("code").repeat_by(length),
    ).explode("row", "key", empty_as_null=True)
    ordered = pl.DataFrame({
        "start": table[start].gather(indices["row"]),
        "end": table[end].gather(indices["row"]),
        "key": indices["key"],
    })
    del indices
    if overlapping(ordered, ["key"], "start", "end"):
        return None
    merged = coalesce(ordered, ["key"], from_column="start", to_column="end",
                      known_sorted_by=("key", "start"))
    distinct = runs.filter(pl.col("code").ne_missing(pl.col("code").shift()))["value"].rechunk()
    del ordered, runs
    return pl.DataFrame({key: distinct.gather(merged["key"]), start: merged["start"], end: merged["end"]})


def _merge_intervals(table, keys, start, end, payload, fractions):
    from .partial_columnar import coalesce_exact

    if len(keys) == 1 and not payload and not fractions:
        merged = _merge_key_runs(table, keys[0], start, end)
        if merged is not None:
            return merged
    ordered = table.sort([*keys, start])
    if overlapping(ordered, keys, start, end):
        raise NotAdmitted(
            "OUTPUT_OVERLAP", "Ready contributions overlap in an identity/time cell"
        )
    return coalesce_exact(ordered, keys, payload, fractions, from_column=start, to_column=end,
                          known_sorted_by=(*keys, start))


def try_merge(compilation, node, store, references, *, allow_suffix=False, pairs=None):
    """Columnar union of ready children. With `allow_suffix`, the union is
    returned at the children's interface so a leaf kernel can continue with the
    node's remaining actions (COMPLETE/POINTWISE/LIFT/FINALIZE)."""
    if not node.children:
        return None
    child = node.children[0].interface
    if any(c.interface != child for c in node.children) or child.summary is not None:
        return None
    merges = [a.rule == "MERGE" for a in node.actions]
    if not allow_suffix and (node.interface.summary is not None or not all(merges)):
        return None
    if allow_suffix and (not merges or not merges[0] or all(merges)):
        return None
    target = child if allow_suffix else node.interface
    if len(references) != len(node.children):
        raise NotAdmitted("COMPLETION_SET", "Missing ready child")
    from .codec import header_witnesses
    from .kernels import merge_witnesses

    pairs = store.read_tables(references) if pairs is None else pairs
    headers = [h for t, h in pairs]
    skeletons = [
        Message(
            h["owner"],
            decode(h["cells"]),
            h["query_id"],
            h["snapshot"],
            decode(h["interface"]),
            [],
            header_witnesses(h),
        )
        for h in headers
    ]
    witnesses = merge_witnesses(skeletons)
    validate_messages(replace(node, interface=target, actions=tuple(a for a in node.actions if a.rule == "MERGE")), skeletons, compilation.query, compilation.layout)
    schema = infer(compilation.query)[0][target.prefix]
    if any(
        t.height and bool(h["records"]["temporal"]) != (schema.kind == "timeline")
        for t, h in pairs
    ):
        raise NotAdmitted("OUTPUT_SCHEMA", "Ready child has the wrong temporal shape")
    try:
        if schema.kind == "timeline":
            for message, (table, header) in zip(skeletons, pairs):
                check_scope(
                    table,
                    header["records"],
                    scope_spans(message.cells, compilation.layout.cuts),
                )
        if any(
            h["records"].get("state_width")
            or h["records"].get("has_state")
            or h["records"].get("encoding") == "state_changes"
            for h in headers
        ):
            raise NotAdmitted("INTERFACE", "Ready merge received partial state")
        bundled = combine(
            compilation, [t for t, h in pairs], headers, prefix=target.prefix
        )
        if bundled is None:
            raise Unavailable("Empty ready relation")
        table, header = bundled
        description = {
            **header["records"],
            "fields": {n: dict(d) for n, d in header["records"]["fields"].items()},
        }
        if bool(description["temporal"]) != (schema.kind == "timeline"):
            raise NotAdmitted(
                "OUTPUT_SCHEMA", "Ready temporal shape differs from the declared schema"
            )
        # Exact per-row fractions (e.g. a finalized mean) are numbers carried as
        # numerator/denominator columns; they pass through the union unchanged.
        fractions = {
            n for n, d in description["fields"].items() if d["kind"] == "fraction"
        }
        env = bindings(
            table,
            {
                **description,
                "fields": {
                    n: d for n, d in description["fields"].items() if n not in fractions
                },
            },
            schema.types,
        )
        for name in compilation.analysis.live[target.prefix]:
            if name in fractions:
                if schema.types[name] != "number":
                    raise NotAdmitted(
                        "OUTPUT_SCHEMA", "Ready payload differs from the declared schema"
                    )
                continue
            if name not in env or (
                description["fields"][name]["kind"] != "null"
                and env[name].kind != schema.types[name]
            ):
                raise NotAdmitted(
                    "OUTPUT_SCHEMA", "Ready payload differs from the declared schema"
                )
        physical = {}
        for i, (name, d) in enumerate(description["fields"].items()):
            if name in fractions:
                physical[name] = (d["numerator"], d["denominator"])
                continue
            if d["kind"] in ("literal", "null"):
                col = f"__ready_value_{i}"
                table = table.with_columns(env[name].expression.alias(col))
                if d["kind"] == "literal":
                    description["fields"][name] = {
                        "kind": env[name].kind,
                        "column": col,
                    }
            else:
                col = d["column"]
            physical[name] = col
        keys = [] if schema.identity == "all" else [physical[schema.identity]]
        if keys and table[keys[0]].null_count():
            raise NotAdmitted("OUTPUT_IDENTITY", "Ready identities must be known")
        if description["temporal"]:
            ds = [description["fields"][n] for n in ("$from", "$to")]
            if any(d["kind"] != "scaled" for d in ds):
                raise Unavailable("Nonuniform time denominators")
            scale = lcm(
                *(int(d["scale"]) for d in ds),
                *(t.denominator for t in compilation.layout.cuts),
            )
            if scale >= 2**126:
                raise Unavailable("Large time scale")
            for d in ds:
                multiplier = scale // int(d["scale"])
                if (largest(table[d["column"]])) * multiplier >= 2**126:
                    raise Unavailable("Large time coordinate")
                if multiplier != 1:
                    table = table.with_columns(
                        (pl.col(d["column"]).cast(pl.Int128) * multiplier).alias(
                            d["column"]
                        )
                    )
                d["scale"] = str(scale)
            start, end = physical["$from"], physical["$to"]
            if table.select(
                (
                    pl.col(start).is_null()
                    | pl.col(end).is_null()
                    | (pl.col(start) >= pl.col(end))
                ).any()
            ).item():
                raise NotAdmitted(
                    "OUTPUT_TIME", "Ready intervals must be positive and known"
                )
            temporary = not keys
            if temporary:
                table = table.with_columns(pl.lit("*").alias("__ready_world"))
                keys = ["__ready_world"]
            payload = []
            for n in description["fields"]:
                if n in ("$from", "$to", schema.identity):
                    continue
                payload.extend(
                    physical[n] if isinstance(physical[n], tuple) else [physical[n]]
                )
            table = _merge_intervals(table, keys, start, end, payload,
                                     {n: description["fields"][n] for n in fractions})
            if temporary:
                table = table.drop("__ready_world")
        elif not schema.events and ((keys and table.select(keys).is_duplicated().any()) or (
            not keys and table.height > 1
        )):
            raise NotAdmitted("OUTPUT_IDENTITY", "Ready scalar identity is duplicated")
        description.update(
            rows=table.height, state_width=0, has_state=False, encoding="intervals"
        )
        return ColumnarReady(table, description, witnesses)
    except Unavailable as error:
        global LAST_UNAVAILABLE
        LAST_UNAVAILABLE = str(error)
        messages = [
            Message(
                m.owner,
                m.cells,
                m.query_id,
                m.snapshot,
                m.interface,
                decode_records(t, h["records"]),
                m.witnesses,
            )
            for m, (t, h) in zip(skeletons, pairs)
        ]
        if schema.kind == "timeline":
            for message in messages:
                spans = scope_spans(message.cells, compilation.layout.cuts)
                if any(
                    r.start is None
                    or r.end is None
                    or r.start >= r.end
                    or not any(a <= r.start and r.end <= b for a, b in spans)
                    for r in message.records
                ):
                    raise NotAdmitted(
                        "OUTPUT_SCOPE",
                        "Ready interval exceeds its certified time coverage",
                    )
        if allow_suffix:
            return None
        return execute_node(compilation, node, messages=messages)


def try_merge_then_leaf(compilation, node, store, references, *, trace=None, join_inputs=None):
    """Root of a contribution-partitioned plan: union the ready children, then run
    the remaining COMPLETE/POINTWISE/LIFT/FINALIZE actions with the leaf kernel."""
    from .fast import try_leaf

    bundled = try_merge(compilation, node, store, references, allow_suffix=True)
    if not isinstance(bundled, ColumnarReady):
        return None
    if trace is not None:
        # Count rows entering the leaf kernel.
        trace['ready_union_rows'] = bundled.table.height
    leaf = replace(node, children=(), actions=tuple(a for a in node.actions if a.rule != "MERGE"))
    result = try_leaf(
        compilation, leaf, bundled.table, {"records": bundled.description},
        initial_prefix=node.children[0].interface.prefix, columnar_ready=True, trace=trace,
        join_inputs=join_inputs, witnesses=bundled.witnesses,
    )
    return result
