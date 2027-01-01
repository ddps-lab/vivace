"""Batch-owned contributions merge before any completion-dependent decoding."""

from dataclasses import replace
from time import perf_counter
from fractions import Fraction as F

from .algebra import Record, NotAdmitted, infer
from .planner import Interface
from .kernels import execute_node, merge_partial, lift
from .native import largest


def first_lift(compilation, node, source):
    from .leaf_batching import first_partial
    return first_partial(compilation, node, source)


def identity_insensitive_prefix(compilation, selected):
    """The first partial consumes a bag of rows without observing their keys."""
    if selected is None:
        return False
    _, action = selected
    op = compilation.query.ops[action.at]
    if op.by == "key" or op.kind not in {"at", "fold"}:
        return False
    for prefix in compilation.query.ops[:action.at]:
        if prefix.kind not in {"select", "map", "extend", "project"}:
            return False
        expressions = ([prefix.expression] if prefix.expression is not None else [])
        expressions += [e for _, e in prefix.assignments]
        if any("key" in e.fields() for e in expressions):
            return False
    return True


def _bounded_count_batch(frame, input_rows):
    """Reduce redundant changes of a completed batch before the next merge.

    For nonnegative row counts, min(K, x + y) equals min(K, min(K, x)
    + min(K, y)). The equality holds at every instant. Sweep the *uncapped*
    deltas first so that expirations behind a plateau cannot end it early.
    A positive cap also preserves the group's nonempty domain.
    """
    if frame.get("kind") != "at_events":
        return 0
    projection = frame["projection"]
    cap = projection.cap
    if (cap is None or cap < 1 or cap >= input_rows or cap.denominator != 1
            or projection.atoms or tuple(frame["scales"]) != (1,)
            or tuple(frame["working"]) != ("b0", "_rows")):
        return 0
    coordinate = next((k for k in ("rows", "n") if k in projection.names
                       and projection.basis == (tuple(int(name == k) for name in projection.names),)), None)
    if coordinate is None:
        return 0
    import polars as pl

    events = frame["events"]
    if events.height < 3:
        return 0
    # sum_events orders by group and instant. Every interval supplies a
    # start and a matching end within the same group, so the running count
    # returns to zero between groups.
    counts = events["b0"].cum_sum()
    if counts.max() <= cap or counts[-1] != 0 or counts.min() < 0:
        return 0
    limited = counts.clip(upper_bound=pl.lit(int(cap), dtype=pl.Int128))
    delta = limited - limited.shift(1, fill_value=0)
    keep = delta != 0
    support = delta
    if coordinate == "n":
        # COUNT(value) can be zero on an existing group of NULLs.
        # Keep the domain changes separately from numeric count changes.
        present = (events["_rows"].cum_sum() > 0).cast(pl.Int128)
        support = present - present.shift(1, fill_value=0)
        keep = keep | (support != 0)
    if frame["by"] == "all":
        # Explicit domain markers are needed even when no rows contribute.
        times = [int(t * frame["time_scale"]) for span in frame["spans"] for t in span]
        keep = keep | events["_t"].is_in(pl.Series(times, dtype=events["_t"].dtype).implode())
    saved = events.height - int(keep.sum())
    if saved:
        # _rows is used solely for support and presence in this projection.
        frame["events"] = events.with_columns(delta.alias("b0"), support.alias("_rows")).filter(keep)
    return saved


class PartialAccumulator:
    def __init__(self, compilation, node, selected):
        self.compilation, self.node = compilation, node
        self.index, action = selected
        self.summary = action.summary
        self.schemas = infer(compilation.query)[0]
        self.partial_node = replace(
            node,
            actions=node.actions[: self.index + 1],
            interface=Interface(self.summary.end, self.summary),
        )
        self.records = []
        self.levels = []
        self.kernel_seconds = 0.0
        self.binding_seconds = 0.0
        self.lift_seconds = 0.0
        self.merge_seconds = 0.0
        self.peak_partial_records = 0
        self.kernel_trace_groups = {}
        self.private_row_offset = 0
        # Reduced moment frames from batches whose LIFT closes the partial node;
        # merged once, columnar, in finish().
        self.frames = []
        self.columnar_merge_seconds = 0.0
        self.event_state_rows = 0
        self.event_peak_merge_rows = 0
        self.event_merge_count = 0
        # Share of the last merged batches' rows that were new endpoints.
        self.event_new_share = 0.0
        self.final_kernel_trace = {}

    @property
    def sweeps_events(self):
        """An instant aggregate turns every admitted row into two signed
        endpoint events; a period fold reduces the rows by key."""
        return self.compilation.query.ops[self.summary.at].kind == "at"

    def consume(self, frame, source):
        from .native_objects import source_table
        from .native_predicate import select_prefix
        from .fast import try_leaf
        from .codec import decode_records

        began = perf_counter()
        selected, prefix, offset = select_prefix(
            self.compilation, self.partial_node, frame, source
        )
        if not selected.height:
            return 0
        required = self.compilation.analysis.live[prefix]
        elided = source.get("private_row_identity", False)
        table, header = source_table(selected, source, required - {"key"} if elided else required)
        if elided:
            # The admitted native prefix does not inspect key. The general
            # fallback below materializes fresh labels before any compaction.
            header["records"]["fields"]["key"] = {"kind": "literal", "value": "private-input-bag"}
        self.binding_seconds += perf_counter() - began
        lift_at = perf_counter()
        node = replace(self.partial_node, actions=self.partial_node.actions[offset:])
        trace = {}
        message = try_leaf(
            self.compilation,
            node,
            table,
            header,
            initial_prefix=prefix,
            event_kernel=source.get("event_kernel", "projected"),
            trace=trace,
            partial_frames=self.frames if source.get("columnar_partials", True) else None,
        )
        if trace.get("columnar_partial_batch") and self.frames:
            saved = _bounded_count_batch(self.frames[-1], selected.height)
            if saved:
                trace["batch_count_rows_elided"] = saved
        fields = ('requested_kernel','actual_kernel','fallback_reason','projected_fallback_reason',
                  'matched_fallback_reason','arithmetic_dtype','source_value_dtype','native_state_coalescing')
        key = tuple(trace.get(k) for k in fields) + (tuple(trace.get('accumulator_columns',())),)
        group = self.kernel_trace_groups.setdefault(key, {**{k:trace.get(k) for k in fields},
                    'accumulator_columns':list(trace.get('accumulator_columns',())), 'batches':0, 'totals':{}})
        group['batches'] += 1
        group['accumulator_dtypes'] = trace.get('accumulator_dtypes',{})
        for k,v in trace.items():
            if isinstance(v,(int,float)) and not isinstance(v,bool):
                group['totals'][k] = group['totals'].get(k,0) + v
        if message is None:
            records = decode_records(table, header["records"])
            if elided:
                for i, record in enumerate(records, self.private_row_offset):
                    record.data["key"] = "private-row-" + str(i)
                self.private_row_offset += len(records)
            message = execute_node(
                self.compilation,
                node,
                initial=(Interface(prefix), records),
            )
        self.lift_seconds += perf_counter() - lift_at
        if trace.get("columnar_partial_batch"):
            self._compact_event_frames()
            self.kernel_seconds += perf_counter() - began
            return selected.height
        merging = perf_counter()
        incoming, level = message.records, 0
        while level < len(self.levels) and self.levels[level] is not None:
            incoming = self.combine(self.levels[level], incoming)
            self.levels[level] = None
            level += 1
        if level == len(self.levels):
            self.levels.append(incoming)
        else:
            self.levels[level] = incoming
        self.peak_partial_records = max(
            self.peak_partial_records, sum(len(x) for x in self.levels if x is not None)
        )
        self.merge_seconds += perf_counter() - merging
        self.kernel_seconds += perf_counter() - began
        return selected.height

    def combine(self, left, right):
        return merge_partial(
            self.compilation.query, self.summary, [*left, *right], self.schemas
        )

    def _compact_event_frames(self):
        """Sum the batches' delta frames so that retained rows follow E, not batches.

Summing a batch into the merged frame removes rows only where the batch
repeats an endpoint the frame already holds. Each merge measures the share
of the merged batches' rows that were new endpoints, and the next merge runs
once the unmerged rows reach that share of the merged frame. Batches that
repeat known endpoints are therefore summed one by one, and the retained rows
stay at E. Batches that bring only new endpoints are summed when they have
doubled the frame: their rows would be retained either way, and the merge
work stays linear in E instead of growing with the square of the batch count.
Between merges the retained rows are below twice the merged frame plus one
batch.

Ordered extrema retain their existing per-batch range representation. Linear
count/sum states have no ordered atoms and can be summed. No sweep or
completion-dependent decoding happens here.
"""
        if (not self.frames or any(f.get('kind') != 'at_events' or f['projection'].atoms
                                   for f in self.frames)):
            return
        merged = self.frames[0]['events'].height
        unmerged = sum(f['events'].height for f in self.frames[1:])
        self.event_peak_merge_rows = max(self.event_peak_merge_rows, merged + unmerged)
        if len(self.frames) > 1 and unmerged >= self.event_new_share * merged:
            began = perf_counter()
            events, projection, common, working, time_scale, spans, by = self._summed_events()
            self.frames = [dict(kind='at_events', events=events, projection=projection,
                scales=common, working=working, time_scale=time_scale, spans=spans, by=by, extrema=None)]
            self.event_new_share = (events.height - merged) / unmerged if unmerged else 0.0
            self.columnar_merge_seconds += perf_counter()-began
            self.event_merge_count += 1
        if len(self.frames) == 1:
            self.event_state_rows = max(self.event_state_rows, self.frames[0]['events'].height)

    def _all_events(self):
        """The summed deltas of every batch, for the single sweep in finish()."""
        summed = self._summed_events()
        if not summed[1].atoms:
            self.event_state_rows = max(self.event_state_rows, summed[0].height)
        return summed

    def _complete_event_frame(self, *, columnar_ready):
        """Complete an owned timeline and execute its suffix without records."""
        remaining = self.node.actions[self.index+1:]
        if (self.records or any(p is not None for p in self.levels) or not self.frames
                or any(f.get('kind') != 'at_events' for f in self.frames)
                or not remaining or remaining[0].rule != 'FINALIZE'
                or remaining[0].summary != self.summary or self.node.interface.deferred):
            return None
        from .planner import contextual_infer, missing_axes, summary_axes
        from .projected_events import sweep_events, projected_active_frame
        from .partial_columnar import decode_observer, split_invariant_consumer
        from .fast import _plain_at_ready, try_leaf, Unavailable
        from .ready_merge import ColumnarReady
        from .codec import decode_records
        from .kernels import Message, query_id

        needs = contextual_infer(self.compilation.query, self.compilation.layout)[1]
        if missing_axes(self.node.cells, summary_axes(self.summary, needs), self.compilation.layout):
            raise NotAdmitted('INCOMPLETE_SCOPE', 'Required ownership is incomplete')
        events, projection, common, working, time_scale, spans, by = self._all_events()
        active = sweep_events(events, projection, common, working, time_scale, spans, by, records=False)
        active, bounds = projected_active_frame(active, projection, common)
        try:
            # As in a reducer (partial_columnar): a consumer that cannot see where an interval is split takes the swept
            # pieces as they are.
            whole = not split_invariant_consumer(self.compilation, self.summary, remaining[1:])
            if self.summary.observation is not None:
                table, header = decode_observer(self.compilation, self.summary, active, common, time_scale, bounds,
                                                coalesce_output=whole)
            else:
                table, header = _plain_at_ready(self.compilation, self.summary, active, common, time_scale,
                                                coalesce_output=whole)
        except Unavailable:
            return None  # Preserve the exact rational fallback for unsupported widths.
        after = replace(self.node, actions=remaining[1:])
        if not after.actions:
            result = ColumnarReady(table, header['records'])
        else:
            result = try_leaf(self.compilation, after, table, header,
                              columnar_ready=True, initial_prefix=self.summary.end)
            if result is None:
                result = execute_node(self.compilation, after,
                    initial=(Interface(self.summary.end), decode_records(table, header['records'])))
        self.frames = []
        if not columnar_ready and isinstance(result, ColumnarReady):
            return Message(self.node.node, self.node.cells, query_id(self.compilation.query),
                self.compilation.layout.snapshot, self.node.interface, result.records, result.witnesses)
        return result

    def _complete_fold_frame(self, *, columnar_ready):
        """FINALIZE the merged fold moments and run the scalar suffix columnar.

The whole-frame leaf's fold route (scalar_kernels.try_fold: one state table,
the registered FINALIZE decoder, scalar pointwise/rank/reduce steps) runs on
the moments merged across the bounded batches. The batch cap and the partial
state are unchanged; only the completion avoids one Python record per group.
A program try_fold does not cover returns None, and the general exact path
then merges the single compacted frame.
"""
        remaining = self.node.actions[self.index + 1:]
        if (not columnar_ready or self.records or any(p is not None for p in self.levels) or not self.frames
                or any(f.get('kind', 'fold_moments') != 'fold_moments' for f in self.frames)
                or not remaining or remaining[0].rule != 'FINALIZE'
                or remaining[0].summary != self.summary or self.node.interface.deferred):
            return None
        from .scalar_kernels import try_fold

        started = perf_counter()
        merged, _, value_scale, weight_scale = self._merged_moments()
        # The whole-frame fold sorts its groups; the merge keeps first appearance.
        merged = merged.sort('_g')
        self.frames = [{**self.frames[0], 'frame': merged, 'value_scale': value_scale,
                        'weight_scale': weight_scale}]
        self.columnar_merge_seconds += perf_counter() - started
        trace = {}
        result = try_fold(self.compilation, self.node, self.index, merged, value_scale, weight_scale, trace=trace)
        if result is None:
            return None
        self.frames = []
        self.final_kernel_trace = dict(trace, execution='bounded_partial_batches', state_rows=merged.height)
        return result

    def merged_frame_records(self, *, columnar=False):
        """Merge the batches' reduced moment frames at common exact scales.

        With `columnar`, a fold partial whose state is a linear image of the
        merged moments is returned as a ColumnarReady state table (the same
        `$s{i}` layout the record codec would produce) instead of Python records."""
        from .kernels import encode_moments

        frames = self.frames
        if not frames:
            return []
        kinds = {f.get("kind", "fold_moments") for f in frames}
        if len(kinds) != 1:
            raise NotAdmitted("STATE_SCHEMA", "Batch partial kinds differ")
        if kinds == {"at_events"}:
            return self._merged_event_records()
        started = perf_counter()
        by = frames[0]["by"]
        moments = frames[0]["moments"]
        order = frames[0]["order"]
        query, summary = self.compilation.query, self.summary
        merged, scale_of, value_scale, weight_scale = self._merged_moments()
        if columnar:
            ready = self.columnar_state(merged, moments, order, by, scale_of, value_scale, weight_scale)
            if ready is not None:
                self.columnar_merge_seconds += perf_counter() - started
                self.frames = []
                return ready
        records = []
        for row in merged.iter_rows(named=True):
            m = {
                "s": F(row.get("s", 0), scale_of["s"]),
                "q": F(row.get("q", 0), scale_of["q"]),
                "n": F(row["n"], weight_scale),
                "rows": F(row["rows"], weight_scale),
                "lo": F(row["lo"], value_scale) if row.get("lo") is not None else None,
                "hi": F(row["hi"], value_scale) if row.get("hi") is not None else None,
                "p": row["rows"] > 0,
            }
            records.append(Record(None, None, {**({by: row["_g"]} if by != "all" else {}),
                                              "__state__": encode_moments(summary, query, m)}))
        self.columnar_merge_seconds += perf_counter() - started
        self.frames = []
        return records

    def _merged_moments(self):
        """The batches' moment frames merged by group at common exact scales.

        Returns (frame of `_g` and Int128 moment/order columns, scale of each
        coordinate, value scale, weight scale); the frames are left unchanged."""
        from math import lcm
        import polars as pl

        frames = self.frames
        moments = frames[0]["moments"]
        order = frames[0]["order"]
        if any(f["moments"] != moments or f["order"] != order or f["by"] != frames[0]["by"] for f in frames):
            raise NotAdmitted("STATE_SCHEMA", "Batch moment layouts differ")
        value_scale = 1
        weight_scale = 1
        for f in frames:
            value_scale = lcm(value_scale, f["value_scale"])
            weight_scale = lcm(weight_scale, f["weight_scale"])
        scale_of = {"n": weight_scale, "rows": weight_scale, "s": value_scale * weight_scale,
                    "q": value_scale ** 2 * weight_scale, "lo": value_scale, "hi": value_scale}
        own_of = lambda f: {"n": f["weight_scale"], "rows": f["weight_scale"],
                            "s": f["value_scale"] * f["weight_scale"],
                            "q": f["value_scale"] ** 2 * f["weight_scale"],
                            "lo": f["value_scale"], "hi": f["value_scale"]}
        parts = []
        for f in frames:
            own = own_of(f)
            columns = [pl.col("_g").cast(pl.String)]
            for name in [*moments, *order]:
                factor = scale_of[name] // own[name]
                if factor > 1:
                    if abs(int(largest(f["frame"][name]))) * factor >= 2**126:
                        raise NotAdmitted("ARITHMETIC_BOUND", "Rescaled batch moment exceeds Int128")
                    columns.append((pl.col(name).cast(pl.Int128) * pl.lit(factor, dtype=pl.Int128)).alias(name))
                else:
                    columns.append(pl.col(name).cast(pl.Int128).alias(name))
            parts.append(f["frame"].select(columns))
        if len(parts) == 1:         # one batch: its groups are distinct already
            return parts[0], scale_of, value_scale, weight_scale
        table = pl.concat(parts, how="vertical")
        for name in moments:
            if table.height * (abs(int(largest(table[name]))) + 1) >= 2**126:
                raise NotAdmitted("ARITHMETIC_BOUND", "Batch moment accumulator exceeds Int128")
        merged = table.group_by("_g", maintain_order=True).agg(
            [pl.col(k).sum().alias(k) for k in moments]
            + [(pl.col("lo").min() if k == "lo" else pl.col("hi").max()).alias(k) for k in order]
        )
        return merged, scale_of, value_scale, weight_scale

    def columnar_state(self, merged, moments, order, by, scale_of, value_scale, weight_scale):
        """Encode the merged moments as exact scaled state columns, or None when
        the state encoding needs the general (record) path."""
        from math import lcm
        import polars as pl
        from .algebra import AGGREGATES, STATE_COMPONENTS
        from .ready_merge import ColumnarReady

        query, summary = self.compilation.query, self.summary
        op = query.ops[summary.at]
        present = set(moments) | set(order)
        available = {"s", "q", "n", "rows", "lo", "hi"}

        def coordinate(name):
            """(Int128 series, scale) of a moment; zero moments are absent columns."""
            if name not in available:
                return None
            if name in present:
                return merged[name].cast(pl.Int128), scale_of[name]
            if name in ("lo", "hi"):
                return pl.Series(name, [None], dtype=pl.Int128).new_from_index(0, merged.height), scale_of[name]
            return pl.Series(name, [0], dtype=pl.Int128).new_from_index(0, merged.height), 1

        def combine_linear(terms, scale):
            """Exact Int128 linear combination Σ factor·series evaluated as expressions."""
            # Bound every product and the whole sum before native arithmetic.
            # Wrapped Int128 products can look small enough to pass emit_scaled.
            bound = sum(abs(factor) * max(abs(int(series.min() or 0)), abs(int(series.max() or 0)))
                        for series, factor in terms)
            if bound >= 2**126:
                raise ValueError("bound")
            frame = pl.DataFrame([series.alias(f"_t{i}") for i, (series, _) in enumerate(terms)])
            total = None
            for i, (series, factor) in enumerate(terms):
                term = pl.col(f"_t{i}") * pl.lit(factor, dtype=pl.Int128)
                total = term if total is None else total + term
            return frame.select(total.alias("_x")).to_series()

        columns, fields, width = [], {}, 0

        def emit_scaled(series, scale):
            nonlocal width
            if series.null_count() == series.len():
                fields[f"$s{width}"] = {"kind": "null"}
            else:
                bound = max(abs(int(series.min())), abs(int(series.max())))
                if bound >= 2**126:
                    raise ValueError("bound")
                name = f"_s{width}"
                columns.append(series.alias(name))
                fields[f"$s{width}"] = {"kind": "scaled", "column": name, "scale": str(scale)}
            width += 1

        def emit_bool(series):
            nonlocal width
            name = f"_s{width}"
            columns.append(series.cast(pl.Boolean).alias(name))
            fields[f"$s{width}"] = {"kind": "bool", "column": name}
            width += 1

        try:
            if summary.representation == "full":
                if op.aggregate not in AGGREGATES:
                    return None
                for field in AGGREGATES[op.aggregate].fields:
                    got = coordinate(STATE_COMPONENTS[field].moment)
                    if got is None:
                        return None
                    emit_scaled(*got)
            elif summary.representation == "observation" and summary.observation is not None:
                projection = summary.observation.projection
                if projection.cap is not None or projection.atom_cuts:
                    return None
                states = {}
                for name in projection.names:
                    got = coordinate(name)
                    if got is None:
                        return None
                    states[name] = got
                for row in projection.basis:
                    terms = [(states[v], c) for v, c in zip(projection.names, row) if c]
                    if not terms:
                        emit_scaled(pl.Series([0] * merged.height, dtype=pl.Int128), 1)
                        continue
                    scale = 1
                    for (series, own_scale), c in terms:
                        scale = lcm(scale, c.denominator * own_scale)
                    if scale.bit_length() > 120:
                        return None
                    linear = []
                    for (series, own_scale), c in terms:
                        factor = c.numerator * (scale // (c.denominator * own_scale))
                        if series.null_count() or abs(factor) >= 2**63:
                            return None
                        linear.append((series, factor))
                    emit_scaled(combine_linear(linear, scale), scale)
                for atom in projection.atoms:
                    got = coordinate(atom)
                    if got is None:
                        return None
                    emit_scaled(*got)
                for v in projection.supports:
                    got = coordinate(v)
                    if got is None or got[0].null_count():
                        return None
                    emit_bool(pl.DataFrame([got[0].alias("_v")]).select(pl.col("_v") > 0).to_series())
                if projection.presence:
                    rows, _ = coordinate("rows")
                    emit_bool(pl.DataFrame([rows.alias("_v")]).select(pl.col("_v") > 0).to_series())
            else:
                return None
        except ValueError:
            return None
        if by != "all":
            columns.insert(0, merged["_g"].cast(pl.String).alias("_group"))
            fields[by] = {"kind": "string", "column": "_group"}
        table = pl.DataFrame(columns) if columns else pl.DataFrame({"_row": range(merged.height)})
        description = {
            "rows": merged.height,
            "temporal": False,
            "state_width": width,
            "has_state": True,
            "fields": fields,
            "encoding": "intervals",
        }
        return ColumnarReady(table, description)

    def _merged_event_state(self):
        """Encode the summed batch deltas once for the next stage."""
        from .projected_events import projected_state_table
        from .ready_merge import ColumnarReady

        started = perf_counter()
        table, description = projected_state_table(*self._all_events())
        self.columnar_merge_seconds += perf_counter() - started
        self.frames = []
        return ColumnarReady(table, description)

    def _summed_events(self):
        from math import lcm
        import polars as pl

        frames = self.frames
        first = frames[0]
        working, by, time_scale, spans, projection = (
            first["working"], first["by"], first["time_scale"], first["spans"], first["projection"])
        if any(f["working"] != working or f["by"] != by or f["time_scale"] != time_scale
               or f["spans"] != spans or f["projection"] != projection for f in frames):
            raise NotAdmitted("STATE_SCHEMA", "Batch event layouts differ")
        if len(frames) == 1 and not projection.atoms:
            return first['events'], projection, list(first['scales']), working, time_scale, spans, by
        common = [1] * len(first["scales"])
        for f in frames:
            for i, scale in enumerate(f["scales"]):
                common[i] = lcm(common[i], scale)
        parts = []
        for f in frames:
            columns = [pl.col("_g"), pl.col("_t")]
            for k in working:
                factor = 1
                if k.startswith("b") and k[1:].isdigit():
                    factor = common[int(k[1:])] // f["scales"][int(k[1:])]
                if factor > 1:
                    if int(largest(f["events"][k])) * factor >= 2**126:
                        raise NotAdmitted("ARITHMETIC_BOUND", "Rescaled event delta exceeds Int128")
                    columns.append((pl.col(k).cast(pl.Int128) * pl.lit(factor, dtype=pl.Int128)).alias(k))
                else:
                    columns.append(pl.col(k).cast(pl.Int128).alias(k))
            parts.append(f["events"].select(columns))
        events = pl.concat(parts, how="vertical")
        for k in working:
            if events.height * (int(largest(events[k])) + 1) >= 2**126:
                raise NotAdmitted("ARITHMETIC_BOUND", "Event accumulator exceeds Int128")
        from .projected_events import sum_events

        events = sum_events(events, working, by)
        if projection.atoms:
            events = self._batch_extrema(events, projection, common)
        return events, projection, common, working, time_scale, spans, by

    def _batch_extrema(self, events, projection, common):
        """Each batch kept its extremum rows; the extremum over all batches is
        their range extremum on the summed endpoints (max/min associate)."""
        import polars as pl
        from .extrema import atom_law, attach_extrema

        basis = len(projection.basis)
        time = events.schema["_t"]
        schema = {"_g": pl.String, "_a": time, "_b": time, **{a: pl.Int128 for a in projection.atoms}}
        parts = []
        for f in self.frames:
            rows = f.get("extrema")
            if rows is None or not rows.height:
                continue
            columns = [pl.col("_g"), pl.col("_a").cast(time), pl.col("_b").cast(time)]
            for j, atom in enumerate(projection.atoms):
                factor = common[basis + j] // f["scales"][basis + j]
                if factor > 1 and int(largest(rows[atom])) * factor >= 2**62:
                    raise NotAdmitted("ARITHMETIC_BOUND", "Rescaled batch extremum exceeds Int64")
                columns.append((pl.col(atom).cast(pl.Int128) * pl.lit(factor, dtype=pl.Int128)).alias(atom))
            parts.append(rows.select(columns))
        rows = pl.concat(parts) if parts else pl.DataFrame(schema=schema)
        return attach_extrema(events, rows, {a: atom_law(a) for a in projection.atoms})

    def _merged_event_records(self):
        """Sum projected event deltas across batches, sweep once, build records once."""
        from .projected_events import sweep_events

        started = perf_counter()
        events, projection, common, working, time_scale, spans, by = self._all_events()
        records = sweep_events(events, projection, common, working, time_scale, spans, by, trace=None)
        self.columnar_merge_seconds += perf_counter() - started
        self.frames = []
        return records

    def finish(self, *, columnar_ready=False):
        from .ready_merge import ColumnarReady

        began = perf_counter()
        for part in self.levels:
            if part is not None:
                self.records = self.combine(self.records, part)
        completed = self._complete_event_frame(columnar_ready=columnar_ready)
        if completed is None:
            completed = self._complete_fold_frame(columnar_ready=columnar_ready)
        if completed is not None:
            elapsed = perf_counter()-began
            self.merge_seconds += elapsed
            self.kernel_seconds += elapsed
            return completed
        # A partial that ends at its LIFT, with every batch reduced columnar,
        # leaves as a state table; the root merges it without Python records.
        direct = (
            columnar_ready and not self.records and not self.node.actions[self.index + 1 :]
            and self.frames and all(f.get("kind", "fold_moments") == "fold_moments" for f in self.frames)
        )
        if (columnar_ready and not self.records and not self.node.actions[self.index + 1 :]
                and self.frames and all(f.get("kind") == "at_events" for f in self.frames)):
            ready = self._merged_event_state()
            self.final_kernel_trace = dict(actual_kernel='projected_state_table',
                python_record_rows=0, state_rows=ready.table.height,
                execution='bounded_event_batches')
            self.merge_seconds += perf_counter() - began
            self.kernel_seconds += perf_counter() - began
            return ready
        frame_records = self.merged_frame_records(columnar=direct)
        if isinstance(frame_records, ColumnarReady):
            self.merge_seconds += perf_counter() - began
            self.kernel_seconds += perf_counter() - began
            return frame_records
        if frame_records:
            self.records = self.combine(self.records, frame_records) if self.records else frame_records
        self.merge_seconds += perf_counter() - began
        if not self.records:
            periods = [
                (self.compilation.layout.cuts[t], self.compilation.layout.cuts[t + 1])
                for t in sorted({t for _, t in self.node.cells})
            ]
            self.records = lift(
                self.compilation.query, self.summary, [], self.schemas, periods
            )
        result = execute_node(
            self.compilation,
            replace(self.node, actions=self.node.actions[self.index + 1 :]),
            initial=(Interface(self.summary.end, self.summary), self.records),
        )
        self.kernel_seconds += perf_counter() - began
        return result
