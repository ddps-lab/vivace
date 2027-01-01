"""Native additive projections before endpoint sorting and accumulation.

Signed expirations update exact counters. Support and presence are projected
only after the sweep; no Boolean OR or saturation is applied to signed deltas.
Ordered atoms (``lo``/``hi``) are range extrema over the same endpoints
(``extrema.attach_extrema``); they are never accumulated as deltas.
"""

from fractions import Fraction as F
from math import gcd, lcm
from time import perf_counter

import polars as pl

from .algebra import Record
from .native import largest


# For short batches the overhead of splitting the two sides and projecting
# the grouped columns can exceed the savings from sorting a narrower table.
LINEAR_EVENTS_MIN_ROWS = 16 * 1024


def projected_active_frame(active, projection, scales):
    """Rename the wire coordinates to the partial-state convention ``_s{i}``
    (basis, ordered atoms, then support flags, then presence) and return
    per-coordinate bounds. ``scales`` covers the basis and the atoms."""
    names = [f"b{i}" for i in range(len(projection.basis))] + list(projection.atoms)
    names += ["seen_" + n for n in projection.supports]
    if projection.presence:
        names.append("present")
    renamed = active.select("_g", "_t", "_to", *(pl.col(n).alias(f"_s{i}") for i, n in enumerate(names)))
    bounds = []
    for i in range(len(scales)):
        column = renamed[f"_s{i}"]
        bounds.append(0 if column.null_count() == column.len() else max(abs(int(column.min())), abs(int(column.max()))))
    return renamed, bounds


def _meeting_pairs(table, by):
    """Mask of starts whose contribution cancels the immediately preceding end."""
    met = (pl.col("_a") == pl.col("_b").shift(1)) & pl.col("_v").eq_missing(pl.col("_v").shift(1))
    if by != "all":
        met = met & (pl.col("_g") == pl.col("_g").shift(1))
    linked = table.select(met.fill_null(False).alias("_link"))["_link"]
    return linked, int(linked.sum())


def endpoint_events(table, working, by, *, cancel=True):
    """Signed endpoint events of interval rows: +w at a row's start (``_a``), -w at its end (``_b``).

    ``table`` holds ``_g``, ``_a``, ``_b`` and the row's value ``_v``; ``working`` maps each
    contribution column to its Int128 expression over ``_v``.

    A row that starts at the instant the row before it ends, in the same group and with the
    same value, would add -w and +w at that one instant. With ``cancel`` neither event is
    built: the sum of the deltas at that instant is the same without the pair, and no other
    instant is touched. Consecutive versions of one key in a key-ordered source are such rows.
    The rows are compared on their source columns, before any contribution is computed.
    Returns the events and the number of pairs left out.
    """
    enters = exits = table
    group = pl.col("_g")
    pairs = 0
    if cancel and table.height > 1:
        linked, pairs = _meeting_pairs(table, by)
        if pairs:
            # Each side keeps the columns its events read; one group for all rows is written back as a literal.
            kept = ["_v"] if by == "all" else ["_g", "_v"]
            if by == "all":
                group = pl.lit(table["_g"][0], dtype=pl.String).alias("_g")
            enters = table.select("_a", *kept).filter(~linked)
            exits = table.select("_b", *kept).filter(~linked.shift(-1, fill_value=False))
    events = pl.concat([
        enters.select(group, pl.col("_a").alias("_t"), *(e.alias(k) for k, e in working.items())),
        exits.select(group, pl.col("_b").alias("_t"),
                     *((e * pl.lit(-1, dtype=pl.Int128)).alias(k) for k, e in working.items())),
    ])
    return events, pairs


def _signed_side(rows, time, sign, edge, amount, valid):
    """Signed count, sum and non-null count at the starts or the ends of one group."""
    times = rows[time]
    same = times == edge
    count = int(same.sum())
    boundary = None
    # When most rows reach a common boundary, reduce them before sorting.
    # Forming one row also avoids repeating their group and projection columns.
    if count and 2 * count >= rows.height:
        columns = [pl.Series("_t", [edge], dtype=times.dtype),
                   pl.Series("_rows", [sign * count], dtype=pl.Int64)]
        if amount or valid:
            values = rows["_v"] if count == rows.height else rows["_v"].filter(same)
            if amount:
                total = int(values.cast(pl.Int128).sum() or 0)
                columns.append(pl.Series("_sum", [sign * total], dtype=pl.Int128))
            if valid:
                columns.append(pl.Series("_n", [sign * (count - values.null_count())], dtype=pl.Int64))
        boundary = pl.DataFrame(columns)
        if count == rows.height:
            return boundary
        rows = rows.filter(~same)

    fields = [pl.col(time).alias("_t"), pl.lit(sign, dtype=pl.Int64).alias("_rows")]
    if amount:
        value = pl.col("_v").cast(pl.Int128).fill_null(0)
        fields.append((value * pl.lit(sign, dtype=pl.Int128)).alias("_sum"))
    if valid:
        fields.append((pl.col("_v").is_not_null().cast(pl.Int64) * sign).alias("_n"))
    part = rows.select(fields)
    return pl.concat([part, boundary]) if boundary is not None else part


def _support_run(table, coefficients):
    """Combine a frequent non-null contribution that only supplies coverage.

    For a non-null physical value v, each transmitted linear coordinate
    receives a*v + b + c. If all are zero, the only observable effects
    left are positive support and presence. Preserve their exact time
    domain even when this value is the only active input. Any count used
    numerically is already in the coordinates tested here.
    """
    value = None
    for a, b, c in coefficients:
        if not a:
            if b + c:
                return table
            continue
        root, remainder = divmod(-b - c, a)
        if remainder or (value is not None and root != value):
            return table
        value = root
    if value is None or not -(2**63) <= value < 2**63:
        return table
    column = table["_v"]
    if column.dtype not in (pl.Int64, pl.Int128):
        return table
    selected = (column == value).fill_null(False)
    if 2 * selected.sum() < table.height:
        return table
    starts, ends = table["_a"].filter(selected), table["_b"].filter(selected)
    lo, hi = starts.min(), ends.max()
    if lo >= hi or (starts >= ends).any():
        return table
    # A leftmost interval and a rightmost interval must overlap or
    # touch. A gap between them leaves coverage unproved, so retain
    # every row. Identical endpoints already collapse in _signed_side.
    reach = ends.filter(starts == lo).max()
    if reach < hi and starts.filter(ends == hi).min() > reach:
        return table
    if starts.max() == lo and ends.min() == hi:
        return table
    remaining = table.select("_g", "_a", "_b", "_v").filter(~selected)
    support = pl.DataFrame([(table["_g"][0], lo, hi, value)], schema=remaining.schema, orient="row")
    return pl.concat([support, remaining])


def _summed_linear_events(table, coefficients, need_n, times):
    """Apply each linear projection to the sums at an instant, once per distinct instant.

    The input bound in projected_event_records covers the sum of absolute
    contributions from both sides. A nonzero integer coefficient of the
    value also bounds the unscaled sum. Counts fit Int64 by the batch size.
    Nonlinear operations (including clipping a count) stay after the sweep.
    """
    linked, pairs = _meeting_pairs(table, "all")
    values = table["_v"]
    all_valid = values.null_count() == 0
    some_valid = values.null_count() < table.height
    amount = some_valid and any(a for a, _, _ in coefficients)
    valid = some_valid and not all_valid and (need_n or any(b for _, b, _ in coefficients))
    payload = ["_v"] if amount or valid else []
    enters = table.select("_a", *payload)
    exits = table.select("_b", *payload)
    if pairs:
        enters = enters.filter(~linked)
        exits = exits.filter(~linked.shift(-1, fill_value=False))
    first = _signed_side(enters, "_a", 1, times[0], amount, valid)
    last = _signed_side(exits, "_b", -1, times[-1], amount, valid)
    # Include every span endpoint even if no input changes at that instant.
    zeros = pl.DataFrame({"_t": times}, schema={"_t": first.schema["_t"]}).with_columns(
        *(pl.lit(0, dtype=dtype).alias(k) for k, dtype in first.schema.items() if k != "_t"))
    sums = pl.concat([first, last, zeros]).sort("_t").group_by("_t", maintain_order=True).sum()
    zero = pl.lit(0, dtype=pl.Int128)
    rows = pl.col("_rows").cast(pl.Int128)
    total = pl.col("_sum") if amount else zero
    count = pl.col("_n").cast(pl.Int128) if valid else (rows if all_valid else zero)
    output = [pl.lit(table["_g"][0], dtype=pl.String).alias("_g"), pl.col("_t")]
    for i, coef in enumerate(coefficients):
        terms = [v if m == 1 else v * pl.lit(m, dtype=pl.Int128)
                 for m, v in zip(coef, (total, count, rows)) if m]
        output.append((sum(terms[1:], terms[0]) if terms else zero).alias(f"b{i}"))
    output.append(rows.alias("_rows"))
    if need_n:
        output.append(count.alias("_n"))
    return sums.select(output), pairs


def sum_events(events, working, by):
    """Add the signed deltas of rows that share (group, instant); the result is
    ordered by group, then instant.

    An all-group timeline has one literal group. Its instants are ordered
    first and rows with the same instant are added as neighbours, so no keyed
    aggregation runs over the group strings.
    """
    if by == "all" and events.height:
        group = events["_g"][0]
        summed = events.select("_t", *working).sort("_t")
        summed = summed.group_by("_t", maintain_order=True).agg(*(pl.col(k).sum() for k in working))
        return summed.select(pl.lit(group, dtype=pl.String).alias("_g"), "_t", *working)
    return events.group_by("_g", "_t").agg(*(pl.col(k).sum() for k in working)).sort("_g", "_t")


def one_ordered_trace(active):
    """One group whose intervals have positive length, are ordered by start and
    do not overlap. A swept all-group timeline has this shape."""
    if not active.height:
        return False
    return active.select((
        (pl.col("_t") < pl.col("_to")).fill_null(False).all()
        & (pl.col("_t") >= pl.col("_to").shift(1)).fill_null(True).all()
        & (pl.col("_g") == pl.col("_g").first()).fill_null(False).all()
    ).alias("_ordered")).item()


def coalesce_runs(active, wire, *, ordered=False):
    """Join neighbouring intervals that meet and carry the same wire state.

    ``ordered`` (see ``one_ordered_trace``) compares each row with the row
    before it and keeps each run's first start and last end; the general case
    numbers the runs per group and aggregates them.
    """
    if ordered:
        changed = [(pl.col("_t") != pl.col("_to").shift(1)).fill_null(True)]
        changed.extend(pl.col(k).ne_missing(pl.col(k).shift(1)) for k in wire)
        flagged = active.with_columns(pl.any_horizontal(changed).alias("_change"))
        flagged = flagged.with_columns(pl.col("_change").shift(-1).fill_null(True).alias("_last"))
        # Every run has one first and one last row, so the two selections align.
        return flagged.filter(pl.col("_change")).select("_g", "_t", *wire).with_columns(
            flagged.filter(pl.col("_last"))["_to"])
    changed = [(pl.col("_t") != pl.col("_to").shift(1).over("_g")).fill_null(True)]
    changed.extend(pl.col(k).ne_missing(pl.col(k).shift(1).over("_g")) for k in wire)
    active = active.with_columns(pl.any_horizontal(changed).alias("_change"))
    active = active.with_columns(pl.col("_change").cast(pl.Int64).cum_sum().over("_g").alias("_run"))
    return active.group_by("_g", "_run", maintain_order=True).agg(
        pl.col("_t").first(), pl.col("_to").last(), *(pl.col(k).first() for k in wire)
    )


def state_table(active, scales, width, time_scale, by):
    """Coalesce a projected trace by its transmitted state and describe it as an
    interval-encoded partial state table.

    ``active`` uses the partial-state convention (``_g``, ``_t``, ``_to``,
    ``_s{i}``): the first ``len(scales)`` coordinates are exact scaled integers,
    the rest are Boolean support/presence flags. The coalescing rule is the one
    ``wire_records`` applies before building Python rows, and the description
    is the layout the record codec would produce, so every consumer (columnar
    merge, completion, or the exact backend through ``decode_records``) reads
    the same partial state.
    """
    wire = [f"_s{i}" for i in range(width)]
    ordered = by == "all" and one_ordered_trace(active)
    active = coalesce_runs(active, wire, ordered=ordered)
    columns = [pl.col("_t").alias("_state_from"), pl.col("_to").alias("_state_to")]
    fields = {
        "$from": {"kind": "scaled", "column": "_state_from", "scale": str(time_scale)},
        "$to": {"kind": "scaled", "column": "_state_to", "scale": str(time_scale)},
    }
    for i, name in enumerate(wire):
        column = f"_state{i}"
        if i < len(scales):
            columns.append(pl.col(name).cast(pl.Int128).alias(column))
            fields[f"$s{i}"] = {"kind": "scaled", "column": column, "scale": str(scales[i])}
        else:
            columns.append(pl.col(name).cast(pl.Boolean).alias(column))
            fields[f"$s{i}"] = {"kind": "bool", "column": column}
    if by != "all":
        columns.append(pl.col("_g").cast(pl.String).alias("_state_group"))
        fields[by] = {"kind": "string", "column": "_state_group"}
    table = active.select(columns)
    description = {"fields": fields, "rows": table.height, "temporal": True,
                   "has_state": True, "state_width": width, "encoding": "intervals"}
    return compact_partial(table, description, scales, width, time_scale, by, ordered=ordered)


def _prime_powers(n):
    powers, p = [], 2
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        if e:
            powers.append((p, e))
        p += 1
    if n > 1:
        powers.append((n, 1))
    return powers


def _reduce_scale(table, column, scale):
    """Smallest exact scale for a scaled integer column: divide out every prime
    power of the scale that divides all values (the record codec keeps reduced
    fractions, so its scale is the lcm of the actual denominators)."""
    if scale <= 1 or not table.height:
        return table, scale
    dtype = table.schema[column]

    def divides(n):
        return table.select((pl.col(column) % pl.lit(n, dtype=dtype)).eq(0).all()).item()

    def divide(n):
        return table.with_columns((pl.col(column) // pl.lit(n, dtype=dtype)).alias(column))

    # Any common divisor must divide a prefix as well. This can rule out
    # reduction immediately, or bound the search on a long, regular time
    # grid. Always verify divisibility on the whole column before dividing.
    candidate = gcd(scale, *(x for x in table[column].head(32) if x is not None))
    if candidate == 1:
        return table, scale
    if divides(candidate):
        return divide(candidate), scale // candidate
    for p, e in _prime_powers(candidate):
        if not divides(p):
            continue
        j = e
        while j > 1 and not divides(p**j):
            j -= 1
        table = divide(p**j)
        scale //= p**j
    return table, scale


def _narrow(table, fields):
    """The record codec's physical choices: reduced exact scales, Int64 when the
    integers fit, and a literal for a constant Boolean/string column."""
    out = {}
    for name, d in fields.items():
        column = d.get("column")
        if column is None:
            out[name] = d
            continue
        series = table[column]
        if d["kind"] in ("string", "bool") and table.height and series.null_count() == 0 and series.n_unique() == 1:
            table = table.drop(column)
            out[name] = {"kind": "literal", "value": series[0]}
            continue
        if d["kind"] == "scaled" and table.height:
            # Values that fit Int64 are narrowed before the divisibility passes
            # of the scale reduction; dividing afterwards keeps them in range.
            if series.dtype == pl.Int128 and int(d["scale"]) < 2**63:
                table = _fit_int64(table, column)
            table, reduced = _reduce_scale(table, column, int(d["scale"]))
            d = {**d, "scale": str(reduced)}
            table = _fit_int64(table, column)
        out[name] = d
    return table, out


def _fit_int64(table, column):
    series = table[column]
    if series.dtype == pl.Int128:
        bound = max(abs(int(series.min() or 0)), abs(int(series.max() or 0)))
        if bound < 2**63:
            table = table.with_columns(series.cast(pl.Int64))
    return table


def _parquet_bytes(table):
    import io
    payload = io.BytesIO()
    table.write_parquet(payload, compression="zstd")
    return payload.tell()


# Rows from which an ordered all-group trace takes the state-change encoding
# without the size comparison (compact_partial).
ORDERED_CHANGES_MIN_ROWS = 65536


def _ordered_changes(numeric, coords, kept):
    """Signed changes of one ordered trace, read off neighbouring intervals.

    Where an interval starts at the previous one's end the two boundary events
    are one row holding the state difference; elsewhere the trace opens with
    its state and closes with the negated state. Starts and ends of ordered,
    disjoint intervals of positive length never share an instant otherwise, so
    these rows are the per-instant sums of the keyed aggregation.
    """
    zero, one = pl.lit(0, dtype=pl.Int128), pl.lit(1, dtype=pl.Int128)
    meets = (pl.col("_state_from") == pl.col("_state_to").shift(1)).fill_null(False)
    numeric = numeric.with_columns(meets.alias("_meets"))
    numeric = numeric.with_columns(pl.col("_meets").shift(-1).fill_null(False).alias("_met"))
    # The instants keep their column type (the general path below casts to
    # Int128 and the narrowing step returns it to Int64).
    opens = numeric.select(
        pl.col("_state_from").alias("_ev_t"),
        *((pl.col(coords[i]) - pl.when(pl.col("_meets")).then(pl.col(coords[i]).shift(1)).otherwise(zero))
          .alias(f"_ev{i}") for i in kept),
        pl.when(pl.col("_meets")).then(zero).otherwise(one).alias("_ev_active"))
    closes = numeric.filter(~pl.col("_met")).select(
        pl.col("_state_to").alias("_ev_t"),
        *((pl.col(coords[i]) * pl.lit(-1, dtype=pl.Int128)).alias(f"_ev{i}") for i in kept),
        pl.lit(-1, dtype=pl.Int128).alias("_ev_active"))
    return pl.concat([opens, closes])


def _change_table(events, decoded_rows, scales, time_scale, by, group, bools, kept, constants, positive):
    """Use the same signed-change encoding for swept and already additive partials."""
    fields = {"__event_time": {"kind": "scaled", "column": "_ev_t", "scale": str(time_scale)}}
    for index, i in enumerate(kept):
        fields[f"$s{index}"] = {"kind": "scaled", "column": f"_ev{i}", "scale": str(1 if bools[i] else scales[i])}
    if positive is None:
        fields["__active"] = {"kind": "scaled", "column": "_ev_active", "scale": "1"}
    else:
        events = events.drop("_ev_active")
    if group:
        fields[by] = {"kind": "string", "column": group}
    table, fields = _narrow(events, fields)
    layout = {"booleans": bools, "kept": kept, "constants": {str(k): v for k, v in constants.items()},
              "positive": positive}
    return table, {"rows": table.height, "temporal": False, "state_width": len(kept),
                   "has_state": True, "fields": fields, "encoding": "state_changes",
                   "event_layout": layout, "decoded_rows": decoded_rows}


def compact_partial(table, description, scales, width, time_scale, by, *, ordered=False):
    """Encode a coalesced partial trace like ``codec.write_message``: build the
    interval and the state-change encodings columnar and keep the smaller.

    The state-change layout follows ``codec.event_records`` (per-group signed
    deltas at each boundary, a positive coordinate or an active counter,
    constant Boolean coordinates elided), which ``partial_columnar.restore_table``
    reconstructs exactly before any merge. ``ordered`` states that ``table`` is
    one all-group trace of ordered, disjoint intervals of positive length
    (``one_ordered_trace``); its changes then come from neighbouring rows."""
    fields = description["fields"]
    coords = [fields[f"$s{i}"]["column"] for i in range(width)]
    bools = [fields[f"$s{i}"]["kind"] == "bool" for i in range(width)]
    group = fields.get(by, {}).get("column") if by != "all" else None

    def interval_form():
        intervals, interval_fields = _narrow(table, fields)
        return intervals, {**description, "fields": interval_fields}

    if not table.height:
        return interval_form()
    numeric = table.with_columns(*(pl.col(c).cast(pl.Int128) for c in coords))
    if any(numeric[coords[i]].null_count() for i in range(width) if not bools[i]):
        return interval_form()  # an unknown extremum has no signed change (codec.event_records)
    positive = next((i for i in range(width) if not bools[i] and int(numeric[coords[i]].min()) > 0), None)
    constants = {i: bool(numeric[coords[i]][0]) for i in range(width)
                 if bools[i] and numeric[coords[i]].n_unique() == 1}
    kept = [i for i in range(width) if i not in constants]
    keys = [group] if group else []
    deltas = [f"_ev{i}" for i in kept]
    if ordered and not keys and not any(numeric[coords[i]].null_count() for i in kept):
        events = _ordered_changes(numeric, coords, kept)
    else:
        starts = numeric.select(*keys, pl.col("_state_from").cast(pl.Int128).alias("_ev_t"),
                                *(pl.col(coords[i]).alias(f"_ev{i}") for i in kept),
                                pl.lit(1, dtype=pl.Int128).alias("_ev_active"))
        ends = numeric.select(*keys, pl.col("_state_to").cast(pl.Int128).alias("_ev_t"),
                              *((pl.col(coords[i]) * pl.lit(-1, dtype=pl.Int128)).alias(f"_ev{i}") for i in kept),
                              pl.lit(-1, dtype=pl.Int128).alias("_ev_active"))
        events = pl.concat([starts, ends]).group_by(*keys, "_ev_t").agg(
            *(pl.col(k).sum() for k in (*deltas, "_ev_active")))
    events = events.filter(pl.any_horizontal(pl.col(k) != 0 for k in (*deltas, "_ev_active"))).sort(*keys, "_ev_t")
    running = events.select((pl.col("_ev_active").cum_sum().over(keys) if keys else pl.col("_ev_active").cum_sum()).alias("_a"))
    if running.select((~pl.col("_a").is_in([0, 1])).any()).item():
        return interval_form()  # overlapping traces keep the interval encoding
    changes = _change_table(events, table.height, scales, time_scale, by, group, bools, kept, constants, positive)
    # A long ordered all-group trace is stored as its state changes without
    # building the interval form: the changes hold one instant per row where
    # the intervals hold two, and comparing the two forms costs a narrowing
    # pass and two trial Parquet encodes of the whole table (0.41 of the 0.76 s
    # this function took for a 3.4M-row trace). Shorter traces and keyed
    # traces keep the smaller of the two encodings.
    if ordered and not keys and table.height >= ORDERED_CHANGES_MIN_ROWS:
        return changes
    intervals = interval_form()
    return changes if _parquet_bytes(changes[0]) < _parquet_bytes(intervals[0]) else intervals


def _additive_changes(events, projection, scales, time_scale, spans, by):
    """Encode one complete time span directly from its sorted endpoint sums.

    For a linear coordinate the difference of consecutive running totals is
    the signed input change itself. Support flags still need running counts,
    and a strictly positive coordinate can stand in for the activity bit.
    A grouped trace, a cap, or an ordered extremum needs the general sweep.
    """
    if (by != "all" or len(spans) != 1 or projection.atoms or projection.cap is not None
            or events.height <= ORDERED_CHANGES_MIN_ROWS):
        return None
    lo, hi = (t * time_scale for t in spans[0])
    instants = events["_t"]
    # The input comes from sum_events. An endpoint outside the requested
    # span requires the sweep's clipping and domain checks.
    if (instants[0] != lo or instants[-1] != hi or lo >= hi
            or not events.select((pl.col("_t") > pl.col("_t").shift()).all()).item()):
        return None
    numeric = [f"b{i}" for i in range(len(projection.basis))]
    support = ["_n" if k == "n" else "_rows" for k in projection.supports]
    if projection.presence:
        support.append("_rows")
    names = list(dict.fromkeys(numeric + support))
    if not names or any(events[k].null_count() for k in names):
        return None
    running = events.select(pl.col(k).cum_sum() for k in names)
    if any(running[k][-1] != 0 for k in names):
        return None
    intervals = events.height - 1
    positive = next((i for i, k in enumerate(numeric) if running[k].head(intervals).min() > 0), None)
    columns = [instants.alias("_ev_t")]
    columns.extend(events[k].alias(f"_ev{i}") for i, k in enumerate(numeric))
    constants = {}
    kept = list(range(len(numeric)))
    for i, k in enumerate(support, len(numeric)):
        present = running[k] > 0
        if present.head(intervals).sum() in (0, intervals):
            constants[i] = present[0]
        else:
            kept.append(i)
            flag = present.cast(pl.Int64)
            columns.append((flag - flag.shift(1, fill_value=0)).alias(f"_ev{i}"))
    del running
    # The all-group domain exists even while no rows are active. Both
    # endpoints survive, and each remaining interior change splits one run.
    boundary = (instants == int(lo)).cast(pl.Int64) - (instants == int(hi)).cast(pl.Int64)
    columns.append(boundary.alias("_ev_active"))
    deltas = pl.DataFrame(columns)
    deltas = deltas.filter(pl.any_horizontal(pl.col(k) != 0 for k in deltas.columns[1:]))
    if deltas.height - 1 < ORDERED_CHANGES_MIN_ROWS:
        return None
    bools = [False] * len(numeric) + [True] * len(support)
    return _change_table(deltas, deltas.height - 1, scales, time_scale, by, None,
                         bools, kept, constants, positive)


def projected_state_table(events, projection, scales, working, time_scale, spans, by, trace=None):
    """Materialize the partial at the end of a lift, including a multi-batch lift."""
    started = perf_counter()
    changes = _additive_changes(events, projection, scales, time_scale, spans, by)
    if changes is not None:
        if trace is not None:
            trace.update(pre_coalescing_rows=events.height - 1,
                         direct_change_seconds=perf_counter() - started)
        return changes
    active = sweep_events(events, projection, scales, working, time_scale, spans, by, trace, records=False)
    active, _ = projected_active_frame(active, projection, scales)
    width = len(scales) + len(projection.supports) + int(projection.presence)
    return state_table(active, scales, width, time_scale, by)


def projected_event_records(
    table, projection, *, value_scale, value_bound, time_scale, spans, by, trace=None,
    partial_frames=None,
):
    began = perf_counter()
    def decline(reason):
        if trace is not None:
            trace['projected_fallback_reason'] = reason
        return None
    if projection.cap is not None and (
        len(projection.basis) != 1 or projection.cap < 0
    ):
        return decline("unsupported_cap")
    if set(projection.supports) - {"n", "rows"}:
        return decline("unsupported_support")
    if any(
        c and name not in {"s", "n", "rows"}
        for row in projection.basis
        for name, c in zip(projection.names, row)
    ):
        return decline("unsupported_basis")
    working, scales, coefficients_by_output = {}, [], []
    seen = pl.col("_v").is_not_null().cast(pl.Int128)
    for index, row in enumerate(projection.basis):
        coefficients = dict(zip(projection.names, row))
        cs = coefficients.get("s", F(0)) / value_scale
        cn, cr = coefficients.get("n", F(0)), coefficients.get("rows", F(0))
        scale = lcm(
            cs.denominator,
            cn.denominator,
            cr.denominator,
            projection.cap.denominator if projection.cap is not None else 1,
        )
        a, b, c = (int(x * scale) for x in (cs, cn, cr))
        coefficients_by_output.append((a, b, c))
        # Even a zero-valued source must be able to construct every native
        # literal. A small product bound alone does not bound its coefficient.
        if any(not -(2**127) <= x < 2**127 for x in (a, b, c)):
            return decline("coefficient_literal_exceeds_int128")
        if projection.cap is not None and not 0 <= int(projection.cap * scale) < 2**127:
            return decline("cap_literal_exceeds_int128")
        # Includes enter+exit sums at a shared endpoint, before cancellation.
        bound = 2 * table.height * (abs(a) * value_bound + abs(b) + abs(c))
        if bound >= 2**126:
            return decline("projected_accumulator_bound_exceeds_int128")
        working[f"b{index}"] = (
            pl.col("_v").cast(pl.Int128).fill_null(0) * pl.lit(a, dtype=pl.Int128)
            + seen * pl.lit(b, dtype=pl.Int128)
            + pl.lit(c, dtype=pl.Int128)
        )
        scales.append(scale)
    atoms = {}
    if projection.atoms:
        from .extrema import ordered_representative
        from .fast import Unavailable, numeric

        value = numeric(pl.col("_v"), value_scale, value_bound)
        cuts = dict(projection.atom_cuts)
        try:
            for atom in projection.atoms:
                atoms[atom] = ordered_representative(value, cuts[atom]) if cuts.get(atom) else value
        except Unavailable:
            return decline("ordered_atom_exceeds_int128")
        scales.extend(column.scale for column in atoms.values())
    # Producer coverage drives group domain even when P is absent from the wire.
    working["_rows"] = pl.lit(1, dtype=pl.Int128)
    if "n" in projection.supports:
        working["_n"] = seen
    if trace is not None:
        trace.update(source_rows=table.height, source_event_rows=2*table.height,
                     accumulator_columns=list(working), arithmetic_dtype="Int128")
    # Extremum rows are attached at the instants of the events, so every instant is kept for them.
    times = sorted({int(t * time_scale) for span in spans for t in span}) if by == "all" else []
    if (times and not atoms and table.height >= LINEAR_EVENTS_MIN_ROWS and table["_v"].dtype.is_integer()
            and not table["_a"].null_count() and not table["_b"].null_count()):
        source = _support_run(table, coefficients_by_output)
        events, met = _summed_linear_events(source, coefficients_by_output, "_n" in working, times)
        if trace is not None:
            trace["linear_event_rows"] = table.height
            trace["support_rows_elided"] = table.height - source.height
    else:
        events, met = endpoint_events(table, working, by, cancel=not atoms)
        if times:
            events = pl.concat([
                events,
                pl.DataFrame({"_g": ["*"] * len(times), "_t": times,
                              **{k: [0] * len(times) for k in working}}, schema=events.schema),
            ])
        events = sum_events(events, list(working), by)
    if trace is not None:
        trace.update(cancelled_endpoint_pairs=met)
        trace.update(endpoint_rows=events.height, event_projection_sort_seconds=perf_counter()-began,
                     accumulator_dtypes={k:str(events.schema[k]) for k in working})
    if atoms:
        from .extrema import attach_extrema, atom_law
        from .fast import Unavailable

        extrema_began = perf_counter()
        rows = table.select("_g", "_a", "_b", *(c.expression.alias(a) for a, c in atoms.items()))
        try:
            events = attach_extrema(events, rows, {a: atom_law(a) for a in atoms})
        except Unavailable:
            return decline("extremum_exceeds_int64_order_key")
        if trace is not None:
            trace.update(range_extrema=list(atoms), range_extrema_seconds=perf_counter() - extrema_began)
    if partial_frames == "table":
        return projected_state_table(events, projection, scales, list(working), time_scale, spans, by, trace)
    if partial_frames is not None and partial_frames == "frame":
        active = sweep_events(events, projection, scales, list(working), time_scale, spans, by, trace, records=False)
        return (*projected_active_frame(active, projection, scales), list(scales))
    if partial_frames is not None:
        # The batch accumulator sums event deltas across batches and sweeps
        # once; an empty record list marks the batch (see stream_partials).
        # Extrema are not deltas: each batch keeps its coalesced extremum rows,
        # and the final sweep takes their range extremum.
        extrema = None
        if atoms:
            from .extrema import extrema_rows

            extrema = extrema_rows(events, list(atoms))
            events = events.drop(*atoms)
        partial_frames.append({"kind": "at_events", "events": events, "scales": list(scales),
                               "working": list(working), "time_scale": time_scale,
                               "spans": spans, "by": by, "projection": projection,
                               "extrema": extrema})
        if trace is not None:
            trace.update(python_record_rows=0, columnar_partial_batch=True)
        return []
    return sweep_events(events, projection, scales, list(working), time_scale, spans, by, trace)


def sweep_events(events, projection, scales, working, time_scale, spans, by, trace=None, records=True):
    """Exact active-state sweep over summed event deltas, then coalesced wire records.

    With ``records=False`` the active state frame (``_g``, ``_t``, ``_to`` and
    the wire coordinates) is returned instead, for a columnar continuation.
    """
    began = perf_counter()
    active = events.with_columns(*(pl.col(k).cum_sum().over("_g") for k in working))
    active = active.with_columns(pl.col("_t").shift(-1).over("_g").alias("_to"))
    active = active.filter(pl.col("_to").is_not_null())
    if by != "all":
        active = active.filter(pl.col("_rows") > 0)
    else:
        active = active.filter(
            pl.any_horizontal(
                [
                    (pl.col("_t") >= int(a * time_scale))
                    & (pl.col("_to") <= int(b * time_scale))
                    for a, b in spans
                ]
            )
        )
    wire = {f"b{i}": pl.col(f"b{i}") for i in range(len(projection.basis))}
    if projection.cap is not None:
        # The compiler admits saturation only for nonnegative contributions.
        # Apply it to the exact active count, after all signed expirations.
        wire["b0"] = pl.col("b0").clip(
            upper_bound=pl.lit(int(projection.cap * scales[0]), dtype=pl.Int128)
        )
    wire.update({atom: pl.col(atom) for atom in projection.atoms})
    wire.update(
        {
            "seen_" + name: pl.col("_n" if name == "n" else "_rows") > 0
            for name in projection.supports
        }
    )
    if projection.presence:
        wire["present"] = pl.col("_rows") > 0
    active = active.select("_g", "_t", "_to", *(e.alias(k) for k, e in wire.items()))
    if trace is not None:
        trace.update(pre_coalescing_rows=active.height, projected_sweep_seconds=perf_counter()-began)
    if not records:
        return active
    return wire_records(active, projection, scales, time_scale, by, trace)


def wire_records(active, projection, scales, time_scale, by, trace=None):
    # Coalesce by the transmitted observation state before creating Python rows.
    began = perf_counter()
    basis = len(projection.basis)
    wire = [f"b{i}" for i in range(basis)] + list(projection.atoms) + ["seen_"+n for n in projection.supports]
    if projection.presence:
        wire.append("present")
    # An unknown extremum equals another unknown one (NULL-aware comparison).
    changed = [(pl.col("_t") != pl.col("_to").shift(1).over("_g")).fill_null(True)]
    changed.extend(pl.col(k).ne_missing(pl.col(k).shift(1).over("_g")) for k in wire)
    active = active.with_columns(pl.any_horizontal(changed).alias("_change"))
    active = active.with_columns(
        pl.col("_change").cast(pl.Int64).cum_sum().over("_g").alias("_run")
    )
    active = active.group_by("_g", "_run", maintain_order=True).agg(
        pl.col("_t").first(), pl.col("_to").last(), *(pl.col(k).first() for k in wire)
    )
    if trace is not None:
        trace.update(native_state_coalescing=True, post_native_coalescing_rows=active.height,
                     native_coalescing_seconds=perf_counter()-began)
    began = perf_counter()
    records = [
        Record(
            F(row["_t"], time_scale),
            F(row["_to"], time_scale),
            {
                **({by: row["_g"]} if by != "all" else {}),
                "__state__": tuple(
                    F(row[f"b{i}"], scales[i]) for i in range(basis)
                )
                + tuple(
                    None if row[atom] is None else F(row[atom], scales[basis + j])
                    for j, atom in enumerate(projection.atoms)
                )
                + tuple(row["seen_" + name] for name in projection.supports)
                + ((row["present"],) if projection.presence else ()),
            },
        )
        for row in active.iter_rows(named=True)
    ]
    if trace is not None:
        trace.update(python_record_rows=len(records), python_record_seconds=perf_counter()-began)
    return records


def moment_wire_records(reduced, projection, *, value_scale, time_scale, by, trace=None):
    """Project exact moments after sweep, with the same wire coalescing as direct projection."""
    began = perf_counter()
    def decline(reason):
        if trace is not None:
            trace['matched_fallback_reason'] = reason
        return None
    if projection.atoms or (projection.cap is not None and len(projection.basis)!=1):
        return decline("unsupported_projection")
    if any(n not in reduced.columns for n in projection.supports):
        return decline("unsupported_support")
    scales=[];wire={}
    for i,row in enumerate(projection.basis):
        coefficients={n:c/F(value_scale if n=='s' else 1) for n,c in zip(projection.names,row) if c}
        if any(n not in {'s','n','rows'} or n not in reduced.columns for n in coefficients):
            return decline("unsupported_basis")
        scale=lcm(*(c.denominator for c in coefficients.values()),
                  projection.cap.denominator if projection.cap is not None else 1)
        integers={n:int(c*scale) for n,c in coefficients.items()}
        if any(not -2**127<=c<2**127 for c in integers.values()):
            return decline("coefficient_literal_exceeds_int128")
        bound=sum(abs(c)*(largest(reduced[n])) for n,c in integers.items())
        if bound>=2**126:
            return decline("projection_product_bound_exceeds_int128")
        result=pl.lit(0,dtype=pl.Int128)
        for n,c in integers.items():
            result=result+pl.col(n).cast(pl.Int128)*pl.lit(c,dtype=pl.Int128)
        if projection.cap is not None:
            cap=int(projection.cap*scale)
            if not 0<=cap<2**127:
                return decline("cap_literal_exceeds_int128")
            result=result.clip(upper_bound=pl.lit(cap,dtype=pl.Int128))
        wire[f'b{i}']=result;scales.append(scale)
    wire.update({'seen_'+n:pl.col(n)>0 for n in projection.supports})
    if projection.presence:
        wire['present']=pl.col('rows')>0
    active=reduced.select('_g','_t','_to',*(v.alias(k) for k,v in wire.items()))
    if trace is not None:
        trace['moment_wire_projection_seconds'] = perf_counter()-began
    return wire_records(active,projection,scales,time_scale,by,trace)
