"""Active extrema over interval rows as vector work.

A sweep keeps the active values in a heap because a running maximum cannot
retract an expired value. Offline, the same answer is a range maximum: every
interval writes the two cells of a sparse table whose power-of-two spans cover
it exactly, and one downward pass per level hands each cell to its two halves.
The work is O(N + S log S) vector operations over S segment positions, with no
per-row Python state. Ordered atoms (``lo``/``hi``) use it at the leaf, in
partial merges, and across streamed batches.
"""

from math import lcm

import numpy as np
import polars as pl

from .fast import Unavailable, numeric

_NONE = np.iinfo(np.int64).min
# Keys and their negation (min as max) must stay inside Int64.
_KEY_BOUND = 2**62


def range_max(size, left, right, keys):
    """Per position in ``[0, size)``, the largest key of the ranges
    ``[left, right)`` that contain it; ``_NONE`` where no range does."""
    table = np.full(size, _NONE, dtype=np.int64)
    if not len(keys):
        return table
    _, exponent = np.frexp((right - left).astype(np.float64))
    level = exponent.astype(np.int64) - 1
    positions = np.concatenate([left, right - (np.int64(1) << level)])
    levels = np.concatenate([level, level]).astype(np.int8)
    keys = np.concatenate([keys, keys])
    order = np.argsort(levels, kind="stable")
    positions, levels, keys = positions[order], levels[order], keys[order]
    top = int(levels[-1])
    starts = np.searchsorted(levels, np.arange(top + 2))
    shifted = np.empty_like(table)
    for k in range(top, -1, -1):
        if k < top:
            # The table holds level k+1: cell x spans [x, x + 2h). Its halves
            # are the level-k cells x (in place) and x + h.
            h = 1 << k
            shifted[h:] = table[: size - h]
            np.maximum(table[h:], shifted[h:], out=table[h:])
        a, b = starts[k], starts[k + 1]
        if b > a:
            np.maximum.at(table, positions[a:b], keys[a:b])
    return table


def attach_extrema(events, rows, laws):
    """Add one column per ``laws`` entry (name -> ``"max"`` | ``"min"``) to
    ``events``: the extremum of that integer column over the ``rows`` (``_g``,
    ``_a``, ``_b``) that cover each segment, NULL where no known value does.

    ``events`` holds every distinct endpoint of ``rows`` per group, sorted by
    (``_g``, ``_t``); its row i stands for the segment [t_i, t_{i+1})."""
    index = events.select("_g", "_t").with_row_index("_pos")
    located = rows.join(index.rename({"_t": "_a", "_pos": "_l"}), on=["_g", "_a"], how="left")
    located = located.join(index.rename({"_t": "_b", "_pos": "_r"}), on=["_g", "_b"], how="left")
    if located.select(pl.col("_l").is_null().any() | pl.col("_r").is_null().any()).item():
        raise ValueError("Extremum rows have endpoints outside the segment index")
    columns = []
    for name, law in laws.items():
        known = located.filter(pl.col(name).is_not_null() & (pl.col("_r") > pl.col("_l")))
        if known.height:
            bound = max(abs(int(known[name].min())), abs(int(known[name].max())))
            if bound >= _KEY_BOUND:
                raise Unavailable("Extremum exceeds the Int64 order key")
        sign = 1 if law == "max" else -1
        best = range_max(
            events.height,
            known["_l"].cast(pl.Int64).to_numpy(),
            known["_r"].cast(pl.Int64).to_numpy(),
            known[name].cast(pl.Int64).to_numpy() * sign,
        )
        missing = best == _NONE
        values = pl.Series(name, np.where(missing, 0, best) * sign, dtype=pl.Int64)
        columns.append(values.scatter(np.flatnonzero(missing), None))
    return events.with_columns(columns)


def extrema_rows(events, names):
    """Attached extrema as interval rows, adjacent equal values coalesced, so
    that a later ``attach_extrema`` can combine several partial results."""
    rows = events.select(
        "_g", pl.col("_t").alias("_a"), pl.col("_t").shift(-1).over("_g").alias("_b"), *names
    ).filter(pl.col("_b").is_not_null() & pl.any_horizontal(pl.col(n).is_not_null() for n in names))
    changed = [(pl.col("_a") != pl.col("_b").shift(1).over("_g")).fill_null(True)]
    changed.extend(pl.col(n).ne_missing(pl.col(n).shift(1).over("_g")).fill_null(True) for n in names)
    rows = rows.with_columns(pl.any_horizontal(changed).cast(pl.Int64).cum_sum().over("_g").alias("_run"))
    return rows.group_by("_g", "_run", maintain_order=True).agg(
        pl.col("_a").first(), pl.col("_b").last(), *(pl.col(n).first() for n in names)
    ).drop("_run")


def ordered_representative(column, cuts):
    """``Projection.encode_atom`` as a column: a value at a cut stays, any other
    value becomes the fixed representative of its open cut interval. The map
    is monotone, so it commutes with max/min."""
    representatives = [cuts[0] - 1, *cuts, cuts[-1] + 1, *((a + b) / 2 for a, b in zip(cuts, cuts[1:]))]
    scale = lcm(column.scale, *(v.denominator for v in representatives))
    factor = scale // column.scale
    bound = max(abs(int(v * scale)) for v in representatives)
    if max(scale, factor, column.bound * factor) >= 2**126:
        raise Unavailable("Ordered coordinate exceeds Int128")
    x = column.expression.cast(pl.Int128) * pl.lit(factor, dtype=pl.Int128)
    encoded = pl.lit(int((cuts[-1] + 1) * scale), dtype=pl.Int128)
    for j in reversed(range(len(cuts))):
        cut = int(cuts[j] * scale)
        lower = int((cuts[j] - 1 if j == 0 else (cuts[j - 1] + cuts[j]) / 2) * scale)
        encoded = (
            pl.when(x < cut).then(pl.lit(lower, dtype=pl.Int128))
            .when(x == cut).then(pl.lit(cut, dtype=pl.Int128))
            .otherwise(encoded)
        )
    return numeric(pl.when(x.is_not_null()).then(encoded).otherwise(None), scale, bound)


def atom_law(atom):
    return "min" if atom == "lo" else "max"
