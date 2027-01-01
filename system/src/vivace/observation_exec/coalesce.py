"""Adjacent-interval coalescing with one sort and positional boundaries.

Equal keys are contiguous after sorting, so a key change and the preceding
row's end/payload determine every new run. This also handles an unsorted
native join result without creating millions of per-key window groups or a
Python dictionary of string categories.
"""
import polars as pl

# Steps that map a row to at most one row from its payload alone: a query
# expression names payload fields, never an interval's endpoints.
ROW_STEPS = ("select", "map", "extend", "project")


def split_invariant_chain(query, start, actions):
    """Whether the operators from `start` on give the same result for any
    split of their input relation's intervals.

    True for row steps followed by the LIFT of a snapshot aggregate or of a
    fold, or by a transition, when that is the node's next action. Row steps turn the pieces
    of a row into pieces of its image. A snapshot aggregate reads the rows
    active at each instant, and the pieces of a row are active over the same
    instants as the row; a fold sums duration-weighted moments and takes
    extrema and support bounds, to which adjacent pieces of equal payload
    contribute what their union contributes. A transition reports a boundary
    where the row before it ends and a compared field differs: the
    pieces of one row meet with equal fields, and the last piece stands before
    the next row as the row did. A relation that leaves the node, a rank or a
    row count is not covered: those see the rows themselves. A step in the
    chain other than a row step (a second join, a
    gate) keeps the coalesced form too.
    """
    # A plan may list its row steps as POINTWISE actions before the LIFT.
    following = [a for a in actions if a.rule != "POINTWISE"]
    if not following or following[0].rule not in ("LIFT", "TRANSITION"):
        return False
    at = following[0].at
    if at < start or query.ops[at].kind not in (("at", "fold") if following[0].rule == "LIFT" else ("transition",)):
        return False
    if any(a.rule == "POINTWISE" and not start <= a.at < at for a in actions[: actions.index(following[0])]):
        return False
    return all(query.ops[i].kind in ROW_STEPS for i in range(start, at))


def is_sorted_by(frame, columns):
    """True when rows are in nondecreasing lexicographic order of `columns`."""
    if frame.height < 2:
        return True
    # Native string comparison already uses lexical order. Categorical keys
    # use their logical strings rather than insertion-order category codes.
    coded = frame.select([
        pl.col(name).cast(pl.String) if frame.schema[name] == pl.Categorical else pl.col(name)
        for name in columns
    ])
    ge = None  # row >= previous row (lexicographic)
    eq = pl.lit(True)
    for name in columns:
        column, previous = pl.col(name), pl.col(name).shift(1)
        # Match Polars' default NULL-first sort, including a NULL after a
        # non-NULL value (which must fail the sorted-input check).
        gt = (column.is_not_null() & previous.is_null()) | (column > previous).fill_null(False)
        same = column.eq_missing(previous)
        ge = (eq & gt) if ge is None else (ge | (eq & gt))
        eq = eq & same
    ge = ge | eq
    return bool(coded.select(ge.all()).item())


def _take_runs(frame, keys, payload, from_column, to_column, new):
    keep = [*keys, from_column, to_column, *payload]
    starts = frame.select([*keys, from_column, *payload]).filter(new)
    ends = frame.select(to_column).filter(new.shift(-1).fill_null(True))
    return starts.hstack(ends).select(keep)


def _coalesce_ordered(frame, keys, payload, from_column, to_column):
    """Run boundaries in a table whose (key, start) ordering is established."""
    changed = pl.col(from_column) != pl.col(to_column).shift(1)
    for name in [*keys, *payload]:
        changed = changed | pl.col(name).ne_missing(pl.col(name).shift(1))
    new = frame.select(changed.fill_null(True).alias('_new')).to_series()
    return _take_runs(frame, keys, payload, from_column, to_column, new)


# Bound temporary string buffers while checking long runs of identical keys.
ORDER_CHECK_ROWS = 262_144
# For longer batches, compare string keys at run boundaries.
RUN_CHECK_ROWS = 4_096


def _coalesce_string_runs(frame, keys, start, end):
    """Check key order at run boundaries and time order within each run.

    The same key-change mask also decides which adjacent intervals can
    coalesce. One preceding row per block checks both rules across the seam.
    Process the independent blocks in parallel.
    """
    from concurrent.futures import ThreadPoolExecutor

    def mask(first):
        """The rows of one block that start a new run, or None when the order does not hold."""
        extra = int(first > 0)
        block = frame.slice(first - extra, ORDER_CHECK_ROWS + extra)
        changed = block.select(pl.any_horizontal(
            pl.col(k).ne_missing(pl.col(k).shift()) for k in keys
        )).to_series()
        if not (changed | (block[start] >= block[start].shift())).all():
            return None
        if not is_sorted_by(block.select(keys).filter(changed), keys):
            return None
        return (changed | (block[start] != block[end].shift())).slice(extra)

    blocks = range(0, frame.height, ORDER_CHECK_ROWS)
    width = min(len(blocks), pl.thread_pool_size())
    if width > 1:
        with ThreadPoolExecutor(width) as pool:
            masks = list(pool.map(mask, blocks))
    else:
        masks = [mask(first) for first in blocks]
    if any(found is None for found in masks):
        return None
    return _take_runs(frame, keys, (), start, end, pl.concat(masks, rechunk=True))


def coalesce_sorted(frame, keys, payload=(), *, from_column="From", to_column="To", known_sorted_by=()):
    """Coalesce adjacent intervals with equal keys and payload, given rows
    sorted by (keys..., from). Returns None when the order does not hold."""
    order = [*keys, from_column]
    keep = [*keys, from_column, to_column, *payload]
    frame = frame.select(keep)
    if frame.height == 0:
        return frame
    if tuple(known_sorted_by) != tuple(order):
        if frame.height >= RUN_CHECK_ROWS and keys and not payload:
            schema = frame.schema
            if (all(schema[k] == pl.String for k in keys)
                    and schema[from_column] == schema[to_column]
                    and (isinstance(schema[from_column], pl.Datetime) or schema[from_column].is_integer())
                    and not any(frame[k].null_count() for k in keep)):
                return _coalesce_string_runs(frame, keys, from_column, to_column)
        if not is_sorted_by(frame, order):
            return None
    return _coalesce_ordered(frame, keys, payload, from_column, to_column)


def coalesce(frame, keys, payload=(), *, from_column="From", to_column="To", known_sorted_by=()):
    """Reuse input order when valid; otherwise sort once before the same scan."""
    keys, payload = list(keys), list(payload)
    fast = coalesce_sorted(frame, keys, payload, from_column=from_column, to_column=to_column,
                           known_sorted_by=known_sorted_by)
    if fast is not None:
        return fast
    ordered = frame.select([*keys, from_column, to_column, *payload]).sort([*keys, from_column])
    return _coalesce_ordered(ordered, keys, payload, from_column, to_column)
