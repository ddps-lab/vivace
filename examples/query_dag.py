"""Run the two-file, two-month plan in Figure 1 with Vivace's local kernels."""

from dataclasses import replace

import polars as pl

from reproduction.common import require
from vivace import SQLSession
from vivace.interval_sql.binding import instant
from vivace.observation_exec import codec, kernels, planner, time_exchange_transport


def compile_tree(prepared, keys_by_file, cuts, tree):
    """Each cell belongs to one order and one half-open time range."""
    tiles = tuple(
        planner.Tile(f"file{i}/range{j}", frozenset((key, j) for key in keys))
        for j in range(len(cuts) - 1)
        for i, keys in enumerate(keys_by_file)
    )
    layout = planner.Layout(tuple(k for keys in keys_by_file for k in keys), cuts, tiles)
    layout.validate()
    compiled = planner.compile_query(prepared.query, layout, tree_names=(tree,))
    return compiled, planner.preferred_plan(compiled.plans)


def trace(files, history, prepared):
    """Read each key range once. Route step states to the calendar months."""
    shards = []
    file_peaks = []
    for path in files:
        frame = pl.read_parquet(path)
        db = SQLSession({"orders": history}, rows={"orders": frame})
        shards.append(db.rows["orders"])
        # Compute each file maximum on the same rows that its leaf processes.
        file_peaks.append(db.execute_local(prepared)[0]["peak_amount"])

    keys = [sorted({row.key for row in rows}) for rows in shards]
    start, end = prepared.window
    cuts = (start, instant("2001-03-01"), end)
    months = list(zip(cuts, cuts[1:]))
    source, direct = compile_tree(prepared, keys, (start, end), "direct")
    target, root = compile_tree(prepared, keys, cuts, "time_first")

    # The two trees share the same partial SUM interface. A sliced message
    # fills one input of a monthly reducer without a second Parquet scan.
    inputs = [[] for _ in months]
    for i, (leaf, rows) in enumerate(zip(direct.children, shards, strict=True)):
        state = kernels.execute_node(source, leaf, rows=rows)
        table, schema = codec.encode_records(state.records)
        by = prepared.query.ops[state.interface.summary.at].by
        parts = time_exchange_transport.slices(table, schema, months, by)
        for j, (part, shape) in enumerate(parts):
            slot = root.children[j].children[i]
            require(slot.cells == frozenset((k, j) for k in keys[i]), "Month routing")
            inputs[j].append(replace(state, owner=slot.node, cells=slot.cells,
                                     records=codec.decode_records(part, shape)))

    maxima = [
        kernels.execute_node(target, reducer, messages=messages)
        for reducer, messages in zip(root.children, inputs, strict=True)
    ]
    peaks = []
    for message in maxima:
        # Exactly one scalar crosses each reducer-to-root edge.
        (row,) = message.records
        (peak,) = row.data["__state__"]
        peaks.append(peak)
    result = kernels.execute_node(target, root, messages=maxima)
    return file_peaks, peaks, prepared.format(result.records)[0]["peak_amount"]
