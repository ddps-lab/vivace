"""Independent hand-written mean-eligible-count baseline with the same information.

Numeric integral plus observed-window union is specified directly. The compiler
and FunctionalProgram are not called. Interval union uses a running maximum.
"""

from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
import polars as pl
from .native_objects import read_source
from .algebra import Record
import json


def partials(source, *, s3_client=None):
    table, header, metrics = read_source(
        source, s3_client=s3_client, required_fields={"group", "value"}
    )
    began = perf_counter()
    desc = header["records"]["fields"]["value"]
    if desc["kind"] == "null":
        value = pl.lit(None, dtype=pl.Int128)
    elif desc["kind"] == "scaled":
        value = pl.col(desc["column"]).cast(pl.Int128)
    else:
        raise ValueError("Manual control requires native scaled values")
    known = value.is_not_null()
    eligible = known & (value * 20 < int(desc.get("scale", 1)))
    duration = pl.col("_to").cast(pl.Int128) - pl.col("_from").cast(pl.Int128)
    totals = dict(
        table.group_by("_group")
        .agg(pl.when(eligible).then(duration).otherwise(0).sum().alias("_total"))
        .iter_rows()
    )
    ordered = (
        table.filter(known)
        .select("_group", "_from", "_to")
        .group_by("_group", "_from")
        .agg(pl.col("_to").max())
        .sort("_group", "_from", "_to")
    )
    grouped = ordered.with_columns(pl.col("_to").cum_max().over("_group").alias("_end"))
    grouped = grouped.with_columns(
        pl.col("_end").shift(1).over("_group").alias("_previous")
    )
    grouped = grouped.with_columns(
        (pl.col("_previous").is_null() | (pl.col("_from") > pl.col("_previous")))
        .cast(pl.Int64)
        .cum_sum()
        .over("_group")
        .alias("_island")
    )
    unioned = grouped.group_by("_group", "_island").agg(
        pl.col("_from").min(), pl.col("_to").max()
    )
    windows = defaultdict(list)
    for group, _, a, b in unioned.iter_rows():
        windows[group].append((a, b))
    metrics["native_kernel_seconds"] = perf_counter() - began
    return totals, windows, metrics


def partial_message(compilation, node, source, *, s3_client=None):
    """Hand-written source kernel using the identical proved interface/transport."""
    from .kernels import Message, query_id
    from .algebra import Query, Op, expr, field, lit, NotAdmitted
    from .native_objects import validate_source_task

    validate_source_task(compilation, node, source)
    expected = Query(
        (
            Op("map", expression=expr("lt", field(), lit(F(1, 20)))),
            Op("at", "sum", "group"),
            Op("fold", "mean", "group"),
        )
    )
    if (
        compilation.query != expected
        or not node.interface.summary
        or not node.interface.summary.functional
    ):
        raise NotAdmitted(
            "MANUAL_QUERY",
            "The manual source implements the declared mean-eligible-count interface",
        )
    totals, windows, metrics = partials(source, s3_client=s3_client)
    rows = []
    for group, total in sorted(totals.items()):
        encoded = json.dumps(
            [
                [str(F(a, 1000000)), str(F(b, 1000000))]
                for a, b in sorted(windows[group])
            ],
            separators=(",", ":"),
        )
        rows.append(
            Record(
                None,
                None,
                {"group": group, "__state__": (F(total, 1000000), encoded, True)},
            )
        )
    return Message(
        node.node,
        node.cells,
        query_id(compilation.query),
        compilation.layout.snapshot,
        node.interface,
        rows,
    ), metrics


def execute(sources, *, s3_client=None):
    totals = defaultdict(int)
    windows = defaultdict(list)
    metrics = []
    for name, source in sources.items():
        partial_totals, partial_windows, m = partials(source, s3_client=s3_client)
        for group, total in partial_totals.items():
            totals[group] += total
        for group, spans in partial_windows.items():
            windows[group].extend(spans)
        metrics.append({"owner": name, **m})
    result = []
    for group, total in sorted(totals.items()):
        merged = []
        for a, b in sorted(windows[group]):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        duration = sum(b - a for a, b in merged)
        result.append(
            Record(
                None,
                None,
                {"group": group, "value": F(total, duration) if duration else None},
            )
        )
    return result, metrics
