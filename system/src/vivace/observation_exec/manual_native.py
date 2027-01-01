"""Hand-written exact baseline for the scale mean-condition query.

It receives the same native input and output contract. All local combine and
suffix operations use vectorized integers; only final fractions become Python
objects. This provides a stronger control for compiler/runtime overhead.
"""

from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
import polars as pl
from .algebra import Record, NotAdmitted
from .native_objects import read_source


def execute(sources, *, s3_client=None):
    total = defaultdict(lambda: [0, 0])
    metrics = []
    for name, source in sources.items():
        table, header, measured = read_source(source, s3_client=s3_client)
        began = perf_counter()
        desc = header["records"]["fields"]["value"]
        if desc["kind"] != "scaled":
            raise NotAdmitted(
                "MANUAL_DOMAIN", "The scale control uses bounded scaled integer prices"
            )
        value = pl.col(desc["column"]).cast(pl.Int128)
        bound = (table[desc["column"]].abs().max() or 0) * table.height * 5
        if bound >= 2**126 or int(desc["scale"]) * table.height * 6 >= 2**126:
            raise NotAdmitted("MANUAL_DOMAIN", "Exact Int128 range exceeded")
        enters = table.select(
            "_group",
            pl.col("_from").alias("_t"),
            value.fill_null(0).alias("_s"),
            value.is_not_null().cast(pl.Int128).alias("_n"),
        )
        exits = table.select(
            "_group",
            pl.col("_to").alias("_t"),
            (value.fill_null(0) * pl.lit(-1, dtype=pl.Int128)).alias("_s"),
            (value.is_not_null().cast(pl.Int128) * pl.lit(-1, dtype=pl.Int128)).alias(
                "_n"
            ),
        )
        events = (
            pl.concat([enters, exits])
            .group_by("_group", "_t")
            .agg(pl.col("_s", "_n").sum())
            .sort("_group", "_t")
        )
        values = events.with_columns(
            pl.col("_s", "_n").cum_sum().over("_group"),
            (pl.col("_t").shift(-1).over("_group") - pl.col("_t")).alias("_duration"),
        )
        parts = values.group_by("_group").agg(
            pl.when(
                (pl.col("_n") > 0)
                & (pl.col("_s") * 5 <= pl.col("_n") * int(desc["scale"]) * 6)
            )
            .then(pl.col("_duration"))
            .otherwise(0)
            .sum()
            .alias("passed"),
            pl.when(pl.col("_n") > 0)
            .then(pl.col("_duration"))
            .otherwise(0)
            .sum()
            .alias("observed"),
        )
        for group, passed, observed in parts.iter_rows():
            total[group][0] += passed
            total[group][1] += observed
        measured["native_kernel_seconds"] = perf_counter() - began
        metrics.append({"owner": name, **measured})
    return [
        Record(None, None, {"group": g, "value": F(n, d) if d else None})
        for g, (n, d) in sorted(total.items())
    ], metrics
