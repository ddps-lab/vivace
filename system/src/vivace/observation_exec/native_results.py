"""Restore the submitted result schema from the generated interface's payload."""

from datetime import datetime, timezone, timedelta
import json
import polars as pl

from .algebra import NotAdmitted
from .codec import encode_records, decode_records
from .fast import bindings, Unavailable
from .native_objects import _microseconds
from .native import to_utc
from .ready_merge import ColumnarReady


def result_frame(result, query_id, query_spec, pk_columns, epoch):
    if isinstance(result, ColumnarReady):
        table, desc = result.table, result.description
    else:
        table, desc = encode_records(
            result.records if hasattr(result, "records") else result
        )
    temporal = query_id != "q2"
    schema = (
        {"From": pl.Datetime("us", "UTC"), "To": pl.Datetime("us", "UTC")}
        if temporal
        else {}
    )
    if query_id in ("q1", "q3_i", "q3_u", "q3_d", "aq_winner", "aq_topk"):
        schema.update({c: pl.String for c in pk_columns})
    if query_id in ("q2", "q4"):
        schema[query_spec.group_column] = pl.String
    if query_id == "q2":
        schema.update(
            {
                f"twa_{query_spec.aggregation_value_column}": pl.Float64,
                "total_duration_s": pl.Int64,
                f"min_{query_spec.aggregation_value_column}": pl.Float64,
                f"max_{query_spec.aggregation_value_column}": pl.Float64,
            }
        )
    if query_id in ("q4", "aq_count"):
        schema["count"] = pl.Int64
    if query_id in ("aq_winner", "aq_topk"):
        schema["winner_value" if query_id == "aq_winner" else "selected_value"] = (
            pl.Float64
        )
    if query_id == "aq_topk":
        schema["rank"] = pl.Int64
    if not table.height:
        return pl.DataFrame(schema=schema)
    try:
        env = bindings(table, desc)
    except Unavailable:
        # The wire contract intentionally permits different denominators per
        # scalar/group. Decode that exact representation before formatting the
        # native result; a global Int128 scale is not a result precondition.
        rows = []
        for record in decode_records(table, desc):
            data = record.data
            row = {}
            if temporal:
                for value, name in ((record.start, "From"), (record.end, "To")):
                    micros = value * 1_000_000
                    if micros.denominator != 1:
                        raise NotAdmitted(
                            "NATIVE_TIME",
                            "Native output requires microsecond coordinates",
                        )
                    row[name] = to_utc(epoch) + timedelta(microseconds=int(micros))
            if query_id in ("q1", "q3_i", "q3_u", "q3_d", "aq_winner", "aq_topk"):
                row.update(json.loads(data["key"]))
            if query_id in ("q2", "q4"):
                row[query_spec.group_column] = data["group"]
            if query_id == "q2":
                if data["weight"].denominator != 1:
                    raise NotAdmitted(
                        "NATIVE_DURATION", "Native duration must be integral"
                    )
                row["total_duration_s"] = int(data["weight"])
                for name, target in (
                    ("value", "twa"),
                    ("min_value", "min"),
                    ("max_value", "max"),
                ):
                    row[f"{target}_{query_spec.aggregation_value_column}"] = (
                        None if data[name] is None else float(data[name])
                    )
            if query_id in ("q4", "aq_count"):
                if data["value"].denominator != 1:
                    raise NotAdmitted("NATIVE_COUNT", "Native count must be integral")
                row["count"] = int(data["value"])
            if query_id in ("aq_winner", "aq_topk"):
                row["winner_value" if query_id == "aq_winner" else "selected_value"] = (
                    float(data["value"])
                )
            if query_id == "aq_topk":
                row["rank"] = int(data["rank"])
            rows.append(row)
        return pl.DataFrame(rows, schema=schema)
    output = []

    def number(name, target, integer=False):
        column = env[name]
        if integer:
            if not table.select((column.expression % column.scale == 0).all()).item():
                raise NotAdmitted(
                    "NATIVE_DURATION", "Native integer output requires integral values"
                )
            return (column.expression // column.scale).cast(pl.Int64).alias(target)
        return (column.expression.cast(pl.Float64) / column.scale).alias(target)

    if temporal:
        epoch_us = _microseconds(
            to_utc(epoch) - datetime(1970, 1, 1, tzinfo=timezone.utc)
        )
        for field, target in (("$from", "From"), ("$to", "To")):
            column = env[field]
            if not table.select(
                ((column.numerator() * 1_000_000) % column.scale == 0).all()
            ).item():
                raise NotAdmitted(
                    "NATIVE_TIME", "Native output requires microsecond time coordinates"
                )
            output.append(
                (
                    (column.numerator() * 1_000_000 // column.scale).cast(pl.Int64)
                    + epoch_us
                )
                .cast(pl.Datetime("us", "UTC"))
                .alias(target)
            )
    if query_id in ("q1", "q3_i", "q3_u", "q3_d", "aq_winner", "aq_topk"):
        key = env["key"].expression.str.json_decode(
            pl.Struct({c: pl.String for c in pk_columns})
        )
        output.extend(key.struct.field(c).alias(c) for c in pk_columns)
    if query_id in ("q2", "q4"):
        output.append(env["group"].expression.alias(query_spec.group_column))
    if query_id == "q2":
        output += [
            number("value", f"twa_{query_spec.aggregation_value_column}"),
            number("weight", "total_duration_s", True),
            number("min_value", f"min_{query_spec.aggregation_value_column}"),
            number("max_value", f"max_{query_spec.aggregation_value_column}"),
        ]
    if query_id in ("q4", "aq_count"):
        output.append(number("value", "count", True))
    if query_id in ("aq_winner", "aq_topk"):
        output.append(
            number(
                "value", "winner_value" if query_id == "aq_winner" else "selected_value"
            )
        )
    if query_id == "aq_topk":
        output.append(number("rank", "rank", True))
    return table.select(output).select(list(schema))


def canonical_submitted_frame(frame, query_id, query_spec, pk_columns):
    """Canonical temporal fields; Q2 physical interval counts remain diagnostic."""
    from vivace.core.comparison import canonicalize_step_timeline

    groups = [query_spec.group_column] if query_id == "q2" else []
    frame = frame.with_columns(
        [
            pl.col(c).cast(pl.String)
            for c in {*pk_columns, *groups}
            if c in frame.columns
        ]
    )
    if query_id == "q2":
        frame = frame.drop("interval_count", strict=False)
        return frame.select(sorted(frame.columns)).sort(query_spec.group_column)
    keys = (
        list(pk_columns)
        if query_id in ("q1", "q3_i", "q3_u", "q3_d")
        else [query_spec.group_column]
        if query_id == "q4"
        else ["rank"]
        if query_id == "aq_topk"
        else []
    )
    dummy = not keys
    if dummy:
        frame = frame.with_columns(pl.lit("*").alias("_world"))
        keys = ["_world"]
    payload = [c for c in frame.columns if c not in [*keys, "From", "To"]]
    frame = canonicalize_step_timeline(frame, keys, payload)
    if dummy:
        frame = frame.drop("_world")
    return frame.select(sorted(frame.columns)).sort(frame.columns)
