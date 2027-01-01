"""Native Vivace interval admission, result contracts and logical-plan adapter."""

from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime, timezone, timedelta
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter

import polars as pl

from vivace.core.config import (
    resolve_dataset_spec,
    resolve_query_spec,
)
from vivace.core.interval import read_scd2_intervals, read_materialized_intervals
from vivace.core.comparison import canonicalize_step_timeline
from .algebra import Row, Query, Op, Expr, field, lit, expr, NotAdmitted
from .planner import layout


def to_utc(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (
        result.replace(tzinfo=timezone.utc)
        if result.tzinfo is None
        else result.astimezone(timezone.utc)
    )


@dataclass
class NativeInput:
    frame: pl.DataFrame
    view: pl.DataFrame
    rows: list[Row] | None
    keys: tuple[str, ...]
    key_values: dict
    pk_columns: tuple[str, ...]
    group_column: str
    value_column: str
    start: datetime
    end: datetime
    metrics: dict
    extra_columns: tuple[str, ...] = ()

    @classmethod
    def load(
        cls,
        dataset,
        start,
        end,
        *,
        root=None,
        form="scd2",
        regions=None,
        instance_types=None,
        value_column=None,
        group_column=None,
        extra_columns=(),
        materialize_rows=True,
    ):
        spec = resolve_dataset_spec(dataset)
        if root:
            spec = replace(spec, dedup_data_path=str(Path(root).resolve()))
        qs = resolve_query_spec(spec)
        value_column = value_column or qs.aggregation_value_column
        group_column = group_column or qs.group_column
        spec.require_interval_stable_columns(
            [value_column, *extra_columns], operation="observation query input"
        )
        reader = {"scd2": read_scd2_intervals, "icp": read_materialized_intervals}[form]
        t = perf_counter()
        frame, stats = reader(
            spec,
            start,
            end,
            regions=regions,
            instance_types=instance_types,
            include_ceased=False,
            filter_sentinels=True,
            required_columns=list(
                dict.fromkeys([value_column, group_column, *extra_columns])
            ),
        )
        loaded = perf_counter() - t
        result = cls.from_frame(
            frame,
            pk_columns=spec.pk_columns,
            group_column=group_column,
            value_column=value_column,
            start=to_utc(start),
            end=to_utc(end),
            extra_columns=extra_columns,
            materialize_rows=materialize_rows,
        )
        result.metrics.update(
            dataset_id=spec.id,
            input_form=form,
            native_reader_seconds=loaded,
            native_reader=stats,
            admission={
                "sentinel_columns": spec.sentinel_columns,
                "sentinel_value": -1,
                "include_ceased": False,
                "zero_is_observation": True,
                "path": "core.interval native reader",
            },
        )
        return result

    @classmethod
    def from_frame(
        cls,
        frame,
        *,
        pk_columns,
        group_column,
        value_column,
        start,
        end,
        extra_columns=(),
        materialize_rows=True,
    ):
        t = perf_counter()
        if (
            frame.schema[value_column] != pl.Null
            and not frame.schema[value_column].is_numeric()
        ):
            raise NotAdmitted(
                "NUMERIC_DOMAIN",
                "Bind a numeric value column; Boolean attributes can be declared as extra inputs",
            )
        if (
            frame.schema[value_column] in (pl.Float32, pl.Float64)
            and not frame[value_column].is_finite().all()
        ):
            raise NotAdmitted(
                "NUMERIC_DOMAIN", "Exact arithmetic requires finite source values"
            )
        if start >= end:
            raise NotAdmitted("WINDOW", "The query window must be nonempty")
        frame = frame.filter(
            (pl.col("From") < end) & (pl.col("To") > start)
        ).with_columns(
            pl.max_horizontal("From", pl.lit(start)).alias("From"),
            pl.min_horizontal("To", pl.lit(end)).alias("To"),
        )
        pk_columns = tuple(pk_columns)
        if frame[group_column].null_count():
            raise NotAdmitted("GROUP_DOMAIN", "Group identifiers must be known")
        value_cols = [
            c
            for c in dict.fromkeys((group_column, value_column, *extra_columns))
            if c not in pk_columns
        ]
        projected = frame.select(
            list(dict.fromkeys([*pk_columns, "From", "To", *value_cols]))
        )
        # Only representation-inert, post-admission cuts are removed. Diagnostics
        # remain tied to the original native input, retained as `frame`.
        view = canonicalize_step_timeline(projected, list(pk_columns), value_cols)
        unique = sorted(
            view.select(pk_columns).unique().iter_rows(),
            key=lambda xs: tuple(str(x) for x in xs),
        )
        key_values = {f"{i:012d}": xs for i, xs in enumerate(unique)}
        key_ids = {xs: k for k, xs in key_values.items()}
        epoch_us = (
            int((start - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds())
            * 1_000_000
            + start.microsecond
        )
        numeric_cache = {}

        def number(v):
            if v is None:
                return None
            if v not in numeric_cache:
                numeric_cache[v] = F(str(v))
            return numeric_cache[v]

        normalized = view.with_columns(
            pl.col("From").dt.epoch("us").alias("_from_us"),
            pl.col("To").dt.epoch("us").alias("_to_us"),
        )
        rows = []
        for r in normalized.iter_rows(named=True) if materialize_rows else ():
            attrs = tuple(
                (
                    c,
                    number(r[c])
                    if isinstance(r[c], (int, float)) and not isinstance(r[c], bool)
                    else r[c],
                )
                for c in extra_columns
            )
            rows.append(
                Row(
                    key_ids[tuple(r[c] for c in pk_columns)],
                    str(r[group_column]),
                    F(r["_from_us"] - epoch_us, 1_000_000),
                    F(r["_to_us"] - epoch_us, 1_000_000),
                    number(r[value_column]),
                    attrs,
                )
            )
        return cls(
            frame,
            view,
            rows if materialize_rows else None,
            tuple(key_values),
            key_values,
            pk_columns,
            group_column,
            value_column,
            start,
            end,
            {
                "native_rows": frame.height,
                "semantic_view_rows": view.height,
                "keys": len(unique),
                "groups": view[group_column].n_unique(),
                "semantic_view_seconds": perf_counter() - t,
                "native_frame_bytes": frame.estimated_size(),
                "semantic_view_bytes": view.estimated_size(),
                "representation_normalization": "post-admission adjacent equal key/payload coalescing",
            },
            tuple(extra_columns),
        )

    def layout(self, *, time_parts=2, key_parts=2, mode="TK"):
        span = F(int((self.end - self.start).total_seconds() * 1_000_000), 1_000_000)
        cuts = tuple(span * i / time_parts for i in range(time_parts + 1))
        count = min(key_parts, len(self.keys))
        units = tuple(f"b{i}" for i in range(count))
        spec = layout(units, cuts, mode, shards=count or 1)
        return replace(spec, partition_modulus=count, entity_count=len(self.keys))

    def reference_rows(self):
        if self.rows is None:
            began = perf_counter()
            expanded = type(self).from_frame(
                self.frame,
                pk_columns=self.pk_columns,
                group_column=self.group_column,
                value_column=self.value_column,
                start=self.start,
                end=self.end,
                extra_columns=self.extra_columns,
            )
            self.rows = expanded.rows
            self.metrics["reference_row_materialization_seconds"] = (
                perf_counter() - began
            )
        return self.rows

    def diagnostic_counts(self, query=None):
        prefix = []
        if query:
            for op in query.ops:
                if op.kind not in ("select", "map", "extend", "project"):
                    break
                prefix.append(op)
        needed = {"value", "group"}
        for op in prefix:
            if op.expression:
                needed |= op.expression.fields()
            for name, e in op.assignments:
                needed |= e.fields()
        frame = self.frame.filter(
            pl.col(self.value_column).is_not_null()
            & ((pl.col("To") - pl.col("From")).dt.total_seconds() > 0)
        )
        source = {
            "value": self.value_column,
            "group": self.group_column,
            **{c: c for c in self.extra_columns},
        }
        if "key" in needed:
            key_frame = pl.DataFrame(
                [
                    {**dict(zip(self.pk_columns, v)), "_key": k}
                    for k, v in self.key_values.items()
                ]
            )
            frame = frame.join(
                key_frame, on=list(self.pk_columns), how="left", validate="m:1"
            )
            source["key"] = "_key"
        fields = {name: column for name, column in source.items() if name in needed}
        counted = (
            frame.select(
                [pl.col(column).alias(name) for name, column in fields.items()]
            )
            .group_by(list(fields))
            .len()
        )
        counts = {}
        for item in counted.iter_rows(named=True):
            n = item.pop("len")
            data = {
                k: F(str(v))
                if isinstance(v, (int, float)) and not isinstance(v, bool)
                else v
                for k, v in item.items()
            }
            keep = True
            for op in prefix:
                if op.kind == "select" and op.expression.eval(data) is not True:
                    keep = False
                    break
                if op.kind == "map":
                    data["value"] = op.expression.eval(data)
                if op.kind == "extend":
                    data.update({k: e.eval(data) for k, e in op.assignments})
            if keep and data.get("value") is not None:
                counts[item["group"]] = counts.get(item["group"], 0) + n
        return counts

    def dataframe(self, records, contract="generic", query=None):
        if (
            contract == "q2"
            and self.frame.select(
                (
                    (pl.col("To") - pl.col("From")).dt.total_microseconds() % 1_000_000
                    != 0
                ).any()
            ).item()
        ):
            raise NotAdmitted(
                "NATIVE_DURATION",
                "Native Q2 truncates individual durations; compatibility requires whole-second source intervals",
            )
        out = []
        for record in records:
            r = {
                k: (float(v) if isinstance(v, F) else v) for k, v in record.data.items()
            }
            if "key" in r:
                r.update(dict(zip(self.pk_columns, self.key_values[r.pop("key")])))
            if "group" in r:
                r[self.group_column] = r.pop("group")
            if record.start is not None:
                r["From"] = self.start + timedelta(
                    microseconds=int(record.start * 1_000_000)
                )
                r["To"] = self.start + timedelta(
                    microseconds=int(record.end * 1_000_000)
                )
            if contract == "q6":
                r["count"] = int(r.pop("value"))
            if contract == "q2":
                if record.data["weight"].denominator != 1:
                    raise NotAdmitted(
                        "NATIVE_DURATION",
                        "Q2 compatibility requires whole-second duration; generic output preserves exact rational duration",
                    )
                r[f"twa_{self.value_column}"] = r.pop("value")
                r[f"min_{self.value_column}"] = r.pop("min_value")
                r[f"max_{self.value_column}"] = r.pop("max_value")
                r["total_duration_s"] = int(r.pop("weight"))
            out.append(r)
        if contract == "q6":
            schema = {
                self.group_column: pl.String,
                "From": pl.Datetime("us", "UTC"),
                "To": pl.Datetime("us", "UTC"),
                "count": pl.Int64,
            }
            return (
                pl.DataFrame(out, schema=schema)
                .select(list(schema))
                .sort([self.group_column, "From"])
            )
        if contract == "q2":
            # Diagnostic from the original native representation, not from the
            # optimized state trace. Never part of temporal semantic equality.
            lookup = self.diagnostic_counts(query)
            grouped = any(self.group_column in r for r in out) or (
                not out
                and (
                    not query
                    or any(o.kind == "fold" and o.by == "group" for o in query.ops)
                )
            )
            for r in out:
                r["interval_count"] = (
                    lookup.get(r[self.group_column], 0)
                    if grouped
                    else sum(lookup.values())
                )
            schema = {
                **({self.group_column: pl.String} if grouped else {}),
                f"twa_{self.value_column}": pl.Float64,
                "total_duration_s": pl.Int64,
                f"min_{self.value_column}": pl.Float64,
                f"max_{self.value_column}": pl.Float64,
                "interval_count": pl.Int64,
            }
            result = pl.DataFrame(out, schema=schema).select(list(schema))
            return result.sort(self.group_column) if grouped else result
        return pl.DataFrame(out) if out else pl.DataFrame()


def from_logical_plan(plan, query_spec):
    """Translate native node meanings, not a query-name dispatch table."""
    ops = []
    extra = {}
    if not plan.nodes or plan.outputs != (plan.nodes[-1].node_id,):
        raise NotAdmitted("NATIVE_IR", "A single terminal output is required")
    previous = None

    def predicate(p):
        if hasattr(p, "column"):
            name = (
                "value" if p.column == query_spec.aggregation_value_column else p.column
            )
            if p.column == query_spec.group_column:
                name = "group"
            kind = (
                "bool"
                if isinstance(p.value, bool)
                else "string"
                if isinstance(p.value, str)
                else "number"
            )
            if name not in ("value", "group"):
                extra[name] = kind
            value = F(str(p.value)) if kind == "number" else p.value
            return Expr(p.op, (field(name), Expr("lit", (value,))))
        operands = [predicate(x) for x in p.operands]
        if p.op == "not":
            return Expr("not", tuple(operands))
        result = operands[0]
        for operand in operands[1:]:
            result = Expr(p.op, (result, operand))
        return result

    for node in plan.nodes:
        if (previous is None and node.inputs) or (
            previous is not None and node.inputs != (previous,)
        ):
            raise NotAdmitted(
                "NATIVE_IR",
                "Use a linear relation pipeline; shared scalar uses are represented by aliases",
            )
        if node.operator in ("predicate_window", "boolean_window"):
            ops.append(Op("select", expression=predicate(node.predicate)))
        elif node.operator == "bind_value":
            if node.value_column != query_spec.aggregation_value_column:
                raise NotAdmitted("NATIVE_IR", "Bind a matching value input")
        elif node.operator == "duration_aggregate":
            if node.value_column != query_spec.aggregation_value_column:
                raise NotAdmitted(
                    "NATIVE_IR", "Aggregate value differs from the declared value input"
                )
            if tuple(node.group_columns) not in ((), (query_spec.group_column,)):
                raise NotAdmitted(
                    "NATIVE_IR", "Declare the matching group input for this aggregation"
                )
            ops.append(
                Op(
                    "fold",
                    "stats",
                    "group" if node.group_columns else "all",
                    domain="observed",
                )
            )
        elif node.operator == "count_timeline":
            if tuple(node.group_columns) != (query_spec.group_column,):
                raise NotAdmitted(
                    "NATIVE_IR", "Count group differs from the declared group input"
                )
            ops.append(Op("at", "count_all", "group"))
        elif node.operator == "threshold_window":
            ops.append(
                Op("select", expression=expr("gt", field(), lit(node.threshold)))
            )
        elif node.operator == "coalesce_window":
            pass
        else:
            raise NotAdmitted("NATIVE_IR", node.operator)
        previous = node.node_id
    return Query(tuple(ops), input_types=tuple(sorted(extra.items())))


def largest(values):
    """The largest absolute value of an integer column; 0 when it holds none. The two ends take half the time of the
    column's absolute values, which are a column of their own (each kernel call bounds its inputs)."""
    low, high = values.min(), values.max()
    return 0 if low is None else max(-low, high)
