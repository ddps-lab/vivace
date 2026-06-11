"""LAMBADA-style exchange prototype for motivation experiments.

This module is intentionally small and measurement-oriented.  It emulates the
generic serverless dataflow shape used by LAMBADA-style analytics systems:
workers run a scan/map stage over temporal interval input, materialize shuffle
shards in shared storage, and reducers read those shards before computing the
final query result.
"""

from __future__ import annotations

import traceback
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import boto3
import polars as pl

from vivace_olap.core.aligned import (
    coalesce_aligned_timeline,
    empty_winner_timeline,
    normalize_entity_keys,
    winner_timeline_intervals,
)
from vivace_olap.core.config import (
    DatasetSpec,
    QuerySpec,
    resolve_dataset_spec_with_override,
    resolve_query_spec,
)
from vivace_olap.core.interval import (
    _filter_sentinel_values,
    read_materialized_intervals,
    read_scd2_intervals,
)
from vivace_olap.core.q2_partials import (
    finalize_interval_q2_partials,
    interval_q2_partials,
)
from vivace_olap.core.queries import (
    count_timeline_from_intervals,
    threshold_count_timeline,
)
from vivace_olap.carriers.count_delta import (
    count_delta_events_from_intervals,
    count_timeline_from_delta_events,
)
from vivace_olap.lambda_exec.io import (
    deserialize_dataframe,
    schema_hash,
    serialize_dataframe,
)

SUPPORTED_LAMBADA_LIKE_QUERIES = ("q2", "q4", "aq_winner")
SUPPORTED_COLD_TIER_FORMS = ("scd2", "interval")
_BUCKET_COLUMN = "_lambada_bucket"
_EXCHANGE_GROUP_FIELD = "exchange_group"
_FINAL_BUCKET_FIELD = "bucket"


def _unique(columns: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(column) for column in columns if column))


def _query_options(event_or_options: Mapping[str, Any], query_name: str) -> dict[str, Any]:
    raw = event_or_options.get("query_options", event_or_options)
    options = dict(raw) if isinstance(raw, Mapping) else {}
    nested = options.get(query_name)
    if isinstance(nested, Mapping):
        merged = dict(options)
        merged.update(nested)
        return merged
    return options


def _as_column_list(value: Any, default: Sequence[str]) -> list[str]:
    if value is None:
        return _unique(default)
    if isinstance(value, str):
        if value.lower() in {"", "none", "null", "global"}:
            return []
        return _unique(part.strip() for part in value.split(","))
    if isinstance(value, Sequence):
        return _unique(str(part) for part in value)
    raise TypeError(f"group column option must be a string or list, got {type(value).__name__}")


def q2_group_columns(query_spec: QuerySpec, options: Mapping[str, Any] | None = None) -> list[str]:
    options = options or {}
    raw = options.get("group_columns", options.get("group_column", options.get("bucket_by")))
    return _as_column_list(raw, [query_spec.group_column])


def q4_group_column(query_spec: QuerySpec, options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    if "group_literal" in options or options.get("global_group"):
        return str(options.get("group_literal_column") or "lambada_group")
    return str(options.get("group_column") or query_spec.group_column)


def q4_group_literal(options: Mapping[str, Any] | None = None) -> str | None:
    options = options or {}
    if "group_literal" in options:
        return str(options["group_literal"])
    if options.get("global_group"):
        return "all"
    return None


def q2_value_column(query_spec: QuerySpec, options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    return str(options.get("value_column") or query_spec.aggregation_value_column)


def q2_prepare_mode(options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    mode = str(options.get("prepare_mode") or "raw").lower()
    aliases = {
        "partial": "partials",
        "partial_aggregate": "partials",
        "partial_aggregates": "partials",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"raw", "partials"}:
        raise ValueError(f"Unsupported q2 prepare_mode '{mode}'")
    return mode


def exchange_payload_mode(options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    mode = str(options.get("exchange_payload_mode") or "query_projected").lower()
    aliases = {
        "projected": "query_projected",
        "query": "query_projected",
        "state": "interval_state",
        "raw_state": "interval_state",
        "full_state": "interval_state",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"query_projected", "interval_state"}:
        raise ValueError(f"Unsupported exchange_payload_mode '{mode}'")
    return mode


def _state_key_columns(options: Mapping[str, Any] | None = None) -> list[str]:
    options = options or {}
    if exchange_payload_mode(options) != "interval_state":
        return []
    raw = options.get("state_key_columns")
    return _as_column_list(raw, [])


def q4_value_column(query_spec: QuerySpec, options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    return str(options.get("value_column") or options.get("selection_column") or query_spec.selection_column)


def q4_prepare_mode(options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    mode = str(options.get("prepare_mode") or "intervals").lower()
    aliases = {
        "raw": "intervals",
        "interval": "intervals",
        "delta": "deltas",
        "count_delta": "deltas",
        "count_deltas": "deltas",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"intervals", "deltas"}:
        raise ValueError(f"Unsupported q4 prepare_mode '{mode}'")
    return mode


def q4_threshold(query_spec: QuerySpec, options: Mapping[str, Any] | None = None) -> float:
    options = options or {}
    return float(options.get("value_threshold", options.get("selection_threshold", query_spec.selection_threshold)))


def q4_op(query_spec: QuerySpec, options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    return str(options.get("value_op") or options.get("selection_op") or query_spec.selection_op)


def q4_count_threshold(query_spec: QuerySpec, options: Mapping[str, Any] | None = None) -> int:
    options = options or {}
    return int(options.get("count_threshold", query_spec.count_threshold))


def aq_winner_plan(options: Mapping[str, Any] | None = None) -> str:
    """Return the generic execution plan for aq_winner.

    ``cohort_hash`` is the standard relational window plan: the cohort is one
    partition key, so every prepared row hashes to a single reducer.
    ``time_range`` is the hand-optimized generic plan: prepared rows are range
    repartitioned (replicate + clip) into uniform time buckets so reducers can
    sweep in parallel, at the cost of a full input shuffle.
    """
    options = options or {}
    plan = str(options.get("plan") or options.get("aq_plan") or "cohort_hash").lower()
    aliases = {
        "hash": "cohort_hash",
        "single_partition": "cohort_hash",
        "window": "cohort_hash",
        "range": "time_range",
        "time-range": "time_range",
        "range_repartition": "time_range",
    }
    plan = aliases.get(plan, plan)
    if plan not in {"cohort_hash", "time_range"}:
        raise ValueError(f"Unsupported aq_winner plan '{plan}'")
    return plan


def aq_value_column(query_spec: QuerySpec, options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    return str(options.get("value_column") or query_spec.aggregation_value_column)


def aq_comparator(options: Mapping[str, Any] | None = None) -> str:
    options = options or {}
    return str(options.get("comparator") or "lt")


def aq_pk_columns(options: Mapping[str, Any] | None = None) -> list[str]:
    options = options or {}
    columns = _as_column_list(options.get("pk_columns"), [])
    if not columns:
        raise ValueError("aq_winner requires pk_columns (injected from the dataset spec or passed in options)")
    return columns


def aq_candidate_keys(
    options: Mapping[str, Any] | None = None,
    pk_columns: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    options = options or {}
    raw = options.get("candidate_keys")
    if not raw:
        raise ValueError("aq_winner requires a non-empty candidate_keys option")
    pk_columns = list(pk_columns) if pk_columns is not None else aq_pk_columns(options)
    keys: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, Mapping):
            keys.append(dict(item))
        elif len(pk_columns) == 1:
            keys.append({pk_columns[0]: item})
        else:
            raise ValueError("candidate_keys entries must be mappings when the dataset has a composite PK")
    return keys


def required_payload_columns_for_query(
    query_name: str,
    dataset_spec: DatasetSpec,
    query_spec: QuerySpec,
    options: Mapping[str, Any] | None = None,
) -> list[str]:
    options = options or {}
    base_columns = set(dataset_spec.pk_columns) | {"From", "To"}
    if query_name == "q2":
        requested = [*q2_group_columns(query_spec, options), q2_value_column(query_spec, options)]
    elif query_name == "q4":
        requested = [q4_value_column(query_spec, options)]
        if q4_group_literal(options) is None:
            requested.append(q4_group_column(query_spec, options))
    elif query_name == "aq_winner":
        requested = [aq_value_column(query_spec, options)]
    else:
        raise ValueError(f"Unsupported LAMBADA-like query '{query_name}'")
    return [column for column in _unique(requested) if column not in base_columns]


def _predicate_expr(column: str, threshold: float, op: str) -> pl.Expr:
    if op == "lt":
        return pl.col(column) < threshold
    if op == "le":
        return pl.col(column) <= threshold
    if op == "gt":
        return pl.col(column) > threshold
    if op == "ge":
        return pl.col(column) >= threshold
    if op == "eq":
        return pl.col(column) == threshold
    raise ValueError(f"Unknown predicate op: {op}")


def _require_columns(frame: pl.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Input frame is missing required columns: {', '.join(missing)}")


def _filter_aq_cohort(
    frame: pl.DataFrame,
    *,
    pk_columns: Sequence[str],
    candidate_keys: Sequence[Mapping[str, Any]],
) -> pl.DataFrame:
    """Semi-join the interval rows down to the explicit cohort."""
    if frame.height == 0:
        return frame
    cohort = pl.DataFrame({column: [key[column] for key in candidate_keys] for column in pk_columns})
    cohort = cohort.with_columns(
        [pl.col(column).cast(frame.schema[column]) for column in pk_columns]
    ).unique()
    return frame.join(cohort, on=list(pk_columns), how="semi")


def prepared_rows_for_query(
    intervals: pl.DataFrame,
    query_name: str,
    query_spec: QuerySpec,
    options: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Return query-ready interval rows before the shuffle stage."""
    options = options or {}
    if query_name == "q2":
        group_columns = q2_group_columns(query_spec, options)
        value_column = q2_value_column(query_spec, options)
        selected = _unique([*_state_key_columns(options), *group_columns, "From", "To", value_column])
        _require_columns(intervals, selected)
        prepared = (
            intervals
            .select(selected)
            .filter(pl.col(value_column).is_not_null() & (pl.col("To") > pl.col("From")))
        )
        if q2_prepare_mode(options) == "partials":
            return interval_q2_partials(prepared, value_column, group_columns)
        return prepared
    if query_name == "q4":
        group_column = q4_group_column(query_spec, options)
        value_column = q4_value_column(query_spec, options)
        literal_group = q4_group_literal(options)
        selected = _unique(
            [*_state_key_columns(options), "From", "To", value_column]
            if literal_group is not None
            else [*_state_key_columns(options), group_column, "From", "To", value_column]
        )
        _require_columns(intervals, selected)
        prepared = (
            intervals
            .select(selected)
            .filter(_predicate_expr(value_column, q4_threshold(query_spec, options), q4_op(query_spec, options)))
            .filter(pl.col("To") > pl.col("From"))
        )
        if literal_group is not None:
            prepared = prepared.with_columns(pl.lit(literal_group).alias(group_column))
        if q4_prepare_mode(options) == "deltas":
            return count_delta_events_from_intervals(prepared.select(_unique([group_column, "From", "To"])), group_column)
        return prepared.select(_unique([*_state_key_columns(options), group_column, "From", "To"]))
    if query_name == "aq_winner":
        pk_columns = aq_pk_columns(options)
        value_column = aq_value_column(query_spec, options)
        candidate_keys = aq_candidate_keys(options, pk_columns)
        selected = _unique([*pk_columns, "From", "To", value_column])
        _require_columns(intervals, selected)
        prepared = (
            intervals
            .select(selected)
            .filter(pl.col(value_column).is_not_null() & (pl.col("To") > pl.col("From")))
        )
        return _filter_aq_cohort(prepared, pk_columns=pk_columns, candidate_keys=candidate_keys)
    raise ValueError(f"Unsupported LAMBADA-like query '{query_name}'")


def shuffle_key_columns_for_query(
    query_name: str,
    query_spec: QuerySpec,
    options: Mapping[str, Any] | None = None,
) -> list[str]:
    options = options or {}
    if query_name == "q2":
        return q2_group_columns(query_spec, options)
    if query_name == "q4":
        return [q4_group_column(query_spec, options)]
    if query_name == "aq_winner":
        # The cohort is the only grouping key of a winner window, so the
        # standard hash plan degenerates to a single shuffle partition.  The
        # time_range plan bypasses hash bucketing entirely.
        return []
    raise ValueError(f"Unsupported LAMBADA-like query '{query_name}'")


def add_shuffle_bucket(
    frame: pl.DataFrame,
    *,
    bucket_columns: Sequence[str],
    reducer_count: int,
) -> pl.DataFrame:
    if reducer_count <= 0:
        raise ValueError("reducer_count must be positive")
    if reducer_count == 1 or not bucket_columns:
        return frame.with_columns(pl.lit(0, dtype=pl.Int64).alias(_BUCKET_COLUMN))
    _require_columns(frame, bucket_columns)
    return frame.with_columns(
        (
            pl.struct(list(bucket_columns)).hash(seed=0, seed_1=0, seed_2=0, seed_3=0)
            % reducer_count
        )
        .cast(pl.Int64)
        .alias(_BUCKET_COLUMN)
    )


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _us_since_epoch(value: datetime) -> int:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    delta = value - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def add_time_range_bucket(
    frame: pl.DataFrame,
    *,
    window_start: datetime,
    window_end: datetime,
    reducer_count: int,
) -> pl.DataFrame:
    """Range-repartition interval rows into uniform time buckets.

    Rows that span multiple buckets are replicated into each overlapped bucket
    and clipped to the bucket range, so every reducer can run a self-contained
    sweep over its own time slice.  Replication is the honest exchange cost of
    recreating time alignment at query time.
    """
    if reducer_count <= 0:
        raise ValueError("reducer_count must be positive")
    if window_end <= window_start:
        raise ValueError("window_end must be after window_start")
    if reducer_count == 1 or frame.height == 0:
        return frame.with_columns(pl.lit(0, dtype=pl.Int64).alias(_BUCKET_COLUMN))
    _require_columns(frame, ["From", "To"])

    time_dtype = frame.schema["From"]
    start_us = _us_since_epoch(window_start)
    end_us = _us_since_epoch(window_end)
    width_us = -(-(end_us - start_us) // reducer_count)
    return (
        frame
        .with_columns(
            ((pl.col("From").cast(pl.Int64) - start_us) // width_us)
            .clip(0, reducer_count - 1)
            .alias("_first_bucket"),
            ((pl.col("To").cast(pl.Int64) - 1 - start_us) // width_us)
            .clip(0, reducer_count - 1)
            .alias("_last_bucket"),
        )
        .with_columns(
            pl.int_ranges(pl.col("_first_bucket"), pl.col("_last_bucket") + 1, dtype=pl.Int64)
            .alias(_BUCKET_COLUMN)
        )
        .explode(_BUCKET_COLUMN)
        .with_columns(
            (pl.lit(start_us, dtype=pl.Int64) + pl.col(_BUCKET_COLUMN) * width_us).alias("_bucket_start_us")
        )
        .with_columns(
            pl.max_horizontal(
                pl.col("From"),
                pl.col("_bucket_start_us").cast(time_dtype),
            ).alias("From"),
            pl.min_horizontal(
                pl.col("To"),
                (pl.col("_bucket_start_us") + width_us).clip(upper_bound=end_us).cast(time_dtype),
            ).alias("To"),
        )
        .filter(pl.col("To") > pl.col("From"))
        .drop(["_first_bucket", "_last_bucket", "_bucket_start_us"])
    )


def add_exchange_group(frame: pl.DataFrame, *, exchange_group_count: int) -> pl.DataFrame:
    if exchange_group_count <= 0:
        raise ValueError("exchange_group_count must be positive")
    if _BUCKET_COLUMN not in frame.columns:
        raise ValueError(f"Input frame is missing required column: {_BUCKET_COLUMN}")
    return frame.with_columns(
        (pl.col(_BUCKET_COLUMN) % exchange_group_count)
        .cast(pl.Int64)
        .alias(_EXCHANGE_GROUP_FIELD)
    )


def bucketed_frames(
    frame: pl.DataFrame,
    *,
    bucket_columns: Sequence[str],
    reducer_count: int,
) -> dict[int, pl.DataFrame]:
    with_bucket = add_shuffle_bucket(frame, bucket_columns=bucket_columns, reducer_count=reducer_count)
    return {
        bucket: with_bucket.filter(pl.col(_BUCKET_COLUMN) == bucket).drop(_BUCKET_COLUMN)
        for bucket in range(reducer_count)
    }


def partitioned_frames(
    frame: pl.DataFrame,
    *,
    partition_column: str,
    partition_count: int,
    drop_partition_column: bool = False,
) -> dict[int, pl.DataFrame]:
    if partition_count <= 0:
        raise ValueError("partition_count must be positive")
    _require_columns(frame, [partition_column])
    result: dict[int, pl.DataFrame] = {}
    for partition in range(partition_count):
        part_frame = frame.filter(pl.col(partition_column) == partition)
        if drop_partition_column:
            part_frame = part_frame.drop(partition_column)
        result[partition] = part_frame
    return result


def _empty_q2_prepared(query_spec: QuerySpec, options: Mapping[str, Any]) -> pl.DataFrame:
    if q2_prepare_mode(options) == "partials":
        schema: dict[str, pl.DataType] = {column: pl.String for column in q2_group_columns(query_spec, options)}
        value_column = q2_value_column(query_spec, options)
        schema["_weighted_sum"] = pl.Float64
        schema["total_duration_s"] = pl.Int64
        schema[f"min_{value_column}"] = pl.Float64
        schema[f"max_{value_column}"] = pl.Float64
        schema["slot_count"] = pl.UInt32
        return pl.DataFrame(schema=schema)
    schema: dict[str, pl.DataType] = {column: pl.String for column in q2_group_columns(query_spec, options)}
    schema["From"] = pl.Datetime("us", "UTC")
    schema["To"] = pl.Datetime("us", "UTC")
    schema[q2_value_column(query_spec, options)] = pl.Float64
    return pl.DataFrame(schema=schema)


def _empty_q4_result(query_spec: QuerySpec, options: Mapping[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            q4_group_column(query_spec, options): pl.String,
            "From": pl.Datetime("us", "UTC"),
            "To": pl.Datetime("us", "UTC"),
            "count": pl.Int64,
        }
    )


def reduce_prepared_rows(
    query_name: str,
    prepared: pl.DataFrame,
    query_spec: QuerySpec,
    options: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Compute a reducer result from shuffled prepared rows."""
    options = options or {}
    if query_name == "q2":
        if prepared.height == 0 and not prepared.columns:
            prepared = _empty_q2_prepared(query_spec, options)
        value_column = q2_value_column(query_spec, options)
        group_columns = q2_group_columns(query_spec, options)
        partials = (
            prepared
            if q2_prepare_mode(options) == "partials"
            else interval_q2_partials(prepared, value_column, group_columns)
        )
        result = finalize_interval_q2_partials(partials, value_column, group_columns)
        if "interval_count" in result.columns:
            result = result.with_columns(pl.col("interval_count").cast(pl.Int64))
        return result
    if query_name == "q4":
        if prepared.height == 0:
            return _empty_q4_result(query_spec, options)
        group_column = q4_group_column(query_spec, options)
        timeline = (
            count_timeline_from_delta_events(prepared, group_column)
            if q4_prepare_mode(options) == "deltas"
            else count_timeline_from_intervals(prepared, group_column)
        )
        return threshold_count_timeline(timeline, q4_count_threshold(query_spec, options), group_column)
    if query_name == "aq_winner":
        pk_columns = aq_pk_columns(options)
        if prepared.height == 0:
            return empty_winner_timeline(pk_columns)
        value_column = aq_value_column(query_spec, options)
        normalized_keys = normalize_entity_keys(aq_candidate_keys(options, pk_columns), pk_columns)
        partitions = prepared.partition_by(list(pk_columns), as_dict=True)
        by_str_key = {
            tuple(str(part) for part in key): frame
            for key, frame in partitions.items()
        }
        empty_candidate = prepared.head(0)
        candidates = [
            by_str_key.get(tuple(str(key[column]) for column in pk_columns), empty_candidate)
            for key in normalized_keys
        ]
        return winner_timeline_intervals(
            candidates,
            pk_columns=pk_columns,
            candidate_keys=normalized_keys,
            value_column=value_column,
            comparator=aq_comparator(options),
        )
    raise ValueError(f"Unsupported LAMBADA-like query '{query_name}'")


def stitch_winner_timelines(
    frames: Sequence[pl.DataFrame],
    *,
    pk_columns: Sequence[str],
) -> pl.DataFrame:
    """Coalesce reducer-local winner timelines into the canonical timeline.

    The time_range plan clips winner segments at bucket boundaries, so the
    client-side finalize step concatenates the reducer outputs and merges
    adjacent segments that elect the same winner.
    """
    non_empty = [frame for frame in frames if frame.height > 0]
    if not non_empty:
        return empty_winner_timeline(pk_columns)
    merged = pl.concat(non_empty, how="diagonal_relaxed")
    return coalesce_aligned_timeline(
        merged,
        value_columns=[*list(pk_columns), "winner_value"],
        empty=empty_winner_timeline(pk_columns),
    )


def _exchange_prefix(event: Mapping[str, Any]) -> str:
    return str(event.get("exchange_prefix") or "lambada-like").strip("/")


def _event_query_id(event: Mapping[str, Any]) -> str:
    return str(event.get("query_id") or "lambada-like-query")


def _event_task_id(event: Mapping[str, Any]) -> str:
    return str(event.get("task_id") or event.get("chunk_id") or "task")


def _exchange_strategy(event: Mapping[str, Any]) -> str:
    strategy = str(event.get("exchange_strategy") or "write_combined").lower()
    aliases = {
        "wc": "write_combined",
        "write-combined": "write_combined",
        "2l": "two_level_write_combined",
        "2l-wc": "two_level_write_combined",
        "two-level-write-combined": "two_level_write_combined",
    }
    strategy = aliases.get(strategy, strategy)
    if strategy not in {"basic", "write_combined", "two_level_write_combined"}:
        raise ValueError(f"Unsupported exchange_strategy '{strategy}'")
    return strategy


def _cold_tier_form(event: Mapping[str, Any]) -> str:
    form = str(event.get("cold_tier_form") or event.get("input_form") or "scd2").lower()
    aliases = {
        "icp": "interval",
        "closed_interval": "interval",
        "materialized_interval": "interval",
        "scd": "scd2",
        "source": "scd2",
    }
    form = aliases.get(form, form)
    if form not in SUPPORTED_COLD_TIER_FORMS:
        raise ValueError(f"Unsupported cold_tier_form '{form}'")
    return form


def _exchange_group_count(event: Mapping[str, Any], reducer_count: int) -> int:
    if event.get("exchange_group_count") is not None:
        value = int(event["exchange_group_count"])
    else:
        value = max(1, round(sqrt(max(1, reducer_count))))
    if value <= 0:
        raise ValueError("exchange_group_count must be positive")
    return min(value, max(1, reducer_count))


def _local_exchange_path(event: Mapping[str, Any], key: str) -> Path:
    base = Path(str(event.get("local_exchange_dir") or "/tmp/vivace-lambada-like-exchange"))
    return base / key


def _put_payload(event: Mapping[str, Any], *, key: str, payload: bytes) -> str:
    bucket = event.get("exchange_bucket")
    if bucket:
        boto3.client("s3").put_object(Bucket=str(bucket), Key=key, Body=payload)
        return f"s3://{bucket}/{key}"
    path = _local_exchange_path(event, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return str(path)


def _read_payload(uri: str) -> bytes:
    parsed = urlparse(uri)
    if parsed.scheme == "s3":
        obj = boto3.client("s3").get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        return obj["Body"].read()
    if parsed.scheme == "local":
        return Path(parsed.path).read_bytes()
    return Path(uri).read_bytes()


def _read_payload_range(uri: str, *, offset: int, length: int) -> bytes:
    if length <= 0:
        return b""
    parsed = urlparse(uri)
    if parsed.scheme == "s3":
        end = offset + length - 1
        obj = boto3.client("s3").get_object(
            Bucket=parsed.netloc,
            Key=parsed.path.lstrip("/"),
            Range=f"bytes={offset}-{end}",
        )
        return obj["Body"].read()
    if parsed.scheme == "local":
        payload = Path(parsed.path).read_bytes()
    else:
        payload = Path(uri).read_bytes()
    return payload[offset : offset + length]


def read_frame_ref(ref: Mapping[str, Any]) -> pl.DataFrame:
    return deserialize_dataframe(_read_payload(str(ref["uri"])))


def _partition_map(ref: Mapping[str, Any], partition_field: str) -> Mapping[str, Any]:
    partitions = ref.get("partitions")
    if isinstance(partitions, Mapping):
        return partitions
    if partition_field == _FINAL_BUCKET_FIELD and isinstance(ref.get("bucket_ranges"), Mapping):
        return ref["bucket_ranges"]
    return {}


def ref_has_partition(ref: Mapping[str, Any], partition_field: str, partition_index: int) -> bool:
    if ref.get("exchange_strategy") != "write_combined":
        if partition_field == _FINAL_BUCKET_FIELD:
            return ref.get("bucket") is None or int(ref.get("bucket")) == partition_index
        return False
    partitions = _partition_map(ref, partition_field)
    return str(partition_index) in partitions


def read_combined_frame_ref(
    ref: Mapping[str, Any],
    *,
    partition_field: str,
    partition_index: int,
) -> pl.DataFrame:
    partitions = _partition_map(ref, partition_field)
    meta = partitions.get(str(partition_index))
    if meta is None:
        return pl.DataFrame()
    payload = _read_payload_range(
        str(ref["uri"]),
        offset=int(meta["offset"]),
        length=int(meta["length"]),
    )
    return deserialize_dataframe(payload)


def read_partitioned_frame_ref(ref: Mapping[str, Any], *, reducer_index: int) -> pl.DataFrame:
    if ref.get("exchange_strategy") == "write_combined":
        return read_combined_frame_ref(
            ref,
            partition_field=_FINAL_BUCKET_FIELD,
            partition_index=reducer_index,
        )
    return read_frame_ref(ref)


def write_frame_ref(
    frame: pl.DataFrame,
    event: Mapping[str, Any],
    *,
    task_id: str,
    query_name: str,
    stage: str,
    bucket: int | None = None,
) -> dict[str, Any]:
    payload = serialize_dataframe(frame)
    bucket_part = "" if bucket is None else f"/bucket-{bucket:04d}"
    key = (
        f"{_exchange_prefix(event)}/{_event_query_id(event)}/lambada_like/"
        f"{stage}/{task_id}/{query_name}{bucket_part}.parquet"
    )
    uri = _put_payload(event, key=key, payload=payload)
    ref = {
        "uri": uri,
        "rows": frame.height,
        "bytes": len(payload),
        "schema_hash": schema_hash(frame),
        "format": "parquet",
        "query_name": query_name,
        "task_id": task_id,
        "stage": stage,
    }
    if bucket is not None:
        ref["bucket"] = bucket
    return ref


def write_combined_frame_ref(
    frames_by_partition: Mapping[int, pl.DataFrame],
    event: Mapping[str, Any],
    *,
    task_id: str,
    query_name: str,
    stage: str,
    partition_field: str,
) -> dict[str, Any] | None:
    partitions: dict[str, dict[str, Any]] = {}
    payload_parts: list[bytes] = []
    offset = 0
    for partition, frame in sorted(frames_by_partition.items()):
        if frame.height == 0 and not event.get("write_empty_shards", False):
            continue
        payload = serialize_dataframe(frame)
        partitions[str(partition)] = {
            "offset": offset,
            "length": len(payload),
            "rows": frame.height,
            "bytes": len(payload),
            "schema_hash": schema_hash(frame),
        }
        payload_parts.append(payload)
        offset += len(payload)
    if not partitions:
        return None

    payload = b"".join(payload_parts)
    key = (
        f"{_exchange_prefix(event)}/{_event_query_id(event)}/lambada_like/"
        f"{stage}/{task_id}/{query_name}/combined.bin"
    )
    uri = _put_payload(event, key=key, payload=payload)
    ref: dict[str, Any] = {
        "uri": uri,
        "rows": sum(int(meta["rows"]) for meta in partitions.values()),
        "bytes": len(payload),
        "schema_hash": schema_hash(next(iter(frames_by_partition.values()))),
        "format": "parquet-segments",
        "query_name": query_name,
        "task_id": task_id,
        "stage": stage,
        "exchange_strategy": "write_combined",
        "partition_field": partition_field,
        "partitions": partitions,
    }
    if partition_field == _FINAL_BUCKET_FIELD:
        ref["bucket_ranges"] = partitions
    return ref


def _event_window(event: Mapping[str, Any]) -> tuple[str, str]:
    start = event.get("start") or event.get("execution_start") or event.get("window_start")
    end = event.get("end") or event.get("execution_end") or event.get("window_end")
    if start is None or end is None:
        raise ValueError("LAMBADA-like event requires start/end or execution_start/execution_end")
    return str(start), str(end)


def _parse_window_datetime(value: str) -> datetime:
    if "T" not in value:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _event_query_name(event: Mapping[str, Any]) -> str:
    query_name = str(event.get("query_name") or event.get("query") or "q2").lower()
    if query_name not in SUPPORTED_LAMBADA_LIKE_QUERIES:
        raise ValueError(f"Unsupported LAMBADA-like query '{query_name}'")
    return query_name


def _resolve_specs(event: Mapping[str, Any]) -> tuple[DatasetSpec, QuerySpec]:
    dataset = str(event.get("dataset") or "motivation_dense_churn")
    root_override = event.get("cold_root_override") or event.get("scd2_root")
    dataset_spec = resolve_dataset_spec_with_override(
        dataset,
        dedup_data_path=str(root_override) if root_override else None,
    )
    query_spec = resolve_query_spec(dataset_spec, event.get("query_spec"))
    return dataset_spec, query_spec


def _query_options_with_dataset_defaults(options: Mapping[str, Any], dataset_spec: DatasetSpec) -> dict[str, Any]:
    merged = dict(options)
    if exchange_payload_mode(merged) == "interval_state" and "state_key_columns" not in merged:
        merged["state_key_columns"] = list(dataset_spec.pk_columns)
    if "pk_columns" not in merged:
        merged["pk_columns"] = list(dataset_spec.pk_columns)
    return merged


def _prepare_mode_label(query_name: str, options: Mapping[str, Any]) -> str:
    if query_name == "q2":
        return q2_prepare_mode(options)
    if query_name == "q4":
        return q4_prepare_mode(options)
    return aq_winner_plan(options)


def _read_input_intervals(
    *,
    event: Mapping[str, Any],
    dataset_spec: DatasetSpec,
    query_name: str,
    query_spec: QuerySpec,
    options: Mapping[str, Any],
    start: str,
    end: str,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    input_files = event.get("input_files")
    if input_files:
        if _cold_tier_form(event) != "interval":
            raise ValueError("input_files direct scan is currently supported for interval cold tier only")
        return _read_interval_input_files(
            files=[str(path) for path in input_files],
            dataset_spec=dataset_spec,
            query_name=query_name,
            query_spec=query_spec,
            options=options,
            start=start,
            end=end,
            include_ceased=bool(event.get("include_ceased", False)),
            filter_sentinels=bool(event.get("filter_sentinels", True)),
        )

    common = {
        "dataset": dataset_spec,
        "start": start,
        "end": end,
        "required_columns": required_payload_columns_for_query(query_name, dataset_spec, query_spec, options),
        "include_ceased": bool(event.get("include_ceased", False)),
        "filter_sentinels": bool(event.get("filter_sentinels", True)),
        "pk_shard": int(event["pk_shard"]) if event.get("pk_shard") is not None else None,
        "pk_shard_count": int(event["pk_shard_count"]) if event.get("pk_shard_count") is not None else None,
    }
    form = _cold_tier_form(event)
    if form == "interval":
        intervals, stats = read_materialized_intervals(**common)
    else:
        intervals, stats = read_scd2_intervals(**common)
    stats["cold_tier_form"] = form
    return intervals, stats


def _read_interval_input_files(
    *,
    files: Sequence[str],
    dataset_spec: DatasetSpec,
    query_name: str,
    query_spec: QuerySpec,
    options: Mapping[str, Any],
    start: str,
    end: str,
    include_ceased: bool,
    filter_sentinels: bool,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    if not files:
        raise ValueError("input_files direct scan requires at least one file")

    start_dt = _parse_window_datetime(start)
    end_dt = _parse_window_datetime(end)
    pk_columns = list(dataset_spec.pk_columns)
    requested_payload = set(required_payload_columns_for_query(query_name, dataset_spec, query_spec, options))

    load_t0 = perf_counter()
    lf = pl.scan_parquet(files[0]) if len(files) == 1 else pl.scan_parquet(list(files))
    schema_names_ordered = lf.collect_schema().names()
    schema_names = set(schema_names_ordered)

    required = set(pk_columns) | {"From", "To"} | requested_payload
    if "Ceased" in schema_names:
        required.add("Ceased")
    required.update(column for column in dataset_spec.sentinel_columns if column in schema_names)
    selected = [name for name in schema_names_ordered if name in required]
    lf = lf.select(selected)
    schema_names = set(selected)

    lf = (
        lf
        .filter(pl.col("From") < pl.lit(end_dt))
        .filter(pl.col("To") > pl.lit(start_dt))
        .with_columns(
            pl.max_horizontal(pl.col("From"), pl.lit(start_dt)).alias("From"),
            pl.min_horizontal(pl.col("To"), pl.lit(end_dt)).alias("To"),
        )
        .filter(pl.col("From") < pl.col("To"))
    )
    if not include_ceased and "Ceased" in schema_names:
        lf = lf.filter(pl.col("Ceased").is_null() | ~pl.col("Ceased"))
    if filter_sentinels and dataset_spec.sentinel_columns:
        lf = _filter_sentinel_values(lf, dataset_spec.sentinel_columns)

    intervals = lf.collect(engine="streaming")
    internal_columns = [column for column in ("atom_id", "atom_start", "atom_end") if column in intervals.columns]
    if internal_columns:
        intervals = intervals.drop(internal_columns)
    keep_columns = [column for column in [*pk_columns, "From", "To"] if column in intervals.columns]
    for column in requested_payload:
        if column in intervals.columns and column not in keep_columns:
            keep_columns.append(column)
    if include_ceased and "Ceased" in intervals.columns and "Ceased" not in keep_columns:
        keep_columns.append("Ceased")
    intervals = intervals.select(keep_columns)
    load_s = perf_counter() - load_t0

    stats = {
        "carry_in": {
            "time": 0.0,
            "rows": 0,
            "files_touched": 0,
            "files": [],
            "mode": "object_split_direct_interval_scan",
        },
        "in_range": {
            "time": load_s,
            "files_touched": len(files),
            "cp_files_touched": 0,
            "anchor_files_touched": 0,
            "files": list(files),
        },
        "build_intervals": {
            "time": 0.0,
            "rows": intervals.height,
            "memory_mb": intervals.estimated_size("mb"),
            "files_touched": len(files),
            "files": list(files),
            "pk_shard": None,
            "pk_shard_count": None,
            "physical_pk_shard_selected": False,
            "pk_bucket_pruning": None,
            "entity_key_filter_count": None,
            "form": "interval",
            "atom_overlap_filter_applied": True,
            "skipped_lead_over_pk": True,
            "input_split": "object",
        },
    }
    return intervals, stats


def run_prepare_action(event: Mapping[str, Any]) -> dict[str, Any]:
    total_t0 = perf_counter()
    query_name = _event_query_name(event)
    dataset_spec, query_spec = _resolve_specs(event)
    options = _query_options_with_dataset_defaults(_query_options(event, query_name), dataset_spec)
    start, end = _event_window(event)
    reducer_count = int(event.get("reducer_count", 1))
    exchange_strategy = _exchange_strategy(event)
    if query_name == "aq_winner" and exchange_strategy == "two_level_write_combined":
        raise ValueError("aq_winner supports the 'basic' and 'write_combined' exchange strategies only")
    cold_tier_form = _cold_tier_form(event)
    exchange_group_count = _exchange_group_count(event, reducer_count)
    task_id = _event_task_id(event)

    input_t0 = perf_counter()
    intervals, build_stats = _read_input_intervals(
        event=event,
        dataset_spec=dataset_spec,
        query_name=query_name,
        query_spec=query_spec,
        options=options,
        start=start,
        end=end,
    )
    input_read_build_s = perf_counter() - input_t0

    prepare_t0 = perf_counter()
    prepared = prepared_rows_for_query(intervals, query_name, query_spec, options)
    prepare_operator_s = perf_counter() - prepare_t0

    partition_t0 = perf_counter()
    bucket_columns = shuffle_key_columns_for_query(query_name, query_spec, options)
    partition_field = _FINAL_BUCKET_FIELD
    if query_name == "aq_winner" and aq_winner_plan(options) == "time_range":
        with_bucket = add_time_range_bucket(
            prepared,
            window_start=_parse_window_datetime(start),
            window_end=_parse_window_datetime(end),
            reducer_count=reducer_count,
        )
        by_partition = partitioned_frames(
            with_bucket,
            partition_column=_BUCKET_COLUMN,
            partition_count=reducer_count,
            drop_partition_column=True,
        )
    elif exchange_strategy == "two_level_write_combined":
        with_bucket = add_shuffle_bucket(prepared, bucket_columns=bucket_columns, reducer_count=reducer_count)
        with_group = add_exchange_group(with_bucket, exchange_group_count=exchange_group_count)
        by_partition = {
            group: with_group.filter(pl.col(_EXCHANGE_GROUP_FIELD) == group).drop(_EXCHANGE_GROUP_FIELD)
            for group in range(exchange_group_count)
        }
        partition_field = _EXCHANGE_GROUP_FIELD
    else:
        by_partition = bucketed_frames(prepared, bucket_columns=bucket_columns, reducer_count=reducer_count)
    partitioned_rows = sum(frame.height for frame in by_partition.values())
    partition_s = perf_counter() - partition_t0

    write_t0 = perf_counter()
    refs: list[dict[str, Any]] = []
    write_empty = bool(event.get("write_empty_shards", False))
    if exchange_strategy == "basic":
        for bucket, frame in by_partition.items():
            if frame.height == 0 and not write_empty:
                continue
            refs.append(
                write_frame_ref(
                    frame,
                    event,
                    task_id=task_id,
                    query_name=query_name,
                    stage="prepare",
                    bucket=bucket,
                )
            )
    else:
        ref = write_combined_frame_ref(
            by_partition,
            event,
            task_id=task_id,
            query_name=query_name,
            stage="prepare",
            partition_field=partition_field,
        )
        if ref is not None:
            refs.append(ref)
    exchange_write_s = perf_counter() - write_t0

    build_intervals = build_stats.get("build_intervals", {}) if isinstance(build_stats, dict) else {}
    carry_in = build_stats.get("carry_in", {}) if isinstance(build_stats, dict) else {}
    files_touched = int(build_intervals.get("files_touched", carry_in.get("files_touched", 0)) or 0)
    source_partitions = int(build_intervals.get("source_partitions_touched", carry_in.get("source_partitions_touched", 0)) or 0)
    return {
        "status": "ok",
        "prototype": "lambada_like_exchange",
        "kind": "prepare",
        "query_id": _event_query_id(event),
        "query_name": query_name,
        "task_id": task_id,
        "dataset": dataset_spec.id,
        "query_spec": query_spec.id,
        "cold_tier_form": cold_tier_form,
        "window_start": start,
        "window_end": end,
        "reducer_count": reducer_count,
        "exchange_strategy": exchange_strategy,
        "exchange_group_count": exchange_group_count if exchange_strategy == "two_level_write_combined" else 1,
        "shuffle_key_columns": bucket_columns,
        "exchange_payload_mode": exchange_payload_mode(options),
        "prepare_mode": _prepare_mode_label(query_name, options),
        "refs": refs,
        "metrics": {
            "input_read_build_s": input_read_build_s,
            "prepare_operator_s": prepare_operator_s,
            "partition_s": partition_s,
            "exchange_write_s": exchange_write_s,
            "end_to_end_s": perf_counter() - total_t0,
            "input_interval_rows": intervals.height,
            "prepared_rows": prepared.height,
            "partitioned_rows": partitioned_rows,
            "prepared_memory_mb": prepared.estimated_size("mb"),
            "exchange_bytes": sum(int(ref["bytes"]) for ref in refs),
            "exchange_put_count": len(refs),
            "exchange_shard_count": len(refs),
            "exchange_segment_count": sum(len(ref.get("partitions", {str(ref.get("bucket", 0)): {}})) for ref in refs),
            "source_files_touched": files_touched,
            "source_partitions_touched": source_partitions,
            "source_s3_get_estimate": files_touched,
            "source_s3_list_estimate": source_partitions,
            "build_stats": build_stats,
            "prepare_mode": _prepare_mode_label(query_name, options),
        },
    }


def run_combine_action(event: Mapping[str, Any]) -> dict[str, Any]:
    total_t0 = perf_counter()
    query_name = _event_query_name(event)
    dataset_spec, query_spec = _resolve_specs(event)
    reducer_count = int(event.get("reducer_count", 1))
    exchange_group_count = _exchange_group_count(event, reducer_count)
    group_index = int(event["exchange_group_index"])
    task_id = _event_task_id(event)
    inputs = [
        ref
        for ref in list(event.get("inputs", []))
        if ref_has_partition(ref, _EXCHANGE_GROUP_FIELD, group_index)
    ]

    read_t0 = perf_counter()
    frames = [
        read_combined_frame_ref(
            ref,
            partition_field=_EXCHANGE_GROUP_FIELD,
            partition_index=group_index,
        )
        for ref in inputs
    ]
    read_exchange_s = perf_counter() - read_t0
    input_bytes = sum(
        int(_partition_map(ref, _EXCHANGE_GROUP_FIELD)[str(group_index)].get("bytes", 0) or 0)
        for ref in inputs
    )
    prepared = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()

    partition_t0 = perf_counter()
    if prepared.height > 0:
        _require_columns(prepared, [_BUCKET_COLUMN])
        by_bucket = {
            bucket: prepared.filter(pl.col(_BUCKET_COLUMN) == bucket).drop(_BUCKET_COLUMN)
            for bucket in range(reducer_count)
            if bucket % exchange_group_count == group_index
        }
    else:
        by_bucket = {}
    partition_s = perf_counter() - partition_t0

    write_t0 = perf_counter()
    ref = write_combined_frame_ref(
        by_bucket,
        event,
        task_id=task_id,
        query_name=query_name,
        stage="combine",
        partition_field=_FINAL_BUCKET_FIELD,
    )
    refs = [] if ref is None else [ref]
    exchange_write_s = perf_counter() - write_t0

    return {
        "status": "ok",
        "prototype": "lambada_like_exchange",
        "kind": "combine",
        "query_id": _event_query_id(event),
        "query_name": query_name,
        "task_id": task_id,
        "dataset": dataset_spec.id,
        "query_spec": query_spec.id,
        "exchange_strategy": "two_level_write_combined",
        "exchange_group_index": group_index,
        "exchange_group_count": exchange_group_count,
        "reducer_count": reducer_count,
        "inputs": inputs,
        "refs": refs,
        "metrics": {
            "read_exchange_s": read_exchange_s,
            "partition_s": partition_s,
            "exchange_write_s": exchange_write_s,
            "end_to_end_s": perf_counter() - total_t0,
            "input_exchange_refs": len(inputs),
            "input_exchange_bytes": input_bytes,
            "input_rows": prepared.height,
            "exchange_get_count": len(inputs),
            "exchange_put_count": len(refs),
            "exchange_bytes": sum(int(ref["bytes"]) for ref in refs),
            "exchange_shard_count": len(refs),
            "exchange_segment_count": sum(len(ref.get("partitions", {})) for ref in refs),
        },
    }


def run_reduce_action(event: Mapping[str, Any]) -> dict[str, Any]:
    total_t0 = perf_counter()
    query_name = _event_query_name(event)
    dataset_spec, query_spec = _resolve_specs(event)
    options = _query_options_with_dataset_defaults(_query_options(event, query_name), dataset_spec)
    reducer_index = event.get("reducer_index")
    task_id = _event_task_id(event)
    inputs = list(event.get("inputs", []))
    if reducer_index is not None:
        reducer_index = int(reducer_index)
        inputs = [
            ref
            for ref in inputs
            if ref_has_partition(ref, _FINAL_BUCKET_FIELD, reducer_index)
        ]

    read_t0 = perf_counter()
    frames = [
        read_partitioned_frame_ref(ref, reducer_index=int(reducer_index))
        if reducer_index is not None
        else read_frame_ref(ref)
        for ref in inputs
    ]
    read_exchange_s = perf_counter() - read_t0
    if reducer_index is not None:
        input_bytes = sum(
            int(_partition_map(ref, _FINAL_BUCKET_FIELD).get(str(reducer_index), ref).get("bytes", 0) or 0)
            for ref in inputs
        )
    else:
        input_bytes = sum(int(ref.get("bytes", 0) or 0) for ref in inputs)
    prepared = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()

    compute_t0 = perf_counter()
    result = reduce_prepared_rows(query_name, prepared, query_spec, options)
    reduce_compute_s = perf_counter() - compute_t0

    write_t0 = perf_counter()
    ref = write_frame_ref(
        result,
        event,
        task_id=task_id,
        query_name=query_name,
        stage="reduce",
        bucket=reducer_index,
    )
    final_write_s = perf_counter() - write_t0

    return {
        "status": "ok",
        "prototype": "lambada_like_exchange",
        "kind": "reduce",
        "query_id": _event_query_id(event),
        "query_name": query_name,
        "task_id": task_id,
        "dataset": dataset_spec.id,
        "query_spec": query_spec.id,
        "reducer_index": reducer_index,
        "inputs": inputs,
        "final_ref": ref,
        "metrics": {
            "read_exchange_s": read_exchange_s,
            "reduce_compute_s": reduce_compute_s,
            "final_write_s": final_write_s,
            "end_to_end_s": perf_counter() - total_t0,
            "input_exchange_refs": len(inputs),
            "input_exchange_bytes": input_bytes,
            "input_rows": prepared.height,
            "result_rows": result.height,
            "result_bytes": ref["bytes"],
            "exchange_get_count": len(inputs),
            "exchange_put_count": 1,
        },
    }


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    try:
        action = str(event.get("lambada_like_action") or event.get("action") or "").lower()
        if action == "prepare":
            return run_prepare_action(event)
        if action == "combine":
            return run_combine_action(event)
        if action == "reduce":
            return run_reduce_action(event)
        raise ValueError("lambada_like_action must be 'prepare', 'combine', or 'reduce'")
    except Exception as exc:  # pragma: no cover - runtime failure payload path
        return {
            "status": "error",
            "prototype": "lambada_like_exchange",
            "kind": str(event.get("lambada_like_action") or event.get("action") or "unknown"),
            "query_id": _event_query_id(event),
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        }
