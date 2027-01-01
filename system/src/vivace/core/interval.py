"""Core building block: CP → Interval representation.

Each CP row records "this PK changed to this value at this time."
Since values are step functions (constant between changes), we can
convert CPs into intervals [From, To) where the value is constant.

This enables temporal OLAP operations directly on change events
without reconstructing full snapshots.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Mapping, Sequence

import polars as pl

from vivace.core.config import DatasetSpec, resolve_dataset_spec
from vivace.core.cold_layout import load_cold_layout, periods_intersecting
from vivace.core.file_utils import (
    get_cp_only_carry_in_files,
    get_in_range_anchor_files,
    get_interval_duration_files,
    get_interval_files,
    get_interval_physical_pk_shard_count,
    get_interval_partitioned_files,
    get_open_interval_files,
    get_required_file_groups,
    get_required_files,
    get_scd2_source_files,
)
from vivace.core.storage import filter_existing_paths, join_data_path, path_exists


def _ap_period_start_for_path(path: str, data_path: str | None = None) -> datetime:
    if data_path is not None:
        layout = load_cold_layout(data_path)
        if layout.is_explicit:
            normalized_path = path.rstrip("/")
            for period in layout.periods:
                if normalized_path == join_data_path(data_path, period.ap_file).rstrip("/"):
                    return period.start
                for cp_file in period.cp_files:
                    if normalized_path == join_data_path(data_path, cp_file).rstrip("/"):
                        return period.start
            raise ValueError(f"AP file is not registered in pressure_bounded layout: {path}")
    name = os.path.basename(path)
    token = name.removesuffix('_AP.parquet').removesuffix('.parquet')
    if len(token) == 7:
        return datetime.strptime(token, '%Y-%m').replace(tzinfo=timezone.utc)
    return datetime.strptime(token, '%Y-%m-%d').replace(tzinfo=timezone.utc)


def _parse_window_dt(value: str) -> datetime:
    if "T" not in value:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _next_month(value: datetime) -> datetime:
    if value.month == 12:
        return value.replace(year=value.year + 1, month=1)
    return value.replace(month=value.month + 1)


def _is_full_month_window(start_dt: datetime, end_dt: datetime) -> bool:
    return (
        start_dt.day == 1
        and start_dt.hour == 0
        and start_dt.minute == 0
        and start_dt.second == 0
        and start_dt.microsecond == 0
        and end_dt == _next_month(start_dt)
    )


def _month_token_from_path(path: str, *, partition_prefix: str, suffix: str) -> str | None:
    for part in path.split("/"):
        if part.startswith(partition_prefix):
            return part.removeprefix(partition_prefix)
    name = os.path.basename(path)
    if name.endswith(suffix) and len(name) >= 7:
        return name[:7]
    return None


def _is_single_full_month_atom_file(
    files: list[str],
    start_dt: datetime,
    end_dt: datetime,
    *,
    partition_prefix: str,
    suffix: str,
) -> bool:
    if len(files) != 1 or not _is_full_month_window(start_dt, end_dt):
        return False
    return _month_token_from_path(files[0], partition_prefix=partition_prefix, suffix=suffix) == start_dt.strftime("%Y-%m")


def build_intervals(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
    required_columns: list[str] | None = None,
    use_anchor_points: bool = True,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
) -> pl.DataFrame:
    """Convert CP + AP data into interval representation.

    Each output row represents a time interval [From, To) during which
    a primary key held constant values.

    Args:
        dataset: Dataset identifier or DatasetSpec
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD)
        instance_types: Filter by instance types (None = all)
        regions: Filter by regions (None = all)
        include_ceased: If True, include intervals where Ceased=True
        filter_sentinels: If True, exclude intervals with sentinel values (-1)
        required_columns: Optional non-PK payload columns to keep in the
            final interval table. Internal control columns such as sentinel
            fields or `Ceased` may still be loaded temporarily for filtering.
        use_anchor_points: If False, reconstruct carry-in from CP history only
            instead of using the monthly AP accelerator.

    Returns:
        DataFrame with columns: pk_columns..., From, To, value_columns...
        where each row means "this PK had these values during [From, To)"
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    data_path = dataset_spec.dedup_data_path
    pk_columns = list(dataset_spec.pk_columns)

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)

    # 1. Load carry-in state + in-range events
    requested_payload = set(required_columns) if required_columns is not None else None
    carry_in = _load_carry_in(
        dataset_spec,
        start,
        start_dt,
        instance_types,
        regions,
        requested_payload=requested_payload,
        include_ceased=include_ceased,
        use_anchor_points=use_anchor_points,
        pk_shard=pk_shard,
        pk_shard_count=pk_shard_count,
        entity_keys=entity_keys,
    )
    in_range = _load_in_range(
        dataset_spec,
        start,
        end,
        start_dt,
        end_dt,
        instance_types,
        regions,
        requested_payload=requested_payload,
        include_ceased=include_ceased,
        pk_shard=pk_shard,
        pk_shard_count=pk_shard_count,
        entity_keys=entity_keys,
        use_anchor_points=use_anchor_points,
    )
    return _finalize_intervals(
        dataset_spec,
        pk_columns,
        carry_in,
        in_range,
        end_dt,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        required_columns=required_columns,
    )


def build_intervals_with_stats(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
    required_columns: list[str] | None = None,
    use_anchor_points: bool = True,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Build intervals and return lightweight phase-level timing / file stats."""
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    requested_payload = set(required_columns) if required_columns is not None else None

    carry_t0 = perf_counter()
    carry_in = _load_carry_in(
        dataset_spec,
        start,
        start_dt,
        instance_types,
        regions,
        requested_payload=requested_payload,
        include_ceased=include_ceased,
        use_anchor_points=use_anchor_points,
        pk_shard=pk_shard,
        pk_shard_count=pk_shard_count,
        entity_keys=entity_keys,
    )
    carry_in_time = perf_counter() - carry_t0

    in_range_t0 = perf_counter()
    in_range = _load_in_range(
        dataset_spec,
        start,
        end,
        start_dt,
        end_dt,
        instance_types,
        regions,
        requested_payload=requested_payload,
        include_ceased=include_ceased,
        pk_shard=pk_shard,
        pk_shard_count=pk_shard_count,
        entity_keys=entity_keys,
        use_anchor_points=use_anchor_points,
    )
    in_range_time = perf_counter() - in_range_t0

    finalize_t0 = perf_counter()
    intervals = _finalize_intervals(
        dataset_spec,
        list(dataset_spec.pk_columns),
        carry_in,
        in_range,
        end_dt,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        required_columns=required_columns,
    )
    finalize_time = perf_counter() - finalize_t0

    anchor_file, carry_in_cps, in_range_cps = get_required_file_groups(start, end, dataset_spec.dedup_data_path)
    if use_anchor_points:
        carry_in_files = filter_existing_paths([anchor_file, *carry_in_cps])
    else:
        carry_in_files = filter_existing_paths(get_cp_only_carry_in_files(start, dataset_spec.dedup_data_path))
    existing_in_range_cps = filter_existing_paths(in_range_cps)
    existing_in_range_aps = (
        filter_existing_paths(get_in_range_anchor_files(start, end, dataset_spec.dedup_data_path))
        if use_anchor_points
        else []
    )
    existing_in_range = sorted(set(existing_in_range_cps + existing_in_range_aps))
    unique_files_touched = sorted(set(carry_in_files + existing_in_range))

    stats = {
        'carry_in': {
            'time': carry_in_time,
            'rows': 0 if carry_in is None else carry_in.height,
            'files_touched': len(carry_in_files),
            'files': carry_in_files,
            'mode': 'cp_plus_ap' if use_anchor_points else 'cp_only',
        },
        'in_range': {
            'time': in_range_time,
            'files_touched': len(existing_in_range),
            'cp_files_touched': len(existing_in_range_cps),
            'anchor_files_touched': len(existing_in_range_aps),
            'files': existing_in_range,
        },
        'build_intervals': {
            'time': carry_in_time + in_range_time + finalize_time,
            'rows': intervals.height,
            'memory_mb': intervals.estimated_size('mb'),
            'files_touched': len(unique_files_touched),
            'files': unique_files_touched,
            'pk_shard': pk_shard,
            'pk_shard_count': pk_shard_count,
            'entity_key_filter_count': _entity_key_count(entity_keys),
        },
    }
    return intervals, stats


def read_change_points_with_stats(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    columns: list[str] | None = None,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Read CP rows in the half-open window ``[start, end)``.

    This is the pass-through input path for the ``changes`` Lambda query.  It
    intentionally reads CP files only: AP files are query accelerators and are
    not part of the exported change stream.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    if end_dt <= start_dt:
        raise ValueError("end must be later than start")

    _, _, candidate_files = get_required_file_groups(
        start,
        end,
        dataset_spec.dedup_data_path,
    )
    files = filter_existing_paths(candidate_files)
    if not files:
        return pl.DataFrame(), {
            "time": 0.0,
            "files_touched": 0,
            "files": [],
            "rows": 0,
            "window_semantics": "start_inclusive_end_exclusive",
        }

    load_t0 = perf_counter()
    lf = _scan_parquet_union_by_name(files)
    lf = _ensure_utc_time(lf, dataset_spec.time_column)
    lf = lf.filter(
        (pl.col(dataset_spec.time_column) >= start_dt)
        & (pl.col(dataset_spec.time_column) < end_dt)
    )
    lf = _apply_filters(
        lf,
        dataset_spec,
        instance_types,
        regions,
        pk_shard,
        pk_shard_count,
    )

    if columns is not None:
        source_columns = set(lf.collect_schema().names())
        required = [*dataset_spec.pk_columns, dataset_spec.time_column]
        required.extend(column for column in columns if column not in required)
        missing = [column for column in required if column not in source_columns]
        if missing:
            raise ValueError(
                "Requested change columns are absent from the source schema: "
                + ", ".join(missing)
            )
        lf = lf.select(required)

    frame = lf.collect(engine="streaming")
    return frame, {
        "time": perf_counter() - load_t0,
        "files_touched": len(files),
        "files": files,
        "rows": frame.height,
        "window_semantics": "start_inclusive_end_exclusive",
    }


def _finalize_pre_materialized_intervals(
    dataset_spec: DatasetSpec,
    pk_columns: list[str],
    intervals_lf: pl.LazyFrame,
    start_dt: datetime,
    end_dt: datetime,
    *,
    include_ceased: bool,
    filter_sentinels: bool,
    required_columns: list[str] | None,
    schema_names: set[str] | None = None,
    clip_to_window: bool = True,
    collect: bool = True,
) -> pl.DataFrame | pl.LazyFrame:
    """Finalize pre-built INTERVAL rows: clip to window, drop ceased/sentinel, project.

    Schema in: ``pk_columns..., From, To, value_columns..., [Ceased]``.
    Schema out: same as ``build_intervals`` output. With ``collect=False`` the
    same row-local pipeline is returned lazily so a caller can push further
    row-local predicates into the scan before materializing.
    """
    if schema_names is None:
        schema_names = set(intervals_lf.collect_schema().names())

    lf = intervals_lf
    if clip_to_window:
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

    finalized = lf if not collect else lf.collect(engine="streaming")
    columns = list(schema_names) if not collect else finalized.columns
    internal_columns = [column for column in ("atom_id", "atom_start", "atom_end") if column in columns]
    if internal_columns:
        finalized = finalized.drop(internal_columns)
    if required_columns is not None:
        keep_columns = pk_columns + ["From", "To"]
        for column in required_columns:
            if column in columns and column not in keep_columns:
                keep_columns.append(column)
        if include_ceased and "Ceased" in columns and "Ceased" not in keep_columns:
            keep_columns.append("Ceased")
        finalized = finalized.select(keep_columns)
    return finalized


def _restore_duration_encoded_intervals(intervals_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Restore ``To`` for dICP files that store ``From`` + ``duration_us``."""
    return _restore_duration_encoded_intervals_with_schema(intervals_lf, None)


def _restore_duration_encoded_intervals_with_schema(
    intervals_lf: pl.LazyFrame,
    schema_names: set[str] | None,
) -> pl.LazyFrame:
    """Restore ``To`` for dICP files, reusing schema metadata when available."""
    if schema_names is None:
        schema_names = set(intervals_lf.collect_schema().names())
    if "duration_us" not in schema_names:
        raise ValueError("duration-encoded INTERVAL files must contain duration_us")
    return intervals_lf.with_columns(
        (pl.col("From") + pl.duration(microseconds=pl.col("duration_us"))).alias("To")
    )


def _apply_atom_overlap_filter(
    intervals_lf: pl.LazyFrame,
    start_dt: datetime,
    end_dt: datetime,
    *,
    schema_names: set[str] | None = None,
) -> tuple[pl.LazyFrame, bool]:
    """Prune grouped atom row groups when atom boundary metadata is present."""
    if schema_names is None:
        schema_names = set(intervals_lf.collect_schema().names())
    if not {"atom_start", "atom_end"}.issubset(schema_names):
        return intervals_lf, False
    return (
        intervals_lf
        .filter(pl.col("atom_start") < pl.lit(end_dt))
        .filter(pl.col("atom_end") > pl.lit(start_dt)),
        True,
    )


def _scan_parquet_union_by_name(files: Sequence[str]) -> pl.LazyFrame:
    """Scan parquet files with sparse schema drift using union-by-name semantics."""
    if len(files) == 1:
        return pl.scan_parquet(files[0])

    # Schema reads hit each parquet footer (an S3 round trip per file when the
    # cold root is remote), so collect them concurrently and merge in file order.
    with ThreadPoolExecutor(max_workers=min(16, len(files))) as executor:
        file_schemas = list(executor.map(lambda path: pl.scan_parquet(path).collect_schema(), files))
    schema: dict[str, pl.DataType] = {}
    for path, file_schema in zip(files, file_schemas):
        for name, dtype in file_schema.items():
            existing = schema.get(name)
            if existing is None:
                schema[name] = dtype
            elif existing != dtype:
                raise ValueError(
                    f"Conflicting parquet dtype for column {name!r}: {existing} vs {dtype} in {path}"
                )
    return pl.scan_parquet(
        list(files),
        schema=schema,
        missing_columns="insert",
        extra_columns="ignore",
    )


def _project_pre_materialized_interval_input(
    lf: pl.LazyFrame,
    *,
    dataset_spec: DatasetSpec,
    base_columns: list[str],
    requested_payload: set[str] | None,
) -> tuple[pl.LazyFrame, set[str] | None]:
    if requested_payload is None:
        return lf, None

    schema_names_ordered = lf.collect_schema().names()
    required = set(base_columns) | requested_payload
    required.update(column for column in dataset_spec.sentinel_columns if column in schema_names_ordered)
    if "Ceased" in schema_names_ordered:
        required.add("Ceased")
    selected = [name for name in schema_names_ordered if name in required]
    return lf.select(selected), set(selected)


def read_materialized_intervals(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
    required_columns: list[str] | None = None,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Read atom-closed materialized INTERVAL files and clip to window.

    Skips ``build_intervals`` work entirely — intervals are already materialized.
    Stats dictionary matches ``build_intervals_with_stats`` shape so callers can
    use the same dispatch.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    pk_columns = list(dataset_spec.pk_columns)

    load_t0 = perf_counter()
    physical_pk_shard_selected = False
    file_pk_shard = None
    file_pk_shard_count = None
    if pk_shard is not None or pk_shard_count is not None:
        physical_count = get_interval_physical_pk_shard_count(start, end, dataset_spec.dedup_data_path)
        if physical_count > 1:
            if pk_shard is None or pk_shard_count is None or pk_shard_count != physical_count:
                raise ValueError(
                    "physical INTERVAL pk shard selection requires matching task shard count "
                    f"(layout={physical_count}, task={pk_shard_count})"
                )
            physical_pk_shard_selected = True
            file_pk_shard = pk_shard
            file_pk_shard_count = pk_shard_count

    files = filter_existing_paths(
        get_interval_files(
            start,
            end,
            dataset_spec.dedup_data_path,
            pk_shard=file_pk_shard,
            pk_shard_count=file_pk_shard_count,
        )
    )
    if not files:
        raise FileNotFoundError(
            f"No INTERVAL files found in {dataset_spec.dedup_data_path} for [{start}, {end})."
        )

    pk_bucket_layout = _interval_pk_bucket_layout(dataset_spec.dedup_data_path, start, end)
    requested_payload = set(required_columns) if required_columns is not None else None
    exact_month_atom_file = _is_single_full_month_atom_file(
        files,
        start_dt,
        end_dt,
        partition_prefix="icp_month=",
        suffix="_INTERVAL.parquet",
    )
    fast_exact_atom = (
        exact_month_atom_file
        and requested_payload is not None
        and not include_ceased
        and not dataset_spec.sentinel_columns
    )

    lf = _scan_parquet_union_by_name(files)
    filter_pk_shard = None if physical_pk_shard_selected else pk_shard
    filter_pk_shard_count = None if physical_pk_shard_selected else pk_shard_count
    lf = _apply_filters(
        lf,
        dataset_spec,
        instance_types,
        regions,
        filter_pk_shard,
        filter_pk_shard_count,
        entity_keys=entity_keys,
        pk_bucket_layout=pk_bucket_layout,
    )
    if fast_exact_atom:
        selected = [*pk_columns, "From", "To"]
        for column in sorted(requested_payload):
            if column not in selected:
                selected.append(column)
        lf = lf.select(selected)
        schema_names = set(selected)
        atom_overlap_filter_applied = False
    else:
        schema_names_ordered = lf.collect_schema().names()
        schema_names = set(schema_names_ordered)
        lf, atom_overlap_filter_applied = _apply_atom_overlap_filter(
            lf,
            start_dt,
            end_dt,
            schema_names=schema_names,
        )

    if requested_payload is not None and not fast_exact_atom:
        required = set(pk_columns) | {"From", "To"} | requested_payload
        required.update(column for column in dataset_spec.sentinel_columns if column in schema_names)
        if "Ceased" in schema_names:
            required.add("Ceased")
        selected = [name for name in schema_names_ordered if name in required]
        lf = lf.select(selected)
        schema_names = set(selected)

    finalize_t0 = perf_counter()
    intervals = _finalize_pre_materialized_intervals(
        dataset_spec,
        pk_columns,
        lf,
        start_dt,
        end_dt,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        required_columns=required_columns,
        schema_names=schema_names,
        clip_to_window=not exact_month_atom_file,
    )
    finalize_time = perf_counter() - finalize_t0
    load_time = perf_counter() - load_t0 - finalize_time

    stats = {
        "carry_in": {
            "time": 0.0,
            "rows": 0,
            "files_touched": 0,
            "files": [],
            "mode": "interval_materialized",
        },
        "in_range": {
            "time": load_time,
            "files_touched": len(files),
            "cp_files_touched": 0,
            "anchor_files_touched": 0,
            "files": files,
        },
        "build_intervals": {
            "time": finalize_time,
            "rows": intervals.height,
            "memory_mb": intervals.estimated_size("mb"),
            "files_touched": len(files),
            "files": files,
            "pk_shard": pk_shard,
            "pk_shard_count": pk_shard_count,
            "physical_pk_shard_selected": physical_pk_shard_selected,
            "pk_bucket_pruning": pk_bucket_layout,
            "entity_key_filter_count": _entity_key_count(entity_keys),
            "form": "interval",
            "atom_overlap_filter_applied": atom_overlap_filter_applied,
            "skipped_lead_over_pk": True,
        },
    }
    return intervals, stats


def read_scd2_intervals(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
    required_columns: list[str] | None = None,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Read valid-from SCD2 interval files and clip overlapping rows.

    SCD2 rows are partitioned by their ``From`` month.  The reader therefore
    selects every source partition earlier than the query end, then lets the
    interval overlap predicate produce the exact query input table.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    pk_columns = list(dataset_spec.pk_columns)

    load_t0 = perf_counter()
    files = get_scd2_source_files(start, end, dataset_spec.dedup_data_path)
    if not files:
        raise FileNotFoundError(
            f"No SCD2 source files found in {dataset_spec.dedup_data_path} for [{start}, {end})."
        )

    requested_payload = set(required_columns) if required_columns is not None else None

    lf = _scan_parquet_union_by_name(files)
    lf = _apply_filters(lf, dataset_spec, instance_types, regions, pk_shard, pk_shard_count, entity_keys=entity_keys)

    lf, projected_schema_names = _project_pre_materialized_interval_input(
        lf,
        dataset_spec=dataset_spec,
        base_columns=[*pk_columns, "From", "To"],
        requested_payload=requested_payload,
    )

    finalize_t0 = perf_counter()
    intervals = _finalize_pre_materialized_intervals(
        dataset_spec,
        pk_columns,
        lf,
        start_dt,
        end_dt,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        required_columns=required_columns,
        schema_names=projected_schema_names,
    )
    finalize_time = perf_counter() - finalize_t0
    load_time = perf_counter() - load_t0 - finalize_time

    source_partitions = sorted(
        {
            part
            for path in files
            for part in path.split("/")
            if part.startswith("source_month=")
        }
    )
    stats = {
        "carry_in": {
            "time": load_time,
            "rows": 0,
            "files_touched": len(files),
            "files": files,
            "mode": "scd2_source_prefix_scan",
            "source_partitions_touched": len(source_partitions),
            "source_partitions": source_partitions,
        },
        "in_range": {
            "time": 0.0,
            "files_touched": 0,
            "cp_files_touched": 0,
            "anchor_files_touched": 0,
            "files": [],
        },
        "build_intervals": {
            "time": finalize_time,
            "rows": intervals.height,
            "memory_mb": intervals.estimated_size("mb"),
            "files_touched": len(files),
            "files": files,
            "pk_shard": pk_shard,
            "pk_shard_count": pk_shard_count,
            "entity_key_filter_count": _entity_key_count(entity_keys),
            "form": "scd2",
            "source_partition_column": "source_month",
            "source_partitions_touched": len(source_partitions),
            "skipped_lead_over_pk": True,
        },
    }
    return intervals, stats


def read_duration_encoded_scd2_intervals(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
    required_columns: list[str] | None = None,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Read duration-encoded SCD2 source files and clip overlapping rows.

    The file layout is the same as SCD2 (``source_month=YYYY-MM``), but rows
    store ``From`` + ``duration_us`` instead of ``From`` + ``To``.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    pk_columns = list(dataset_spec.pk_columns)

    load_t0 = perf_counter()
    files = get_scd2_source_files(start, end, dataset_spec.dedup_data_path)
    if not files:
        raise FileNotFoundError(
            f"No duration-encoded SCD2 source files found in {dataset_spec.dedup_data_path} for [{start}, {end})."
        )

    requested_payload = set(required_columns) if required_columns is not None else None

    lf = _scan_parquet_union_by_name(files)
    lf = _apply_filters(lf, dataset_spec, instance_types, regions, pk_shard, pk_shard_count, entity_keys=entity_keys)

    lf, projected_schema_names = _project_pre_materialized_interval_input(
        lf,
        dataset_spec=dataset_spec,
        base_columns=[*pk_columns, "From", "duration_us"],
        requested_payload=requested_payload,
    )

    restore_t0 = perf_counter()
    schema_names = projected_schema_names or set(lf.collect_schema().names())
    lf = _restore_duration_encoded_intervals_with_schema(lf, schema_names)
    restored_schema_names = set(schema_names)
    restored_schema_names.add("To")
    restore_plan_time = perf_counter() - restore_t0

    finalize_t0 = perf_counter()
    intervals = _finalize_pre_materialized_intervals(
        dataset_spec,
        pk_columns,
        lf,
        start_dt,
        end_dt,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        required_columns=required_columns,
        schema_names=restored_schema_names,
    )
    finalize_time = perf_counter() - finalize_t0
    load_time = perf_counter() - load_t0 - restore_plan_time - finalize_time

    source_partitions = sorted(
        {
            part
            for path in files
            for part in path.split("/")
            if part.startswith("source_month=")
        }
    )
    stats = {
        "carry_in": {
            "time": load_time,
            "rows": 0,
            "files_touched": len(files),
            "files": files,
            "mode": "scd2_duration_source_prefix_scan",
            "source_partitions_touched": len(source_partitions),
            "source_partitions": source_partitions,
        },
        "in_range": {
            "time": 0.0,
            "files_touched": 0,
            "cp_files_touched": 0,
            "anchor_files_touched": 0,
            "files": [],
        },
        "build_intervals": {
            "time": finalize_time,
            "duration_restore_plan_time": restore_plan_time,
            "rows": intervals.height,
            "memory_mb": intervals.estimated_size("mb"),
            "files_touched": len(files),
            "files": files,
            "pk_shard": pk_shard,
            "pk_shard_count": pk_shard_count,
            "entity_key_filter_count": _entity_key_count(entity_keys),
            "form": "scd2_duration",
            "endpoint_encoding": "duration_us",
            "source_partition_column": "source_month",
            "source_partitions_touched": len(source_partitions),
            "skipped_lead_over_pk": True,
        },
    }
    return intervals, stats


def read_duration_encoded_intervals(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
    required_columns: list[str] | None = None,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Read duration-encoded atom-closed INTERVAL files and restore ``To``.

    dICP uses the same atom-local interval semantics as ``interval`` form, but
    stores ``duration_us`` instead of the absolute ``To`` endpoint to reduce
    Parquet endpoint bytes.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    pk_columns = list(dataset_spec.pk_columns)

    load_t0 = perf_counter()
    files = filter_existing_paths(get_interval_duration_files(start, end, dataset_spec.dedup_data_path))
    if not files:
        raise FileNotFoundError(
            f"No duration-encoded INTERVAL files found in {dataset_spec.dedup_data_path} for [{start}, {end})."
        )

    requested_payload = set(required_columns) if required_columns is not None else None
    exact_month_atom_file = _is_single_full_month_atom_file(
        files,
        start_dt,
        end_dt,
        partition_prefix="dicp_month=",
        suffix="_INTERVAL_DURATION_US.parquet",
    )
    fast_exact_atom = (
        exact_month_atom_file
        and requested_payload is not None
        and not include_ceased
        and not dataset_spec.sentinel_columns
    )

    frames = [pl.scan_parquet(path) for path in files]
    lf = pl.concat(frames, how="diagonal") if len(frames) > 1 else frames[0]
    lf = _apply_filters(lf, dataset_spec, instance_types, regions, pk_shard, pk_shard_count, entity_keys=entity_keys)
    if fast_exact_atom:
        selected = [*pk_columns, "From", "duration_us"]
        for column in sorted(requested_payload):
            if column not in selected:
                selected.append(column)
        lf = lf.select(selected)
        schema_names = set(selected)
        atom_overlap_filter_applied = False
    else:
        schema_names_ordered = lf.collect_schema().names()
        schema_names = set(schema_names_ordered)
        lf, atom_overlap_filter_applied = _apply_atom_overlap_filter(
            lf,
            start_dt,
            end_dt,
            schema_names=schema_names,
        )

    if requested_payload is not None and not fast_exact_atom:
        required = set(pk_columns) | {"From", "duration_us"} | requested_payload
        required.update(column for column in dataset_spec.sentinel_columns if column in schema_names)
        if "Ceased" in schema_names:
            required.add("Ceased")
        selected = [name for name in schema_names_ordered if name in required]
        lf = lf.select(selected)
        schema_names = set(selected)

    restore_t0 = perf_counter()
    lf = _restore_duration_encoded_intervals_with_schema(lf, schema_names)
    schema_names = set(schema_names)
    schema_names.add("To")
    restore_plan_time = perf_counter() - restore_t0

    finalize_t0 = perf_counter()
    intervals = _finalize_pre_materialized_intervals(
        dataset_spec,
        pk_columns,
        lf,
        start_dt,
        end_dt,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        required_columns=required_columns,
        schema_names=schema_names,
        clip_to_window=not exact_month_atom_file,
    )
    finalize_time = perf_counter() - finalize_t0
    load_time = perf_counter() - load_t0 - restore_plan_time - finalize_time

    stats = {
        "carry_in": {
            "time": 0.0,
            "rows": 0,
            "files_touched": 0,
            "files": [],
            "mode": "interval_duration_materialized",
        },
        "in_range": {
            "time": load_time,
            "files_touched": len(files),
            "cp_files_touched": 0,
            "anchor_files_touched": 0,
            "files": files,
        },
        "build_intervals": {
            "time": finalize_time,
            "duration_restore_plan_time": restore_plan_time,
            "rows": intervals.height,
            "memory_mb": intervals.estimated_size("mb"),
            "files_touched": len(files),
            "files": files,
            "pk_shard": pk_shard,
            "pk_shard_count": pk_shard_count,
            "entity_key_filter_count": _entity_key_count(entity_keys),
            "form": "interval_duration",
            "endpoint_encoding": "duration_us",
            "atom_overlap_filter_applied": atom_overlap_filter_applied,
            "skipped_lead_over_pk": True,
        },
    }
    return intervals, stats


def read_interval_partitioned(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
    required_columns: list[str] | None = None,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Read interval-partitioned files (AP_int + CP_int) and concat.

    Each atom contributes two self-contained files: AP_int holds carry-in rows
    (``From == atom_start``); CP_int holds in-range rows. Their union equals the
    closure form's single file — no LEAD over PK needed at query time.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    pk_columns = list(dataset_spec.pk_columns)

    ap_files, cp_files = get_interval_partitioned_files(start, end, dataset_spec.dedup_data_path)
    ap_files = filter_existing_paths(ap_files)
    cp_files = filter_existing_paths(cp_files)
    if not ap_files and not cp_files:
        raise FileNotFoundError(
            f"No interval_partitioned files found in {dataset_spec.dedup_data_path} for [{start}, {end})."
        )

    requested_payload = set(required_columns) if required_columns is not None else None

    carry_t0 = perf_counter()
    ap_frames = [pl.scan_parquet(p) for p in ap_files]
    ap_lf = (
        pl.concat(ap_frames, how="diagonal")
        if len(ap_frames) > 1
        else (ap_frames[0] if ap_frames else None)
    )
    if ap_lf is not None:
        ap_lf = _apply_filters(
            ap_lf,
            dataset_spec,
            instance_types,
            regions,
            pk_shard,
            pk_shard_count,
            entity_keys=entity_keys,
        )
    carry_in_time = perf_counter() - carry_t0

    in_range_t0 = perf_counter()
    cp_frames = [pl.scan_parquet(p) for p in cp_files]
    cp_lf = (
        pl.concat(cp_frames, how="diagonal")
        if len(cp_frames) > 1
        else (cp_frames[0] if cp_frames else None)
    )
    if cp_lf is not None:
        cp_lf = _apply_filters(
            cp_lf,
            dataset_spec,
            instance_types,
            regions,
            pk_shard,
            pk_shard_count,
            entity_keys=entity_keys,
        )
    in_range_time = perf_counter() - in_range_t0

    if ap_lf is not None and cp_lf is not None:
        lf = pl.concat([ap_lf, cp_lf], how="diagonal")
    elif ap_lf is not None:
        lf = ap_lf
    else:
        lf = cp_lf

    schema_names_ordered = lf.collect_schema().names()
    schema_names = set(schema_names_ordered)
    if requested_payload is not None:
        required = set(pk_columns) | {"From", "To"} | requested_payload
        required.update(column for column in dataset_spec.sentinel_columns if column in schema_names)
        if "Ceased" in schema_names:
            required.add("Ceased")
        selected = [name for name in schema_names_ordered if name in required]
        lf = lf.select(selected)
        schema_names = set(selected)

    finalize_t0 = perf_counter()
    intervals = _finalize_pre_materialized_intervals(
        dataset_spec,
        pk_columns,
        lf,
        start_dt,
        end_dt,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        required_columns=required_columns,
        schema_names=schema_names,
    )
    finalize_time = perf_counter() - finalize_t0

    all_files = list(ap_files) + list(cp_files)
    stats = {
        "carry_in": {
            "time": carry_in_time,
            "rows": 0,
            "files_touched": len(ap_files),
            "files": list(ap_files),
            "mode": "interval_partitioned_ap",
        },
        "in_range": {
            "time": in_range_time,
            "files_touched": len(cp_files),
            "cp_files_touched": len(cp_files),
            "anchor_files_touched": 0,
            "files": list(cp_files),
        },
        "build_intervals": {
            "time": finalize_time,
            "rows": intervals.height,
            "memory_mb": intervals.estimated_size("mb"),
            "files_touched": len(all_files),
            "files": all_files,
            "pk_shard": pk_shard,
            "pk_shard_count": pk_shard_count,
            "entity_key_filter_count": _entity_key_count(entity_keys),
            "form": "interval_partitioned",
            "skipped_lead_over_pk": True,
        },
    }
    return intervals, stats


def read_open_intervals_with_ap_stitch(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
    required_columns: list[str] | None = None,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Read open INTERVAL files + AP carry-in, stitch ``To`` via LEAD over PK.

    Open files only contain PKs that changed in the period. The AP file at the
    window start supplies state for PKs that did not change.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    pk_columns = list(dataset_spec.pk_columns)

    ap_file, open_files = get_open_interval_files(start, end, dataset_spec.dedup_data_path)
    if not path_exists(ap_file):
        raise FileNotFoundError(f"AP file required for interval_open carry-in: {ap_file}")
    open_files = filter_existing_paths(open_files)
    if not open_files:
        raise FileNotFoundError(
            f"No open-INTERVAL files found in {dataset_spec.dedup_data_path} for [{start}, {end})."
        )

    requested_payload = set(required_columns) if required_columns is not None else None

    # Load AP (state at window start) — synthesize carry-in rows with From=start_dt, To=null
    carry_t0 = perf_counter()
    ap_lf = pl.scan_parquet(ap_file)
    ap_lf = _apply_filters(
        ap_lf,
        dataset_spec,
        instance_types,
        regions,
        pk_shard,
        pk_shard_count,
        entity_keys=entity_keys,
    )
    ap_schema_names = set(ap_lf.collect_schema().names())
    time_col = dataset_spec.time_column
    ap_select_exprs = [pl.col(c) for c in pk_columns]
    ap_select_exprs.append(pl.lit(start_dt).cast(pl.Datetime("us", time_zone="UTC")).alias("From"))
    ap_select_exprs.append(pl.lit(None).cast(pl.Datetime("us", time_zone="UTC")).alias("To"))
    for column in ap_schema_names:
        if column in pk_columns or column == time_col or column in {"From", "To"}:
            continue
        ap_select_exprs.append(pl.col(column))
    if "Ceased" not in ap_schema_names:
        ap_select_exprs.append(pl.lit(None).cast(pl.Boolean).alias("Ceased"))
    ap_lf = ap_lf.select(ap_select_exprs).with_columns(pl.lit(0, dtype=pl.Int32).alias("_src"))
    carry_in_time = perf_counter() - carry_t0

    # Load open intervals — already have From, To (To may be null = open-at-period-end)
    load_t0 = perf_counter()
    open_frames = [pl.scan_parquet(path) for path in open_files]
    open_lf = pl.concat(open_frames, how="diagonal") if len(open_frames) > 1 else open_frames[0]
    open_lf = _apply_filters(
        open_lf,
        dataset_spec,
        instance_types,
        regions,
        pk_shard,
        pk_shard_count,
        entity_keys=entity_keys,
    )
    open_lf = open_lf.with_columns(pl.lit(1, dtype=pl.Int32).alias("_src"))
    in_range_time = perf_counter() - load_t0

    # Stitch — common-schema concat, LEAD over PK, project required cols
    stitch_t0 = perf_counter()
    unioned = pl.concat([ap_lf, open_lf], how="diagonal_relaxed")
    sort_cols = pk_columns + ["From", "_src"]
    stitched = (
        unioned
        .sort(sort_cols)
        .with_columns(
            pl.coalesce(
                pl.col("To"),
                pl.col("From").shift(-1).over(pk_columns),
                pl.lit(end_dt).cast(pl.Datetime("us", time_zone="UTC")),
            ).alias("To")
        )
        .drop("_src")
    )

    if requested_payload is not None:
        schema_names = set(stitched.collect_schema().names())
        required = set(pk_columns) | {"From", "To"} | requested_payload
        required.update(column for column in dataset_spec.sentinel_columns if column in schema_names)
        if "Ceased" in schema_names:
            required.add("Ceased")
        stitched = stitched.select([name for name in schema_names if name in required])

    intervals = _finalize_pre_materialized_intervals(
        dataset_spec,
        pk_columns,
        stitched,
        start_dt,
        end_dt,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        required_columns=required_columns,
    )
    stitch_time = perf_counter() - stitch_t0

    stats = {
        "carry_in": {
            "time": carry_in_time,
            "rows": 0,  # carry-in rows merged into stitched output
            "files_touched": 1,
            "files": [ap_file],
            "mode": "interval_open_ap_carry",
        },
        "in_range": {
            "time": in_range_time,
            "files_touched": len(open_files),
            "cp_files_touched": 0,
            "anchor_files_touched": 0,
            "files": open_files,
        },
        "build_intervals": {
            "time": stitch_time,
            "rows": intervals.height,
            "memory_mb": intervals.estimated_size("mb"),
            "files_touched": len(open_files) + 1,
            "files": [ap_file] + list(open_files),
            "pk_shard": pk_shard,
            "pk_shard_count": pk_shard_count,
            "entity_key_filter_count": _entity_key_count(entity_keys),
            "form": "interval_open",
            "skipped_lead_over_pk": False,  # LEAD retained for stitching
        },
    }
    return intervals, stats


def _finalize_intervals(
    dataset_spec: DatasetSpec,
    pk_columns: list[str],
    carry_in: pl.DataFrame | None,
    in_range: pl.LazyFrame | None,
    end_dt: datetime,
    *,
    include_ceased: bool,
    filter_sentinels: bool,
    required_columns: list[str] | None,
) -> pl.DataFrame:
    """Merge carry-in and in-range events into the final interval table."""
    frames: list[pl.LazyFrame] = []
    if carry_in is not None and carry_in.height > 0:
        frames.append(carry_in.lazy())
    if in_range is not None:
        frames.append(in_range)

    if not frames:
        return pl.DataFrame()

    time_column = dataset_spec.time_column
    timeline = pl.concat(frames, how='diagonal')
    timeline_schema = timeline.collect_schema()
    sort_columns = pk_columns + [time_column]
    if '_vivace_source_priority' in timeline_schema.names():
        sort_columns.append('_vivace_source_priority')
    timeline = timeline.sort(sort_columns)
    timeline = timeline.with_columns(
        pl.col(time_column).shift(-1).over(pk_columns).alias('NextTime')
    )
    timeline = timeline.with_columns(
        pl.when(pl.col('NextTime').is_null())
        .then(pl.lit(end_dt))
        .otherwise(pl.col('NextTime'))
        .alias('NextTime')
    )
    timeline = (
        timeline
        .rename({time_column: 'From', 'NextTime': 'To'})
        .filter(pl.col('From') < pl.col('To'))
    )
    if not include_ceased and 'Ceased' in timeline_schema.names():
        timeline = timeline.filter(pl.col('Ceased').is_null() | ~pl.col('Ceased'))
    if filter_sentinels:
        timeline = _filter_sentinel_values(timeline, dataset_spec.sentinel_columns)

    finalized = timeline.collect(engine='streaming')
    if '_vivace_source_priority' in finalized.columns:
        finalized = finalized.drop('_vivace_source_priority')
    if required_columns is not None:
        keep_columns = pk_columns + ['From', 'To']
        for column in required_columns:
            if column in finalized.columns and column not in keep_columns:
                keep_columns.append(column)
        if include_ceased and 'Ceased' in finalized.columns and 'Ceased' not in keep_columns:
            keep_columns.append('Ceased')
        finalized = finalized.select(keep_columns)
    return finalized


def _load_carry_in(
    dataset_spec: DatasetSpec,
    start: str,
    start_dt: datetime,
    instance_types: list[str] | None,
    regions: list[str] | None,
    *,
    requested_payload: set[str] | None,
    include_ceased: bool,
    use_anchor_points: bool,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
    sentinel_payload: set[str] | None = None,
    collect_engine: str | None = "streaming",
) -> pl.LazyFrame | None:
    """Load carry-in state: last known value for each PK at start_dt."""
    pk_columns = list(dataset_spec.pk_columns)
    files: list[str] = []
    if use_anchor_points:
        anchor_file, carry_in_cps, _ = get_required_file_groups(start, start, dataset_spec.dedup_data_path)
        if path_exists(anchor_file):
            files.append(anchor_file)
        files.extend(path for path in carry_in_cps if path_exists(path))
    else:
        files.extend(
            path for path in get_cp_only_carry_in_files(start, dataset_spec.dedup_data_path)
            if path_exists(path)
        )

    if not files:
        return None

    scans = []
    for idx, file_path in enumerate(files):
        # AP and same-month CP can both contain rows at the exact chunk
        # boundary. CP rows must win that tie because they represent changes
        # observed at the boundary, while AP is the pre-month anchor state.
        source_priority = 0 if idx == 0 and use_anchor_points else 1
        scan = _ensure_utc_time(pl.scan_parquet(file_path), dataset_spec.time_column)
        scans.append(scan.with_columns(pl.lit(source_priority).alias('_vivace_source_priority')))
    lf = pl.concat(scans, how='diagonal')
    # Normalize timezone: cast naive timestamps to UTC
    lf = _ensure_utc_time(lf, dataset_spec.time_column)
    lf = _project_relevant_columns(lf, dataset_spec, requested_payload, include_ceased, sentinel_payload=sentinel_payload)
    lf = lf.filter(pl.col(dataset_spec.time_column) <= start_dt)
    lf = _apply_filters(
        lf,
        dataset_spec,
        instance_types,
        regions,
        pk_shard,
        pk_shard_count,
        entity_keys=entity_keys,
    )

    # ARG_MAX: get values at max Time per PK
    schema = lf.collect_schema()
    value_cols = [c for c in schema.names() if c != dataset_spec.time_column and c not in pk_columns]

    sort_keys = [dataset_spec.time_column, '_vivace_source_priority']
    agg_exprs = [pl.col(dataset_spec.time_column).sort_by(sort_keys).last()]
    for col in value_cols:
        if col == '_vivace_source_priority':
            continue
        agg_exprs.append(pl.col(col).sort_by(sort_keys).last())

    grouped = lf.group_by(pk_columns).agg(agg_exprs)
    if collect_engine is None or str(collect_engine).lower() in {"auto", "default"}:
        result = grouped.collect()
    elif str(collect_engine).lower() == "streaming":
        result = grouped.collect(engine='streaming')
    else:
        raise ValueError(f"Unsupported carry-in collect engine '{collect_engine}'")

    # Set carry-in Time to start_dt (interval starts at query start)
    result = result.with_columns(pl.lit(start_dt).alias(dataset_spec.time_column))

    return result


def _load_in_range(
    dataset_spec: DatasetSpec,
    start: str,
    end: str,
    start_dt: datetime,
    end_dt: datetime,
    instance_types: list[str] | None,
    regions: list[str] | None,
    *,
    requested_payload: set[str] | None,
    include_ceased: bool,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
    use_anchor_points: bool = True,
    sentinel_payload: set[str] | None = None,
) -> pl.DataFrame | None:
    """Load in-range change points: events where start_dt < Time <= end_dt."""
    _, _, in_range_cps = get_required_file_groups(start, end, dataset_spec.dedup_data_path)
    in_range_aps = get_in_range_anchor_files(start, end, dataset_spec.dedup_data_path) if use_anchor_points else []

    existing_cps = filter_existing_paths(in_range_cps)
    existing_aps = filter_existing_paths(in_range_aps)
    existing = existing_aps + existing_cps
    if not existing:
        return None

    scan_specs = [
        (_ap_period_start_for_path(path, dataset_spec.dedup_data_path), 0, path, True)
        for path in existing_aps
    ] + [
        (_ap_period_start_for_path(path, dataset_spec.dedup_data_path), 1, path, False)
        for path in existing_cps
    ]
    scan_specs.sort(key=lambda item: (item[0], item[1], item[2]))
    scans = []
    for period_start, source_priority, path, is_ap in scan_specs:
        lf_scan = pl.scan_parquet(path)
        if is_ap:
            lf_scan = lf_scan.with_columns(pl.lit(period_start).alias(dataset_spec.time_column))
        lf_scan = _ensure_utc_time(lf_scan, dataset_spec.time_column)
        lf_scan = lf_scan.with_columns(pl.lit(source_priority).alias('_vivace_source_priority'))
        scans.append(lf_scan)
    lf = pl.concat(scans, how='diagonal')
    # Normalize timezone: cast naive timestamps to UTC
    lf = _ensure_utc_time(lf, dataset_spec.time_column)
    lf = _project_relevant_columns(lf, dataset_spec, requested_payload, include_ceased, sentinel_payload=sentinel_payload)
    lf = lf.filter(
        (pl.col(dataset_spec.time_column) > start_dt)
        & (pl.col(dataset_spec.time_column) <= end_dt)
    )
    lf = _apply_filters(
        lf,
        dataset_spec,
        instance_types,
        regions,
        pk_shard,
        pk_shard_count,
        entity_keys=entity_keys,
    )

    return lf


def _ensure_utc_time(lf: pl.LazyFrame, time_column: str) -> pl.LazyFrame:
    """Normalize a timestamp column to UTC before mixed-file concatenation."""
    schema = lf.collect_schema()
    time_dtype = schema.get(time_column)
    if not isinstance(time_dtype, pl.Datetime):
        return lf
    if time_dtype.time_zone is None:
        return lf.with_columns(pl.col(time_column).dt.replace_time_zone('UTC'))
    if time_dtype.time_zone != 'UTC':
        return lf.with_columns(pl.col(time_column).dt.convert_time_zone('UTC'))
    return lf


def _interval_pk_bucket_layout(
    data_path: str,
    start: str,
    end: str,
) -> dict[str, Any] | None:
    layout = load_cold_layout(data_path)
    if not layout.is_explicit:
        return None
    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    configs: list[dict[str, Any]] = []
    for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=False):
        pressure = period.pressure if isinstance(period.pressure, dict) else {}
        count = pressure.get("pk_bucket_count")
        column = pressure.get("pk_bucket_column", "pk_bucket")
        if count is None:
            continue
        configs.append(
            {
                "column": str(column),
                "count": int(count),
                "method": str(pressure.get("pk_bucket_method", "polars_struct_hash_mod")),
            }
        )
    if not configs:
        return None
    first = configs[0]
    for config in configs[1:]:
        if config != first:
            raise ValueError(f"mixed INTERVAL pk bucket layouts are not supported yet: {configs}")
    if int(first["count"]) <= 0:
        return None
    return first


def _lazy_schema_names(lf: pl.LazyFrame) -> set[str]:
    return set(lf.collect_schema().names())


def _entity_key_bucket_values(
    dataset_spec: DatasetSpec,
    entity_keys: Sequence[Mapping[str, Any]] | None,
    *,
    bucket_count: int,
    method: str,
) -> list[int]:
    if not entity_keys:
        return []
    pk_columns = list(dataset_spec.pk_columns)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entity in entity_keys:
        row = {column: entity[column] for column in pk_columns}
        key = tuple(row[column] for column in pk_columns)
        if key in seen:
            continue
        rows.append(row)
        seen.add(key)
    if not rows:
        return []
    if method == "single_int_pk_mod" and len(pk_columns) == 1:
        column = pk_columns[0]
        return sorted({int(row[column]) % bucket_count for row in rows})
    frame = pl.DataFrame(rows)
    values = (
        frame.select(
            (
                pl.struct(pk_columns).hash(seed=0, seed_1=0, seed_2=0, seed_3=0)
                % bucket_count
            ).alias("_pk_bucket")
        )["_pk_bucket"]
        .cast(pl.Int64)
        .to_list()
    )
    return sorted({int(value) for value in values})


# Above this many distinct candidate buckets the OR-of-equality predicate stops
# paying off (it prunes few row groups while the predicate grows), so keep is_in.
_PK_BUCKET_ENTITY_OR_PRUNE_MAX = 128


def _apply_pk_bucket_entity_pruning(
    lf: pl.LazyFrame,
    dataset_spec: DatasetSpec,
    entity_keys: Sequence[Mapping[str, Any]] | None,
    *,
    pk_bucket_layout: dict[str, Any] | None,
    schema_names: set[str],
) -> pl.LazyFrame:
    if pk_bucket_layout is None or not entity_keys:
        return lf
    column = str(pk_bucket_layout.get("column", "pk_bucket"))
    if column not in schema_names:
        return lf
    bucket_count = int(pk_bucket_layout["count"])
    buckets = _entity_key_bucket_values(
        dataset_spec,
        entity_keys,
        bucket_count=bucket_count,
        method=str(pk_bucket_layout.get("method", "polars_struct_hash_mod")),
    )
    if not buckets:
        return lf.filter(pl.lit(False))
    # Polars does not push `is_in([...])` down to Parquet row-group statistics, so an
    # is_in filter on a bucket-clustered INTERVAL file scans every row group (no skip).
    # Equality/range comparisons DO push down, so build an OR of `== bucket` predicates
    # to prune to only the candidate buckets' row groups (same result rows as is_in).
    # For a cohort that spreads across many buckets the OR gives little benefit and a
    # large predicate, so fall back to is_in above that threshold.
    if len(buckets) <= _PK_BUCKET_ENTITY_OR_PRUNE_MAX:
        predicate = pl.col(column) == buckets[0]
        for bucket in buckets[1:]:
            predicate = predicate | (pl.col(column) == bucket)
        return lf.filter(predicate)
    return lf.filter(pl.col(column).is_in(buckets))


def _apply_pk_bucket_range_pruning(
    lf: pl.LazyFrame,
    pk_shard: int | None,
    pk_shard_count: int | None,
    *,
    pk_bucket_layout: dict[str, Any] | None,
    schema_names: set[str],
) -> tuple[pl.LazyFrame, bool]:
    if pk_bucket_layout is None or pk_shard is None or pk_shard_count is None:
        return lf, False
    column = str(pk_bucket_layout.get("column", "pk_bucket"))
    if column not in schema_names:
        return lf, False
    bucket_count = int(pk_bucket_layout["count"])
    if bucket_count <= 0 or pk_shard_count <= 0 or pk_shard_count > bucket_count:
        return lf, False
    lo = (int(pk_shard) * bucket_count) // int(pk_shard_count)
    hi = ((int(pk_shard) + 1) * bucket_count) // int(pk_shard_count)
    return lf.filter((pl.col(column) >= lo) & (pl.col(column) < hi)), True


def _apply_filters(
    lf: pl.LazyFrame,
    dataset_spec: DatasetSpec,
    instance_types: list[str] | None,
    regions: list[str] | None,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
    *,
    entity_keys: Sequence[Mapping[str, Any]] | None = None,
    pk_bucket_layout: dict[str, Any] | None = None,
) -> pl.LazyFrame:
    schema_names = _lazy_schema_names(lf) if pk_bucket_layout is not None else set()
    if instance_types:
        lf = lf.filter(pl.col(dataset_spec.instance_type_column).is_in(instance_types))
    if regions:
        lf = lf.filter(pl.col(dataset_spec.region_column).is_in(regions))
    lf = _apply_pk_bucket_entity_pruning(
        lf,
        dataset_spec,
        entity_keys,
        pk_bucket_layout=pk_bucket_layout,
        schema_names=schema_names,
    )
    lf = _apply_entity_key_filter(lf, dataset_spec, entity_keys)
    if pk_shard is not None or pk_shard_count is not None:
        if pk_shard is None or pk_shard_count is None or pk_shard_count <= 0:
            raise ValueError("pk_shard and pk_shard_count must be provided together")
        if not 0 <= pk_shard < pk_shard_count:
            raise ValueError("pk_shard must satisfy 0 <= pk_shard < pk_shard_count")
        lf, used_bucket_pruning = _apply_pk_bucket_range_pruning(
            lf,
            pk_shard,
            pk_shard_count,
            pk_bucket_layout=pk_bucket_layout,
            schema_names=schema_names,
        )
        if used_bucket_pruning:
            return lf
        shard_expr = pl.struct(list(dataset_spec.pk_columns)).hash(seed=0, seed_1=0, seed_2=0, seed_3=0) % pk_shard_count
        lf = lf.filter(shard_expr == pk_shard)
    return lf


def _entity_key_count(entity_keys: Sequence[Mapping[str, Any]] | None) -> int | None:
    if entity_keys is None:
        return None
    return len(entity_keys)


def _apply_entity_key_filter(
    lf: pl.LazyFrame,
    dataset_spec: DatasetSpec,
    entity_keys: Sequence[Mapping[str, Any]] | None,
) -> pl.LazyFrame:
    """Restrict a lazy interval scan to an explicit cohort before materialization."""
    if entity_keys is None:
        return lf

    pk_columns = list(dataset_spec.pk_columns)
    if not entity_keys:
        return lf.filter(pl.lit(False))

    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entity in entity_keys:
        row = {column: entity[column] for column in pk_columns}
        key = tuple(row[column] for column in pk_columns)
        if key in seen:
            continue
        rows.append(row)
        seen.add(key)

    if not rows:
        return lf.filter(pl.lit(False))

    schema = lf.collect_schema()
    key_lf = pl.DataFrame(rows).lazy()
    cast_exprs = []
    for column in pk_columns:
        expr = pl.col(column)
        dtype = schema.get(column)
        if dtype is not None:
            expr = expr.cast(dtype)
        cast_exprs.append(expr)
    key_lf = key_lf.select(cast_exprs)
    return lf.join(key_lf, on=pk_columns, how="semi")


def _project_relevant_columns(
    lf: pl.LazyFrame,
    dataset_spec: DatasetSpec,
    requested_payload: set[str] | None,
    include_ceased: bool,
    *,
    sentinel_payload: set[str] | None = None,
) -> pl.LazyFrame:
    """Project only the payload needed by the caller plus control columns."""
    if requested_payload is None:
        return lf

    schema = lf.collect_schema()
    time_column = dataset_spec.time_column
    required = set(dataset_spec.pk_columns)
    required.add(time_column)
    if '_vivace_source_priority' in schema.names():
        required.add('_vivace_source_priority')
    required.update(requested_payload)
    if sentinel_payload is None:
        required.update(dataset_spec.sentinel_columns)
    else:
        required.update(column for column in dataset_spec.sentinel_columns if column in sentinel_payload)
    if include_ceased or 'Ceased' in schema.names():
        required.add('Ceased')

    selected = [name for name in schema.names() if name in required]
    return lf.select(selected)


def _filter_sentinel_values(
    df: pl.DataFrame | pl.LazyFrame,
    sentinel_columns: tuple[str, ...],
) -> pl.DataFrame | pl.LazyFrame:
    schema = df.collect_schema() if isinstance(df, pl.LazyFrame) else df.schema
    schema_names = set(schema.names())
    for column in sentinel_columns:
        if column not in schema_names:
            continue
        dtype = schema[column]
        if dtype in (pl.Float64, pl.Float32):
            df = df.filter(pl.col(column) != -1.0)
        elif dtype in (pl.Int64, pl.Int32):
            df = df.filter(pl.col(column) != -1)
    return df


# --- Interval set operations ---

def interval_intersection(
    a: pl.DataFrame,
    b: pl.DataFrame,
    pk_columns: list[str],
) -> pl.DataFrame:
    """Compute intersection of two interval sets for matching PKs.

    For each PK present in both A and B, find overlapping intervals
    and return their intersection [max(From_a, From_b), min(To_a, To_b)).
    """
    joined = a.join(b, on=pk_columns, how='inner', suffix='_b')

    result = (
        joined
        .with_columns(
            pl.max_horizontal('From', 'From_b').alias('From_new'),
            pl.min_horizontal('To', 'To_b').alias('To_new'),
        )
        .filter(pl.col('From_new') < pl.col('To_new'))
        .drop(['From', 'To', 'From_b', 'To_b'])
        .rename({'From_new': 'From', 'To_new': 'To'})
    )

    # Keep only pk + From + To columns (values from A)
    keep_cols = pk_columns + ['From', 'To']
    value_cols_a = [c for c in a.columns if c not in pk_columns and c not in ('From', 'To')]
    for c in value_cols_a:
        if c in result.columns:
            keep_cols.append(c)

    return result.select(keep_cols)


def interval_union(
    a: pl.DataFrame,
    b: pl.DataFrame,
    pk_columns: list[str],
) -> pl.DataFrame:
    """Compute union of two interval sets, merging overlapping intervals.

    Uses event-based sweep: +1 at each From, -1 at each To.
    Merged intervals are where cumulative count > 0.
    """
    cols = pk_columns + ['From', 'To']

    # Create +1/-1 events from both sets
    enters_a = a.select(pk_columns + [pl.col('From').alias('Time')]).with_columns(pl.lit(1).alias('delta'))
    exits_a = a.select(pk_columns + [pl.col('To').alias('Time')]).with_columns(pl.lit(-1).alias('delta'))
    enters_b = b.select(pk_columns + [pl.col('From').alias('Time')]).with_columns(pl.lit(1).alias('delta'))
    exits_b = b.select(pk_columns + [pl.col('To').alias('Time')]).with_columns(pl.lit(-1).alias('delta'))

    events = pl.concat([enters_a, exits_a, enters_b, exits_b])

    # Sum deltas at same (PK, Time) to handle simultaneous events
    events = (
        events
        .group_by(pk_columns + ['Time'])
        .agg(pl.col('delta').sum())
        .sort(pk_columns + ['Time'])
    )

    # Prefix sum per PK → active count over time
    events = events.with_columns(
        pl.col('delta').cum_sum().over(pk_columns).alias('active')
    )

    # Add previous active count to detect transitions
    events = events.with_columns(
        (pl.col('active') - pl.col('delta')).alias('prev_active')
    )

    # Interval starts: prev_active == 0 and active > 0
    # Interval ends: active == 0 and prev_active > 0
    starts = events.filter(
        (pl.col('prev_active') <= 0) & (pl.col('active') > 0)
    ).select(pk_columns + [pl.col('Time').alias('From')])

    ends = events.filter(
        (pl.col('active') <= 0) & (pl.col('prev_active') > 0)
    ).select(pk_columns + [pl.col('Time').alias('To')])

    # Pair starts with ends: for each PK, the i-th start pairs with the i-th end
    starts = starts.with_columns(
        pl.int_range(pl.len()).over(pk_columns).alias('_idx')
    )
    ends = ends.with_columns(
        pl.int_range(pl.len()).over(pk_columns).alias('_idx')
    )

    result = starts.join(ends, on=pk_columns + ['_idx'], how='inner').drop('_idx')
    return result.filter(pl.col('From') < pl.col('To')).select(cols)


def interval_difference(
    a: pl.DataFrame,
    b: pl.DataFrame,
    pk_columns: list[str],
) -> pl.DataFrame:
    """Compute A - B: intervals in A that are NOT covered by B.

    Uses event-based sweep: A contributes +1/-1, B contributes -1/+1 (inverted).
    Result intervals are where A is active AND B is not.
    """
    cols = pk_columns + ['From', 'To']
    value_cols = [c for c in a.columns if c not in pk_columns and c not in ('From', 'To')]

    # Events from A: +1 at From, -1 at To (A active)
    a_enters = a.select(pk_columns + [pl.col('From').alias('Time')]).with_columns(
        pl.lit(1).alias('d_a'), pl.lit(0).alias('d_b')
    )
    a_exits = a.select(pk_columns + [pl.col('To').alias('Time')]).with_columns(
        pl.lit(-1).alias('d_a'), pl.lit(0).alias('d_b')
    )

    # Events from B: +1 at From, -1 at To (B active — we subtract this)
    b_enters = b.select(pk_columns + [pl.col('From').alias('Time')]).with_columns(
        pl.lit(0).alias('d_a'), pl.lit(1).alias('d_b')
    )
    b_exits = b.select(pk_columns + [pl.col('To').alias('Time')]).with_columns(
        pl.lit(0).alias('d_a'), pl.lit(-1).alias('d_b')
    )

    events = pl.concat([a_enters, a_exits, b_enters, b_exits])
    events = (
        events
        .group_by(pk_columns + ['Time'])
        .agg([pl.col('d_a').sum(), pl.col('d_b').sum()])
        .sort(pk_columns + ['Time'])
    )

    # Prefix sums for A-active and B-active counts
    events = events.with_columns(
        pl.col('d_a').cum_sum().over(pk_columns).alias('a_active'),
        pl.col('d_b').cum_sum().over(pk_columns).alias('b_active'),
    )

    # Previous state
    events = events.with_columns(
        (pl.col('a_active') - pl.col('d_a')).alias('prev_a'),
        (pl.col('b_active') - pl.col('d_b')).alias('prev_b'),
    )

    # "A-B active" = a_active > 0 AND b_active <= 0
    events = events.with_columns(
        ((pl.col('a_active') > 0) & (pl.col('b_active') <= 0)).alias('in_result'),
        ((pl.col('prev_a') > 0) & (pl.col('prev_b') <= 0)).alias('was_in_result'),
    )

    # Transitions
    starts = events.filter(
        pl.col('in_result') & ~pl.col('was_in_result')
    ).select(pk_columns + [pl.col('Time').alias('From')])

    ends = events.filter(
        ~pl.col('in_result') & pl.col('was_in_result')
    ).select(pk_columns + [pl.col('Time').alias('To')])

    starts = starts.with_columns(pl.int_range(pl.len()).over(pk_columns).alias('_idx'))
    ends = ends.with_columns(pl.int_range(pl.len()).over(pk_columns).alias('_idx'))

    result = starts.join(ends, on=pk_columns + ['_idx'], how='inner').drop('_idx')
    result = result.filter(pl.col('From') < pl.col('To'))

    # Recover A's values by joining back with A intervals
    if value_cols:
        # For each result interval, find the A interval that contains it
        result = result.join(
            a.select(pk_columns + ['From', 'To'] + value_cols),
            on=pk_columns,
            how='left',
            suffix='_a',
        ).filter(
            (pl.col('From') >= pl.col('From_a')) & (pl.col('To') <= pl.col('To_a'))
        ).drop(['From_a', 'To_a'])

        # Deduplicate (a result interval might match multiple A intervals)
        result = result.unique(subset=pk_columns + ['From', 'To'])

    return result.select(cols + value_cols)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Build interval representation from CP data')
    parser.add_argument('--dataset', default='aws')
    parser.add_argument('--provider', help='Deprecated alias for --dataset')
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--instance-type', nargs='*')
    parser.add_argument('--region', nargs='*')
    args = parser.parse_args()

    dataset_id = args.provider or args.dataset

    intervals = build_intervals(
        dataset=dataset_id,
        start=args.start,
        end=args.end,
        instance_types=args.instance_type,
        regions=args.region,
    )

    print(f"Intervals: {intervals.shape[0]} rows, {intervals.shape[1]} columns")
    print(f"Columns: {intervals.columns}")
    if intervals.height > 0:
        print(f"\nFirst 10 rows:")
        print(intervals.head(10))
        print(f"\nPK count: {intervals.select(intervals.columns[:3]).n_unique()}")

        # Verify: check that intervals are contiguous per PK
        dataset_spec = resolve_dataset_spec(dataset_id)
        pk_cols = list(dataset_spec.pk_columns)
        gaps = (
            intervals
            .sort(pk_cols + ['From'])
            .with_columns(
                pl.col('To').shift(1).over(pk_cols).alias('PrevTo')
            )
            .filter(
                pl.col('PrevTo').is_not_null()
                & (pl.col('From') != pl.col('PrevTo'))
            )
        )
        if gaps.height == 0:
            print("\nContiguity check: PASS (no gaps between intervals per PK)")
        else:
            print(f"\nContiguity check: {gaps.height} gaps found")
            print(gaps.head(5))
