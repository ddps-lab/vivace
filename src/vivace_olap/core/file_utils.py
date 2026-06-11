"""File path utilities for VIVACE OLAP."""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone

from dateutil.relativedelta import relativedelta
from vivace_olap.core.cold_layout import (
    ColdLayout,
    ap_filename,
    cp_filename,
    interval_duration_filename,
    interval_filename,
    iter_period_starts,
    load_cold_layout,
    next_period_start,
    open_interval_filename,
    parse_period_token,
    period_for_datetime,
    period_start_for,
    periods_intersecting,
)
from vivace_olap.core.storage import (
    filter_existing_paths,
    join_data_path,
    list_child_prefixes,
    list_directory_entries,
    list_parquet_files,
    path_exists,
    path_getsize,
    path_is_file,
)

CP_FILE_RE = re.compile(r'^(\d{4}-\d{2})\.parquet$')
AP_FILE_RE = re.compile(r'^(\d{4}-\d{2})_AP\.parquet$')
DATE_CP_FILE_RE = re.compile(r'^(\d{4}-\d{2}-\d{2})\.parquet$')
DATE_AP_FILE_RE = re.compile(r'^(\d{4}-\d{2}-\d{2})_AP\.parquet$')
SCD2_SOURCE_PARTITION_RE = re.compile(r'^source_month=(\d{4}-\d{2})$')
ICP_PARTITION_RE = re.compile(r'^icp_month=(\d{4}-\d{2})$')


def _parse_window_dt(value: str) -> datetime:
    if "T" not in value:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _file_matchers(layout: ColdLayout) -> tuple[re.Pattern[str], re.Pattern[str]]:
    if layout.uses_daily_tokens:
        return DATE_CP_FILE_RE, DATE_AP_FILE_RE
    return CP_FILE_RE, AP_FILE_RE


def _match_period_token(entry: str, layout: ColdLayout) -> tuple[str | None, bool]:
    cp_matcher, ap_matcher = _file_matchers(layout)
    cp_match = cp_matcher.match(entry)
    if cp_match:
        return cp_match.group(1), False
    ap_match = ap_matcher.match(entry)
    if ap_match:
        return ap_match.group(1), True
    return None, False


def get_required_files(
    start: str,
    end: str,
    data_path: str,
) -> tuple[str, str, list[str]]:
    """Get required files for a VIVACE query.

    Returns:
        (anchor_file, carry_in_cp, in_range_cps)
    """
    anchor_file, carry_in_cps, in_range_cps = get_required_file_groups(start, end, data_path)
    carry_in_cp = carry_in_cps[0] if carry_in_cps else ""
    return anchor_file, carry_in_cp, in_range_cps


def get_required_file_groups(
    start: str,
    end: str,
    data_path: str,
) -> tuple[str, list[str], list[str]]:
    """Return AP and CP file groups needed for a VIVACE query.

    Calendar layouts have a single carry-in CP file. Explicit pressure-bounded
    layouts may split a period into multiple CP segment files, so callers that
    execute queries should use this grouped API instead of the legacy
    `get_required_files` tuple.
    """
    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    layout = load_cold_layout(data_path)

    if layout.is_explicit:
        return _get_required_explicit_file_groups(start_dt, end_dt, data_path, layout)

    start_period = period_start_for(start_dt, layout)
    anchor_file = join_data_path(data_path, ap_filename(start_period, layout))
    carry_in_cps = [join_data_path(data_path, cp_filename(start_period, layout))]

    in_range_cps: list[str] = []
    for period_start in iter_period_starts(start_dt, end_dt, layout):
        cp_file = join_data_path(data_path, cp_filename(period_start, layout))
        if path_exists(cp_file):
            in_range_cps.append(cp_file)

    return anchor_file, carry_in_cps, in_range_cps


def _get_required_explicit_file_groups(
    start_dt: datetime,
    end_dt: datetime,
    data_path: str,
    layout: ColdLayout,
) -> tuple[str, list[str], list[str]]:
    start_period = period_for_datetime(start_dt, layout)
    anchor_file = join_data_path(data_path, start_period.ap_file)
    carry_in_cps = [join_data_path(data_path, name) for name in start_period.cp_files]

    in_range_cps: list[str] = []
    for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=True):
        for name in period.cp_files:
            path = join_data_path(data_path, name)
            if path_exists(path):
                in_range_cps.append(path)

    return anchor_file, carry_in_cps, in_range_cps


def get_interval_files(
    start: str,
    end: str,
    data_path: str,
    *,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
) -> list[str]:
    """List per-atom INTERVAL parquet files (atom-closed) covering [start, end).

    Each file contains all PK intervals for one period, with the last interval
    of each PK closed at the period end (artifact split — coalesced at query
    time by adjacent-interval algebra).

    Filename convention: ``{period_token}_INTERVAL.parquet``.
    """
    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    layout = load_cold_layout(data_path)

    if layout.is_explicit:
        files: list[str] = []
        for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=False):
            files.extend(
                _explicit_period_interval_files(
                    data_path,
                    period,
                    pk_shard=pk_shard,
                    pk_shard_count=pk_shard_count,
                )
            )
        return list(dict.fromkeys(files))

    files = []
    for period_start in _iter_half_open_period_starts(start_dt, end_dt, layout):
        path = join_data_path(data_path, interval_filename(period_start, layout))
        if path_exists(path):
            files.append(path)
    if files:
        return files
    return _get_month_partition_files(data_path, ICP_PARTITION_RE, start_dt, end_dt)


def _explicit_period_interval_files(
    data_path: str,
    period,
    *,
    pk_shard: int | None = None,
    pk_shard_count: int | None = None,
) -> list[str]:
    shard_files = _period_interval_pk_shard_files(period)
    if shard_files:
        if pk_shard is not None or pk_shard_count is not None:
            if pk_shard is None or pk_shard_count is None or pk_shard_count <= 0:
                raise ValueError("pk_shard and pk_shard_count must be provided together")
            if len(shard_files) != pk_shard_count:
                raise ValueError(
                    "physical INTERVAL pk shard count mismatch: "
                    f"layout has {len(shard_files)} shards but task requested {pk_shard_count}"
                )
            if not 0 <= pk_shard < pk_shard_count:
                raise ValueError("pk_shard must satisfy 0 <= pk_shard < pk_shard_count")
            path = join_data_path(data_path, shard_files[pk_shard])
            return [path] if path_exists(path) else []
        return [
            path
            for path in (join_data_path(data_path, rel_path) for rel_path in shard_files)
            if path_exists(path)
        ]

    path = join_data_path(data_path, interval_filename(period.start, load_cold_layout(data_path)))
    return [path] if path_exists(path) else []


def _period_interval_pk_shard_files(period) -> tuple[str, ...]:
    pressure = period.pressure if isinstance(period.pressure, dict) else {}
    entries = pressure.get("pk_shard_files")
    if not isinstance(entries, list):
        return ()
    paths: list[str] = []
    for item in entries:
        if isinstance(item, dict):
            path = item.get("path")
        else:
            path = item
        if path:
            paths.append(str(path))
    return tuple(paths)


def get_interval_physical_pk_shard_count(
    start: str,
    end: str,
    data_path: str,
) -> int:
    """Return explicit INTERVAL physical PK shard count for a query window.

    A return value greater than one means the cold layout already partitions
    each interval atom into exact PK-disjoint files. Runtime readers should
    select the matching physical file and skip hash-based PK filtering.
    """
    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    layout = load_cold_layout(data_path)
    if not layout.is_explicit:
        return 1
    counts = {
        len(shard_files)
        for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=False)
        if (shard_files := _period_interval_pk_shard_files(period))
    }
    if not counts:
        return 1
    if len(counts) != 1:
        raise ValueError(f"mixed physical INTERVAL pk shard counts are not supported yet: {sorted(counts)}")
    return max(counts)


def _get_month_partition_files(
    data_path: str,
    partition_re: re.Pattern[str],
    start_dt: datetime,
    end_dt: datetime,
) -> list[str]:
    files: list[str] = []
    for child in list_child_prefixes(data_path):
        match = partition_re.match(child)
        if match is None:
            continue
        period_start = datetime.strptime(match.group(1), "%Y-%m").replace(tzinfo=timezone.utc)
        if period_start >= end_dt:
            continue
        if period_start + relativedelta(months=1) <= start_dt:
            continue
        files.extend(list_parquet_files(join_data_path(data_path, child), recursive=True))
    return sorted(dict.fromkeys(files))


def get_interval_duration_files(
    start: str,
    end: str,
    data_path: str,
) -> list[str]:
    """List duration-encoded atom-closed INTERVAL files covering [start, end).

    Filename convention: ``{period_token}_INTERVAL_DURATION_US.parquet``.
    The schema stores ``From`` + ``duration_us`` instead of ``From`` + ``To``.
    """
    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    layout = load_cold_layout(data_path)

    if layout.is_explicit:
        files: list[str] = []
        for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=False):
            path = join_data_path(data_path, interval_duration_filename(period.start, layout))
            if path_exists(path):
                files.append(path)
        return list(dict.fromkeys(files))

    files = []
    for period_start in _iter_half_open_period_starts(start_dt, end_dt, layout):
        path = join_data_path(data_path, interval_duration_filename(period_start, layout))
        if path_exists(path):
            files.append(path)
    return files


def get_scd2_source_files(
    start: str,
    end: str,
    data_path: str,
) -> list[str]:
    """Return valid-from SCD2 source files that may overlap ``[start, end)``.

    The supported layout is Hive-style ``source_month=YYYY-MM/*.parquet`` where
    ``source_month`` is derived from the interval ``From`` endpoint.  A query
    must include every source partition earlier than the query end because a row
    that starts in an earlier source month may still overlap the query window.
    """
    end_dt = _parse_window_dt(end)
    files: list[str] = []
    for child in list_child_prefixes(data_path):
        match = SCD2_SOURCE_PARTITION_RE.match(child)
        if match is None:
            continue
        period_start = datetime.strptime(match.group(1), "%Y-%m").replace(tzinfo=timezone.utc)
        if period_start >= end_dt:
            continue
        files.extend(list_parquet_files(join_data_path(data_path, child), recursive=True))
    if files:
        return sorted(dict.fromkeys(files))

    # Allow simple local/S3 roots containing only SCD2 Parquet files.  The
    # overlap predicate in the reader remains authoritative.
    return list_parquet_files(data_path, recursive=True)


def get_interval_partitioned_files(
    start: str,
    end: str,
    data_path: str,
) -> tuple[list[str], list[str]]:
    """Return (ap_int_files, cp_int_files) for form='interval_partitioned'.

    Both lists cover [start, end). The AP file holds carry-in interval rows
    (``From == atom_start``); the CP file holds in-range rows. Their union
    equals the closure form's single file, with no LEAD over PK required.

    Filename convention: ``{period_token}_INTERVAL_AP.parquet`` +
    ``{period_token}_INTERVAL_CP.parquet``.
    """
    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    layout = load_cold_layout(data_path)

    ap_files: list[str] = []
    cp_files: list[str] = []
    if layout.is_explicit:
        for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=False):
            ap_path = join_data_path(data_path, f"{period.period_id}_INTERVAL_AP.parquet")
            cp_path = join_data_path(data_path, f"{period.period_id}_INTERVAL_CP.parquet")
            if path_exists(ap_path):
                ap_files.append(ap_path)
            if path_exists(cp_path):
                cp_files.append(cp_path)
        return ap_files, cp_files

    for period_start in _iter_half_open_period_starts(start_dt, end_dt, layout):
        token = period_start.strftime("%Y-%m") if not layout.uses_daily_tokens else period_start.strftime("%Y-%m-%d")
        ap_path = join_data_path(data_path, f"{token}_INTERVAL_AP.parquet")
        cp_path = join_data_path(data_path, f"{token}_INTERVAL_CP.parquet")
        if path_exists(ap_path):
            ap_files.append(ap_path)
        if path_exists(cp_path):
            cp_files.append(cp_path)
    return ap_files, cp_files


def get_open_interval_files(
    start: str,
    end: str,
    data_path: str,
) -> tuple[str, list[str]]:
    """Return (carry_in_ap_file, per-atom open-interval files) for form='interval_open'.

    Open INTERVAL files only contain rows for PKs that had at least one change
    in the period. The AP file at the window start supplies carry-in for
    unchanged PKs (stitched at query time via LEAD over PK).

    Filename convention: ``{period_token}_INTERVAL_OPEN.parquet``.
    """
    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    layout = load_cold_layout(data_path)

    if layout.is_explicit:
        start_period = period_for_datetime(start_dt, layout)
        ap_file = join_data_path(data_path, start_period.ap_file)
        files: list[str] = []
        for period in periods_intersecting(start_dt, end_dt, layout, include_end_start=False):
            path = join_data_path(data_path, f"{period.period_id}_INTERVAL_OPEN.parquet")
            if path_exists(path):
                files.append(path)
        return ap_file, files

    start_period = period_start_for(start_dt, layout)
    ap_file = join_data_path(data_path, ap_filename(start_period, layout))
    files = []
    for period_start in _iter_half_open_period_starts(start_dt, end_dt, layout):
        path = join_data_path(data_path, open_interval_filename(period_start, layout))
        if path_exists(path):
            files.append(path)
    return ap_file, files


def _iter_half_open_period_starts(
    start_dt: datetime,
    end_dt: datetime,
    layout: ColdLayout,
) -> list[datetime]:
    """Return period starts whose period overlaps ``[start_dt, end_dt)``.

    ``iter_period_starts`` is intentionally inclusive of the end boundary for
    CP/AP planning. Materialized interval files are already closed at atom
    boundaries, so a period that starts exactly at ``end_dt`` would only produce
    rows rejected by ``From < end`` and should not be selected.
    """
    starts: list[datetime] = []
    for period_start in iter_period_starts(start_dt, end_dt, layout):
        if period_start >= end_dt:
            break
        if next_period_start(period_start, layout) <= start_dt:
            continue
        starts.append(period_start)
    return starts


def get_in_range_anchor_files(
    start: str,
    end: str,
    data_path: str,
) -> list[str]:
    """Return AP files strictly inside the query window.

    AP files are authoritative period-start state. A monolithic interval build
    must include interior AP boundaries to match AP-seeded fan-out semantics.
    The start AP is handled by carry-in; the end AP would only create zero-width
    intervals and is intentionally excluded.
    """
    start_dt = _parse_window_dt(start)
    end_dt = _parse_window_dt(end)
    layout = load_cold_layout(data_path)
    if layout.is_explicit:
        files: list[str] = []
        for period in layout.periods:
            if start_dt < period.start < end_dt:
                ap_file = join_data_path(data_path, period.ap_file)
                if path_exists(ap_file):
                    files.append(ap_file)
        return files

    current = next_period_start(period_start_for(start_dt, layout), layout)
    files: list[str] = []
    while current < end_dt:
        ap_file = join_data_path(data_path, ap_filename(current, layout))
        if path_exists(ap_file):
            files.append(ap_file)
        current = next_period_start(current, layout)
    return files


def get_cp_only_carry_in_files(
    start: str,
    data_path: str,
) -> list[str]:
    """Return all historical CP files needed for carry-in without AP support."""
    start_dt = _parse_window_dt(start)
    layout = load_cold_layout(data_path)
    if layout.is_explicit:
        start_period = period_for_datetime(start_dt, layout)
        files: list[str] = []
        for period in layout.periods:
            if period.start <= start_period.start:
                files.extend(join_data_path(data_path, name) for name in period.cp_files)
        return [path for path in files if path_exists(path)]

    start_period = period_start_for(start_dt, layout)

    cp_files: list[tuple[datetime, str]] = []
    for entry in list_directory_entries(data_path):
        token, is_ap = _match_period_token(entry, layout)
        if token is None or is_ap:
            continue
        period_dt = parse_period_token(token, layout)
        if period_dt <= start_period:
            cp_files.append((period_dt, join_data_path(data_path, entry)))

    cp_files.sort(key=lambda item: item[0])
    return [path for _, path in cp_files]


def list_cp_ap_files(data_path: str) -> list[str]:
    """Return all monthly CP/AP parquet files in a VIVACE cold directory."""
    layout = load_cold_layout(data_path)
    if layout.is_explicit:
        files: list[str] = []
        for period in layout.periods:
            files.append(join_data_path(data_path, period.ap_file))
            files.extend(join_data_path(data_path, name) for name in period.cp_files)
        return sorted(path for path in files if path_is_file(path))

    files: list[str] = []
    for entry in list_directory_entries(data_path):
        token, _ = _match_period_token(entry, layout)
        if token is None:
            continue
        path = join_data_path(data_path, entry)
        if path_is_file(path):
            files.append(path)
    return sorted(files)


def get_file_pruning_stats(
    start: str,
    end: str,
    data_path: str,
    *,
    use_anchor_points: bool = True,
) -> dict:
    """Summarize file-level pruning for a query window."""
    all_files = filter_existing_paths(list_cp_ap_files(data_path))

    anchor_file, carry_in_cps, in_range_cps = get_required_file_groups(start, end, data_path)
    if use_anchor_points:
        carry_in_files = filter_existing_paths([anchor_file, *carry_in_cps])
    else:
        carry_in_files = filter_existing_paths(get_cp_only_carry_in_files(start, data_path))

    in_range_cp_files = filter_existing_paths(in_range_cps)
    in_range_anchor_files = (
        filter_existing_paths(get_in_range_anchor_files(start, end, data_path))
        if use_anchor_points
        else []
    )
    in_range_files = sorted(set(in_range_cp_files + in_range_anchor_files))
    touched_files = sorted(set(carry_in_files + in_range_files))
    touched_set = set(touched_files)
    skipped_files = [path for path in all_files if path not in touched_set]

    def _size(paths: list[str]) -> int:
        return sum(path_getsize(path) for path in paths if path_exists(path))

    total_bytes = _size(all_files)
    touched_bytes = _size(touched_files)
    skipped_bytes = _size(skipped_files)

    return {
        'start': start,
        'end': end,
        'use_anchor_points': use_anchor_points,
        'carry_in_files_touched': len(carry_in_files),
        'in_range_files_touched': len(in_range_files),
        'in_range_cp_files_touched': len(in_range_cp_files),
        'in_range_anchor_files_touched': len(in_range_anchor_files),
        'files_touched': len(touched_files),
        'files_skipped': len(skipped_files),
        'total_files': len(all_files),
        'touched_bytes': touched_bytes,
        'skipped_bytes': skipped_bytes,
        'total_bytes': total_bytes,
        'file_touch_fraction': (len(touched_files) / len(all_files)) if all_files else 0.0,
        'byte_touch_fraction': (touched_bytes / total_bytes) if total_bytes else 0.0,
        'carry_in_files': carry_in_files,
        'in_range_files': in_range_files,
        'in_range_cp_files': in_range_cp_files,
        'in_range_anchor_files': in_range_anchor_files,
        'touched_files': touched_files,
        'skipped_files': skipped_files,
    }


def _month_key_for_path(path: str) -> str | None:
    """Extract YYYY-MM from a monthly CP/AP parquet filename."""
    name = os.path.basename(path)
    cp_match = CP_FILE_RE.match(name)
    if cp_match:
        return cp_match.group(1)
    ap_match = AP_FILE_RE.match(name)
    if ap_match:
        return ap_match.group(1)
    return None


def _virtual_partition_key(month_key: str, granularity: str) -> str:
    """Map a month key to a virtual coarser partition label."""
    month_dt = datetime.strptime(month_key, '%Y-%m')
    if granularity == 'monthly':
        return month_key
    if granularity == 'quarterly':
        quarter = ((month_dt.month - 1) // 3) + 1
        return f'{month_dt.year}-Q{quarter}'
    if granularity == 'yearly':
        return f'{month_dt.year}'
    raise ValueError(f'Unknown granularity: {granularity}')


def get_virtual_layout_pruning_stats(
    start: str,
    end: str,
    data_path: str,
    *,
    granularity: str,
    use_anchor_points: bool = True,
) -> dict:
    """Summarize pruning under a virtual coarser partition layout.

    This keeps the current monthly files fixed and models coarser physical
    partitioning by grouping monthly files into quarterly/yearly buckets.
    """
    file_stats = get_file_pruning_stats(start, end, data_path, use_anchor_points=use_anchor_points)
    all_files = file_stats['touched_files'] + file_stats['skipped_files']

    partitions: dict[str, list[str]] = {}
    for path in all_files:
        month_key = _month_key_for_path(path)
        if month_key is None:
            continue
        partition_key = _virtual_partition_key(month_key, granularity)
        partitions.setdefault(partition_key, []).append(path)

    touched_partition_keys = sorted(
        {
            _virtual_partition_key(month_key, granularity)
            for path in file_stats['touched_files']
            if (month_key := _month_key_for_path(path)) is not None
        }
    )
    skipped_partition_keys = sorted(key for key in partitions if key not in set(touched_partition_keys))

    touched_partition_files = sorted(
        path for key in touched_partition_keys for path in partitions.get(key, [])
    )
    skipped_partition_files = sorted(
        path for key in skipped_partition_keys for path in partitions.get(key, [])
    )

    def _size(paths: list[str]) -> int:
        return sum(path_getsize(path) for path in paths if path_exists(path))

    total_bytes = _size(all_files)
    touched_bytes = _size(touched_partition_files)
    skipped_bytes = _size(skipped_partition_files)

    return {
        'start': start,
        'end': end,
        'granularity': granularity,
        'use_anchor_points': use_anchor_points,
        'partitions_touched': len(touched_partition_keys),
        'partitions_skipped': len(skipped_partition_keys),
        'total_partitions': len(partitions),
        'files_in_touched_partitions': len(touched_partition_files),
        'files_in_skipped_partitions': len(skipped_partition_files),
        'touched_bytes': touched_bytes,
        'skipped_bytes': skipped_bytes,
        'total_bytes': total_bytes,
        'partition_touch_fraction': (
            len(touched_partition_keys) / len(partitions) if partitions else 0.0
        ),
        'byte_touch_fraction': (touched_bytes / total_bytes) if total_bytes else 0.0,
        'touched_partitions': touched_partition_keys,
        'skipped_partitions': skipped_partition_keys,
        'touched_partition_files': touched_partition_files,
        'skipped_partition_files': skipped_partition_files,
    }
