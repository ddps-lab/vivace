"""Planner-only statistics of immutable source objects, keyed by object SHA-256.

The runtime never reads these files. A sidecar records, for every Parquet row
group of one immutable object, the row count, the compressed bytes, the
leading key column's footer extrema ``key_min``/``key_max`` (when key columns
are supplied; the footer only, no key scan) and the valid-time bounds
``time_min_start`` = min(interval start) and
``time_max_end`` = max(interval end), read from the footer statistics (a
column scan replaces missing statistics). An open interval end (the TPC-BiH
9999-12-31 sentinel) and an unknown bound are recorded as ``None``: +infinity
for an end, -infinity for a start. Times are epoch microseconds.

Pruning predicate (``overlapping_row_groups``). A row whose interval is
[s, e) can meet the half-open window [start, end) only if s < end and
e > start. For row group g, min_start(g) <= s and e <= max_end(g) for every
row, so a group with min_start(g) >= end or max_end(g) <= start holds no row
that meets the window. Every other group is kept. Groups with zero rows are
dropped. The predicate never inspects keys, so it composes with the
footer key-range selection (key_ranges.group_overlaps) by intersection.

Join-key sketches (``join_key_sketch``) describe an exchanged input: equi-depth
buckets over the join-key value domain whose boundaries are actual key
values, with exact per-bucket row and identity counts (rows optionally
restricted to the rows meeting a window). A cut placed at a bucket boundary
therefore has an exact count on either side. ``key_value_counts`` counts rows
for arbitrary cuts with one column scan; ``aligned_counts`` counts another
source's rows over the same bucket boundaries and the per-key join upper
min(nL*nR, nL + kL*nR) that the v3 raw ledger uses.
"""
from bisect import bisect_right
from hashlib import sha256
import gzip
import json
from pathlib import Path
from vivace.observation_exec.row_group_time import overlaps

from . import preparation

SCHEMA = 'vivace_source_stats_v1'
# TPC-BiH originals mark an open version with this end (original_scd2.OPEN_END_US).
OPEN_END_US = 253402214400000000
SIDECAR_GZIP_BYTES = 5 * 1024 * 1024
REPOSITORY = Path(__file__).resolve().parents[3]
DEFAULT_DIRECTORY = Path('statistics')
_SCALE = {'s': 1_000_000, 'ms': 1_000, 'us': 1, 'ns': None}


def _parquet(path_or_file):
    import pyarrow.parquet as pq
    if hasattr(path_or_file, 'metadata') and hasattr(path_or_file, 'schema_arrow'):
        return path_or_file, False
    if preparation.current() is not None and isinstance(path_or_file, (str, Path)):
        parquet = pq.ParquetFile(preparation.open_source(path_or_file))
        return preparation.MeasuredParquet(parquet, path_or_file), True
    return pq.ParquetFile(path_or_file), True


def time_columns_for(source):
    """(start column, end column, unit) of a source's physical valid-time columns.

    TPC-BiH originals (schema adapter tpcbih_scd2_v1) store Int64 epoch
    microseconds in sys_start/sys_end. Native interval files store From/To.
    """
    adapter = source.get('schema_adapter')
    if isinstance(adapter, dict) and adapter.get('kind') == 'tpcbih_scd2_v1':
        return ('sys_start', 'sys_end', 'epoch_us')
    if adapter is None and source.get('format') in ('native_scd2', 'native_icp', 'native_events', None):
        return ('From', 'To', 'timestamp')
    raise ValueError('No known valid-time columns for this source')


def _column_unit(field, unit):
    """Return the multiplier from the stored integer to epoch microseconds (None for ns)."""
    import pyarrow as pa
    kind = field.type
    if pa.types.is_timestamp(kind):
        if kind.unit not in _SCALE:
            raise ValueError('Unsupported timestamp unit')
        return kind.unit
    if pa.types.is_integer(kind) and unit in ('epoch_us', 'us'):
        return 'us'
    raise ValueError('Valid-time column must be an epoch-microsecond integer or a timestamp')


def _to_us(value, unit, *, outward):
    """Stored integer -> epoch microseconds, rounding outward (floor for a start, ceil for an end)."""
    if value is None:
        return None
    if unit == 'ns':
        q, r = divmod(int(value), 1000)
        return q + (1 if outward == 'ceil' and r else 0)
    return int(value) * _SCALE[unit]


def _raw(statistics, which):
    value = statistics.min_raw if which == 'min' else statistics.max_raw
    if not isinstance(value, int):
        raise TypeError('Valid-time statistics must be integers')
    return value


def _scan_bounds(parquet, index, start, end, units, open_end):
    import pyarrow.compute as pc
    table = parquet.read_row_group(index, columns=[start, end])
    lows, highs = table.column(start), table.column(end)
    if table.num_rows == 0:
        return None, None
    if lows.null_count or highs.null_count:
        # A null endpoint has no interval meaning; keep the group unpruned.
        return None, None
    low = pc.min(lows.cast('int64') if lows.type != 'int64' else lows).as_py()
    high = pc.max(highs.cast('int64') if highs.type != 'int64' else highs).as_py()
    low, high = _to_us(low, units[0], outward='floor'), _to_us(high, units[1], outward='ceil')
    if open_end is not None and high is not None and high >= open_end:
        high = None
    return low, high


def row_group_time_bounds(path_or_parquetfile, start_column, end_column, *, unit='epoch_us', open_end=None,
                          scan_missing=True):
    """[(min_start_us, max_end_us), ...] per row group; None is -inf (start) / +inf (end).

    Footer statistics are used when present (raw integers, no datetime per
    group). A group without min/max statistics is scanned when
    ``scan_missing``; otherwise its bounds are unknown (None, None) and the
    group can never be pruned. ``open_end`` (default: the TPC-BiH sentinel for
    epoch-microsecond columns) and anything beyond it record +inf.
    """
    parquet, owned = _parquet(path_or_parquetfile)
    try:
        schema = parquet.schema_arrow
        names = schema.names
        if start_column not in names or end_column not in names:
            raise ValueError('Valid-time columns are absent from the Parquet schema')
        units = (_column_unit(schema.field(start_column), unit), _column_unit(schema.field(end_column), unit))
        if open_end is None and units[1] == 'us' and unit in ('epoch_us', 'us'):
            open_end = OPEN_END_US
        metadata = parquet.metadata
        leaf = {metadata.schema.column(j).path: j for j in range(metadata.num_columns)}
        result = []
        for i in range(metadata.num_row_groups):
            group = metadata.row_group(i)
            if group.num_rows == 0:
                result.append((None, None))
                continue
            low_stats = group.column(leaf[start_column]).statistics
            high_stats = group.column(leaf[end_column]).statistics
            usable = all(s is not None and s.has_min_max and (s.null_count or 0) == 0 for s in (low_stats, high_stats))
            if usable:
                low = _to_us(_raw(low_stats, 'min'), units[0], outward='floor')
                high = _to_us(_raw(high_stats, 'max'), units[1], outward='ceil')
                if open_end is not None and high >= open_end:
                    high = None
            elif scan_missing:
                low, high = _scan_bounds(parquet, i, start_column, end_column, units, open_end)
            else:
                low, high = None, None
            result.append((low, high))
        return result
    finally:
        if owned:
            parquet.close()


def overlapping_row_groups(bounds, start_us, end_us, candidates=None, *, rows=None):
    """Indices of the groups that can hold a row meeting [start_us, end_us).

    ``bounds`` is row_group_time_bounds output or sidecar records (dicts with
    time_min_start/time_max_end and rows). ``candidates`` restricts the
    search (e.g. the footer key-range groups of a source); zero-row groups are
    dropped when their row counts are known.
    """
    if type(start_us) is not int or type(end_us) is not int or start_us >= end_us:
        raise ValueError('Window bounds must be integers with start < end')
    records = []
    for i, item in enumerate(bounds):
        if isinstance(item, dict):
            records.append(((item.get('time_min_start'), item.get('time_max_end')), item.get('rows')))
        else:
            records.append((tuple(item), None if rows is None else rows[i]))
    indices = range(len(records)) if candidates is None else candidates
    kept = []
    for i in indices:
        pair, count = records[i]
        if count == 0:
            continue
        if overlaps(pair, start_us, end_us):
            kept.append(i)
    return kept


def epoch_us(value):
    """ISO text, datetime or integer microseconds -> integer epoch microseconds."""
    from datetime import datetime, timezone
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        delta = value - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    raise TypeError('Unsupported time value')


def _file_identity(path):
    from vivace.observation_exec.key_ranges import footer_digest
    digest, size = sha256(), 0
    with preparation.identity_stage(), preparation.open_source(path) as stream:
        while chunk := stream.read(1 << 22):
            digest.update(chunk)
            size += len(chunk)
        footer = footer_digest(stream)
    return dict(object_sha256=digest.hexdigest(), bytes=size, footer_sha256=footer)


def _window_label(window):
    if window is None:
        return 'all'
    start, end = window
    return f'{start}/{end}'


def _window_frame(path, columns, window, time_columns):
    """Polars frame of ``columns`` (plus the overlap filter for a window)."""
    import polars as pl
    if preparation.current() is not None:
        selected = list(dict.fromkeys([*columns, *(time_columns[:2] if window and time_columns else ())]))
        parquet, _ = _parquet(path)
        try:
            frame = pl.from_arrow(parquet.read(columns=selected, use_threads=False))
        finally:
            parquet.close()
        if window is None:
            return frame
        if not time_columns:
            raise ValueError('A window needs the source valid-time columns')
        start_column, end_column = time_columns[:2]
        lows, highs = pl.col(start_column), pl.col(end_column)
        if frame.schema[start_column] != pl.Int64:
            lows = lows.dt.epoch('us')
        if frame.schema[end_column] != pl.Int64:
            highs = highs.dt.epoch('us')
        return frame.filter((lows < epoch_us(window[1])) & (highs > epoch_us(window[0]))).select(columns)
    if window is None:
        return pl.read_parquet(path, columns=list(dict.fromkeys(columns)))
    if not time_columns:
        raise ValueError('A window needs the source valid-time columns')
    start_column, end_column = time_columns[0], time_columns[1]
    start, end = epoch_us(window[0]), epoch_us(window[1])
    frame = pl.scan_parquet(path).select(list(dict.fromkeys([*columns, start_column, end_column])))
    schema = frame.collect_schema()
    lows, highs = pl.col(start_column), pl.col(end_column)
    if schema[start_column] != pl.Int64:
        lows = lows.dt.epoch('us')
    if schema[end_column] != pl.Int64:
        highs = highs.dt.epoch('us')
    return frame.filter((lows < end) & (highs > start)).select(list(dict.fromkeys(columns))).collect()


def _key_counts(path, column, identity_columns, window, time_columns):
    """Per distinct key: rows and distinct identities (sorted by key)."""
    import polars as pl
    frame = _window_frame(path, [column, *identity_columns], window, time_columns)
    if frame[column].null_count():
        raise ValueError('Join keys must be non-null')
    if identity_columns:
        identity = pl.struct(identity_columns) if len(identity_columns) > 1 else pl.col(identity_columns[0])
        grouped = frame.group_by(column).agg(pl.len().alias('rows'), identity.n_unique().alias('identities'))
    else:
        grouped = frame.group_by(column).agg(pl.len().alias('rows'), pl.len().alias('identities'))
    return grouped.sort(column)


def join_key_sketch(path, column, *, identity_columns=(), window=None, time_columns=None, buckets=4096):
    """Equi-depth buckets over the join-key domain with exact per-bucket counts.

    Boundaries are distinct key values, so a key never spans two buckets and
    a cut at a boundary separates exact counts. ``window`` (start, end)
    counts the rows meeting [start, end) through the raw time columns.
    For cuts and aligned counts, bucket 0 covers every key below its hi and
    the last bucket every key from its lo (keys of another source outside
    the left key domain fall into the end buckets).
    """
    if type(buckets) is not int or buckets < 1:
        raise ValueError('Positive bucket count required')
    counts = _key_counts(path, column, list(identity_columns), window, time_columns)
    keys = counts[column].to_list()
    rows = counts['rows'].to_list()
    identities = counts['identities'].to_list()
    total = sum(rows)
    result = []
    if keys:
        boundaries, cumulative, target = [0], 0, 1
        for i, n in enumerate(rows[:-1]):
            cumulative += n
            while target < buckets and cumulative >= total * target / buckets:
                target += 1
                if boundaries[-1] != i + 1:
                    boundaries.append(i + 1)
        boundaries.append(len(keys))
        for a, b in zip(boundaries, boundaries[1:]):
            result.append(dict(lo=keys[a], hi=keys[b] if b < len(keys) else None,
                               rows=sum(rows[a:b]), identities=sum(identities[a:b]), keys=b - a))
    return dict(column=column, identity_columns=list(identity_columns), window=_window_label(window),
                window_us=None if window is None else [epoch_us(window[0]), epoch_us(window[1])],
                rows=total, distinct_keys=len(keys), buckets=result,
                boundary_rule='equi-depth by rows; boundaries are distinct key values; hi is exclusive, None is +inf')


def key_value_counts(path, column, cuts, *, window=None, time_columns=None, batch_rows=4_000_000):
    """Exact rows per half-open range of ``cuts`` (len(cuts)+1 ranges) with one column scan."""
    import numpy as np
    import pyarrow.parquet as pq
    cuts = list(cuts)
    if any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError('Cuts must be strictly increasing')
    if window is not None:
        frame = _window_frame(path, [column], window, time_columns)
        values = frame[column].to_numpy()
        index = np.searchsorted(np.asarray(cuts), values, side='right') if cuts else np.zeros(len(values), dtype=np.int64)
        return np.bincount(index, minlength=len(cuts) + 1).astype(int).tolist()
    total = np.zeros(len(cuts) + 1, dtype=np.int64)
    parquet, _ = _parquet(path)
    try:
        for batch in parquet.iter_batches(columns=[column], batch_size=batch_rows, use_threads=False):
            values = batch.column(0).to_numpy(zero_copy_only=False)
            index = np.searchsorted(np.asarray(cuts), values, side='right') if cuts else np.zeros(len(values), dtype=np.int64)
            total += np.bincount(index, minlength=len(cuts) + 1)
    finally:
        parquet.close()
    return total.astype(int).tolist()


def aligned_counts(sketch, right_path, right_column, *, left_path, left_column, left_identity_columns=(),
                   window=None, left_time_columns=None, right_time_columns=None):
    """Right rows and the per-key join upper over a left sketch's bucket boundaries.

    The join upper of one key is min(nL*nR, nL + kL*nR) with nL left rows,
    kL left identities and nR right rows (the v3 raw-ledger formula); the
    per-bucket sum is exact and additive over buckets.
    """
    import numpy as np
    import polars as pl
    if sketch['window'] != _window_label(window):
        raise ValueError('Aligned counts must use the sketch window')
    left = _key_counts(left_path, left_column, list(left_identity_columns), window, left_time_columns)
    right = _window_frame(right_path, [right_column], window, right_time_columns).group_by(right_column).agg(
        pl.len().alias('right_rows')).rename({right_column: left_column})
    joined = left.join(right, on=left_column, how='full', coalesce=True).fill_null(0).sort(left_column)
    boundaries = [b['lo'] for b in sketch['buckets'][1:]]
    keys = joined[left_column].to_numpy()
    owner = np.searchsorted(np.asarray(boundaries), keys, side='right') if boundaries else np.zeros(len(keys), dtype=np.int64)
    nl = joined['rows'].to_numpy().astype(object)
    kl = joined['identities'].to_numpy().astype(object)
    nr = joined['right_rows'].to_numpy().astype(object)
    upper = [min(a * c, a + b * c) for a, b, c in zip(nl, kl, nr)]
    size = max(1, len(sketch['buckets']))
    right_rows, join_upper = [0] * size, [0] * size
    for i, r, u in zip(owner.tolist(), nr.tolist(), upper):
        right_rows[i] += int(r)
        join_upper[i] += int(u)
    return dict(right_rows=right_rows, join_upper=join_upper,
                join_upper_formula='sum over keys of min(nL*nR, nL + kL*nR)')


def build_source_stats(path, *, key_columns=None, time_columns=None, sketches=(), label=None):
    """Assemble one sidecar for the immutable Parquet object at ``path``.

    ``key_columns`` adds each row group's leading-key footer extrema
    (key_ranges.footer_key_bounds; footer only). ``time_columns`` is (start,
    end, unit) as returned by time_columns_for. ``sketches`` is a list of dicts
    with keys column, identity_columns, windows (labels -> (start, end) or None)
    and optional buckets and right ({path, column, time_columns,
    object_sha256}) for aligned pair counts.
    """
    from vivace.observation_exec.key_ranges import digest_bounds, footer_key_bounds
    path = Path(path)
    identity = _file_identity(path)
    parquet, _ = _parquet(path)
    try:
        metadata = parquet.metadata
        groups = []
        bounds = (row_group_time_bounds(parquet, time_columns[0], time_columns[1], unit=time_columns[2])
                  if time_columns else None)
        keys = footer_key_bounds(parquet, key_columns[0]) if key_columns else None
        for i in range(metadata.num_row_groups):
            group = metadata.row_group(i)
            record = dict(index=i, rows=group.num_rows,
                          compressed_bytes=sum(group.column(j).total_compressed_size for j in range(group.num_columns)),
                          uncompressed_bytes=sum(group.column(j).total_uncompressed_size for j in range(group.num_columns)))
            if keys is not None:
                record.update(key_min=keys[i][2], key_max=keys[i][3])
            if bounds is not None:
                record.update(time_min_start=bounds[i][0], time_max_end=bounds[i][1])
            groups.append(record)
        rows = metadata.num_rows
    finally:
        parquet.close()
    result = dict(kind=SCHEMA, label=label, object=dict(**identity, rows=rows, local_path=str(path)),
                  key_columns=list(key_columns) if key_columns else None,
                  key_bounds_sha256=digest_bounds(keys) if keys is not None else None,
                  key_bound_source='leading-key footer statistics' if keys is not None else None,
                  time_columns=dict(start=time_columns[0], end=time_columns[1], unit=time_columns[2]) if time_columns else None,
                  time_bound_source='footer statistics (column scan when missing); None = open/unknown',
                  open_end_us=OPEN_END_US if time_columns and time_columns[2] == 'epoch_us' else None,
                  row_groups=groups, join_key_sketches={},
                  pruning_predicate='keep g iff (time_min_start is None or time_min_start < end) and '
                                    '(time_max_end is None or time_max_end > start)',
                  scope='planner metadata; the runtime never reads this sidecar')
    for spec in sketches:
        column = spec['column']
        right = spec.get('right')
        if right is not None and _file_identity(right['path'])['object_sha256'] != right['object_sha256']:
            raise ValueError('Aligned right input differs from its immutable object identity')
        entry = result['join_key_sketches'].setdefault(column, {})
        for name, window in spec.get('windows', {'all': None}).items():
            sketch = join_key_sketch(path, column, identity_columns=spec.get('identity_columns', ()), window=window,
                                     time_columns=time_columns, buckets=spec.get('buckets', 4096))
            sketch['name'] = name
            right = spec.get('right')
            if right is not None:
                aligned = aligned_counts(sketch, right['path'], right['column'], left_path=path, left_column=column,
                                         left_identity_columns=spec.get('identity_columns', ()), window=window,
                                         left_time_columns=time_columns, right_time_columns=right.get('time_columns'))
                sketch['right'] = dict(object_sha256=right['object_sha256'], column=right['column'], **aligned)
            entry[sketch['window']] = sketch
    return result


def _encode(stats):
    return (json.dumps(stats, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n').encode()


def write_source_stats(stats, directory=DEFAULT_DIRECTORY):
    """Write <directory>/<object_sha256>.json (gzip above 5 MB); returns (path, sha256 of the bytes)."""
    if stats.get('kind') != SCHEMA:
        raise ValueError('Not a source-statistics sidecar')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    body = _encode(stats)
    name = stats['object']['object_sha256']
    if len(body) > SIDECAR_GZIP_BYTES:
        path, data = directory / f'{name}.json.gz', gzip.compress(body, mtime=0)
        stale = directory / f'{name}.json'
    else:
        path, data = directory / f'{name}.json', body
        stale = directory / f'{name}.json.gz'
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)
    if stale.exists():
        stale.unlink()
    return path, sha256(data).hexdigest()


def load_source_stats(directory, object_sha256, *, footer=None, object_bytes=None):
    """Read and validate the sidecar of one object; a footer index must agree when given."""
    directory = Path(directory)
    for path in (directory / f'{object_sha256}.json', directory / f'{object_sha256}.json.gz'):
        if path.is_file():
            raw = path.read_bytes()
            stats = json.loads(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)
            break
    else:
        raise FileNotFoundError('No source-statistics sidecar for ' + object_sha256)
    obj = stats.get('object') or {}
    groups = stats.get('row_groups') or []
    if (stats.get('kind') != SCHEMA or obj.get('object_sha256') != object_sha256
            or (object_bytes is not None and obj.get('bytes') != object_bytes)
            or [g.get('index') for g in groups] != list(range(len(groups)))
            or sum(g.get('rows', 0) for g in groups) != obj.get('rows')):
        raise ValueError('Source-statistics sidecar does not describe this object')
    if footer is not None:
        if (footer.get('bytes') != obj.get('bytes') or footer.get('footer_sha256') != obj.get('footer_sha256')
                or [g.get('rows') for g in footer.get('row_groups') or []] != [g.get('rows') for g in groups]):
            raise ValueError('Sidecar and footer index disagree')
    return stats


def key_range_groups(stats_or_footer, lo, hi, *, width=None):
    """Identify the row groups the reader opens for the half-open key range."""
    from vivace.observation_exec.key_ranges import group_overlaps
    groups = stats_or_footer['row_groups']
    width = width or (len(lo) if lo is not None else len(hi) if hi is not None else 1)
    kept = []
    for g in groups:
        if not g.get('rows'):
            continue
        if 'key_min' not in g:
            raise ValueError('Row groups lack leading-key footer bounds; rebuild the sidecar with key columns')
        if group_overlaps(g['rows'], g['key_min'], g['key_max'], lo, hi, width):
            kept.append(g['index'])
    return kept


def pruned_footprint(stats, groups, start, end):
    """Rows/bytes of a group set before and after the time-overlap predicate for [start, end)."""
    start_us, end_us = epoch_us(start), epoch_us(end)
    records = stats['row_groups']
    kept = overlapping_row_groups(records, start_us, end_us, candidates=groups)
    total = lambda items, key: sum(records[i][key] for i in items)
    return dict(groups=len(groups), kept=len(kept), rows=total(groups, 'rows'), kept_rows=total(kept, 'rows'),
                bytes=total(groups, 'compressed_bytes'), kept_bytes=total(kept, 'compressed_bytes'),
                kept_groups=kept)


def time_span(stats, groups):
    """[min time_min_start, max time_max_end) of a group set (None: unknown / +inf)."""
    records = [stats['row_groups'][i] for i in groups if stats['row_groups'][i]['rows']]
    if not records:
        return None
    starts = [r.get('time_min_start') for r in records]
    ends = [r.get('time_max_end') for r in records]
    return [None if any(s is None for s in starts) else min(starts), None if any(e is None for e in ends) else max(ends)]


def bisect_bucket(sketch, key):
    """Index of the sketch bucket that holds ``key``."""
    boundaries = [b['lo'] for b in sketch['buckets'][1:]]
    return bisect_right(boundaries, key)


def source_footprint(source, *, directory=DEFAULT_DIRECTORY, time_pruning=True, stats=None):
    """Row groups, rows and bytes one graph source reads, with and without the time predicate.

    ``source`` is a planner/graph source (sha256 label, bytes, start, end and
    an optional key_range {columns, lo, hi, footer}). The key-range groups
    follow the footer rule of key_ranges.range_group_selector; the time
    predicate uses the source's own window, as the reader's row filter does.
    ``time_pruning=False`` prices what the deployed D1 reader reads today.
    """
    stats = stats or load_source_stats(directory, source['sha256'], object_bytes=source.get('bytes'))
    key = source.get('key_range') or {}
    if key:
        footer = key.get('footer')
        index = footer if isinstance(footer, dict) and footer.get('row_groups') is not None else stats
        groups = key_range_groups(index, key.get('lo'), key.get('hi'), width=len(key['columns']))
    else:
        groups = [g['index'] for g in stats['row_groups'] if g['rows']]
    kept = (overlapping_row_groups(stats['row_groups'], epoch_us(source['start']), epoch_us(source['end']),
                                   candidates=groups) if time_pruning else list(groups))
    records = stats['row_groups']
    total = lambda items, field: sum(records[i][field] for i in items)
    return dict(row_groups=groups, kept_row_groups=kept, rows=total(groups, 'rows'), kept_rows=total(kept, 'rows'),
                bytes=total(groups, 'compressed_bytes'), kept_bytes=total(kept, 'compressed_bytes'),
                empty=not kept, time_pruning=time_pruning)
