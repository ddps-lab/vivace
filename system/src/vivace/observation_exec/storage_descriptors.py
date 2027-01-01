"""Represent physical column and row-group metadata bound to a Parquet object."""
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from functools import lru_cache
import gzip
import json
from pathlib import Path

from .key_ranges import footer_digest

KIND = 'storage_descriptor_v1'
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _utc(value):
    value = datetime.fromisoformat(value.replace('Z', '+00:00')) if isinstance(value, str) else value
    return value.replace(tzinfo=value.tzinfo or timezone.utc).astimezone(timezone.utc)


def _bound(value, unit, *, upper=False):
    if unit == 'epoch_us':
        value = EPOCH + timedelta(microseconds=int(value))
    # Arrow may return a nanosecond pandas Timestamp. Round outward to the
    # microsecond domain used by datetime; never discard a possible overlap.
    if hasattr(value, "nanosecond"):
        remainder = value.nanosecond
        value = value.to_pydatetime(warn=False)
        if upper and remainder:
            value += timedelta(microseconds=1)
    return _utc(value).isoformat()


def _read(path):
    raw = Path(path).read_bytes()
    return raw, json.loads(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)


def time_probe(groups, start, end):
    """Half-open overlap; unknown bounds retain a group (no false negatives)."""
    start, end = _utc(start), _utc(end)
    if start >= end:
        raise ValueError('Time window must have start < end')
    kept = [g['index'] for g in groups
            if (g.get('from_min') is None or _utc(g['from_min']) < end)
            and (g.get('to_max') is None or _utc(g['to_max']) > start)]
    return dict(start=start.isoformat(), end=end.isoformat(), row_groups_total=len(groups),
                row_groups_kept=kept, remaining_ratio=len(kept)/len(groups) if groups else 0)


def _leading_key(group, index):
    """Exact non-null footer extrema of the leading key column, else (None, None, nulls)."""
    stats = group.column(index).statistics if index is not None else None
    if stats is None or not stats.has_min_max:
        return None, None, None
    nulls = stats.null_count if stats.has_null_count else None
    if nulls or type(stats.min) not in (int, str) or type(stats.max) is not type(stats.min):
        return None, None, nulls
    return stats.min, stats.max, nulls


def generate_descriptor(path, *, key_columns, object_sha256=None, etag=None, s3_uri=None,
                        declared_sort_columns=(), logical_key_columns=None, source_month=None,
                        time_columns=('From', 'To'), time_unit='timestamp', windows=None, sort_axis=None):
    """Read the footer only; the caller supplies the S3 URI and ETag of the same object.

    The object identity is (uri, bytes, ETag, footer SHA-256). A whole-object
    SHA-256 label is recorded only when the caller already has one; it is not
    computed or required. The key ordering is a declaration: 'key' is recorded
    when the leading-key footer bounds are monotone across row groups (or when
    `sort_axis` declares it) and a streaming reader checks it while reading.
    """
    import pyarrow.parquet as pq
    from .key_ranges import _native_type
    path = Path(path)
    if time_unit not in ('timestamp', 'epoch_us'):
        raise ValueError('Unsupported physical time unit')
    with path.open('rb') as file:
        footer = footer_digest(file)
        parquet = pq.ParquetFile(file)
        names = parquet.schema_arrow.names
        def stats(group, name):
            if name not in names:
                return None
            s = group.column(names.index(name)).statistics
            return s if s is not None and s.has_min_max else None
        lead = names.index(key_columns[0]) if key_columns and key_columns[0] in names else None
        types = [(_native_type(parquet.schema_arrow.field(c).type) if c in names else None) for c in key_columns]
        groups = []
        for i in range(parquet.num_row_groups):
            g = parquet.metadata.row_group(i)
            low, high = (stats(g, c) for c in time_columns)
            key_min, key_max, key_nulls = _leading_key(g, lead) if g.num_rows else (None, None, 0)
            groups.append(dict(index=i, rows=g.num_rows,
                compressed_bytes=sum(g.column(j).total_compressed_size for j in range(g.num_columns)),
                uncompressed_bytes=sum(g.column(j).total_uncompressed_size for j in range(g.num_columns)),
                from_min=_bound(low.min, time_unit) if low else None,
                from_max=_bound(low.max, time_unit, upper=True) if low else None,
                to_max=_bound(high.max, time_unit, upper=True) if high else None,
                leading_key_min=key_min, leading_key_max=key_max, leading_key_null_count=key_nulls))
        obj = dict(local_path=str(path), s3_uri=s3_uri, etag=etag, footer_sha256=footer,
                   bytes=path.stat().st_size, rows=parquet.metadata.num_rows)
        if object_sha256 is not None:
            obj['sha256'] = object_sha256
    bounded = [g for g in groups if g['rows']]
    monotone = bool(bounded) and all(g['leading_key_min'] is not None for g in bounded) and all(
        a['leading_key_max'] <= b['leading_key_min'] for a, b in zip(bounded, bounded[1:]))
    axis = sort_axis or ('key' if monotone else 'none')
    if axis not in ('time', 'key', 'none'):
        raise ValueError('Unsupported sort axis')
    if axis == 'time' and (time_unit != 'epoch_us' or list(key_columns) != [time_columns[0]]):
        raise ValueError('Time order requires a native integer start-time key column')
    probes = {label: time_probe(groups, *window) for label, window in (windows or {}).items()}
    has_time = any(g['from_min'] is not None or g['to_max'] is not None for g in groups)
    def all_bound(name, fn):
        return fn(g[name] for g in groups) if groups and all(g[name] is not None for g in groups) else None
    partition = dict(source_month=source_month, start=None, end=None, semantics='source_partition_label_only')
    if source_month:
        month = datetime.strptime(source_month, '%Y-%m').replace(tzinfo=timezone.utc)
        end = month.replace(year=month.year+1, month=1) if month.month == 12 else month.replace(month=month.month+1)
        partition.update(start=month.isoformat(), end=end.isoformat())
    return dict(kind=KIND, object=obj, row_groups=groups, row_group_count=len(groups),
        ordering=dict(axis=axis, columns=list(key_columns) if axis != 'none' else [],
                      declared_columns=list(declared_sort_columns),
                      evidence='declared_checked_while_reading' if axis != 'none' else 'unverified',
                      leading_footer_bounds_monotone=monotone),
        keys=dict(physical_columns=list(key_columns), logical_columns=list(logical_key_columns or key_columns),
                  physical_types=types),
        key_pruning=dict(available=any(g['leading_key_min'] is not None for g in groups),
                         evidence='leading_footer_statistics'),
        time_pruning=dict(available=has_time, evidence='conservative_interval_overlap_footer',
                          physical_columns=list(time_columns), physical_unit=time_unit,
                          native_reader_supported=list(time_columns) == ['From', 'To'] and time_unit == 'timestamp',
                          reduces_for_any_probe=any(p['remaining_ratio'] < 1 for p in probes.values()), probes=probes),
        file_time_scope=dict(partition=partition, interval_envelope=dict(
            from_min=all_bound('from_min', min), from_max=all_bound('from_max', max), to_max=all_bound('to_max', max))),
        scope='physical_read_evidence_only; no cross-file key completion or planner admission')


def load_descriptor(path, *, expected_object=None):
    """Load and validate a JSON or compressed JSON descriptor. Resolve relative references from its
    parent directory."""
    path = Path(path)
    _, data = _read(path)
    if data.get('kind') != KIND:
        raise ValueError('Unsupported storage descriptor version')
    obj, groups = data['object'], data['row_groups']
    if len(obj['footer_sha256']) != 64 or any(c not in '0123456789abcdef' for c in obj['footer_sha256']):
        raise ValueError('Invalid source footer digest')
    if (type(obj['bytes']) is not int or obj['bytes'] < 0
            or data['row_group_count'] != len(groups)
            or [g['index'] for g in groups] != list(range(len(groups)))
            or any(type(g['rows']) is not int or g['rows'] < 0 for g in groups)
            or sum(g['rows'] for g in groups) != obj['rows']):
        raise ValueError('Invalid source dimensions')
    if expected_object:
        for key in ('sha256', 'bytes', 'etag', 'footer_sha256'):
            if key in expected_object and key in obj and obj.get(key) != expected_object[key]:
                raise ValueError('Descriptor source identity mismatch: '+key)
        for key in ('bytes', 'footer_sha256'):
            if key in expected_object and obj.get(key) != expected_object[key]:
                raise ValueError('Descriptor source identity mismatch: '+key)
    order = data['ordering']
    if order['axis'] not in ('time', 'key', 'none'):
        raise ValueError('Unsupported ordering axis')
    if order['axis'] != 'none' and order['columns'] != data['keys']['physical_columns']:
        raise ValueError('Ordering claim differs from the physical key')
    if order['axis'] == 'time' and (data['time_pruning']['physical_unit'] != 'epoch_us'
            or order['columns'] != [data['time_pruning']['physical_columns'][0]]):
        raise ValueError('Unsupported time ordering evidence')
    if data['key_pruning']['available'] != any(g['leading_key_min'] is not None for g in groups):
        raise ValueError('Inconsistent key pruning availability')
    if data['time_pruning']['available'] != any(g['from_min'] is not None or g['to_max'] is not None for g in groups):
        raise ValueError('Inconsistent time pruning availability')
    if data['time_pruning']['reduces_for_any_probe'] != any(p['remaining_ratio'] < 1 for p in data['time_pruning']['probes'].values()):
        raise ValueError('Inconsistent time pruning selectivity')
    time = data['time_pruning']
    if time['native_reader_supported'] != (time['physical_columns'] == ['From', 'To'] and time['physical_unit'] == 'timestamp'):
        raise ValueError('Inconsistent native reader support')
    envelope = data['file_time_scope']['interval_envelope']
    for field, fn in (('from_min', min), ('from_max', max), ('to_max', max)):
        expected = fn(g[field] for g in groups) if groups and all(g[field] is not None for g in groups) else None
        if envelope[field] != expected:
            raise ValueError('Inconsistent file time envelope')
    for probe in data['time_pruning']['probes'].values():
        if probe != time_probe(groups, probe['start'], probe['end']):
            raise ValueError('Inconsistent time pruning evidence')
    if 'width_contract' in data:
        validate_width_contract(data['width_contract'], obj, digest=data['width_contract_sha256'])
    return data


@lru_cache(maxsize=1048576, typed=True)
def _exact_source_ratio(value):
    # Decimal's C parser and normalized ratio implement exactly the rational
    # denoted by str(value), without Fraction's Python string-parser overhead.
    # Typed keys distinguish Decimal.from_float(0.1) from float 0.1.
    from decimal import Decimal
    return Decimal(str(value)).as_integer_ratio()


def _exact_source_number(value):
    from fractions import Fraction
    return Fraction(*_exact_source_ratio(value))


class _ColumnWidths:
    """Bounded batches, vectorized byte lengths, and bounded exact-value memo."""
    def __init__(self, kind):
        import pyarrow as pa
        self.kind = kind.value_type if pa.types.is_dictionary(kind) else kind
        self.rows = self.nulls = self.total_bytes = self.max_bytes = self.max_elements = 0
        self.minimum = self.maximum = None
        self.numerator = 0
        self.denominator = self.denominator_divisor = 1
        self.nonfinite = 0
        self.children = {}
        self.seen = set()

    def observe(self, array):
        import math
        import pyarrow as pa
        import pyarrow.compute as pc
        if pa.types.is_dictionary(array.type):
            array = array.dictionary_decode()
        t = self.kind
        self.rows += len(array)
        self.nulls += array.null_count
        count = len(array) - array.null_count
        nested = pa.types.is_struct(t) or pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t) or pa.types.is_map(t)
        if not count and not nested:
            return
        if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_binary(t) or pa.types.is_large_binary(t):
            lengths = pc.binary_length(array)
            self.max_bytes = max(self.max_bytes, pc.max(lengths).as_py())
            self.total_bytes += pc.sum(pc.cast(lengths, pa.int64())).as_py()
        elif pa.types.is_integer(t):
            bounds = pc.min_max(array).as_py()
            lo, hi = bounds['min'], bounds['max']
            self.minimum = lo if self.minimum is None else min(self.minimum, lo)
            self.maximum = hi if self.maximum is None else max(self.maximum, hi)
            self.numerator = max(self.numerator, abs(lo), abs(hi))
        elif pa.types.is_floating(t) or pa.types.is_decimal(t):
            if pa.types.is_floating(t):
                finite = pc.is_finite(array)
                self.nonfinite += pc.sum(pc.cast(pc.invert(finite), pa.int64())).as_py() or 0
                array = pc.filter(array, finite)
            bounds = pc.min_max(array).as_py()
            if bounds['min'] is not None:
                lo, hi = bounds['min'], bounds['max']
                self.minimum = lo if self.minimum is None else min(self.minimum, lo)
                self.maximum = hi if self.maximum is None else max(self.maximum, hi)
            # Native input uses Fraction(str(v)), including binary64 columns.
            # Do not substitute the much wider binary as_integer_ratio domain.
            for value in pc.unique(array).to_pylist():
                if value is None or value in self.seen:
                    continue
                if len(self.seen) >= 65536:
                    self.seen.clear()
                self.seen.add(value)
                numerator, denominator = _exact_source_ratio(value)
                self.numerator = max(self.numerator, abs(numerator))
                self.denominator = max(self.denominator, denominator)
                if self.denominator_divisor % denominator:
                    self.denominator_divisor = math.lcm(self.denominator_divisor, denominator)
        elif pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
            size = t.list_size if pa.types.is_fixed_size_list(t) else (pc.max(pc.subtract(array.offsets.slice(1), array.offsets.slice(0, len(array)))).as_py() or 0)
            self.max_elements = max(self.max_elements, size)
            self.children.setdefault('element', _ColumnWidths(t.value_type)).observe(array.values)
        elif pa.types.is_struct(t):
            # Parent-null child slots may contain data. Counting those too is
            # conservative and their own population size is recorded separately.
            for field in t:
                self.children.setdefault(field.name, _ColumnWidths(field.type)).observe(array.field(field.name))
            self.max_elements = len(t)
        elif pa.types.is_map(t):
            self.max_elements = max(self.max_elements, pc.max(pc.subtract(array.offsets.slice(1), array.offsets.slice(0, len(array)))).as_py() or 0)
            self.children.setdefault('key', _ColumnWidths(t.key_type)).observe(array.keys)
            self.children.setdefault('item', _ColumnWidths(t.item_type)).observe(array.items)

    def finish(self):
        import pyarrow as pa
        t = self.kind
        nonnull = self.rows - self.nulls
        result = dict(type=str(t), rows=self.rows, null_rows=self.nulls,
                      null_ratio=self.nulls/self.rows if self.rows else 0,
                      source='certified_width')
        variable = pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_binary(t) or pa.types.is_large_binary(t)
        if variable:
            result.update(max_utf8_bytes=self.max_bytes if pa.types.is_string(t) or pa.types.is_large_string(t) else None,
                          max_payload_bytes=self.max_bytes, total_payload_bytes=self.total_bytes,
                          mean_payload_bytes_nonnull=self.total_bytes/nonnull if nonnull else 0,
                          mean_utf8_bytes=self.total_bytes/nonnull if nonnull else 0,
                          mean_payload_bytes_all_rows=self.total_bytes/self.rows if self.rows else 0,
                          decoded_row_bytes_upper=16+self.max_bytes+0.125)
        elif pa.types.is_integer(t) or pa.types.is_decimal(t) or pa.types.is_floating(t):
            result.update(min_value=str(self.minimum) if self.minimum is not None else None,
                          max_value=str(self.maximum) if self.maximum is not None else None,
                          physical_bits=t.bit_width, decoded_row_bytes_upper=t.bit_width/8+0.125,
                          exact=dict(encoding='Fraction(str(value))', bounded=self.nonfinite == 0,
                            nonfinite_rows=self.nonfinite, max_abs_numerator=str(self.numerator),
                            max_denominator=str(self.denominator), denominator_divisor=str(self.denominator_divisor),
                            numerator_bits=self.numerator.bit_length(), denominator_bits=self.denominator.bit_length(),
                            numerator_digits=len(str(self.numerator)), denominator_digits=len(str(self.denominator))))
            if pa.types.is_integer(t):
                lo, hi = self.minimum or 0, self.maximum or 0
                result['value_magnitude_bits'] = max(abs(lo), abs(hi)).bit_length()
                result['value_signed_bits'] = max((~lo).bit_length()+1 if lo < 0 else 1, hi.bit_length()+1 if hi >= 0 else 1)
            elif pa.types.is_decimal(t):
                # Exact rational bit widths already reflect reduced actual values.
                result['value_magnitude_bits'] = self.numerator.bit_length()
        elif self.children or pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t) or pa.types.is_struct(t) or pa.types.is_map(t):
            children = {name: child.finish() for name, child in self.children.items()}
            widths = [c.get('decoded_row_bytes_upper') for c in children.values()]
            # Each child owns a separately rounded validity bitmap. Charging
            # an extra byte per child/row also covers a one-row nested array.
            width = None if any(v is None for v in widths) else sum(v+1 for v in widths)
            if width is not None:
                width = width+0.125 if pa.types.is_struct(t) else 16+self.max_elements*width+0.125
            result.update(max_elements=self.max_elements, children=children, decoded_row_bytes_upper=width,
                          nested_scope='all physical child slots; conservative for null parents')
        else:
            try:
                width = t.byte_width if pa.types.is_fixed_size_binary(t) else t.bit_width/8
            except (AttributeError, ValueError):
                width = None
            if pa.types.is_null(t):
                width = 0
            result['decoded_row_bytes_upper'] = None if width is None else width+0.125
        if not nonnull and result.get('decoded_row_bytes_upper') is None:
            result['decoded_row_bytes_upper'] = 0.125
        return result


def width_contract_digest(contract):
    return sha256(json.dumps(contract, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def scan_width_contract(path, *, expected_sha256=None, batch_rows=65536):
    """Full all-column scan; native exact numeric semantics and bounded memory.

    SHA is streamed over file bytes. Scan identity is checked before/after the
    column pass. A certificate applies only to this immutable physical object.
    """
    import pyarrow.parquet as pq
    path = Path(path)
    before = path.stat()
    with path.open('rb') as file:
        digest = sha256()
        while chunk := file.read(1024*1024):
            digest.update(chunk)
        footer = footer_digest(file)
    identity = digest.hexdigest()
    if expected_sha256 is not None and identity != expected_sha256:
        raise ValueError('Width scan source SHA mismatch')
    columns, rows = {}, 0
    with pq.ParquetFile(path) as parquet:
        for field in parquet.schema_arrow:
            columns[field.name] = _ColumnWidths(field.type)
        for batch in parquet.iter_batches(batch_size=batch_rows, use_threads=False):
            rows += batch.num_rows
            for name, array in zip(batch.schema.names, batch.columns):
                columns[name].observe(array)
        if rows != parquet.metadata.num_rows:
            raise ValueError('Incomplete width scan')
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('Width scan source changed during verification')
    return dict(kind='column_widths_v1', verification='full_scan', object_sha256=identity,
                footer_sha256=footer, bytes=after.st_size, rows=rows, rows_scanned=rows,
                scanned_at=datetime.now(timezone.utc).isoformat(), batch_rows=batch_rows,
                exact_encoding='Fraction(str(value))', columns={k:v.finish() for k,v in columns.items()})


def validate_width_contract(contract, expected_object, *, digest=None):
    """Validate scan completeness and immutable identity; no dataset-name fallback."""
    import math
    obj = expected_object
    if (type(contract.get('rows')) is not int or contract['rows'] < 0
            or contract.get('kind') != 'column_widths_v1' or contract.get('verification') != 'full_scan'
            or contract.get('rows_scanned') != contract.get('rows')
            or contract.get('exact_encoding') != 'Fraction(str(value))'):
        raise ValueError('Incomplete or unsupported width contract')
    for label, key in (('object_sha256','sha256'),('bytes','bytes'),('footer_sha256','footer_sha256'),('rows','rows')):
        if key in obj and contract.get(label) != obj[key]:
            raise ValueError('Width contract source identity mismatch: '+key)
    if not obj.get('sha256') and not obj.get('footer_sha256'):
        raise ValueError('Width contract requires an immutable object identity')
    if digest is not None and width_contract_digest(contract) != digest:
        raise ValueError('Width contract digest mismatch')
    _utc(contract['scanned_at'])
    for column in contract['columns'].values():
        if column['rows'] != contract['rows'] or not 0 <= column['null_rows'] <= column['rows']:
            raise ValueError('Width column population differs from full scan')
        if column['null_ratio'] != (column['null_rows']/column['rows'] if column['rows'] else 0):
            raise ValueError('Width null ratio mismatch')
        width = column.get('decoded_row_bytes_upper')
        if width is not None and (not isinstance(width, (int, float)) or not math.isfinite(width) or width < 0):
            raise ValueError('Invalid decoded width')
        exact = column.get('exact')
        if exact:
            n, d, common = (int(exact[k]) for k in ('max_abs_numerator','max_denominator','denominator_divisor'))
            if n < 0 or d < 1 or common < d or common % d:
                raise ValueError('Invalid exact width domain')
            if (exact['numerator_bits'] != n.bit_length() or exact['denominator_bits'] != d.bit_length()
                    or exact['numerator_digits'] != len(str(n)) or exact['denominator_digits'] != len(str(d))):
                raise ValueError('Exact bit/digit width mismatch')
    return contract


def attach_width_contract(descriptor, contract):
    """Return a new descriptor, preserving ordering and prior reader evidence."""
    from copy import deepcopy
    validate_width_contract(contract, descriptor['object'])
    result = deepcopy(descriptor)
    result['width_contract'] = contract
    result['width_contract_sha256'] = width_contract_digest(contract)
    return result
