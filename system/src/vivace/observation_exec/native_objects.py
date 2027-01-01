"""Execute from unchanged native objects; no centrally prepared interval shards.

Storage manifests certify disjoint monthly ownership. Source bytes are checked
inside each reader. The serial baseline executes the same complete monthly
subplans in one process, retaining only their sufficient outputs between reads.
"""

from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import polars as pl

from vivace.core.config import resolve_dataset_spec
from vivace.core.interval import _finalize_pre_materialized_intervals
from .algebra import NotAdmitted
from .codec import numeric_column, decode_records
from .runtime_common import json_bytes
from .fast import try_leaf
from .kernels import execute_node
from .native import to_utc
from .planner import layout, Interface, refine_source_bundle
from .serde import encode, decode


# Exchange payloads use Zstandard compression.
EXCHANGE_ZSTD_LEVEL = 1


def _exchange_binding(binding):
    if (not isinstance(binding, dict)
            or set(binding) != {'query_id', 'source_snapshot', 'contract_sha256'}
            or any(not isinstance(v, str) or not v for v in binding.values())
            or len(binding['contract_sha256']) != 64
            or any(c not in '0123456789abcdef' for c in binding['contract_sha256'])):
        raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Exchange must bind its query, source and routing contract')


def _exchange_partitions(partitions):
    import re
    if (not isinstance(partitions, (tuple, list)) or not partitions
            or any(not isinstance(p, str) or re.fullmatch(r'[A-Za-z0-9_-]+', p) is None for p in partitions)
            or len(set(partitions)) != len(partitions)):
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Declare distinct exchange partition identities')


EMPTY_PART = 'empty.parquet'
PACK = 'parts.pack'
EMPTY_SEGMENT = '#empty'
# Bound concurrent encodes within a worker. Polars also parallelizes each encode.
EXCHANGE_ENCODE_PARALLELISM = 4
# Split the producer output into consecutive objects that fit a single PUT.
EXCHANGE_OBJECT_MAX_BYTES = 8 * 1024 * 1024
EXCHANGE_OBJECT_MIN_BYTES = 1024 * 1024


def _integer_intervals(table, description):
    """The projected key exchange has native signed ticks and identifiers."""
    if 'format' not in description:
        return False
    from .compact_join import FORMAT
    return (description.get('format') == FORMAT and table.height > 0 and table.width > 0
            and all(t == pl.Int64 for t in table.dtypes))


def _write_integer_intervals(table, header, compression_level):
    """One independently decodable Parquet segment, with the ordinary route header.

    Delta encoding uses adjacent differences for ordered columns. Byte-stream
    split groups the equally significant bytes of the other integer columns
    before compression. No sort, lossy narrowing or change to a row is needed.
    """
    import io
    import pyarrow.parquet as pq

    arrow = table.to_arrow()
    encodings = {name: ('DELTA_BINARY_PACKED' if table[name].is_sorted() else 'BYTE_STREAM_SPLIT')
                 for name in table.columns}
    body = io.BytesIO()
    # There are no Arrow-only types here. Keep just one copy of the route
    # header rather than storing it again in a serialized Arrow schema.
    with pq.ParquetWriter(body, arrow.schema, compression='zstd', compression_level=compression_level,
                          write_statistics=False, use_dictionary=False, column_encoding=encodings,
                          store_schema=False) as writer:
        writer.add_key_value_metadata({'vivace.key_exchange': json_bytes(header).decode(),
                                       'vivace.integer_intervals': '1'})
        writer.write_table(arrow)
    return body.getvalue()


def _part_bytes(table, header, compression_level):
    """Serialize one exchange part with its binding header. Return the Parquet bytes and encoding
    time."""
    import io
    began = perf_counter()
    if _integer_intervals(table, header.get('records', {})):
        return _write_integer_intervals(table, header, compression_level), perf_counter() - began
    body = io.BytesIO()
    table.write_parquet(body, compression='zstd', compression_level=compression_level, statistics=False,
                        metadata={'vivace.key_exchange': json_bytes(header).decode()})
    return body.getvalue(), perf_counter() - began


def _key_pack_minimum(parts):
    """Compact integer segments encode quickly. Collect at least half a
    target pack before considering a smaller final PUT. The last flush may
    contain less. Each segment retains its original narrow read range."""
    if any(t.height for t, _ in parts.values()) and all(
        not t.height or _integer_intervals(t, d) for t, d in parts.values()
    ):
        return max(EXCHANGE_OBJECT_MIN_BYTES, EXCHANGE_OBJECT_MAX_BYTES // 2)
    return EXCHANGE_OBJECT_MIN_BYTES


def write_key_exchange_parts(store, prefix, parts, *, producer, partitions, binding, max_workers=None,
                             metrics=None, compression_level=EXCHANGE_ZSTD_LEVEL):
    """Publish partitions as separate Parquet segments in a producer's output. Each reference
    identifies the object's byte range and carries the metadata needed by its reader."""
    _exchange_binding(binding)
    _exchange_partitions(partitions)
    if not isinstance(producer, str) or not producer or set(parts) != set(partitions):
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'A producer must publish every partition')
    for partition in partitions:
        table, description = parts[partition]
        if (not isinstance(table, pl.DataFrame) or not isinstance(description, dict)
                or type(description.get('rows')) is not int
                or description['rows'] != table.height
                or not isinstance(description.get('fields'), dict)):
            raise NotAdmitted('KEY_EXCHANGE_SCHEMA', 'Exchange row count and typed description must match')
    from .exchange_io import ordered_map
    filled = [p for p in partitions if parts[p][0].height]
    empty = [p for p in partitions if not parts[p][0].height]
    if empty and any(parts[p][1] != parts[empty[0]][1] or parts[p][0].schema != parts[empty[0]][0].schema
                     for p in empty):
        filled, empty = list(partitions), []
    def run(partition):
        if partition is None:
            table, description = parts[empty[0]]
            header = dict(kind='runtime_key_exchange_part_v1', producer=producer, partition=None,
                          partitions=list(empty), binding=binding, records=description)
        else:
            table, description = parts[partition]
            header = dict(kind='runtime_key_exchange_part_v1', producer=producer,
                          partition=partition, binding=binding, records=description)
        body, encode_seconds = _part_bytes(table, header, compression_level)
        return partition, body, table.height, encode_seconds
    from .codec import write_profile_mark, write_profile_since
    width = max_workers or EXCHANGE_ENCODE_PARALLELISM
    encoded = []
    order = filled + ([None] if empty else [])
    # Rows still to encode after each segment: with the bytes per row encoded
    # so far, the estimate that lets the last pack objects shrink.
    rows_after, remaining = [], sum(parts[p][0].height for p in filled)
    for partition in order:
        remaining -= parts[partition][0].height if partition is not None else 0
        rows_after.append(remaining)

    def stream():
        # Each segment enters the pack as soon as the ordered encodes reach it; a closed pack object
        # goes up while later partitions are still encoding.
        rows_done = bytes_done = 0
        for index, (partition, body, rows, seconds) in enumerate(ordered_map(run, order, width)):
            encoded.append((partition, rows, seconds))
            rows_done, bytes_done = rows_done + rows, bytes_done + len(body)
            after = rows_after[index] * bytes_done / rows_done if rows_done else 0
            yield (EMPTY_SEGMENT if partition is None else partition), body, after
    mark = write_profile_mark(store)
    objects, segments = store.put_pack_objects(f'{prefix}/{PACK}', stream(),
                                               max_object_bytes=EXCHANGE_OBJECT_MAX_BYTES,
                                               min_object_bytes=_key_pack_minimum(parts))
    profile = write_profile_since(store, mark)
    references = {partition: {**segments[partition], 'rows': rows}
                  for partition, rows, _ in encoded if partition is not None}
    for partition in empty:
        references[partition] = {**segments[EMPTY_SEGMENT], 'rows': 0}
    if metrics is not None:
        # Count each stored pack object once when pricing writes.
        metrics.update(key_exchange_encode_seconds_sum=sum(e for _, _, e in encoded),
                       key_exchange_put_seconds_sum=profile.get('put_wait_seconds', 0.0),
                       key_exchange_upload_parts=profile.get('parts', 1),
                       key_exchange_upload_part_seconds_sum=profile.get('part_seconds_sum', 0.0),
                       key_exchange_multipart=bool(profile.get('multipart_objects', 0)),
                       key_exchange_write_parallelism=width, key_exchange_objects_put=len(objects),
                       key_exchange_pack_segments=len(encoded),
                       key_exchange_pack_bytes=sum(o['bytes'] for o in objects),
                       key_exchange_empty_partitions=len(empty),
                       key_exchange_compression=f'zstd-{compression_level}')
    return dict(kind='runtime_key_exchange_manifest_v1', producer=producer,
                binding=dict(binding), partitions=list(partitions),
                parts={p: references[p] for p in partitions},
                rows=sum(p['rows'] for p in references.values()))


def read_key_exchange_parts(store, manifests, *, partition, producers, partitions, binding, max_workers=None):
    """Check the complete producer × partition manifest before reading one column."""
    _exchange_binding(binding)
    _exchange_partitions(partitions)
    if (partition not in partitions or not isinstance(producers, (tuple, list))
            or not producers or len(set(producers)) != len(producers)
            or any(not isinstance(p, str) or not p for p in producers)):
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Declare the complete producer set and target partition')
    manifests = list(manifests)
    if (any(not isinstance(m, dict) for m in manifests)
            or len(manifests) != len(producers)
            or {m.get('producer') for m in manifests} != set(producers)):
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Missing or duplicate producer manifest')
    by_producer = {m['producer']: m for m in manifests}
    object_keys = set()
    for manifest in manifests:
        entries = manifest.get('parts')
        if (manifest.get('kind') != 'runtime_key_exchange_manifest_v1'
                or manifest.get('binding') != binding
                or manifest.get('partitions') != list(partitions)
                or not isinstance(entries, dict) or set(entries) != set(partitions)):
            raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Producer manifest does not cover every partition')
        empty_keys = set()
        for entry in entries.values():
            if (not isinstance(entry, dict) or not isinstance(entry.get('key'), str)
                    or not isinstance(entry.get('sha256'), str) or len(entry['sha256']) != 64
                    or type(entry.get('bytes')) is not int or entry['bytes'] <= 0
                    or type(entry.get('rows')) is not int or entry['rows'] < 0):
                raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Every partition needs an immutable object reference')
            # A partition's payload is an object or a segment of the producer's pack; identity is the
            # object and its range.
            identity = (entry['key'], tuple(entry['segment']) if entry.get('segment') is not None else None)
            if entry['rows'] == 0:
                # Empty partitions of one producer share its zero-row payload.
                empty_keys.add(identity)
                continue
            if identity in object_keys:
                raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Distinct producer partitions require distinct objects')
            object_keys.add(identity)
        if empty_keys & object_keys:
            raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Distinct producer partitions require distinct objects')
        if type(manifest.get('rows')) is not int or manifest['rows'] != sum(e['rows'] for e in entries.values()):
            raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Producer row counts do not cover its partitions')
    return read_partition_entries(store, {p: by_producer[p]['parts'][partition] for p in producers},
                                  partition=partition, binding=binding, max_workers=max_workers)


def read_partition_entries(store, entries, *, partition, binding, max_workers=None):
    """Read one partition from every producer's verified entry (producer -> {key, bytes, sha256, rows}).

    Entries with rows read their object; entries without rows are skipped
    unless all are empty, in which case the first producer's object supplies
    the zero-row schema. Each object's header must name its producer, this
    partition (or list it among a shared empty object's partitions) and the
    binding, and its row count must equal the entry's.
    """
    import io
    from .exchange_io import ordered_map, RUNTIME_KEY_READER_PARALLELISM
    producers = list(entries)
    wanted = [p for p in producers if entries[p]['rows']] or producers[:1]
    def read(producer):
        reference = entries[producer]
        began = perf_counter()
        body = store.get(reference)
        fetched = perf_counter()
        metadata = pl.read_parquet_metadata(io.BytesIO(body))
        try:
            header = json.loads(metadata['vivace.key_exchange'])
        except (KeyError, ValueError, TypeError) as error:
            raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Exchange object lacks its binding') from error
        named = (header.get('partition') == partition if header.get('partition') is not None
                 else partition in (header.get('partitions') or ()))
        if (header.get('kind') != 'runtime_key_exchange_part_v1'
                or header.get('producer') != producer or not named
                or header.get('binding') != binding):
            raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Exchange object differs from its certified route')
        description = header.get('records', {})
        if metadata.get('vivace.integer_intervals') == '1':
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pl.from_arrow(pq.ParquetFile(pa.BufferReader(body)).read(use_threads=False), rechunk=False)
            if not _integer_intervals(table, description):
                raise NotAdmitted('KEY_EXCHANGE_SCHEMA', 'Invalid integer interval segment')
        else:
            table = pl.read_parquet(io.BytesIO(body))
        if (type(description.get('rows')) is not int or description['rows'] != reference['rows'] or table.height != reference['rows']
                or not isinstance(description.get('fields'), dict)):
            raise NotAdmitted('KEY_EXCHANGE_SCHEMA', 'Exchange payload row count or description changed')
        return (table, description), len(body), table.height, fetched - began, perf_counter() - fetched
    width = max_workers or RUNTIME_KEY_READER_PARALLELISM
    loaded = list(ordered_map(read, wanted, width))
    result = [pair for pair, _, _, _, _ in loaded]
    total_bytes = sum(size for _, size, _, _, _ in loaded)
    total_rows = sum(rows for _, _, rows, _, _ in loaded)
    return result, dict(key_exchange_objects_read=len(result), key_exchange_input_rows=total_rows,
                        key_exchange_read_bytes=total_bytes,
                        key_exchange_empty_entries_skipped=len(producers) - len(result),
                        key_exchange_get_seconds_sum=sum(g for _, _, _, g, _ in loaded),
                        key_exchange_decode_seconds_sum=sum(d for _, _, _, _, d in loaded),
                        key_exchange_read_parallelism=width)


def _microseconds(delta):
    return (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds


def monthly_manifest(path, *, months=None):
    """Use existing audited SCD2/ICP monthly files without reading source rows."""
    manifest = json.loads(Path(path).read_text())
    if (
        manifest["form"] not in ("scd2", "icp")
        or manifest["dataset_id"] != "spotlake_aws"
    ):
        raise NotAdmitted(
            "NATIVE_MANIFEST",
            "This adapter admits the audited AWS monthly interval corpora",
        )
    all_shards = sorted(manifest["shards"], key=lambda s: s["atom_id"])
    shards = all_shards
    if months:
        shards = [s for s in shards if s["atom_id"] in months]
    if not shards:
        raise NotAdmitted("NATIVE_MANIFEST", "No source months")
    starts = [to_utc(s["atom_id"] + "-01") for s in shards]
    ends = [
        s.replace(year=s.year + (s.month == 12), month=s.month % 12 + 1) for s in starts
    ]
    if starts[1:] != ends[:-1]:
        raise NotAdmitted("NATIVE_MANIFEST", "Monthly ownership must be consecutive")
    epoch = starts[0]
    cuts = tuple(F(int((t - epoch).total_seconds())) for t in [*starts, ends[-1]])
    spec = replace(
        layout(("all-native-keys",), cuts, "T"), universal_key_unit="all-native-keys"
    )
    sources = {}
    for tile, shard, start, end in zip(spec.tiles, shards, starts, ends):
        sources[tile.name] = {
            "dataset": "aws",
            "format": "native_" + manifest["form"],
            **_object_identity(shard),
            "rows_before_admission": shard["rows"],
            "start": start.isoformat(),
            "end": end.isoformat(),
            "epoch": epoch.isoformat(),
            "group_column": "Region",
            "value_column": "SpotPrice",
            "pk_columns": ["InstanceType", "Region", "AZ"],
        }
        if manifest["form"] == "scd2":
            sources[tile.name]["carry_sources"] = [
                _object_identity(s)
                for s in all_shards
                if s["atom_id"] < shard["atom_id"]
            ]
    snapshot = sha256(
        json_bytes({"sources": sources, "layout": encode(spec)})
    ).hexdigest()
    return replace(spec, snapshot=snapshot), sources


def origin_manifest(path, *, months=None):
    """Assign each original interval once, clipped to the whole query window."""
    time_spec, time_sources = monthly_manifest(path, months=months)
    first = next(iter(time_sources.values()))
    start = first["epoch"]
    end = list(time_sources.values())[-1]["end"]
    original = json.loads(Path(path).read_text())
    selected = [
        s
        for s in sorted(original["shards"], key=lambda x: x["atom_id"])
        if s["atom_id"] < end[:7]
        and (original["form"] == "scd2" or s["atom_id"] >= start[:7])
    ]
    units = tuple(f"origin-{i}" for i in range(len(selected)))
    spec = replace(
        layout(units, (time_spec.cuts[0], time_spec.cuts[-1]), "K", shards=len(units)),
        contribution_partition=True,
    )
    sources = {}
    for tile, unit, shard in zip(spec.tiles, units, selected):
        sources[tile.name] = {
            "dataset": first["dataset"],
            "format": first["format"],
            **_object_identity(shard),
            "rows_before_admission": shard["rows"],
            "start": start,
            "end": end,
            "epoch": start,
            "group_column": first["group_column"],
            "value_column": first["value_column"],
            "pk_columns": first["pk_columns"],
            "owner_unit": unit,
        }
    snapshot = sha256(
        json_bytes({"sources": sources, "layout": encode(spec)})
    ).hexdigest()
    return replace(spec, snapshot=snapshot), sources


def _object_identity(shard):
    from .native_manifest import object_identity
    return object_identity(shard)


def range_sources_digest(sources, layout_wire, footers):
    """Compute the digest of the sources and layout while serializing each repeated footer only once."""
    import re
    marker = {id(footer): f'\x00footer:{index}' for index, footer in enumerate(footers.values())}
    texts = [json_bytes(footer) for footer in footers.values()]
    placed = 0

    def marked(obj):
        nonlocal placed
        placed += 1
        return {**obj, 'key_range': {**obj['key_range'], 'footer': marker[id(obj['key_range']['footer'])]}}

    document = {}
    for name, source in sources.items():
        document[name] = marked(source)
        if 'carry_sources' in source:
            document[name]['carry_sources'] = [marked(obj) for obj in source['carry_sources']]
    pieces = re.split(rb'"\\u0000footer:(\d+)"', json_bytes({'sources': document, 'layout': layout_wire}))
    if len(pieces) != 2 * placed + 1:
        return sha256(json_bytes({'sources': sources, 'layout': layout_wire})).hexdigest()
    digest = sha256()
    for position, piece in enumerate(pieces):
        digest.update(texts[int(piece)] if position % 2 else piece)
    return digest.hexdigest()


def key_range_manifest(sources, footers, cuts, *, columns=None):
    """Bind caller-chosen key cuts to unchanged source files through their footers.

    `footers` maps each object identity to its footer index (key_ranges.
    footer_index or index_from_descriptor). This constructs one history owner
    per range over the whole query window. It does not enumerate cuts, price
    layouts, or derive memory statistics. All source-month files of a range
    are opened by that range's same owner.
    """
    from .key_ranges import KeyRangeOwnership, key_source_identity

    sources = list(sources.values()) if isinstance(sources, dict) else list(sources)
    if not sources:
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Key ranges need original source files')
    first = sources[0]
    common = ('dataset', 'format', 'pk_columns', 'group_column', 'value_column',
              'extra_columns', 'group_literal_value', 'schema_adapter')
    if (any(any(s.get(k) != first.get(k) for k in common) for s in sources)
            or any(to_utc(s['epoch']) != to_utc(first['epoch']) for s in sources)
            or any(s.get('time_unit', 'seconds') != first.get('time_unit', 'seconds') for s in sources)):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Key ranges need one native row and time interpretation')
    objects = {}
    for source in sources:
        if source.get('join_inputs') or source.get('forms'):
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Key ranges certify one original history relation')
        for obj in [*source.get('carry_sources', ()), source]:
            if any(obj.get(k) is not None for k in
                   ('key_range', 'row_group_range', 'pk_bucket_partition', 'physical_hash_bucket', 'co_partition')):
                raise NotAdmitted('SOURCE_OWNERSHIP', 'Key ranges require unsliced original objects')
            identity = key_source_identity(obj)
            bound = {k: obj[k] for k in ('local_path', 's3_uri', 'sha256', 'bytes', 'etag', 'footer_sha256')
                     if k in obj}
            if identity in objects and any(objects[identity].get(k) != bound.get(k)
                                           for k in ('sha256', 'bytes', 'etag', 'footer_sha256')):
                raise NotAdmitted('SOURCE_OWNERSHIP', 'One immutable version per original object')
            objects.setdefault(identity, bound)
    if set(footers) != set(objects):
        raise NotAdmitted('SOURCE_COVERAGE', 'Footer indexes must cover exactly the original source objects')
    original = [{**first, **obj} for obj in objects.values()]
    ownership = KeyRangeOwnership.from_footers(original, footers, cuts, columns=columns)
    start = min((s['start'] for s in sources), key=to_utc)
    end = max((s['end'] for s in sources), key=to_utc)
    epoch = to_utc(first['epoch'])
    divisor = 1 if first.get('time_unit') == 'microseconds' else 1000000
    time_cuts = tuple(F(_microseconds(to_utc(t) - epoch), divisor) for t in (start, end))
    spec = replace(layout(ownership.units, time_cuts, 'K', shards=len(ownership.units)),
                   key_range_ownership=ownership)
    result = {}
    for tile, unit in zip(spec.tiles, ownership.units):
        lo, hi = ownership.bounds(unit)
        owned = []
        for identity, obj in sorted(objects.items()):
            owned.append({**obj, 'key_range': dict(columns=list(ownership.columns),
                lo=list(lo) if lo is not None else None, hi=list(hi) if hi is not None else None,
                footer=footers[identity])})
        source = {k: first[k] for k in (*common, 'time_unit') if k in first}
        source.update(owned[-1], start=start, end=end, epoch=first['epoch'],
                      read_mode='certified_ranges', key_range_owner=unit)
        if len(owned) > 1:
            source['carry_sources'] = owned[:-1]
        result[tile.name] = source
    spec = replace(spec, snapshot=range_sources_digest(result, encode(spec), footers))
    # The snapshot was digested from these source objects on the line above (the layout had the
    # reference snapshot): the validation takes that digest and serialises them no second time.
    validate_sources(spec, result, snapshot_digest=spec.snapshot)
    return spec, result


def vectorized_decimal_embedding(frame, column, *, sample=256, distinct=None):
    """Exact fixed-Decimal or finite-float embedding without Python Fractions.

    A native Decimal already stores an Int128 numerator with a declared
    decimal scale. Preserve that physical integer directly, including NULLs
    and values beyond binary64's exact range. Check the physical dtype so an
    older reader without this representation retains the dictionary fallback.

    The exact value of a binary64 source number is Fraction(str(v)), the
    shortest round-trip decimal. For a digit count k, n = round(v * 10^k) is
    that decimal exactly when (a) n is exact in binary64 (|v| * 10^k < 2^52),
    so the rounding interval of v is narrower than 10^-k and holds at most one
    k-digit decimal, and (b) float(n) / 10^k == v, a correctly rounded division
    that tests whether n/10^k round-trips to v. Both are single vector passes;
    k comes from the shortest decimals of a bounded sample and grows until the
    checks pass. The scale is then reduced by the largest 2^a 5^b dividing every
    n (the Fraction dictionary's LCM), and a bounded sample is cross-checked
    against Fraction(str(v)) itself. Any failure returns None so the caller keeps
    the exact dictionary path; the result is never less exact than that path.
    """
    dtype = frame.schema[column]
    if dtype.is_decimal():
        physical = frame[column].to_physical()
        if physical.dtype != pl.Int128:
            return None
        bound = max(abs(int(physical.min() or 0)), abs(int(physical.max() or 0)))
        integer = pl.Int64 if bound < 2**63 else pl.Int128
        return 10 ** dtype.scale, pl.col(column).to_physical().cast(integer)
    if dtype not in (pl.Float32, pl.Float64):
        return None
    # Every check is per value, so it runs once over the distinct values
    # (which the caller may already hold).
    if distinct is None:
        distinct = frame[column].unique()
    values = pl.DataFrame([distinct.cast(pl.Float64).alias("v")]).drop_nulls()
    if values.height == 0:
        return None
    if not values.select(pl.col("v").is_finite().all()).item():
        return None
    # Digits hypothesis from the shortest decimals of a bounded sample.
    text = values.head(4096).select(pl.col("v").cast(pl.String).alias("t"))
    if text.select(pl.col("t").str.contains("[eEiInN]").any()).item():
        return None
    digits = int(text.select(pl.col("t").str.extract(r"\.(\d+)$", 1).fill_null("").str.len_chars().max()).item() or 0)
    scale = None
    while digits <= 18:
        candidate_scale = 10 ** digits
        scaled = pl.col("v") * float(candidate_scale)
        # The divisor is a materialized column: Polars rewrites division by a
        # constant into multiplication by its reciprocal, which is not the
        # correctly rounded quotient this round-trip test relies on.
        divisor = pl.select(pl.repeat(float(candidate_scale), values.height, dtype=pl.Float64)).to_series()
        ok = values.with_columns(divisor.alias("_sc")).select(
            ((scaled.abs() < float(2 ** 52)).all()).alias("exact"),
            ((scaled.round(0) / pl.col("_sc")) == pl.col("v")).all().alias("roundtrip"),
        ).row(0)
        if not ok[0]:
            return None
        if ok[1]:
            scale = candidate_scale
            break
        digits += 1
    if scale is None:
        return None
    embedded = values.with_columns((pl.col("v") * float(scale)).round(0).cast(pl.Int64).alias("n"))
    # Reduce to the same minimal scale as the Fraction dictionary: the LCM of
    # the reduced denominators is 10**digits divided by the largest 2^a 5^b
    # dividing every embedded integer.
    reduce = 1
    for base in (2, 5):
        power = 1
        for _ in range(digits):
            if not embedded.select((pl.col("n") % (power * base) == 0).all()).item():
                break
            power *= base
        reduce *= power
    if reduce > 1:
        scale //= reduce
        embedded = embedded.with_columns((pl.col("n") // reduce).alias("n"))
    candidate = (pl.col(column).cast(pl.Float64) * float(scale)).round(0).cast(
        pl.Int64, strict=False
    )
    # Bounded exact cross-check against the reference definition Fraction(str(v)).
    ordered = embedded.sort("v")
    picks = ordered.head(sample // 2).vstack(ordered.tail(sample // 2)) if ordered.height > sample else ordered
    for v, n_value in zip(picks["v"].to_list(), picks["n"].to_list()):
        if F(str(v)) * scale != n_value:
            return None
    return scale, candidate


def _verified_float_scale(data):
    """Propose the minimal decimal denominator from a sample and prove it on every row.

    If d fractional digits occur in the sample, the sampled denominator s
    divides 10**d. Thus n/s lies on that decimal grid. Below the bound used
    here a binary64 rounding interval is narrower than the grid spacing.
    A successful round trip proves n/s is the shortest decimal value: any
    shorter one lies on that same grid, and the grid point is unique.
    The sampled rows already require s. Any counterexample, including a
    single unsampled finer value, defers to the existing dictionary path.
    """
    if len(data) < 16384 or data.dtype not in (pl.Float32, pl.Float64):
        return None
    from decimal import Decimal
    from math import isfinite, lcm

    sample = data.gather_every(len(data) // 32).drop_nulls().to_list()
    if not sample or not all(isfinite(value) for value in sample):
        return None
    decimals = [Decimal(str(value)) for value in sample]
    digits = max(0, max(-v.as_tuple().exponent for v in decimals))
    if digits > 18:
        return None
    scale = lcm(*(v.as_integer_ratio()[1] for v in decimals))
    if scale > 2**52:
        return None
    limit = 2**50 * scale / 10**digits
    # Bound transient storage independently of the input size. A materialized
    # divisor preserves correctly rounded division (see the dictionary path).
    block = 131072
    for start in range(0, len(data), block):
        values = data.slice(start, block).cast(pl.Float64)
        scaled = values * float(scale)
        if not scaled.is_finite().all() or (scaled.abs().max() or 0) >= limit:
            return None
        divisor = pl.Series([float(scale)], dtype=pl.Float64).new_from_index(0, len(scaled))
        if not (scaled.round(0) / divisor).eq_missing(values).all():
            return None
    return scale


def source_table(frame, source, required_fields=None):
    """Bind native values exactly; dictionary conversion preserves decimal input semantics."""
    pk = source["pk_columns"]
    # Producer-certified physical order survives clipping/filter/projection.
    # JSON escaping is not generally order preserving, hence the explicit
    # single-string key-domain certificate from the materializer.
    ordered = (not source.get("schema_adapter") and pk == ["key"] and source.get("sorted_by") == ["key", "From"]
               and source.get("identity_sort") == "single_string_json_ascii")
    required_fields = (
        set(required_fields)
        if required_fields is not None
        else {"key", "group", "value"}
    )
    epoch_us = _microseconds(
        to_utc(source["epoch"]) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    )
    time_unit = source.get('time_unit', 'seconds')
    if time_unit not in ('seconds', 'microseconds'):
        raise NotAdmitted('TIME_UNIT', 'Native time unit is seconds or microseconds')
    time_scale = '1' if time_unit == 'microseconds' else '1000000'
    fields = {
        "$from": {"kind": "scaled", "column": "_from", "scale": time_scale},
        "$to": {"kind": "scaled", "column": "_to", "scale": time_scale},
    }
    columns = [
        (pl.col("From").dt.epoch("us") - epoch_us).alias("_from"),
        (pl.col("To").dt.epoch("us") - epoch_us).alias("_to"),
    ]
    if "key" in required_fields:
        # Retain the IR's hidden identity, materializing its string only if a
        # kernel groups/observes it. Group aggregates consume the original PK
        # struct without a global dictionary or row-wise key-string join.
        columns.append(pl.struct([pl.col(c).cast(pl.String) for c in pk]).alias("_key"))
        fields["key"] = {"kind": "json_struct", "column": "_key"}
    if "group" in required_fields:
        columns.append(pl.col(source["group_column"]).cast(pl.String).alias("_group"))
        fields["group"] = {"kind": "string", "column": "_group"}
    if "value" in required_fields:
        value = source["value_column"]
        data = frame[value]
        # Integers and fixed decimals already have an exact physical
        # scale. Only floating-point inputs need a dictionary to check
        # that every distinct value has an exact decimal embedding.
        distinct = None
        integral = data.dtype.is_integer()
        verified = None
        if integral:
            bound = max(abs(data.min() or 0), abs(data.max() or 0))
        elif data.dtype in (pl.Float32, pl.Float64):
            verified = _verified_float_scale(data)
            if verified is None:
                distinct = data.unique()
                bound = max(abs(distinct.min() or 0), abs(distinct.max() or 0))
                non_null = distinct.drop_nulls()
                integral = (bound < 2**53 and distinct.is_finite().all()
                            and non_null.eq(non_null.floor()).all())
        if verified is not None:
            expression = (pl.col(value).cast(pl.Float64) * float(verified)).round(0).cast(pl.Int64)
            columns.append(expression.alias("_value"))
            fields["value"] = {"kind": "scaled", "column": "_value", "scale": str(verified)}
        elif integral:
            # Finite binary64 integers below 2**53 have the same exact
            # Fraction(str(v)) value. Native integer columns are already exact.
            dtype = pl.Int64 if bound < 2**63 else pl.Int128
            columns.append(pl.col(value).cast(dtype).alias("_value"))
            fields["value"] = {"kind": "scaled", "column": "_value", "scale": "1"}
        elif (embedding := vectorized_decimal_embedding(frame, value, distinct=distinct)) is not None:
            scale, expression = embedding
            columns.append(expression.alias("_value"))
            fields["value"] = {"kind": "scaled", "column": "_value", "scale": str(scale)}
        else:
            values = (data.unique() if distinct is None else distinct).to_list()
            series, desc = numeric_column(
                [None if v is None else F(str(v)) for v in values], "_value"
            )
            if series:
                mapping = pl.DataFrame(
                    [pl.Series(value, values, dtype=frame.schema[value]), *series]
                )
                cast_expression = None
                if (
                    desc["kind"] == "scaled"
                    and series[0].dtype == pl.Int64
                    and int(desc["scale"]) <= 2**52
                    and (series[0].abs().max() or 0) < 2**52
                ):
                    candidate = (
                        (pl.col(value).cast(pl.Float64) * float(desc["scale"]))
                        .round(0)
                        .cast(pl.Int64)
                    )
                    # Verify the exact decimal embedding for every distinct source
                    # value using the identical vector expression. Otherwise retain
                    # the exact dictionary join (including large scales/integers).
                    if mapping.select(
                        candidate.eq_missing(pl.col(series[0].name)).all()
                    ).item():
                        cast_expression = candidate.alias(series[0].name)
                if cast_expression is not None:
                    frame = frame.with_columns(cast_expression)
                else:
                    ordered = False
                    frame = frame.join(
                        mapping, on=value, how="left", validate="m:1", nulls_equal=True
                    )
                columns.extend(pl.col(s.name) for s in series)
            fields["value"] = desc
    for index, name in enumerate(sorted(required_fields - {"key", "group", "value"})):
        source_name = source.get("extra_columns", {}).get(name, name)
        if source_name not in frame.columns:
            raise NotAdmitted(
                "SOURCE_SCHEMA", "Required native field is absent: " + source_name
            )
        dtype = frame.schema[source_name]
        physical = f"_extra_{index}"
        if dtype == pl.Boolean or dtype == pl.String:
            columns.append(pl.col(source_name).alias(physical))
            fields[name] = {
                "kind": "bool" if dtype == pl.Boolean else "string",
                "column": physical,
            }
        elif dtype.is_numeric() or dtype == pl.Null:
            if (
                dtype in (pl.Float32, pl.Float64)
                and not frame[source_name].is_finite().all()
            ):
                raise NotAdmitted("NUMERIC_DOMAIN", "Finite native attributes required")
            if dtype.is_integer() and frame[source_name].null_count() < frame.height:
                # An integer column is its own exact scale-1 embedding: the same values and dtype the
                # Fraction dictionary below builds (one Fraction per distinct value and a join), without
                # either. The dictionary path never certified the row order; neither does this.
                data = frame[source_name]
                bound = max(abs(int(data.min())), abs(int(data.max())))
                columns.append(pl.col(source_name).cast(pl.Int64 if bound < 2**63 else pl.Int128).alias(physical))
                fields[name] = {"kind": "scaled", "column": physical, "scale": "1"}
                ordered = False
                continue
            embedding = vectorized_decimal_embedding(frame, source_name)
            if embedding is not None:
                scale, expression = embedding
                columns.append(expression.alias(physical))
                fields[name] = {"kind": "scaled", "column": physical, "scale": str(scale)}
                continue
            values = frame[source_name].unique().to_list()
            series, desc = numeric_column(
                [None if v is None else F(str(v)) for v in values], physical
            )
            if series:
                mapping = pl.DataFrame(
                    [pl.Series(source_name, values, dtype=dtype), *series]
                )
                ordered = False
                frame = frame.join(
                    mapping,
                    on=source_name,
                    how="left",
                    validate="m:1",
                    nulls_equal=True,
                )
                columns.extend(pl.col(s.name) for s in series)
            fields[name] = desc
        else:
            raise NotAdmitted(
                "SOURCE_SCHEMA", "Unsupported native attribute type: " + str(dtype)
            )
    table = frame.select(columns)
    return table, {
        "records": {
            "fields": fields,
            "rows": table.height,
            "temporal": True,
            "state_width": 0,
            "has_state": False,
            **({"sorted_by": ["key", "$from"]} if ordered and "key" in required_fields else {}),
        }
    }


def validate_sources(spec, sources, *, snapshot_digest=None):
    """Validate the exact source metadata bound to a native ownership snapshot.

    `snapshot_digest` lets a caller that has just digested these same source
    objects (time refinement) pass that digest instead of a second
    serialization; every other caller recomputes it.
    """
    if spec.key_range_ownership is None and any(
            s.get('key_range_owner') is not None
            or any(obj.get('key_range') is not None for obj in [*s.get('carry_sources', ()), s])
            for s in sources.values()):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Reader ranges require footer-bound key-range ownership')
    if set(sources) != {t.name for t in spec.tiles} or (
        spec.universal_key_unit is None
        and not spec.contribution_partition
        and spec.native_bucket_partition is None
        and spec.native_hash_partition is None
        and spec.co_partition is None
        and spec.key_range_ownership is None
        and spec.key_buckets is None
    ):
        raise NotAdmitted(
            "SOURCE_OWNERSHIP", "Native sources need complete time ownership"
        )
    if spec.key_buckets is not None:
        from .bucket_exchange import validate_bucket_sources
        validate_bucket_sources(spec, sources)
    if spec.key_range_ownership is not None:
        spec.validate()
        from .key_ranges import FooterMemo
        memo = FooterMemo()  # one footer per object, shared by its key range's time tiles
        for tile in spec.tiles:
            spec.key_range_ownership.validate_source(sources[tile.name], {k for k, _ in tile.cells}, memo=memo)
    elif spec.contribution_partition:
        from .row_pieces import validate_piece_coverage
        validate_piece_coverage(sources)
        if any(
            sources[t.name].get("owner_unit") != {k for k, v in t.cells}.pop()
            or sources[t.name].get("carry_sources")
            for t in spec.tiles
        ):
            raise NotAdmitted(
                "SOURCE_OWNERSHIP", "Original contributions must have exactly one owner"
            )
    elif any('row_group_range' in s for s in sources.values()):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Row pieces require contribution ownership')
    digest = snapshot_digest if snapshot_digest is not None else sha256(
        json_bytes(
            {
                "sources": sources,
                "layout": encode(replace(spec, snapshot="reference-v1")),
            }
        )
    ).hexdigest()
    if digest != spec.snapshot or any(
        s.get("format") not in ("native_scd2", "native_icp") for s in sources.values()
    ):
        raise NotAdmitted(
            "NATIVE_SNAPSHOT", "Native source descriptors differ from the snapshot"
        )
    for s in sources.values():
        joined = s.get("join_inputs", {})
        if set(spec.inputs) - set(joined) or any(
            j.get("format") not in ("native_scd2", "native_icp", "native_events")
            for j in joined.values()
        ):
            raise NotAdmitted(
                "SOURCE_OWNERSHIP", "Every tile must carry each declared co-located input"
            )
    if spec.co_partition is not None:
        from .co_partition import validate_source_certificate
        for tile in spec.tiles:
            source = sources[tile.name]
            units = {k for k, _ in tile.cells}
            validate_source_certificate(spec.co_partition, source, units)
            for name in spec.inputs:
                validate_source_certificate(spec.co_partition, source['join_inputs'][name], units, name)


def read_source(
    source, *, s3_client=None, required_fields=None, compilation=None, node=None, _allow_validity_read=False
):
    began = perf_counter()
    dataset = resolve_dataset_spec(source["dataset"])
    if tuple(source["pk_columns"]) != dataset.pk_columns:
        raise NotAdmitted("NATIVE_SCHEMA", "Primary key differs from native dataset")
    with TemporaryDirectory(prefix="vivace-native-") as tmp:
        read_bytes = 0
        dependency_metrics = {}
        range_metrics = []
        paths = []
        objects = listed = [*source.get("carry_sources", []), source]
        if source.get("read_mode") == "certified_ranges":
            from .planned_reads import holding
            objects = holding(listed)       # the plan names the objects that hold a row group of this task
        required = set(required_fields or ("key", "group", "value"))
        extra = [
            source.get("extra_columns", {}).get(n, n)
            for n in required - {"key", "group", "value"}
        ]
        range_mode = source.get("read_mode") == "certified_ranges"
        key_scope = None
        presence = False
        if compilation is not None:
            from .native_range import selected_keys
            key_scope = selected_keys(compilation.query)
        if range_mode:
            from .native_dependencies import ensure_arrow

            dependency_metrics = ensure_arrow(s3_client)
            from .native_range import read_parquet_object, selected_keys

            from .planned_reads import relation_columns
            columns = relation_columns(dataset, source, extra)
            keys = selected_keys(compilation.query) if compilation is not None else None
            other_columns = {*dataset.pk_columns, "From", "To", source["group_column"],
                             *extra, *dataset.sentinel_columns, "Ceased"}
            if source.get("pk_bucket_partition"):
                other_columns.add(source["pk_bucket_partition"]["pk_column"])
            if (_allow_validity_read and compilation is not None and node is not None
                    and source["value_column"] not in other_columns):
                from .native_predicate import counts_presence_only
                presence = counts_presence_only(compilation.query, node)
            frames = []
            from .native_range import open_parquet_object, decode_parquet_object
            from concurrent.futures import ThreadPoolExecutor
            from .planned_reads import copyable
            from .stream_windows import whole_copy_bytes
            copied = (s3_client is not None and source.get("reader_mode", "auto") != "ranges"
                      and copyable(objects, source, int(source.get("whole_max_bytes", whole_copy_bytes())), together=True))

            # Carry-in and in-range objects are opened together so their
            # transfers overlap; decoding stays in object order.
            parallel_open = len(objects) > 1 and bool(source.get("parallel_open", True))
            workers = max(2, min(16, 32 // len(objects))) if parallel_open else 16

            from .key_ranges import range_descriptor
            from .native_range import PREFETCH_MAX_BYTES
            from .original_scd2 import adapter_relation

            def opened(obj):
                # Without a key cohort, a key-range descriptor or an adapter the
                # decoder reads every kept row group into one table
                # (decode_parquet_object), so all of its ranges are prefetched:
                # the 128 MiB bound left an object above it to block-by-block
                # reads (an h4 yearly orders tile of 150 MB: 701 requests one
                # after another for 325 MB, 15.7-18.7 s of a 27-31 s task).
                whole_table = (keys is None and range_descriptor(obj, source) is None
                               and adapter_relation(source) is None)
                return open_parquet_object(
                    obj, source, client=s3_client, columns=columns, keys=keys,
                    pipelined_prefetch=bool(source.get("pipelined_prefetch", True)),
                    prefetch_workers=workers,
                    # An adapted source reads only the physical columns of `columns`.
                    project=bool(source.get("adapter_projection", True)),
                    count_presence=presence,
                    prefetch_max_bytes=source.get("prefetch_max_bytes", None if whole_table else PREFETCH_MAX_BYTES),
                )

            handles = []
            try:
                if copied:
                    # the native scanner on sparse copies of the planned spans, as the window reader has it.
                    from .planned_reads import copied_frames
                    frames, range_metrics = copied_frames(
                        objects, source, s3_client, tmp, columns=columns, keys=keys, presence=presence,
                        project=bool(source.get("adapter_projection", True)))
                elif parallel_open:
                    with ThreadPoolExecutor(max_workers=min(8, len(objects))) as pool:
                        futures = [pool.submit(opened, obj) for obj in objects]
                        for future in futures:
                            try:
                                handles.append(future.result())
                            except BaseException:
                                for other in futures:
                                    if other is not future and other.done() and other.exception() is None:
                                        other.result().file.close()
                                raise
                else:
                    handles = [opened(obj) for obj in objects]
                for handle in handles:
                    part, measured = decode_parquet_object(handle, keys=keys)
                    if getattr(handle, "known_value", None) is not None:
                        # This leaf consumes only validity, before any rows
                        # leave it. Every admitted row of this object is known.
                        part = part.with_columns(pl.lit(1, dtype=pl.Int64).alias(source["value_column"]))
                        measured["count_read_from_validity"] = True
                    measured["native_parallel_open"] = parallel_open
                    frames.append(part)
                    range_metrics.append(measured)
            finally:
                for handle in handles:
                    handle.file.close()
            raw = pl.concat(frames, how="diagonal_relaxed").lazy()
            read_bytes = sum(m["native_source_bytes"] for m in range_metrics)
        for index, obj in enumerate(() if range_mode else objects):
            # Bind each read to the source URI, byte size, ETag and Parquet footer digest.
            legacy_label = not obj.get("etag") and not obj.get("footer_sha256")
            if legacy_label and (s3_client is not None or not obj.get("sha256")):
                raise NotAdmitted(
                    "NATIVE_SNAPSHOT", "Whole-object reads need the object's ETag or footer digest"
                )
            path = Path(obj["local_path"])
            size = 0
            if s3_client is not None:
                bucket, key = obj["s3_uri"].removeprefix("s3://").split("/", 1)
                request = dict(Bucket=bucket, Key=key)
                if obj.get("etag"):
                    request["IfMatch"] = obj["etag"]
                response = s3_client.get_object(**request)
                if obj.get("etag") and response.get("ETag", obj["etag"]) != obj["etag"]:
                    raise NotAdmitted("NATIVE_SNAPSHOT", "Source object differs from its ETag")
                path = Path(tmp) / f"source-{index}.parquet"
                body = response["Body"]
                try:
                    with path.open("wb") as output:
                        for chunk in body.iter_chunks(chunk_size=1024 * 1024):
                            size += len(chunk)
                            output.write(chunk)
                finally:
                    body.close()
            else:
                size = path.stat().st_size
                if legacy_label:
                    with path.open("rb") as stream:
                        if file_digest(stream, "sha256").hexdigest() != obj["sha256"]:
                            raise NotAdmitted(
                                "NATIVE_DIGEST", "Source object differs from its SHA-256 label"
                            )
            if size != obj["bytes"]:
                raise NotAdmitted(
                    "NATIVE_DIGEST", "Source object size differs from the storage manifest"
                )
            if obj.get("footer_sha256"):
                from .key_ranges import footer_digest
                with path.open("rb") as stream:
                    if footer_digest(stream) != obj["footer_sha256"]:
                        raise NotAdmitted(
                            "NATIVE_DIGEST", "Source footer differs from the storage manifest"
                        )
            read_bytes += size
            paths.append(path)
        download_seconds = perf_counter() - began
        from .runtime_common import mark_rss
        mark_rss('read')
        required = set(required_fields or ("key", "group", "value"))
        extra = [
            source.get("extra_columns", {}).get(n, n)
            for n in required - {"key", "group", "value"}
        ]
        if not range_mode:
            if source.get('schema_adapter') or any(obj.get('key_range') is not None for obj in objects):
                from .original_scd2 import adapt_original
                from .key_ranges import range_descriptor, filter_key_range
                parts = []
                for path, obj in zip(paths, objects):
                    descriptor = range_descriptor(obj, source)
                    if descriptor is not None:
                        # Check the same object-bound proof in whole-object mode.
                        import pyarrow.parquet as pq
                        from .key_ranges import range_group_selector
                        with path.open('rb') as stream:
                            parquet = pq.ParquetFile(stream)
                            range_group_selector(obj, source, parquet, stream,
                                                 remote=s3_client is not None)
                    part = pl.scan_parquet(path, parallel="prefiltered" if key_scope is not None else "auto")
                    parts.append(adapt_original(filter_key_range(part, descriptor), source))
                raw = pl.concat(parts, how="diagonal_relaxed")
            else:
                raw = pl.scan_parquet(paths, parallel="prefiltered" if key_scope is not None else "auto")
            if key_scope is not None:
                schema = raw.collect_schema()
                from .native_range import cohort_predicate

                raw = raw.filter(cohort_predicate(list(source['pk_columns']), list(key_scope)))
        if source.get("group_literal_value") is not None:
            raw = raw.with_columns(
                pl.lit(source["group_literal_value"]).alias(source["group_column"])
            )
        bucket = source.get("pk_bucket_partition")
        if bucket:
            expected_bucket = (
                pl.col(bucket["pk_column"]).cast(pl.Int64) % bucket["bucket_count"]
            )
            raw = raw.filter(
                (expected_bucket * bucket["parts"] // bucket["bucket_count"])
                == bucket["part"]
            )
        # Projection is legal after retaining every field used by native
        # admission. It removes unused payload decoding before collect; it
        # never turns per-attribute sentinel filtering into value-only admission.
        schema_names = set(raw.collect_schema().names())
        keep = list(
            dict.fromkeys(
                [
                    *dataset.pk_columns,
                    "From",
                    "To",
                    source["group_column"],
                    source["value_column"],
                    *extra,
                    *(c for c in dataset.sentinel_columns if c in schema_names),
                    *(["Ceased"] if "Ceased" in schema_names else []),
                ]
            )
        )
        raw = raw.select(keep)
        frame = _finalize_pre_materialized_intervals(
            dataset,
            list(dataset.pk_columns),
            raw,
            to_utc(source["start"]),
            to_utc(source["end"]),
            include_ceased=False,
            filter_sentinels=True,
            required_columns=list(
                dict.fromkeys([source["group_column"], source["value_column"], *extra])
            ),
        )
    if frame[source["group_column"]].null_count():
        raise NotAdmitted("GROUP_DOMAIN", "Known native group required")
    value_type = frame.schema[source["value_column"]]
    if value_type != pl.Null and not value_type.is_numeric():
        raise NotAdmitted("NUMERIC_DOMAIN", "Bind a numeric native value column")
    # Fixed-point Decimal cannot contain NaN/Infinity; Polars is_finite does
    # not accept Decimal. Keep the non-finite check on floating input types.
    if value_type in (pl.Float32, pl.Float64) and not frame[source["value_column"]].is_finite().all():
        raise NotAdmitted("NUMERIC_DOMAIN", "Finite native values required")
    # Declared value widths (width_contracts). Range readers check every decoded batch; a whole-object
    # read checks the frame it materialized.
    if range_mode and not copied:
        from .width_contracts import merge_metrics
        width_record = merge_metrics([m.get("source_width_contract") for m in range_metrics])
    else:
        from .width_contracts import WidthGuard
        width_guard = WidthGuard(source.get("dataset"))
        width_guard.observe(frame)
        width_record = width_guard.metrics()
    read_seconds = perf_counter() - began
    from .runtime_common import mark_rss
    mark_rss('decode')
    original_rows = frame.height
    admitted_bytes = frame.estimated_size()
    prefix = offset = 0
    gate_filter = None
    if compilation is not None and node is not None:
        from .native_predicate import completed_gate_filter, select_prefix

        for name in compilation.analysis.live[0] - {"key", "group", "value"}:
            column = source.get("extra_columns", {}).get(name, name)
            if (
                frame.schema[column] in (pl.Float32, pl.Float64)
                and not frame[column].is_finite().all()
            ):
                raise NotAdmitted("NUMERIC_DOMAIN", "Finite native attributes required")
        frame, prefix, offset = select_prefix(compilation, node, frame, source)
        selected = completed_gate_filter(compilation, node, frame, source, prefix, offset)
        if selected is not None:
            gate_filter = prefix
            frame = selected
            prefix += 2
            offset += 2
        required_fields = compilation.analysis.live[prefix]
    pointwise_seconds = perf_counter() - began - read_seconds
    binding_source = source if len(listed) == 1 else {**source, "sorted_by": []}
    table, header = source_table(frame, binding_source, required_fields)
    header.update(native_prefix=prefix, native_action_offset=offset)
    form_trace = {"native_layout_form": "interval"}
    if source.get("prepared_events") and compilation is not None and node is not None:
        from .layout_events import compatibility
        _, form_trace["native_layout_fallback"] = compatibility(compilation, node, source)
    return (
        table,
        header,
        {
            **dependency_metrics,
            **form_trace,
            **({"source_width_contract": width_record} if width_record else {}),
            **({'native_selected_form': source['selected_form'],
                'native_form_selection_score': source['form_selection_score']}
               if source.get('selected_form') else {}),
            "native_rows": original_rows,
            "native_source_rows_catalog": sum(o['rows_before_admission'] for o in listed)
            if all('rows_before_admission' in o for o in listed) else None,
            "native_rows_after_prefix": frame.height,
            **({"count_validity_objects": sum(m.get("count_read_from_validity", False) for m in range_metrics)}
               if presence else {}),
            "native_pointwise_prefix": prefix if gate_filter is None else gate_filter,
            **({"native_gate_filter_at": gate_filter} if gate_filter is not None else {}),
            "native_pointwise_seconds": pointwise_seconds,
            "native_frame_bytes": admitted_bytes,
            "native_projected_frame_bytes": frame.estimated_size(),
            "native_sorted_input": bool(header["records"].get("sorted_by")),
            "native_source_bytes": read_bytes,
            "native_source_gets": sum(m["native_source_gets"] for m in range_metrics)
            if range_mode
            else len(objects)
            if s3_client is not None
            else 0,
            "native_read_mode": "certified_ranges"
            if range_mode
            else "verified_whole_objects_prefiltered" if key_scope is not None else "verified_whole_objects",
            "native_key_pushdown": key_scope is not None and not range_mode,
            "native_key_predicate_count": len(key_scope) if key_scope is not None else None,
            "source_row_groups": sum(m["source_row_groups"] for m in range_metrics),
            "source_row_groups_read": sum(
                m["source_row_groups_read"] for m in range_metrics
            ),
            "source_row_groups_pruned": sum(m.get("source_row_groups_pruned", 0) for m in range_metrics),
            "time_reader_bootstrap": {
                **dependency_metrics,
                "footer_seconds": sum(m.get("source_footer_seconds", 0.) for m in range_metrics),
                "footer_requests": sum(m.get("source_footer_requests", 0) for m in range_metrics),
                "row_group_binding_seconds": sum(m.get("source_row_group_binding_seconds", 0.) for m in range_metrics),
                "row_group_bindings": sorted({m.get("source_row_group_binding", "full") for m in range_metrics}),
                "timing_scope": "detail within native_read_seconds; not an additional disjoint timer",
            },
            "source_object_count": len(listed),
            **({"source_objects_opened": len(objects)} if len(objects) != len(listed) else {}),
            # Request timing of the first objects' range transfers (HedgedTransfer.profile).
            "native_transfer_profile": [m["native_transfer_profile"] for m in range_metrics
                                        if m.get("native_transfer_profile")][:4],
            # The footer key-bound rule(s) of the planned key ranges (the selector enforces them).
            "source_key_bound_rules": _key_bound_rules(listed),
            "source_transfer_and_digest_seconds": download_seconds,
            "native_read_seconds": read_seconds,
            "native_binding_seconds": perf_counter()
            - began
            - read_seconds
            - pointwise_seconds,
        },
    )


def validate_source_task(compilation, node, source):
    if getattr(getattr(compilation, 'layout', None), 'key_buckets', None) is not None:
        # A bucket cell is the restriction of a time producer's partial state; no reader may stand in
        # for that producer.
        raise NotAdmitted('KEY_BUCKETS', 'Key-bucket cells are published by their time producers')
    ownership = getattr(getattr(compilation, 'layout', None), 'key_range_ownership', None)
    if ownership is not None:
        if node is None:
            raise NotAdmitted('SOURCE_OWNERSHIP', 'A key-range source needs its certified task')
        ownership.validate_source(source, {k for k, _ in node.cells})
    elif source.get('key_range') is not None or any(s.get('key_range') is not None for s in source.get('carry_sources', [])):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Reader ranges require footer-bound key-range ownership')
    times = {t for _, t in node.cells}
    if node.children or len(node.sources) != 1 or not times or ownership is None and len(times) != 1:
        raise NotAdmitted(
            "NATIVE_PLAN", "Native monthly reader needs one certified time tile"
        )
    if ownership is not None:
        if (any(type(t) is not int for t in times)
                or min(times) < 0 or max(times) >= len(compilation.layout.cuts) - 1
                or times != set(range(min(times), max(times) + 1))):
            raise NotAdmitted('SOURCE_COVERAGE', 'Key-range task needs contiguous certified time atoms')
    if compilation.layout.co_partition is not None:
        from .co_partition import validate_source_certificate
        validate_source_certificate(compilation.layout.co_partition, source, {k for k, _ in node.cells})
    if compilation.layout.contribution_partition and {source.get("owner_unit")} != {
        k for k, t in node.cells
    }:
        raise NotAdmitted("SOURCE_OWNERSHIP", "Source row owner differs from the task")
    hashed = source.get("physical_hash_bucket")
    expected_hash = compilation.layout.native_hash_partition
    if expected_hash is not None:
        if (
            not hashed
            or tuple(hashed["columns"]) != expected_hash[0]
            or tuple(map(tuple, hashed["constants"])) != expected_hash[1]
            or hashed["modulus"] != expected_hash[2]
            or {k for k, t in node.cells} != {f"b{hashed['bucket']}"}
        ):
            raise NotAdmitted(
                "SOURCE_OWNERSHIP", "Physical hash source differs from the key owner"
            )
    elif hashed:
        raise NotAdmitted("SOURCE_OWNERSHIP", "Unexpected physical hash source")
    bucket = source.get("pk_bucket_partition")
    expected = compilation.layout.native_bucket_partition
    if expected is not None:
        if (
            not bucket
            or (bucket["pk_column"], bucket["bucket_count"], bucket["parts"])
            != expected
            or {k for k, t in node.cells} != {f"b{bucket['part']}"}
        ):
            raise NotAdmitted(
                "SOURCE_OWNERSHIP", "Native PK bucket differs from the task"
            )
    elif bucket:
        raise NotAdmitted("SOURCE_OWNERSHIP", "Unexpected native PK bucket restriction")
    if ownership is not None:
        a, b = compilation.layout.cuts[min(times)], compilation.layout.cuts[max(times) + 1]
    else:
        t = next(iter(times))
        a, b = compilation.layout.cuts[t : t + 2]
    epoch = to_utc(source["epoch"])
    divisor = 1 if source.get('time_unit') == 'microseconds' else 1000000
    if (
        F(_microseconds(to_utc(source["start"]) - epoch), divisor),
        F(_microseconds(to_utc(source["end"]) - epoch), divisor),
    ) != (a, b):
        raise NotAdmitted(
            "SOURCE_COVERAGE", "Native time interval differs from its tile"
        )


def execute_source(compilation, node, source, *, s3_client=None, columnar_ready=False):
    from .input_forms import select_source_form

    selected = select_source_form(compilation, source, node=node)
    if selected.get('leaf_execution') is not None:
        from .chunked_leaf import execute_source_chunks
        result, measured = execute_source_chunks(compilation, node, selected,
            s3_client=s3_client, columnar_ready=columnar_ready)
        if result is not None:
            return result, measured
        result, fallback = _execute_source(compilation, node, selected,
            s3_client=s3_client, columnar_ready=columnar_ready)
        return result, {**fallback, **measured}
    return _execute_source(compilation, node, selected,
                           s3_client=s3_client, columnar_ready=columnar_ready)


def _execute_source(compilation, node, source, *, s3_client=None, columnar_ready=False):
    if compilation.query.inputs:
        from .native_join import execute_join_source

        return execute_join_source(
            compilation, node, source, s3_client=s3_client, columnar_ready=columnar_ready
        )
    validate_source_task(compilation, node, source)
    if source.get("prepared_events"):
        from .layout_events import try_execute
        prepared = try_execute(compilation, node, source, s3_client=s3_client, columnar_ready=columnar_ready)
        if prepared is not None:
            return prepared
    from .stream_windows import eligible, execute as stream_windows
    from .stream_partials import first_lift, PartialAccumulator

    from .leaf_batching import execution_source
    source = execution_source(compilation, node, source)
    selected = first_lift(compilation, node, source)
    if selected is not None:
        return stream_windows(
            compilation, node, source, s3_client=s3_client,
            columnar_ready=columnar_ready,
            partial_accumulator=PartialAccumulator(compilation, node, selected),
        )

    if not source.get("schema_adapter") and eligible(compilation, node, source):
        try:
            return stream_windows(
                compilation,
                node,
                source,
                s3_client=s3_client,
                columnar_ready=columnar_ready,
            )
        except NotAdmitted as error:
            if error.code != "NATIVE_BATCH":
                raise
    table, header, metrics = read_source(
        source,
        s3_client=s3_client,
        required_fields=compilation.analysis.live[0],
        compilation=compilation,
        node=node,
        _allow_validity_read=True,
    )
    began = perf_counter()
    prefix = header["native_prefix"]
    remaining = replace(node, actions=node.actions[header["native_action_offset"] :])
    trace = {}
    result = try_leaf(
        compilation,
        remaining,
        table,
        header,
        columnar_ready=columnar_ready,
        initial_prefix=prefix,
        event_kernel=source.get("event_kernel", "projected"),
        trace=trace,
    )
    if result is None:
        result = execute_node(
            compilation,
            remaining,
            initial=(Interface(prefix), decode_records(table, header["records"])),
        )
    metrics["native_kernel_seconds"] = perf_counter() - began
    metrics["native_kernel_trace"] = trace
    return result, metrics


def execute_native_leaf(
    compilation, node, sources, *, s3_client=None, columnar_ready=False, transition_sources=None
):
    """Execute a certified source set, retaining results rather than raw frames."""
    if node.children or set(node.sources) != set(sources):
        raise NotAdmitted(
            "SOURCE_COVERAGE", "Native sources differ from the planned leaf"
        )
    from .transitions import local_transition
    if local_transition(node):
        from .transition_readers import native_leaf
        return native_leaf(compilation, node, sources, transition_sources or {},
                           s3_client=s3_client, columnar_ready=columnar_ready)
    if len(node.sources) == 1:
        result, measured = execute_source(
            compilation,
            node,
            sources[node.sources[0]],
            s3_client=s3_client,
            columnar_ready=columnar_ready,
        )
        return result, {
            **measured,
            "native_bundle_sources": 1,
            "native_max_source_rows": measured["native_rows"],
        }
    internal = refine_source_bundle(compilation, node)
    if columnar_ready:
        from .native_join import serial_worker_chain
        from .ready_merge import ColumnarReady
        (table, header), parts = serial_worker_chain(compilation, internal, sources,
            s3_client=s3_client, _return_table=True)
        result = ColumnarReady(table, header['records'], {int(k): frozenset(v) for k, v in header.get('witnesses', {}).items()})
        interface, cells = decode(header['interface']), decode(header['cells'])
    else:
        result, parts = execute_serial(compilation, internal, sources, s3_client=s3_client, worker_chain=False)
        interface, cells = result.interface, result.cells
    if interface != node.interface or cells != node.cells:
        raise NotAdmitted(
            "BUNDLE_REFINEMENT", "Native refinement changed its exit contract"
        )
    additive = (
        "native_rows",
        "native_source_bytes",
        "native_source_gets",
        "source_object_count",
        "source_transfer_and_digest_seconds",
        "native_read_seconds",
        "native_binding_seconds",
        "native_kernel_seconds",
    )
    from .width_contracts import merge_metrics as merge_width_metrics
    width_record = merge_width_metrics([p.get("source_width_contract") for p in parts])
    return result, {
        **{name: sum(p.get(name, 0) for p in parts) for name in additive},
        **({"source_width_contract": width_record} if width_record else {}),
        "native_frame_bytes": max((p.get("native_frame_bytes", 0) for p in parts), default=0),
        "native_max_source_rows": max((p.get("native_rows", 0) for p in parts), default=0),
        "native_bundle_sources": len(node.sources),
        "native_internal_plan": internal.fingerprint,
        "native_parts": ([{k: v for k, v in p.items() if k not in
                            ('output_interface', 'native_kernel_trace')} for p in parts] if columnar_ready else parts),
        **({'native_bundle_execution': 'serial_columnar_local_spill',
            'native_internal_spill_bytes': parts[-1].get('object_bytes_written', 0),
            'native_join_inputs': {'bundled': {
                key: sum(v.get(key, 0) for p in parts for v in p.get('native_join_inputs', {}).values())
                for key in ('native_rows', 'native_source_bytes', 'native_source_gets')
            }}} if columnar_ready else {}),
    }


def execute_serial(compilation, plan, sources, *, s3_client=None, progress=None, worker_chain=True):
    """One process, sequential source reads, same combiner and suffix as workers.

    Only output states survive between source reads. No intermediate S3 writes.
    A time-complete child may fold its timeline before reading the next month.
    Join queries run the worker entrypoint per node (columnar merges through
    a temporary store); the in-function refinement of a source bundle keeps
    the direct visit with a union binding for its internal merges.
    """
    if compilation.query.inputs and worker_chain:
        from .native_join import serial_worker_chain

        return serial_worker_chain(compilation, plan, sources, s3_client=s3_client, progress=progress)
    from .side_witness import complete_witnesses

    metrics = []

    def side(at, side_compilation, side_plan):
        message, measured = execute_serial(
            side_compilation, side_plan, sources, s3_client=s3_client, worker_chain=worker_chain
        )
        metrics.extend({**m, "witness_gate": at} for m in measured)
        return message.records

    compilation = complete_witnesses(compilation, plan, side)
    resolve = None
    if compilation.query.inputs:
        from .native_join import union_binding

        resolve = union_binding(compilation, sources, s3_client=s3_client)

    def visit(node):
        if not node.children:
            from .transition_readers import task_boundary
            result, measured = execute_native_leaf(
                compilation,
                node,
                {s: sources[s] for s in node.sources},
                s3_client=s3_client,
                **task_boundary(compilation, node, sources),
            )
            metrics.append({"owner": node.node, **measured})
            if progress:
                progress(metrics[-1])
            return result
        children = [visit(child) for child in node.children]
        return execute_node(compilation, node, messages=children, inputs=resolve)

    return visit(plan), metrics


def _key_bound_rules(objects):
    """Key-bound rules of the footer evidence of key-range objects (empty without key ranges)."""
    from .key_ranges import BINDING_KIND, INDEX_KIND, prefix_rule_of
    footers = [(o.get('key_range') or {}).get('footer') for o in objects]
    return sorted({prefix_rule_of(f) for f in footers if isinstance(f, dict) and f.get('kind') in (INDEX_KIND, BINDING_KIND)})
