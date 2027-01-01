"""Small physical read hints for immutable, range-partitioned join inputs.

Registration reads a local copy of the Parquet footer. A selection may send
one contiguous byte window for an owned key range. This is scheduling input
only. The reader still opens the remote footer, checks identity and computes
the exact projected column ranges before it can consume a prefetched byte.
"""
from datetime import timedelta
from pathlib import Path


def _key(source):
    return ('key_read_ahead_v1', source.get('sha256'), source.get('bytes'), source.get('footer_sha256'))


def describe(stream, source):
    import pyarrow.parquet as pq
    from vivace.observation_exec.key_ranges import footer_digest
    from vivace.observation_exec.row_group_time import int64_bounds
    from vivace.observation_exec.original_scd2 import OPEN_END_US

    if stream.seek(0, 2) != source['bytes'] or footer_digest(stream) != source['footer_sha256']:
        raise ValueError("Registered footer differs from the immutable input")
    stream.seek(-8, 2)
    tail = int.from_bytes(stream.read(4), "little") + 8
    pq_file = pq.ParquetFile(stream)
    meta = pq_file.metadata
    names = pq_file.schema_arrow.names
    if (len(names) != meta.num_columns or len(set(names)) != len(names)
            or not {'sys_start', 'sys_end'} <= set(names)):
        return None
    start, end = names.index('sys_start'), names.index('sys_end')
    groups = []
    for i in range(meta.num_row_groups):
        g = meta.row_group(i)
        bounds = int64_bounds(g, start, end, open_end=OPEN_END_US)
        chunks = []
        for j in range(g.num_columns):
            c = g.column(j)
            offsets = [a for a in (c.dictionary_page_offset, c.data_page_offset) if a is not None and a >= 0]
            if not offsets or c.total_compressed_size <= 0:
                return None
            a = min(offsets)
            chunks.append((a, a + c.total_compressed_size))
        ordered = sorted(chunks)
        a, b = ordered[0]
        gap = 0
        for first, last in ordered[1:]:
            gap = max(gap, first-b)
            b = max(b, last)
        if not g.num_rows or a < 4 or b > source['bytes'] - tail:
            return None
        groups.append((a, b, gap, bounds))
    return dict(columns=sorted(names), tail=tail, groups=groups)


def register(store):
    """Attach scan coordinates to physical object identities, before any query."""
    docs = store.documents
    pending = {}
    for k in sorted(set(docs.files) | set(docs.loaded), key=repr):
        if k[:1] != ("layout_source",):
            continue
        layout = docs.get(k)
        if layout['family'] != 'join':
            continue
        for field in ('left_source', 'right_source'):
            source = layout['contract'][field]
            key = _key(source)
            if (key in pending or not all(key) or not source.get('schema_adapter')
                    or source.get('carry_sources')):
                continue
            path = store.data_path(source)
            if not path:
                continue
            with Path(path).open('rb') as stream:
                pending[key] = describe(stream, source)
    for key, value in pending.items():
        docs.put(key, value)
    return sum(v is not None for v in pending.values())


def window(groups, indexes, start, end, gap_limit):
    from vivace.observation_exec.row_group_time import overlaps
    a = b = None
    for i in indexes:
        lo, hi, gap, bounds = groups[i]
        if not overlaps(bounds, start, end):
            continue
        if gap > gap_limit or (b is not None and (lo < b or lo-b > gap_limit)):
            return None
        if a is None:
            a = lo
        b = hi
    return None if a is None else [a, b]


def attach(reader, store, join):
    """Only encode windows for the selected partitioning and time interval."""
    from vivace.observation_exec.native_range import EPOCH, PREFETCH_MAX_BYTES, transfer_settings
    from vivace.observation_exec.native import to_utc
    from vivace.observation_exec.reader_knobs import range_label
    if (not join or "read_ahead" in reader or "footer_tail_bytes" in reader
            or join.get("left_source", {}).get("sha256") == join.get("right_source", {}).get("sha256")):
        return
    hints = {}
    lengths = dict(reader.get('footer_lengths', {}))
    unit = timedelta(microseconds=1)
    for side in ('left', 'right'):
        source = join[side+'_source']
        if not source.get('etag') or source.get('carry_sources'):
            continue
        layout = store.documents.get(_key(source))
        if not layout:
            continue
        lengths.setdefault(source['footer_sha256'], layout['tail'])
        start, end = ((to_utc(source[k])-EPOCH)//unit for k in ('start', 'end'))
        span, workers, gap = transfer_settings({**source, **reader})
        limit = min(PREFETCH_MAX_BYTES, (workers-1)*span)
        windows = {}
        for piece in join[side+'_manifest']['ranges']:
            pair = window(layout['groups'], piece['row_groups'], start, end, gap)
            if pair and pair[1]-pair[0] <= limit:
                windows[range_label(piece['key_range'])] = pair
        if windows:
            hints[source['sha256']] = dict(columns=layout['columns'], windows=windows,
                                           footer=source['footer_sha256'], size=source['bytes'])
    if lengths:
        reader['footer_lengths'] = lengths
    if hints:
        reader['read_ahead'] = hints
