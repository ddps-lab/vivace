"""One shared byte budget for closed output and compressed RG read-ahead."""
from functools import lru_cache
import io
from math import ceil
from pathlib import Path

import polars as pl


BUFFER_BYTES = 16 * 1024 * 1024
# Read-ahead, retained IPC, incoming IPC, decoded flush, encoded publication.
PEAK_BUFFER_BYTES = 5 * BUFFER_BYTES


class BufferedOutput:
    """Own serialized bytes, so tiny windows cannot retain a source allocation."""
    def __init__(self, publish, limit=None):
        self.publish = publish
        self.limit = BUFFER_BYTES if limit is None else limit
        self.parts = []
        self.bytes = self.maximum = 0

    def add(self, table):
        if not table.height:
            return
        if table.estimated_size() >= self.limit:
            self.flush()
            self.publish(table)
            return
        payload = table.write_ipc(None, compression='uncompressed').getvalue()
        if len(payload) > self.limit:
            self.flush()
            self.publish(table)
            return
        if self.bytes + len(payload) > self.limit:
            self.flush()
        self.parts.append(payload)
        self.bytes += len(payload)
        self.maximum = max(self.maximum, self.bytes)

    def flush(self):
        if not self.parts:
            return
        frames = [pl.read_ipc(io.BytesIO(body), memory_map=False) for body in self.parts]
        self.publish(pl.concat(frames, rechunk=False))
        self.parts.clear()
        self.bytes = 0


def column_ranges(metadata, names, columns, groups):
    result = []
    for group in groups:
        for name in columns:
            column = metadata.row_group(group).column(names.index(name))
            start = min(x for x in (column.dictionary_page_offset, column.data_page_offset)
                        if x is not None and x >= 0)
            result.append((start, start + column.total_compressed_size))
    return result


def prefetch_plan(batches, ranges, limit=None):
    """Merge consecutive RGs up to the byte budget, keeping decode batches intact."""
    limit = BUFFER_BYTES if limit is None else limit
    result = []
    index = 0
    while index < len(batches):
        groups = list(batches[index])
        spans = [span for group in groups for span in ranges[group]]
        if not spans:
            result.append((index, index + 1, []))
            index += 1
            continue
        first, last = min(a for a, _ in spans), max(b for _, b in spans)
        stop = index + 1
        # Large decode batches retain the existing per-chunk range behavior.
        # Additional compressed read-ahead is always at most BUFFER_BYTES.
        if last - first <= limit:
            while stop < len(batches) and batches[stop] and groups[-1] + 1 == batches[stop][0]:
                extra = [span for group in batches[stop] for span in ranges[group]]
                a, b = min(first, min(x for x, _ in extra)), max(last, max(y for _, y in extra))
                if b - a > limit:
                    break
                first, last = a, b
                groups.extend(batches[stop])
                stop += 1
            spans = [(first, last)]
        result.append((index, stop, spans))
        index = stop
    return result


class ChunkRanges:
    def __init__(self, handle, batches, limit=BUFFER_BYTES):
        self.handle = handle
        ranges = {group: column_ranges(handle.parquet.metadata, handle.names, handle.columns, [group])
                  for batch in batches for group in batch}
        self.windows = {start: (stop, spans) for start, stop, spans in prefetch_plan(batches, ranges, limit)}
        self.maximum = self.requests = 0

    def prepare(self, index):
        if index not in self.windows:
            return
        _, spans = self.windows[index]
        file = self.handle.file
        file.resolve_prefetch()
        file.prefetched = []
        file.prefetched_starts = []
        file.cache.clear()
        file.prefetch(spans, gap_bytes=0, pipelined=False)
        self.maximum = max(self.maximum, sum(b - a for a, b in spans))
        self.requests += 1


@lru_cache(maxsize=64)
def _footer_ranges(path, source_identity, size, modified_ns, columns):
    # Planner-only: inspect the immutable source's local footer, never rows.
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as parquet:
        names = parquet.schema_arrow.names
        return tuple(tuple(column_ranges(parquet.metadata, names, columns, [i]))
                     for i in range(parquet.num_row_groups))


def metadata_ranges(source, columns):
    path = source.get('local_path')
    if not path or not Path(path).is_file():
        return None
    stat = Path(path).stat()
    identity = source.get('footer_sha256') or source.get('sha256')
    return _footer_ranges(str(Path(path).resolve()), identity, stat.st_size, stat.st_mtime_ns, tuple(columns))


def request_profile(batches, ranges, limit=None):
    """Requests and exposed waves for synchronous, 16-way range prefetch.

    Each window finishes before its decode batches. Requests within a window
    overlap each other; they do not overlap decode in this consumer.
    """
    requests = waves = 1  # Immutable footer read.
    for _, _, spans in prefetch_plan(batches, ranges, limit):
        merged = []
        for first, last in sorted(spans):
            if merged and first <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(last, merged[-1][1]))
            else:
                merged.append((first, last))
        # If prefetch exceeds RangeFile's existing 128 MiB cap, conservatively
        # count its fallback at the 256 KiB block granularity.
        block = 256 * 1024 if sum(b-a for a,b in merged) > 128 * 1024**2 else 4 * 1024**2
        count = sum(ceil((last-first)/block) for first,last in merged)
        requests += count
        waves += count if block == 256 * 1024 else ceil(count / 16)
    return dict(requests=requests, waves=waves)


def request_count(batches, ranges, limit=None):
    """Mirror RangeFile's touching-span merge and existing 4 MiB split."""
    return request_profile(batches, ranges, limit)['requests']
