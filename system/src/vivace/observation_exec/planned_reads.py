"""What a plan names of the objects a task reads.

The planner holds the footers of the registered objects. For each object of a task it writes, into the object's record
in the graph, `read = {"groups": [[first, stop], ...], "spans": [[start, stop], ...]}`: the row groups whose footer
bounds meet the task's key range, window and key set, and the byte ranges of their needed column chunks. Without it a
task opened every object its key range covers, chose the row groups again from the whole footer, compared the bounds of
all of them with the planner's digest, and only then asked for data (an Azure year leaf: 12 footers with 4,334 row
groups for 100 it reads, 0.4 s of its 1 s; a task of an AWS winner query: 33 footers for no row group at all).

With it a task opens the objects that hold something, and asks for footer and data together. The footer stays the
authority over the bytes: it must have the registered digest, and a needed column chunk outside the named spans is
fetched as before. `groups` and `spans` are read scheduling: every reader still filters rows by key range and window.
"""
from .algebra import NotAdmitted


def _pairs(value, least):
    out = []
    for pair in value if isinstance(value, (list, tuple)) else (None,):
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(type(x) is not int for x in pair)
                or not least <= pair[0] < pair[1]):
            raise NotAdmitted('READER', 'A planned read names ordered, non-empty, disjoint ranges')
        out.append((pair[0], pair[1]))
        least = pair[1]
    return out


def of(obj):
    """(row groups, byte spans) the plan names for one object, or None for an object without a planned read."""
    read = obj.get('read')
    if read is None:
        return None
    if not isinstance(read, dict) or set(read) - {'groups', 'spans'} or 'groups' not in read:
        raise NotAdmitted('READER', 'Unknown planned read')
    groups = [i for a, b in _pairs(read['groups'], 0) for i in range(a, b)]
    return groups, _pairs(read.get('spans') or [], 4)


def holding(objects):
    """The objects a task has to open: those with a row group to read, in order.

    One object stays when none has any, because its footer gives the column types of the empty input. All objects stay
    when one has no planned read.
    """
    reads = [of(obj) for obj in objects]
    if any(read is None for read in reads):
        return list(objects)
    return [obj for obj, (groups, _) in zip(objects, reads) if groups] or list(objects[-1:])


def attach(sources, reads):
    """The source records with their planned reads: `reads` lists one per object, carry objects first, by source name.

    A carry object that holds no row group for its task leaves the record: the task would skip it, and most files of a
    long window hold nothing in a narrow key range (3,840 of the 4,224 entries of a plan over 33 monthly files, whose
    document took 9 MB). The caller has validated the sources with every object listed. The source's own record stays,
    whatever it holds: it describes the read."""
    if not reads:
        return sources
    out = {}
    for name, source in sources.items():
        found = reads.get(name)
        if found is None:
            out[name] = source
            continue
        carry = source.get('carry_sources') or []
        if len(found) != len(carry) + 1:
            raise NotAdmitted('READER', 'A planned read names every object of its source')
        record = dict(source)
        if found[-1] is not None:
            record['read'] = found[-1]
        if carry:
            record['carry_sources'] = [obj if read is None else {**obj, 'read': read} for obj, read in zip(carry, found)
                                       if read is None or read['groups']]
        out[name] = record
    return out


def pieces(spans, limit):
    """The requests of `spans`: at most `limit` bytes each."""
    return [(x, min(x + limit, b)) for a, b in spans for x in range(a, b, limit)]


# One connection to the store carries about 140 MB/s and a function several times that, after 30 ms to the first byte: a
# transfer asked for as one 8 MB request took 90 ms, as four of 2 MB 45 ms. More, smaller requests only add calls.
PIECES, PIECE_MIN, PIECE_MAX = 8, 2 * 1024 * 1024, 8 * 1024 * 1024
# Copies of this size and more are decoded while they arrive: in requests of PIECE_FLOWING bytes in the order of the rows,
# FLOWING at a time, so that the first row groups (or objects) are complete long before the last ones.
FLOW_BYTES, PIECE_FLOWING, FLOWING = 24 * 1024 * 1024, 4 * 1024 * 1024, 12


def piece_bytes(source, volume):
    """The request size of copies that move `volume` bytes together (`scan_part_bytes` in the reader settings wins)."""
    explicit = source.get('scan_part_bytes')
    return int(explicit) if explicit else min(PIECE_MAX, max(PIECE_MIN, -(-volume // PIECES)))


class Arrival:
    """The bytes of one copy that are in its file already."""

    def __init__(self):
        from threading import Condition
        self.changed, self.spans, self.ended = Condition(), [], None

    def landed(self, a, b):
        from bisect import insort
        with self.changed:
            insort(self.spans, (a, b))
            merged = []
            for x, y in self.spans:
                if merged and x <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(y, merged[-1][1]))
                else:
                    merged.append((x, y))
            self.spans = merged
            self.changed.notify_all()

    def end(self, future):
        """The transfer is over, well or not."""
        with self.changed:
            self.ended = future
            self.changed.notify_all()

    def wait(self, ranges):
        """Until every one of the byte ranges is in the file; the transfer's error if it failed before."""
        with self.changed:
            while not covers(self.spans, ranges):
                if self.ended is not None:
                    self.ended.result()
                    raise NotAdmitted('NATIVE_SNAPSHOT', 'A copy ended without the bytes it was made for')
                self.changed.wait()


def covers(spans, ranges):
    """Whether every needed byte range lies in one of the ordered `spans`."""
    from bisect import bisect_right
    starts = [a for a, _ in spans]
    for a, b in ranges:
        if a == b:
            continue
        i = bisect_right(starts, a) - 1
        if i < 0 or b > spans[i][1]:
            return False
    return True


def copyable(objects, source, max_bytes, *, together=False):
    """Whether every object can be read from a sparse local copy made in one transfer with its footer.

    `max_bytes` bounds each copy, or all of them where they are on disk `together`.
    """
    from .native_range import footer_tail_bytes
    volume = []
    for obj in objects:
        read = of(obj)
        if read is None or not read[1] or footer_tail_bytes(source, obj) is None or not obj.get('footer_sha256'):
            return False
        volume.append(sum(b - a for a, b in read[1]))
    return bool(volume) and (sum(volume) if together else max(volume)) <= max_bytes


def opener(source, columns, keys, project, presence=False):
    """Open an object as its sparse copy at a path holds it: the footer's checks and column ranges of the range reader."""
    from types import SimpleNamespace
    from .native_range import open_parquet_object

    def opened(obj, path):
        handle = open_parquet_object({**obj, 'local_path': path}, source, client=None, columns=columns, keys=keys,
                                     start_transfer=False, project=project, count_presence=presence, want_ranges=True)
        handle.file.close()             # the scanner opens the path itself; the footer is in memory
        handle.file = SimpleNamespace(bytes_read=0, requests=0, hedged=0, close=lambda: None)
        handle.footer_requests = 1
        return handle
    return opened


def windowed(source, columns, client, max_bytes=1 << 30):
    """(opened handle, its kept rows in the reader's columns, transfer measurements) of a join's original input, from a
    sparse copy of the window the plan names, or None where it names none.

    The window is one request group with the footer; the footer then chooses the row groups and columns as it does for
    the range reader, and a needed chunk outside the window sends the input back to that reader.
    """
    import polars as pl
    from tempfile import TemporaryDirectory
    from .native_range import footer_tail_bytes, hinted_window
    from .stream_windows import kept_runs
    span = hinted_window(source, source, columns) if client is not None else None
    if span is None or footer_tail_bytes(source, source) is None or span[1] - span[0] > max_bytes:
        return None
    named = {**source, 'read': {'groups': [], 'spans': [list(span)]}}
    with TemporaryDirectory(prefix='vivace-window-') as folder:
        copies = Copies([named], source, client, folder, opener(source, columns, None, True), max_bytes=1 << 62, choose=True)
        try:
            handle, path, (gets, transferred, hedged, seconds, profile) = copies.next(0)
            if profile.get('planned_spans') == 'missed':
                return None
            scan = lambda first, count: pl.scan_parquet(path).select(handle.columns).slice(first, count)
            slices = [scan(first, sum(counts)) for first, counts in kept_runs(handle.parquet.metadata, handle.kept)]
            # (two runs of one object must stay two scans, see copied_frames)
            frame = (pl.concat(slices) if slices else pl.scan_parquet(path).select(handle.columns).head(0)).collect(
                engine='streaming', optimizations=pl.QueryOptFlags(comm_subplan_elim=False))
        finally:
            copies.close()
    return handle, frame, dict(gets=gets, bytes=transferred, hedged=hedged, seconds=seconds, profile=profile)


def copied_frames(objects, source, client, folder, *, columns, keys, project, presence):
    """([frame], [measurements]) of a task's objects, scanned from their sparse copies in `folder`: the rows of the key
    range and key set that meet the window."""
    import polars as pl
    from .native_range import footer_binding_metrics
    from .stream_windows import copy_slices
    frames, measured = [], []
    copies = Copies(objects, source, client, folder, opener(source, columns, keys, project, presence), max_bytes=1 << 62)
    try:
        for index in range(len(objects)):
            handle, path, (gets, transferred, hedged, seconds, profile) = copies.next(index)
            runs, adapted_slice = copy_slices(handle, path, source, keys)
            slices = [adapted_slice(offset, sum(counts)) for offset, counts in runs]
            frame = slices[0] if len(slices) == 1 else pl.concat(slices, how='vertical')
            frame = frame.filter((pl.col('From') < handle.end) & (pl.col('To') > handle.start))
            if handle.known_value is not None:
                # This leaf consumes only validity: every admitted row of this object is known.
                frame = frame.with_columns(pl.lit(1, dtype=pl.Int64).alias(source['value_column']))
            frames.append(frame)
            measured.append({**footer_binding_metrics(handle), 'source_row_groups': handle.parquet.num_row_groups,
                             'source_row_groups_read': len(handle.kept), 'source_row_groups_pruned': 0,
                             'native_source_bytes': transferred, 'native_source_gets': gets, 'native_hedged_gets': hedged,
                             'native_transfer_seconds': seconds, 'native_transfer_profile': profile or None,
                             'native_transfer': 'sparse_scan', 'native_scan_runs': len(runs),
                             **({'count_read_from_validity': True} if handle.known_value is not None else {})})
    finally:
        copies.close()
    # Two runs of one object are two scans of one path. Merged into one shared scan they would lose their slices and
    # touch the row groups between them, which the copy does not hold.
    return pl.collect_all(frames, engine='streaming',
                          optimizations=pl.QueryOptFlags(comm_subplan_elim=False)), measured


class Copies:
    """Sparse local copies of the objects of a task, each made by one transfer of its planned spans and its footer.

    Copies are made side by side while their bytes stay within the bound of one copy, and are used in order. `next`
    waits for the copy of the next object and returns (opened handle, path, what the transfer measured).
    """

    def __init__(self, objects, source, client, folder, opened, *, max_bytes, connections=32, choose=False, flowing=False):
        from concurrent.futures import ThreadPoolExecutor
        self.objects, self.source, self.client, self.folder, self.opened = objects, source, client, folder, opened
        self.max_bytes, self.connections, self.choose = max_bytes, connections, choose
        self.reads = [of(obj)[1] for obj in objects]
        self.volume = [sum(b - a for a, b in spans) for spans in self.reads]
        self.pool = ThreadPoolExecutor(max_workers=min(16, len(objects)))
        self.started, self.waiting, self.together = 0, {}, 0
        # `flowing`: the caller uses the copies in order.  A large one is taken as it arrives (`arriving`); of several,
        # the requests go out object by object, so the first copy is complete while the others still arrive.
        self.flowing = int(source.get('scan_flowing', FLOWING)) if flowing and not choose and sum(self.volume) >= FLOW_BYTES else 0
        self.turns = ThreadPoolExecutor(max_workers=self.flowing) if self.flowing else None
        self.arrivals = {}

    def _start(self):
        first, total = self.started, 0
        while self.started < len(self.objects) and (self.started == first
                                                     or total + self.volume[self.started] <= self.max_bytes):
            total += self.volume[self.started]
            self.started += 1
        group = range(first, self.started)
        self.together = max(self.together, len(group))
        # Every request of a copy at once, but no more connections than the function has for all of them.
        share, limit = max(2, self.connections // len(group)), piece_bytes(self.source, total)
        if self.flowing:
            limit = min(limit, PIECE_FLOWING)
        for index in group:
            arrival = self.arrivals[index] = Arrival() if self.flowing and self.volume[index] >= FLOW_BYTES else None
            self.waiting[index] = self.pool.submit(self._copy, index, share, limit)
            if arrival is not None:
                self.waiting[index].add_done_callback(arrival.end)

    def _copy(self, index, connections, limit):
        from time import perf_counter
        from .native_range import coalesced_spans, download_ranges, footer_tail_bytes, hedge_settings
        obj, source, path = self.objects[index], self.source, f'{self.folder}/{index}.parquet'
        size, tail = int(obj['bytes']), footer_tail_bytes(self.source, obj)
        began, profile = perf_counter(), {}

        def transfer(requests, **more):
            return download_ranges(obj, self.client, path, requests, workers=max(1, min(connections, len(requests))),
                                   hedge=hedge_settings(source), profile=profile,
                                   landed=arrival.landed if arrival is not None and requests is first else None,
                                   pool=self.turns, **more)
        arrival, first = self.arrivals.get(index), pieces(self.reads[index], limit)
        gets, transferred, hedged = transfer(first, footer=(size - tail, size))
        if arrival is not None:
            return None, path, (gets, transferred, hedged, perf_counter() - began, profile)
        transferred_at = perf_counter()
        # `choose`: the plan names the bytes only, and the footer chooses the row groups.
        handle = self.opened({k: v for k, v in obj.items() if k != 'read'} if self.choose else obj, path)
        opened_at = perf_counter()
        if self.choose and not covers(self.reads[index], handle.ranges):
            profile['planned_spans'] = 'missed'
        elif not covers(self.reads[index], handle.ranges):
            # The footer needs more than the plan named: the copy is made again from the footer's own ranges.
            with open(path, 'rb') as copy:
                copy.seek(size - tail)
                footer = copy.read(tail)
            spans = coalesced_spans(handle.ranges, gap_bytes=int(source.get('scan_gap_bytes', 512 * 1024)), limit=limit)
            more = transfer(spans, extra=((size - tail, footer),))
            gets, transferred, hedged = (a + b for a, b in zip((gets, transferred, hedged), more))
            profile['planned_spans'] = 'missed'
        handle.open_seconds = opened_at - transferred_at
        return handle, path, (gets, transferred, hedged, perf_counter() - began, profile)

    def next(self, index):
        if index not in self.waiting:
            self._start()
        return self.waiting.pop(index).result()

    def arriving(self, index):
        """(opened handle, path, `arrived`, `ended`) of an object whose copy is still being made, or None where the copy
        is not taken as it arrives, or its footer asks for more than the plan named: then `next` has it when complete.

        `arrived(first, last)` returns once the column chunks of the kept row groups first..last-1 (positions in
        handle.kept) are in the file; `ended()` waits for the transfer and gives what it measured.
        """
        from time import perf_counter
        from .native_range import footer_tail_bytes
        if index not in self.waiting:
            self._start()
        arrival = self.arrivals.get(index)
        if arrival is None:
            return None
        obj, path = self.objects[index], f'{self.folder}/{index}.parquet'
        size, tail = int(obj['bytes']), footer_tail_bytes(self.source, obj)
        arrival.wait([(size - tail, size)])
        opened_at = perf_counter()
        handle = self.opened(obj, path)
        handle.open_seconds = perf_counter() - opened_at
        if not covers(self.reads[index], handle.ranges):
            self.waiting.pop(index).result()
            self.arrivals[index] = None
            self.waiting[index] = self.pool.submit(self._copy, index, self.connections, piece_bytes(self.source, self.volume[index]))
            return None
        width = len(handle.columns)

        def ended():
            return self.waiting.pop(index).result()[2]
        return handle, path, lambda first, last: arrival.wait(handle.ranges[first * width:last * width]), ended

    def close(self):
        """A failed object leaves the copies of its group behind: they end before the folder goes."""
        for copy in self.waiting.values():
            copy.cancel()
        self.pool.shutdown(wait=True)
        if self.turns is not None:
            self.turns.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------- the columns a reader asks for

def window_columns(compilation, node, source, partial):
    """What `stream_windows.execute` projects: (columns, needed, whether row identity is dropped, adapter projection).

    `partial`: (position, action) of the partial state the read feeds, or None for windows.
    """
    from vivace.core.config import resolve_dataset_spec
    from .stream_partials import identity_insensitive_prefix
    ds = resolve_dataset_spec(source["dataset"])
    pk = list(ds.pk_columns)
    elide_identity = (
        partial is not None
        and source.get("identity_elision", "auto") != "disabled"
        and identity_insensitive_prefix(compilation, partial)
    )
    extra = [
        source.get("extra_columns", {}).get(n, n)
        for n in compilation.analysis.live[0] - {"key", "group", "value"}
    ]
    # An adapted source reads the physical columns of the requested logical
    # columns only (original_scd2.projected_columns). Its value is an integer
    # column by the adapter's schema contract, so no admission check depends
    # on it and it is read only when the query uses it.
    adapter_projection = bool(source.get("schema_adapter")) and bool(source.get("adapter_projection", True))
    value_read = not adapter_projection or "value" in compilation.analysis.live[0]
    needed = list(
        dict.fromkeys([source["group_column"], *([source["value_column"]] if value_read else []), *extra])
    )
    physical_key_fields = (
        [source["pk_bucket_partition"]["pk_column"]]
        if source.get("pk_bucket_partition") else []
    )
    columns = list(dict.fromkeys([
        *([] if elide_identity else pk), *physical_key_fields,
        "From", "To", *needed, *ds.sentinel_columns, "Ceased",
    ]))
    return columns, needed, elide_identity, adapter_projection


def relation_columns(dataset, source, extra):
    """What `native_objects.read_source` projects of a range-read source."""
    return list(dict.fromkeys([*dataset.pk_columns, "From", "To", source["group_column"], source["value_column"],
                               *extra, *dataset.sentinel_columns, "Ceased"]))


def object_columns(source, columns, keys, project):
    """(physical columns, the adapter's projection or None) that `open_parquet_object` asks an object for."""
    from .original_scd2 import physical_columns, projected_columns
    if project and source.get('schema_adapter'):
        # A key cohort is matched on the adapter's logical key.
        projection = list(dict.fromkeys([*columns, *(source['pk_columns'] if keys is not None else ())]))
        return projected_columns(source, projection), projection
    return physical_columns(source, columns), None


def leaf_columns(compilation, node, source):
    """The reader `native_objects._execute_source` picks for a leaf over a range-read source, without the columns of the
    key range itself: (physical columns, whether the read feeds a partial state, the physical value column if the leaf
    only counts it or None, the columns without it)."""
    from vivace.core.config import resolve_dataset_spec
    from .leaf_batching import execution_source
    from .native_predicate import counts_presence_only
    from .native_range import selected_keys
    from .stream_partials import first_lift
    from .stream_windows import eligible
    source = execution_source(compilation, node, source)
    keys = selected_keys(compilation.query)
    partial = first_lift(compilation, node, source)
    if partial is not None or not source.get("schema_adapter") and eligible(compilation, node, source):
        columns, _, _, project = window_columns(compilation, node, source, partial)
        columns = object_columns(source, columns, keys, project)[0]
        single = bool(source.get("whole_single_batch", False))
        return columns, partial is not None and not single, None, columns
    dataset = resolve_dataset_spec(source["dataset"])
    extra = [source.get("extra_columns", {}).get(n, n) for n in compilation.analysis.live[0] - {"key", "group", "value"}]
    others = {*dataset.pk_columns, "From", "To", source["group_column"], *extra, *dataset.sentinel_columns, "Ceased"}
    if source.get("pk_bucket_partition"):
        others.add(source["pk_bucket_partition"]["pk_column"])
    counted = source["value_column"] not in others and counts_presence_only(compilation.query, node)
    project = bool(source.get("adapter_projection", True))
    columns, projection = object_columns(source, relation_columns(dataset, source, extra), keys, project)
    value, rest = source["value_column"], columns
    if counted and source.get("schema_adapter"):
        # as native_range._known_value: the one physical column that only the adapter's value is computed from
        from .original_scd2 import projected_columns
        rest = projected_columns(source, [k for k in projection if k != value]) if projection and value == "value" else columns
        dropped = set(columns) - set(rest)
        value = dropped.pop() if len(dropped) == 1 else None
    elif counted:
        rest = [c for c in columns if c != value]
    if not counted or value not in columns:
        return columns, False, None, columns
    return columns, False, value, rest
