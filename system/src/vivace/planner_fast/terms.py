"""Model terms that are expected to change with the runtime, kept in one place.

These rules live here and nowhere else in the stage-level planner:

* CPU work proxy of a batched event leaf (`planner_v5.cpu_terms`, policy
  `event_join_v1`): the row-equivalent work added to a task's rows.  A runtime whose
  event merge is linear replaces `EVENT_TERMS['event_join_v1']` by another entry.
* Reader path and request geometry of a source read (`storage_pricing`): which reader
  a read uses (bounded prefetch of coalesced spans, or the synchronous block reader
  above the prefetch limit) and how many requests, request waves and bytes it issues.
  `ReaderRule` carries every limit, so a runtime that changes a limit, or the rule
  that picks the reader, supplies another `ReaderRule`.  The rule also receives the
  facts the next runtime's choice depends on (rows kept, whether the source feeds a
  partial accumulation, the function's temporary storage).
* Read bytes of a bound source read (`read_bytes`): which bytes of an object a read
  is charged for.
* Read time of a source read (`read_seconds`): seconds from request waves and bytes.
* Request counts of a read without footer geometry (`byte_rule_profile`).
* Request counts of result delivery (`DeliveryRule` and the functions below it): the
  PUT of a task output, the client's GETs of a materialized result, and the PUTs,
  manifest requests and client GETs and request waves of a ready-union result.
* Task time and the client end of the latency (`task_seconds`, `fetched_inputs`,
  `result_objects`, `answer_seconds`): the v5 form, or the refitted time form when the
  constants are a `planner_v5.time_form.TimeForm` (the constants object says which).
* Rows of a batched event read (`event_read`): the event quantity of the time form.
* Request counts of a source read under the executor's reader path (`ReaderRule`,
  `runtime_request_profile`): used for the billed requests of the time form.

The array code calls these functions; it never writes the formulas inline.
"""
from dataclasses import dataclass
from math import ceil

import numpy as np


# ---------------------------------------------------------------- CPU term

def _event_join_v1(endpoints, batch_rows):
    """max(0, E^2/B + E - 2B): two full-frame passes per prefix merge (cpu_terms.event_units)."""
    e = np.maximum(0., np.asarray(endpoints, dtype=np.float64))
    b = np.asarray(batch_rows, dtype=np.float64)
    value = np.maximum(0., e * e / np.where(b > 0, b, 1.) + e - 2 * b)
    return np.where(b > 0, value, 0.)


def _event_linear(endpoints, batch_rows):
    """Estimate repeated merge work for a linear event merge."""
    return np.zeros(np.broadcast(endpoints, batch_rows).shape)


EVENT_TERMS = {'event_join_v1': _event_join_v1, 'event_linear_v0': _event_linear}


def event_extra_rows(endpoints, batch_rows, physical_rows, *, policy='event_join_v1'):
    """Row-equivalent CPU work of batched event leaves (arrays, one entry per source read).

    `endpoints` is the endpoint estimate of the read, `batch_rows` the enforced batch
    size and `physical_rows` the owned rows of the binding: a read that fits one batch
    has no repeated merge (cpu_terms.event_terms).
    """
    extra = EVENT_TERMS[policy](endpoints, batch_rows)
    return np.where(np.asarray(physical_rows) <= np.asarray(batch_rows), 0., extra)


def event_read(rule, ops):
    """Whether a source read with this stage rule is a batched event read (cpu_terms.event_rows).

    The reader enforces batches (a selected partial that is not read as one frame) and the
    first partial is a linear at-lift; the event-state bound of the read exists.
    """
    if not (rule.selected and not rule.single and rule.event and rule.partial_position is not None) or rule.aggregate:
        return False
    op = ops[rule.partial_position]
    return op.kind == 'at' and op.aggregate in EVENT_AGGREGATES


EVENT_AGGREGATES = frozenset({'count', 'count_all', 'sum', 'stats', 'average', 'avg'})


# ---------------------------------------------------------------- task time and the client end

def time_form(constants):
    """Whether the constants are the refitted time form (planner_v5.time_form.TimeForm)."""
    return getattr(constants, 'form', None) is not None


def fetched_inputs(exchange_gets, previous, inline_output_bytes):
    """Inputs each task of a stage fetches from the object store (arrays [variant or 1, node]).

    `previous` is the work record of the stage before it (None for the first stage).  When
    every output of that stage travels inside its commit (model._inline_output: a known size
    up to the inline size, no forced PUT, no producer pack), the stage fetches nothing.
    """
    gets = np.atleast_2d(np.asarray(exchange_gets, dtype=np.float64))
    if previous is None or 'put_objects' in previous:
        return gets
    out = np.atleast_2d(np.asarray(previous['output_bytes'], dtype=np.float64))
    inline = ((inline_output_bytes > 0) & (out > 0) & (out <= inline_output_bytes)).all(axis=1)
    return np.where(inline[:, None], 0., gets)


def slowdown(constants, tier):
    """g(M) of the time form: time of one-core work on a tier, relative to one core (TimeForm.slowdown)."""
    cores = np.minimum(constants.cores_limit, np.asarray(tier, dtype=np.float64) / constants.core_mb)
    return np.where(cores >= 1., constants.sigma + (1. - constants.sigma) / np.maximum(cores, 1e-300), 1. / np.maximum(cores, 1e-300))


def rows_counted(constants, work, zero):
    """What k_row and k_event multiply for every task of a stage (arrays [variant or 1, node]).

    Under `event_count = merged` (time_form) the rows of a task that reads no source are rows it merges, at a cost of
    their own, and a source-reading task has only its rows."""
    wide = lambda value: np.atleast_2d(np.asarray(value, dtype=np.float64))
    units, events = wide(work.get('row_units', work['rows']) + zero), wide(work.get('event_rows', 0.) + zero)
    if getattr(constants, 'event_count', 'rows') != 'merged':
        return units, events
    reads = wide(work['source_bytes'] + zero) > 0
    return np.where(reads, units, 0.), np.where(reads, 0., units)


def task_seconds(constants, tier, work, *, fetched, request_wave_seconds, closer=None):
    """Seconds of every task of one stage, [variant, node] (model.task_seconds).

    `work` is the stage's work record, `fetched` its fetched inputs (time form).  With
    `closer` ([variant] tiers) the result is the single task run in its closer's invocation
    ([variant]): the closer's memory, and no fixed work.
    """
    wide = lambda value: np.atleast_2d(np.asarray(value, dtype=np.float64))
    zero = np.zeros(np.asarray(tier).shape[1])
    if time_form(constants):
        # cpu_terms.read_share: of the bound key range, the share of the read its reader keeps
        rounds, source = wide(work.get('read_rounds', 0.) + zero), wide(work['source_bytes'] * work.get('read_share', 1.) + zero)
        written = wide(work.get('written_bytes', 0.) + zero)
        units, events = rows_counted(constants, work, zero)
        network = constants.t0 * rounds + np.maximum(0., source - constants.burst_bytes) / constants.sustained_bytes_per_second
        core = constants.k_byte * (source + written) + constants.k_row * units + constants.k_event * events
        if getattr(constants, 'k_x', None) is not None:
            # document form refit_v3 (TimeForm.task_seconds): the inputs a task fetches are one-core work
            core = core + constants.k_x * fetched
            if closer is not None:
                return (network + core * slowdown(constants, closer)[:, None])[:, 0]
            return network + (constants.w0 + core) * slowdown(constants, tier)
        if closer is not None:
            return (network + constants.t_x * fetched + core * slowdown(constants, closer)[:, None])[:, 0]
        return network + constants.t_x * fetched + (constants.w0 + core) * slowdown(constants, tier)
    scale = lambda memory: (5120. / memory) ** constants.alpha
    base = wide(constants.c_row * work['rows'] + constants.c_byte * work['source_bytes'])
    io = wide(request_wave_seconds * work['request_waves'] + work.get('output_transfer_seconds', 0.) + zero)
    if closer is not None:
        return base[:, 0] * scale(closer) + io[:, 0]
    return constants.f + base * scale(tier) + io


def task_parts(constants, n, work, fetched):
    """(network, fixed, core) of every task of a stage of `n` tasks under the time form: the terms of `task_seconds`.

    `task_seconds` is network + fixed + (w0 + core) g(M) on a memory size M, and network + fixed + core g(M) for a
    task run in its closer.  `network` and `fixed` (the seconds per fetched input of a document of an earlier form;
    0 otherwise) do not depend on the size; `core` is one-core work.  What reads a task's time at more than one
    size, or its least value over the sizes, reads the parts (candidates.Floor).
    """
    wide = lambda value: np.atleast_2d(np.asarray(value, dtype=np.float64))
    zero = np.zeros(n)
    rounds, source = wide(work.get('read_rounds', 0.) + zero), wide(work['source_bytes'] * work.get('read_share', 1.) + zero)
    written = wide(work.get('written_bytes', 0.) + zero)
    units, events = rows_counted(constants, work, zero)
    network = constants.t0 * rounds + np.maximum(0., source - constants.burst_bytes) / constants.sustained_bytes_per_second
    core = constants.k_byte * (source + written) + constants.k_row * units + constants.k_event * events
    if getattr(constants, 'k_x', None) is not None:
        return network, 0., core + constants.k_x * fetched
    return network, constants.t_x * fetched, core


def result_objects(work, tiers, inline_output_bytes, terminal):
    """Result objects the client reads from the object store, [variant or 1] (model.result_objects).

    The publishing tasks of a ready union (`terminal` given), one object for the result of a
    single last task whose output exceeds the inline size, none otherwise.
    """
    last = tiers[-1].shape[1]
    if terminal is not None:
        return np.array([float(last)])
    if last != 1:
        return np.zeros(1)
    out = np.atleast_2d(np.asarray(work[-1]['output_bytes'], dtype=np.float64) + np.zeros(1))[:, 0]
    return np.where(out > inline_output_bytes, 1., 0.)


def answer_seconds(constants, objects):
    """The client end of the latency under the time form (TimeForm.answer_seconds)."""
    fixed = constants.a0 if constants.u0 is None else constants.u0      # a document of the earlier form holds u0
    return np.where(objects > 0, fixed + constants.u1 * objects, constants.a0)


# ---------------------------------------------------------------- reader rule

@dataclass(frozen=True)
class ReaderRule:
    """Limits of the native range reader (storage_pricing / native_range defaults)."""
    workers: int = 16                      # parallel prefetch requests (source `prefetch_workers`)
    gap_bytes: int = 512 * 1024            # spans closer than this are merged
    piece_bytes: int = 4 * 1024**2         # a prefetch request reads at most this
    prefetch_limit_bytes: int = 128 * 1024**2   # above it the synchronous block reader is used
    block_bytes: int = 256 * 1024          # block reader granularity
    cache_blocks: int = 32                 # block reader LRU size
    footer_tail_floor: int = 256 * 1024    # footer tail: max(floor, min(cap, object bytes // 1024))
    footer_tail_cap: int = 4 * 1024**2
    byte_rule_block_bytes: int = 2 * 1024**2    # request size of the block reader when no footer geometry exists
    # Whole-copy reader limits of the runtime (not part of the pinned planner's estimate; `whole_copy`).
    whole_max_rows: int | None = 16 * 1000**2
    whole_max_bytes: int = 256 * 1024**2
    temp_storage_bytes: int | None = None  # the function's temporary storage; None: not considered

    def footer_tail(self, object_bytes, tail_bytes=None):
        if tail_bytes is not None:
            return tail_bytes
        return max(self.footer_tail_floor, min(self.footer_tail_cap, object_bytes // 1024))

    def uses_block_reader(self, coalesced_bytes, *, rows=None, prefetch=True, partial_accumulation=False):
        """The reader path rule: bounded prefetch unless the coalesced volume exceeds the limit.

        `rows` (the rows of the row groups the read keeps) and `partial_accumulation`
        (the source feeds the first partial of an at/fold) are passed by every caller,
        so a runtime whose path choice depends on them overrides this method only; the
        pinned planner's rule reads the byte volume alone.
        """
        return (not prefetch) or coalesced_bytes > self.prefetch_limit_bytes

    def whole_copy(self, object_bytes, rows, *, partial_accumulation=False, next_runtime=False):
        """Whether the runtime copies the whole object before reading (row and byte limits).

        Pinned runtime: at most `whole_max_rows` rows and `whole_max_bytes` bytes.  Next
        runtime (`next_runtime`): a partial-accumulation source has no row limit, and the
        byte limit is max(whole_max_bytes, temporary storage / 4).  The pinned planner's
        estimate does not depend on this choice; the rule is kept here for the estimate
        that will.
        """
        limit_bytes = self.whole_max_bytes
        limit_rows = self.whole_max_rows
        if next_runtime:
            if self.temp_storage_bytes is not None:
                limit_bytes = max(limit_bytes, self.temp_storage_bytes // 4)
            if partial_accumulation:
                limit_rows = None
        return object_bytes <= limit_bytes and (limit_rows is None or rows <= limit_rows)


DEFAULT_READER = ReaderRule()


def _coalesce(starts, stops, gap):
    """Gap-merged spans of byte ranges sorted by (start, stop); zero-length ranges are dropped."""
    keep = stops > starts
    starts, stops = starts[keep], stops[keep]
    if not len(starts):
        return starts, stops
    reach = np.maximum.accumulate(stops)
    new = np.empty(len(starts), dtype=bool)
    new[0] = True
    new[1:] = starts[1:] > reach[:-1] + gap
    first = np.flatnonzero(new)
    last = np.concatenate((first[1:], [len(starts)])) - 1
    return starts[first], reach[last]


def _block_profile(ranges, object_bytes, rule, tail_bytes, seed_footer=True):
    """storage_pricing.block_cache_request_profile: synchronous column reads through a block LRU.

    The cache is kept as runs of consecutive blocks from the least to the most recently used one (inside a run the
    lower block is the older one), because a request puts a run in and the reads that follow walk through it: a read
    that ends inside the newest run leaves the order as it is.
    """
    block_bytes, cache_blocks = rule.block_bytes, rule.cache_blocks
    tail = tail_bytes if tail_bytes is not None else max(block_bytes, min(rule.footer_tail_cap, object_bytes // 1024))
    runs, held = [], 0                  # [first block, last block] per run, and the number of blocks in all of them
    requests = volume = 0
    for first, stop in ([(object_bytes - 1, object_bytes)] if seed_footer else []) + list(ranges):
        if stop <= first:
            continue
        block, final = first // block_bytes, (stop - 1) // block_bytes
        while block <= final:
            at = len(runs) - 1
            while at >= 0 and not runs[at][0] <= block <= runs[at][1]:
                at -= 1
            if at >= 0:                 # a hit: the block becomes the most recently used one
                low, high = runs[at]
                if at != len(runs) - 1 or block != high:
                    parts = [r for r in ([low, block - 1], [block + 1, high]) if r[0] <= r[1]]
                    runs[at:at + 1] = parts
                    if runs and runs[-1][1] == block - 1:
                        runs[-1][1] = block
                    else:
                        runs.append([block, block])
                block += 1
                continue
            last = min(final, block + cache_blocks - 1)
            end = min(object_bytes, (last + 1) * block_bytes)
            begin = block * block_bytes
            start_block = block
            if end == object_bytes and tail > end - begin:
                start_block = max(0, object_bytes - tail) // block_bytes
                begin = start_block * block_bytes
            requests += 1
            volume += end - begin
            # the blocks of the request that the cache already holds keep their place in its order
            inside = [r for r in runs if r[0] <= last and r[1] >= start_block]
            if inside:
                present = {i for r in inside for i in range(max(r[0], start_block), min(r[1], last) + 1)}
                fresh = [i for i in range(start_block, last + 1) if i not in present]
                for i in fresh:
                    if runs and runs[-1][1] == i - 1:
                        runs[-1][1] = i
                    else:
                        runs.append([i, i])
                held += len(fresh)
            else:
                runs.append([start_block, last])
                held += last - start_block + 1
            while held > cache_blocks:
                oldest = runs[0]
                drop = min(held - cache_blocks, oldest[1] - oldest[0] + 1)
                oldest[0] += drop
                held -= drop
                if oldest[0] > oldest[1]:
                    del runs[0]
            if not inside and last - start_block < cache_blocks:
                block = last + 1        # hits on the run just put in, in its own order
    return requests, volume


def _block_requests(starts, stops, object_bytes, rule, tail_bytes):
    """`_block_profile` of many short ranges as arrays, or None where these bounds do not settle it.

    A range of at most half the cache makes one request at most: from the first of its blocks that the cache does not
    hold to its last one.  A block is held when the blocks touched since it was last read, together with the range's own,
    fit the cache, and it is gone when more distinct blocks than the cache holds were touched since.  Touches bound the
    distinct blocks from above, and touches of blocks not seen before from below.
    """
    block_bytes, cache_blocks = rule.block_bytes, rule.cache_blocks
    keep = stops > starts
    first, final = starts[keep] // block_bytes, (stops[keep] - 1) // block_bytes
    ending = (object_bytes - 1) // block_bytes
    width = final - first + 1
    if not len(first) or width.max() > cache_blocks // 2 or final.max() >= ending:
        return None
    tail = tail_bytes if tail_bytes is not None else max(block_bytes, min(rule.footer_tail_cap, object_bytes // 1024))
    opening = min(ending, max(0, object_bytes - tail) // block_bytes)       # the footer's request, read before the ranges
    footer = ending - opening + 1
    if footer > cache_blocks:
        return None
    begin = footer + np.cumsum(width) - width           # position of every range's first block among all touches
    count = footer + int(width.sum())
    blocks = np.empty(count, dtype=np.int64)
    blocks[:footer] = np.arange(opening, ending + 1)
    blocks[footer:] = np.repeat(first - begin, width) + np.arange(footer, count)
    order = np.argsort(blocks, kind='stable')
    same = np.flatnonzero(blocks[order[1:]] == blocks[order[:-1]])
    before, again = order[same], order[same + 1]        # two touches of one block that follow each other
    repeats = np.zeros(count + 1, dtype=np.int64)
    repeats[again + 1] = 1
    repeats = np.cumsum(repeats)                        # touches of blocks seen before, up to a position
    owner = np.searchsorted(begin, again, side='right') - 1
    start = begin[owner]
    touched = start - before - 1
    distinct = touched - (repeats[start] - repeats[before + 1])
    held = touched + width[owner] <= cache_blocks
    if not (held | (distinct >= cache_blocks)).all():
        return None
    present = np.zeros(count, dtype=bool)
    present[again[held]] = True
    missing = np.flatnonzero(~present[footer:]) + footer
    asked, at = np.unique(np.searchsorted(begin, missing, side='right') - 1, return_index=True)
    fetched = begin[asked] + width[asked] - missing[at]
    return 1 + len(asked), object_bytes - opening * block_bytes + int(fetched.sum()) * block_bytes


def footer_requests(object_bytes, *, rule=DEFAULT_READER, tail_bytes=None):
    """The requests of reading one object's footer: the part of a read's requests that its window does not change."""
    return _block_profile((), object_bytes, rule, tail_bytes)[0]


def request_profile(starts, stops, object_bytes, *, rule=DEFAULT_READER, workers=None, tail_bytes=None,
                    prefetch=True, rows=None, partial_accumulation=False):
    """(requests, waves, request bytes, critical bytes) of one projected read of one object.

    `starts`/`stops` are the column-chunk byte ranges in reader order (row group, then
    projected column).  Mirrors storage_pricing.reader_request_profile for one footer
    request; the result feeds both the task I/O time (waves, critical bytes) and the
    request counts.
    """
    workers = rule.workers if workers is None else workers
    starts = np.asarray(starts, dtype=np.int64)
    stops = np.asarray(stops, dtype=np.int64)
    order = np.lexsort((stops, starts))
    span_starts, span_stops = _coalesce(starts[order], stops[order], rule.gap_bytes)
    volume = int((span_stops - span_starts).sum())
    if rule.uses_block_reader(volume, rows=rows, prefetch=prefetch, partial_accumulation=partial_accumulation):
        requests, total = (_block_requests(starts, stops, object_bytes, rule, tail_bytes)
                           or _block_profile(zip(starts.tolist(), stops.tolist()), object_bytes, rule, tail_bytes))
        return requests, requests, total, total
    footer_requests, footer_bytes = _block_profile((), object_bytes, rule, tail_bytes)
    # Split every coalesced span into pieces of at most `piece_bytes`.
    lengths = span_stops - span_starts
    pieces = -(-lengths // rule.piece_bytes)
    count = int(pieces.sum())
    if not count:
        return footer_requests, footer_requests, footer_bytes, footer_bytes
    owner = np.repeat(np.arange(len(lengths)), pieces)
    index = np.arange(count) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    sizes = np.minimum(rule.piece_bytes, lengths[owner] - index * rule.piece_bytes)
    waves = ceil(count / workers)
    critical = int(np.maximum.reduceat(sizes, np.arange(0, count, workers)).sum())
    return (footer_requests + count, footer_requests + waves, footer_bytes + int(sizes.sum()),
            footer_bytes + critical)


def whole_copy_requests(starts, stops, object_bytes, rows, *, partial, limit_bytes, limit_rows, piece_bytes,
                        rule=DEFAULT_READER, tail_bytes=None):
    """Requests of the executor's whole-object copy of one read, or None when it does not copy the object.

    model._whole_copy_gets for contiguous kept row groups: the gap-merged spans of the column
    chunks in pieces of `piece_bytes`, plus the footer request.  The copy needs the bytes to fit
    `limit_bytes` and, unless the read feeds an enforced partial accumulation, at most
    `limit_rows` kept rows.
    """
    starts = np.asarray(starts, dtype=np.int64)
    stops = np.asarray(stops, dtype=np.int64)
    order = np.lexsort((stops, starts))
    span_starts, span_stops = _coalesce(starts[order], stops[order], rule.gap_bytes)
    lengths = span_stops - span_starts
    volume = int(lengths.sum())
    if not volume or volume > limit_bytes or (not partial and rows > limit_rows):
        return None
    footer_requests, _ = _block_profile((), object_bytes, rule, tail_bytes)
    return footer_requests + int((-(-lengths // piece_bytes)).sum())


def whole_object_profile(object_bytes):
    """A source read without a bound range reader: one request for the whole object."""
    return 1, 1, object_bytes, object_bytes


def byte_rule_profile(read_bytes, *, rule=DEFAULT_READER):
    """(requests, waves) of reads without footer geometry (planner_v5.model._byte_rule_profile), arrays.

    Above the prefetch limit the block reader issues one request per block and one more
    for the footer, each its own wave; below it the prefetcher reads pieces in parallel.
    """
    read_bytes = np.asarray(read_bytes, dtype=np.float64)
    block = read_bytes > rule.prefetch_limit_bytes
    calls = np.ceil(read_bytes / rule.byte_rule_block_bytes)
    pieces = np.where(read_bytes > 0, np.ceil(read_bytes / rule.piece_bytes), 0.)
    return (np.where(block, calls + 1, pieces + 1),
            np.where(block, calls + 1, 1 + np.ceil(pieces / rule.workers)))


def read_bytes(overhead_bytes, group_bytes, *, column_bytes=None):
    """Bytes a bound read of selected row groups is charged (storage_pricing.read_footprint).

    Pinned rule: every non-column byte of the object plus the full compressed size of the
    row groups read.  A reader that receives the query's columns only supplies
    `column_bytes` (the compressed bytes of those columns in the row groups) instead.
    """
    return overhead_bytes + (group_bytes if column_bytes is None else column_bytes)


def read_seconds(waves, critical_bytes, physical, *, concurrent_readers=1):
    """Seconds of a source read from its request waves and the bytes on its critical path.

    `physical` holds the per-wave seconds (`t_req`) and the per-byte seconds (`beta`).
    `concurrent_readers` is the number of functions reading the same object at once;
    the pinned model does not depend on it.
    """
    return physical.t_req * waves + physical.beta * critical_bytes


# ---------------------------------------------------------------- the store of the exchange

def exchange_store_prices(rates, store=None):
    """The request rates with those of the store that holds what tasks and the client exchange (outputs, the graph,
    results): `exchange_get` and `exchange_put` per request.

    `store` gives usd per GET and per PUT; without one, exchanges are requests to the store of the source.  What a
    store charges per byte is left out: the plans of a query send the same rows whatever their numbers of parts (two
    plans of h16 R3b sent 334 and 337 MB, two of h16 R6 945 and 946 MB), so it does not tell them apart, and the
    planner knows sent rows by upper bounds only."""
    if store is None:
        return dict(rates, exchange_get=rates['s3_get'], exchange_put=rates['s3_put'])
    return dict(rates, exchange_get=store['get'], exchange_put=store['put'])


# ---------------------------------------------------------------- result delivery

@dataclass(frozen=True)
class DeliveryRule:
    """Request counts of result delivery (planner_v5.model.request_units, planner_v5.terminal_delivery).

    Pinned runtime: the client reads a materialized root result with two GETs (header and
    payload); every ready-union part costs the client a header GET and a payload GET after
    the manifest GET.  A runtime that carries a small root result in the commit sets
    `inline_result_bytes` (the client then issues no GET for such a result), and one that
    drops the per-part header GET sets `part_client_gets=1`.
    """
    materialized_client_gets: int = 2
    part_client_gets: int = 2
    inline_result_bytes: int | None = None
    manifest_fragment_bytes: int = 4096          # the fragment header a publishing task writes besides its part
    closing_parallelism: int = 16                # manifest closing reads the part headers this many at a time

    def client_gets(self, result_bytes):
        """GETs the client issues for a materialized root result of `result_bytes`."""
        if self.inline_result_bytes is not None and result_bytes <= self.inline_result_bytes:
            return 0
        return self.materialized_client_gets


DEFAULT_DELIVERY = DeliveryRule()
# The executor the time form was fitted on: the manifest carries the part references, so the client
# reads the manifest and one object per part (receipts: 10, 13 and 65 GETs for 9, 12 and 64 parts).
TIME_FORM_DELIVERY = DeliveryRule(part_client_gets=1)


def delivery_rule(constants):
    """The delivery rule the constants were fitted with."""
    return TIME_FORM_DELIVERY if time_form(constants) else DEFAULT_DELIVERY


def output_puts(output_bytes, objects, inline_output_bytes):
    """PUTs of task outputs (model.request_units): an output up to the inline size rides in the commit."""
    output_bytes = np.asarray(output_bytes, dtype=np.float64)
    inline = (inline_output_bytes > 0) & (output_bytes > 0) & (output_bytes <= inline_output_bytes)
    return np.where(inline, 0., objects)


def materialized_client(rows, width, *, constants, physical, rule=DEFAULT_DELIVERY):
    """(seconds, client GETs) of reading and decoding a materialized root result (price_materialized).

    Under the time form the client end of the latency is part of the price function
    (`answer_seconds`); the seconds here are 0 and only the GETs remain.
    """
    size = rows * width + 4096
    gets = rule.client_gets(size)
    if time_form(constants):
        return 0., gets
    return gets * physical.t_req + physical.beta * size + constants.c_row * rows * 2, gets


def ready_part_requests(part_bytes, *, multipart_threshold, multipart_part_bytes, multipart_workers,
                        rule=DEFAULT_DELIVERY, constants=None):
    """(PUTs, request waves) of a task that publishes one result part and its fragment header (arrays).

    Under the time form the part is one PUT (terminal_delivery.price): `part_bytes` is a bound of
    the result rows at the wire width and the planner has no estimate of the result size, so the
    upload parts of a part that reaches the multipart minimum are not counted.
    """
    part_bytes = np.asarray(part_bytes, dtype=np.float64)
    if time_form(constants):
        part_bytes = np.minimum(part_bytes, multipart_threshold)
    puts = np.where(part_bytes > multipart_threshold, 2 + np.ceil(part_bytes / multipart_part_bytes), 1.)
    puts = puts + (2 + ceil(rule.manifest_fragment_bytes / multipart_part_bytes)
                   if rule.manifest_fragment_bytes > multipart_threshold else 1)
    return puts, np.ceil(puts / multipart_workers)


def ready_manifest(tasks, physical, *, rule=DEFAULT_DELIVERY):
    """Closing a ready union: seconds of the manifest step and its request units (terminal_delivery.price)."""
    return dict(completion_seconds=physical.t_req * (ceil(tasks / rule.closing_parallelism) + 1),
                s3_get=tasks, s3_put=1)


def ready_client(tasks, rows, part_bytes, *, constants, physical, parallelism, rule=DEFAULT_DELIVERY):
    """(seconds, client GETs) of reading and merging a ready union of `tasks` parts (client_terms).

    The client reads the manifest, then the parts `parallelism` at a time; each part is a
    chain of `rule.part_client_gets` requests.  Merging costs N (2 + log2 P) row units.
    Under the time form the seconds are 0 (`answer_seconds` holds the client end).
    """
    chain = rule.part_client_gets
    waves = 1 + chain * ceil(tasks / parallelism)
    gets = 1 + chain * tasks
    if time_form(constants):
        return 0., gets
    seconds = constants.c_row * rows * (2 + np.log2(tasks)) + physical.t_req * waves + physical.beta * part_bytes
    return seconds, gets


# ------------------------------------------------------------------ time exchange: which queries have one

STEP_STATE_PREFIX = ('select', 'project', 'map', 'extend')


def time_exchange_position(ops):
    """Position of an `at` whose step state a time exchange can restrict to time slices, or None.

    The producers of a time exchange send the partial state of an `at` operator cut into
    time slices.  The runtime does that only when every operator before the `at` is
    row-local (select, project, map, extend): a gate, fold, join or reference lookup in
    the prefix decides over a scope the slices do not own (time_exchange.derive).  A query
    without such an `at` has no time exchange plan on any layout.
    """
    for position, op in enumerate(ops):
        if op.kind == 'at' and all(before.kind in STEP_STATE_PREFIX for before in ops[:position]):
            return position
    return None


# ---------------------------------------------------------------- many reads of one object

class ChunkSpans:
    """The gap-merged spans of several row-group sets of one object under one projection, made in one pass.

    `sets` are ascending row-group positions.  Row groups follow each other in a file, so a
    set's column chunks in file order are its groups in order, each with its chunks by offset;
    `make` returns None for an object whose chunks do not lie like that, and the caller then
    prices its sets one by one.
    """

    @classmethod
    def make(cls, start, stop, sets, gap):
        columns = start.shape[1]
        order = np.lexsort((stop, start), axis=1)
        at = np.arange(len(start))[:, None]
        start, stop = start[at, order], stop[at, order]
        flat_start, flat_stop = start.ravel(), stop.ravel()
        if (flat_stop <= flat_start).any() or (flat_start[1:] < flat_stop[:-1]).any():
            return None                      # an empty chunk, or chunks that overlap or are not in file order
        self = cls()
        sizes = np.array([len(x) for x in sets], dtype=np.int64)
        self.count = len(sets)
        self.filled = np.flatnonzero(sizes)
        groups = np.concatenate([np.asarray(sets[i], dtype=np.int64) for i in self.filled]) if len(self.filled) else np.zeros(0, dtype=np.int64)
        s, e = start[groups].ravel(), stop[groups].ravel()
        first = np.cumsum(sizes[self.filled] * columns) - sizes[self.filled] * columns     # first chunk of every set
        new = np.empty(len(s), dtype=bool)
        new[1:] = s[1:] > e[:-1] + gap
        new[first] = True
        begin = np.flatnonzero(new)
        end = np.concatenate((begin[1:], [len(s)])) - 1 if len(s) else begin
        self.lengths = e[end] - s[begin]
        self.offsets = np.searchsorted(begin, first)          # first span of every set
        self.volume = np.zeros(self.count, dtype=np.int64)
        if len(self.filled):
            self.volume[self.filled] = np.add.reduceat(self.lengths, self.offsets)
        return self

    def pieces(self, piece_bytes):
        """(pieces of every span, pieces of every set)."""
        pieces = -(-self.lengths // piece_bytes)
        total = np.zeros(self.count, dtype=np.int64)
        if len(self.filled):
            total[self.filled] = np.add.reduceat(pieces, self.offsets)
        return pieces, total

    def critical(self, pieces, total, piece_bytes, workers):
        """Per set: the sum over its waves of `workers` pieces of the largest piece."""
        result = np.zeros(self.count, dtype=np.int64)
        if not len(self.filled):
            return result
        count = int(pieces.sum())
        ends = np.cumsum(pieces)
        sizes = np.full(count, piece_bytes, dtype=np.int64)
        sizes[ends - 1] = self.lengths - (pieces - 1) * piece_bytes      # the last piece of a span holds its rest
        mine = total[self.filled]
        origin = np.cumsum(mine) - mine
        within = np.arange(count) - np.repeat(origin, mine)
        waves = np.flatnonzero(within % workers == 0)
        largest = np.maximum.reduceat(sizes, waves)
        result[self.filled] = np.add.reduceat(largest, np.searchsorted(waves, origin))
        return result


_MAKE = object()            # the caller has not made the spans


def request_profiles(start, stop, sets, object_bytes, rows, *, rule=DEFAULT_READER, workers=None, tail_bytes=None,
                     partial_accumulation=False, spans=_MAKE):
    """`request_profile` of every row-group set of one object: an array [4, set].

    `start`/`stop` are [row group, projected column] byte ranges and `rows` the rows of every set.  `spans`: their
    `ChunkSpans` when the caller has them (None for sets priced one by one).
    """
    workers = rule.workers if workers is None else workers
    one = lambda i: request_profile(start[sets[i]].ravel(), stop[sets[i]].ravel(), object_bytes, rule=rule, workers=workers,
                                    tail_bytes=tail_bytes, rows=int(rows[i]), partial_accumulation=partial_accumulation)
    if spans is _MAKE:
        spans = ChunkSpans.make(start, stop, sets, rule.gap_bytes) if len(sets) > 1 else None
    if spans is None:
        return np.array([one(i) for i in range(len(sets))], dtype=np.float64).reshape(len(sets), 4).T
    footer, footer_bytes = _block_profile((), object_bytes, rule, tail_bytes)
    pieces, total = spans.pieces(rule.piece_bytes)
    out = np.empty((4, len(sets)), dtype=np.float64)
    out[0] = footer + total
    out[1] = footer + -(-total // workers)
    out[2] = footer_bytes + spans.volume
    out[3] = footer_bytes + spans.critical(pieces, total, rule.piece_bytes, workers)
    for i in range(len(sets)):
        if rule.uses_block_reader(int(spans.volume[i]), rows=int(rows[i]), prefetch=True, partial_accumulation=partial_accumulation):
            out[:, i] = one(i)
    return out


def planned_piece_bytes(volume):
    """The request size of a copy that moves `volume` bytes (planned_reads.piece_bytes and its flowing copies), arrays."""
    from vivace.observation_exec import planned_reads as reads
    volume = np.asarray(volume, dtype=np.int64)
    size = np.clip(-(-volume // reads.PIECES), reads.PIECE_MIN, reads.PIECE_MAX)
    return np.where(volume >= reads.FLOW_BYTES, np.minimum(size, reads.PIECE_FLOWING), size)


def planned_requests(start, stop, sets, *, rule=DEFAULT_READER, spans=_MAKE):
    """The requests of every row-group set of one object when the plan names what a task reads: the spans in pieces and
    the footer beside them, and none for a set without a row group (the task leaves the object out)."""
    if spans is _MAKE:
        spans = ChunkSpans.make(start, stop, sets, rule.gap_bytes) if len(sets) > 1 else None
    if spans is not None:
        filled, total = spans.filled, np.zeros(spans.count, dtype=np.float64)
        if len(filled):
            size = np.repeat(planned_piece_bytes(spans.volume[filled]), np.diff(np.append(spans.offsets, len(spans.lengths))))
            total[filled] = 1 + np.add.reduceat(-(-spans.lengths // size), spans.offsets)
        return total
    out = []
    for groups in sets:
        a, b = start[groups].ravel(), stop[groups].ravel()
        if not len(a):
            out.append(0.)
            continue
        order = np.lexsort((b, a))
        first, last = _coalesce(a[order], b[order], rule.gap_bytes)
        lengths = last - first
        out.append(1. + float((-(-lengths // planned_piece_bytes(lengths.sum()))).sum()))
    return np.array(out, dtype=np.float64)


def whole_copies(start, stop, sets, object_bytes, rows, *, partial, limit_bytes, limit_rows, piece_bytes,
                 rule=DEFAULT_READER, tail_bytes=None, spans=_MAKE):
    """`whole_copy_requests` of every row-group set of one object (NaN where the executor does not copy it)."""
    if spans is _MAKE:
        spans = ChunkSpans.make(start, stop, sets, rule.gap_bytes) if len(sets) > 1 else None
    if spans is None:
        found = [whole_copy_requests(start[g].ravel(), stop[g].ravel(), object_bytes, int(r), partial=partial, limit_bytes=limit_bytes,
                                     limit_rows=limit_rows, piece_bytes=piece_bytes, rule=rule, tail_bytes=tail_bytes)
                 for g, r in zip(sets, rows)]
        return np.array([np.nan if x is None else x for x in found], dtype=np.float64)
    footer, _ = _block_profile((), object_bytes, rule, tail_bytes)
    total = spans.pieces(piece_bytes)[1].astype(np.float64)
    copied = (spans.volume > 0) & (spans.volume <= limit_bytes)
    if not partial:
        copied &= np.asarray(rows) <= limit_rows
    return np.where(copied, footer + total, np.nan)
