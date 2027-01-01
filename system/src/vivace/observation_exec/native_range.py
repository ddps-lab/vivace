"""Metered conditional S3 ranges over footer-bound immutable Parquet objects (ETag-pinned reads)."""

from collections import OrderedDict
from bisect import bisect_right
from concurrent.futures import Future, ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timedelta, timezone
from statistics import median
from time import monotonic, sleep, time
from types import SimpleNamespace
import io
import json
import os
import threading
import polars as pl
from .algebra import NotAdmitted
from .native import to_utc


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

HEDGE_DEFAULTS = {"floor": 0.05, "factor": 1.5, "budget": 0.25, "min_samples": 3, "drain": 0.25, "single": 0.25}


def transfer_settings(source, workers=16):
    """Shape of a source's range transfer (execution-only reader knobs):
    `prefetch_span_bytes`, the largest range of one request (256 KiB to 256 MiB;
    default 4 MiB); `prefetch_workers`, the connections (1 to 32; default the
    caller's count); `prefetch_gap_bytes`, the largest gap between needed ranges
    that one request reads through (0 to 64 MiB; default 512 KiB)."""
    source = source or {}
    span = int(source.get("prefetch_span_bytes", 4 * 1024 * 1024))
    count = int(source.get("prefetch_workers", workers))
    gap = int(source.get("prefetch_gap_bytes", 512 * 1024))
    if not (262144 <= span <= 256 * 1024 * 1024 and 1 <= count <= 32 and 0 <= gap <= 64 * 1024 * 1024):
        raise NotAdmitted("READER", "Transfer span, worker count or gap is outside its range")
    return span, count, gap


def hedge_settings(source):
    """Straggler hedging knobs from a source descriptor (execution-only reader
    knobs; `hedge=False` disables duplicates). Values are validated so a graph
    cannot turn the reader into a request storm."""
    if source is None or not source.get("hedge", True):
        return None
    out = dict(HEDGE_DEFAULTS)
    out["floor"] = float(source.get("hedge_floor_ms", HEDGE_DEFAULTS["floor"] * 1000)) / 1000
    out["factor"] = float(source.get("hedge_factor", HEDGE_DEFAULTS["factor"]))
    out["budget"] = float(source.get("hedge_budget", HEDGE_DEFAULTS["budget"]))
    out["drain"] = float(source.get("hedge_drain", HEDGE_DEFAULTS["drain"]))
    out["single"] = float(source.get("hedge_single_ms", HEDGE_DEFAULTS["single"] * 1000)) / 1000
    if not (
        0 <= out["floor"] <= 10 and 1 <= out["factor"] <= 100 and 0 <= out["budget"] <= 1
        and 0 <= out["drain"] <= 1 and 0.02 <= out["single"] <= 10
    ):
        raise NotAdmitted("READER", "Hedging knobs are outside their admitted range")
    return out


def hedged_single(call, floor):
    """One request with a fixed-floor hedge: if the first attempt has not
    returned within `floor` seconds, issue one duplicate and keep whichever
    returns first. Used for a lone request (the footer) that has no peers to
    compare against. Returns (result, duplicated)."""
    pool = ThreadPoolExecutor(max_workers=2)
    first = pool.submit(call)
    done, _ = wait([first], timeout=floor)
    if done:
        pool.shutdown(wait=False)
        return first.result(), False
    second = pool.submit(call)
    done, _ = wait([first, second], return_when=FIRST_COMPLETED)
    winner = next(iter(done))
    try:
        return winner.result(), True
    except BaseException:
        other = second if winner is first else first
        return other.result(), True
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def read_body(body, progress=None, chunk_bytes=256 * 1024):
    """Read a response body to completion; after each chunk, `progress(received,
    chunk)` reports the bytes so far, so a straggling attempt is visible while
    it runs and its prefix can be reused by a duplicate of the remainder."""
    try:
        if progress is None:
            return body.read()
        parts = []
        received = 0
        while True:
            chunk = body.read(chunk_bytes)
            if not chunk:
                break
            parts.append(chunk)
            received += len(chunk)
            progress(received, chunk)
        return b"".join(parts)
    finally:
        body.close()


class _Abandoned(Exception):
    """Raised inside a losing attempt once the other attempt has delivered the
    span, so it stops reading instead of finishing a download nobody needs."""


SILENT_SECONDS = 0.06


class HedgedTransfer:
    """Parallel conditional range reads with straggler hedging.

    Every span is requested once on the transfer pool; `fetch(span, progress)`
    returns the span's bytes and reports each chunk as it arrives. In the
    drain phase a first attempt whose remaining bytes would take too long at
    its own pace gets one duplicate on a small side pool, and the duplicate
    asks only for the bytes not yet received (same object, same ETag
    condition); its result is the first attempt's prefix plus that tail.
    Whichever attempt completes the span first is kept and the other stops at
    its next chunk. Duplicates are capped at `budget` of the span count. This
    bounds the effect of a slow S3 connection on a task without changing what
    is read.
    """

    def __init__(self, fetch, spans, *, workers, hedge=None, pool=None):
        """`pool`: the requests take their turn in this pool, after those submitted to it before (it stays open)."""
        self.fetch = fetch
        self.spans = list(spans)
        self.settings = hedge
        self.limit = int(hedge["budget"] * len(self.spans) + 0.999) if hedge else 0
        self.lock = threading.Lock()
        self.slots = {span: Future() for span in self.spans}
        self.created = monotonic()
        self.created_epoch = time()
        self.started = {}
        self.last_progress = {}
        self.first_byte = {}
        self.finished = {}
        self.progress = {}
        self.chunks = {}
        self.attempts = {span: 1 for span in self.spans}
        self.rates = []
        self.hedged = []
        self.workers = max(1, min(workers, len(self.spans)))
        self.own = pool is None
        self.pool = pool or (ThreadPoolExecutor(max_workers=self.workers) if self.spans else None)
        self.hedge_pool = None
        self._watcher = None
        for span in self.spans:
            self.pool.submit(self._attempt, span, False)

    @property
    def hedged_count(self):
        return len(self.hedged)

    def _attempt(self, span, hedge, offset=0):
        slot = self.slots[span]
        t0 = monotonic()
        if not hedge:
            with self.lock:
                self.started[span] = t0
                self.last_progress[span] = t0
                self.progress[span] = 0
                self.chunks[span] = []

        def progress(received, chunk):
            if not hedge:
                with self.lock:
                    now = monotonic()
                    self.last_progress[span] = now
                    if received == len(chunk):
                        self.first_byte[span] = now
                    self.progress[span] = received
                    self.chunks[span].append(chunk)
            if slot.done():
                raise _Abandoned()

        try:
            data = self.fetch((span[0] + offset, span[1]), progress)
        except _Abandoned:
            with self.lock:
                self.attempts[span] -= 1
            return
        except BaseException as error:
            with self.lock:
                self.attempts[span] -= 1
                if not slot.done() and self.attempts[span] == 0:
                    slot.set_exception(error)
            return
        with self.lock:
            self.attempts[span] -= 1
            if not slot.done():
                if hedge and offset:
                    # The first attempt's chunks arrive in order, so their
                    # concatenation is a prefix of the span; take exactly the
                    # bytes the duplicate did not request.
                    data = b"".join(self.chunks[span])[:offset] + data
                self.finished[span] = monotonic()
                slot.set_result(data)
                # The chunks served a duplicate's prefix; a delivered span keeps one copy of its bytes.
                self.chunks[span] = []
                if not hedge:
                    self.rates.append((monotonic() - t0) / max(1, span[1] - span[0]))

    def profile(self, detail=32):
        """Timing of the transfer's requests, for the task record.

        Offsets are seconds from the transfer's creation. `queued` is the wait
        for a pool connection, `first_chunk` the time from the request to its
        first body chunk (request latency plus up to one chunk), `body` the
        rest of the stream. A hedged span reports the instant its first
        completed attempt delivered it. `requests_ms` lists up to `detail`
        requests as [start, first chunk, done, bytes] with times in
        milliseconds from creation, in start order.
        """
        with self.lock:
            rows = sorted(
                (self.started[span] - self.created,
                 self.first_byte.get(span, self.finished.get(span)),
                 self.finished.get(span), span[1] - span[0])
                for span in self.spans if span in self.started
            )
            hedged = len(self.hedged)
        done = [(start, first - self.created, end - self.created, size)
                for start, first, end, size in rows if first is not None and end is not None]
        out = dict(begin_epoch=round(self.created_epoch, 3), requests=len(self.spans), workers=self.workers,
                   hedged=hedged, completed=len(done), bytes=sum(size for *_, size in done))
        if done:
            waits = [first - start for start, first, _, _ in done]
            bodies = [end - first for _, first, end, _ in done]
            out.update(
                queued_max_s=round(max(start for start, *_ in done), 4),
                first_chunk_median_s=round(median(waits), 4), first_chunk_max_s=round(max(waits), 4),
                body_median_s=round(median(bodies), 4), body_max_s=round(max(bodies), 4),
                request_max_s=round(max(end - start for start, _, end, _ in done), 4),
                wall_s=round(max(end for _, _, end, _ in done), 4),
                requests_ms=[[round(start * 1000), round(first * 1000), round(end * 1000), size]
                             for start, first, end, size in done[:detail]],
            )
        return out

    def tick(self):
        """Issue a duplicate for a first attempt whose remaining bytes, at the
        pace it has shown so far, would take longer than a fresh request.

        Only the drain phase is hedged: while spans are still queued, or more
        than `drain` of the pool's connections are busy, a slow attempt is the
        bandwidth being shared, and a duplicate would only add to that. Once
        the transfer is down to its last few attempts, one whose projected
        remaining time (bytes left / its own rate; a stalled attempt projects
        to infinity) exceeds `floor + factor * expected` for those bytes at the
        transfer's median pace is a slow connection. Also handle a
        connection that stops delivering chunks: a short read may have too
        few peers for the relative-rate test, or may stall on its last chunk.
        Keep the same per-transfer limit and copy only the missing suffix.

        A connection is silent once nothing has arrived for twice the
        transfer's median wait for a first chunk, at least SILENT_SECONDS.
        Shared bandwidth slows chunks down and does not stop them, so the
        silent one is replaced while others are still busy. (A lost packet
        holds a connection for 0.2 s or more; one such task in 64 set the
        time of a stage, 0.41 s against 0.24 s for the slowest other task.)
        Before any chunk has arrived there is nothing to compare with: the
        drain phase then waits 0.3 s or more, as for a single request.
        """
        if not self.settings:
            return
        with self.lock:
            if len(self.hedged) >= self.limit:
                return
            running = [span for span, t0 in self.started.items() if not self.slots[span].done()]
            queued = len(self.spans) - len(self.started)
            draining = not queued and len(running) <= max(1, int(self.workers * self.settings["drain"]))
            waits = [first - self.started[span] for span, first in self.first_byte.items()]
            if not draining and not waits:
                return
            rate = median(self.rates) if len(self.rates) >= self.settings["min_samples"] else None
            silence = max(0.3, 2 * self.settings.get("single", HEDGE_DEFAULTS["single"]))
            if waits:
                silence = min(silence, max(SILENT_SECONDS, 2 * median(waits)))
            now = monotonic()
            due = []
            for span in running:
                if span in self.hedged:
                    continue
                elapsed = now - self.started[span]
                if elapsed < self.settings["floor"]:
                    continue
                received = self.progress.get(span, 0)
                remaining = (span[1] - span[0]) - received
                if remaining <= 0:
                    continue
                if now - self.last_progress[span] >= silence:
                    due.append((span, received))
                    continue
                if rate is None or not draining:
                    continue
                if received == 0:
                    # No byte yet: judged on elapsed time against the whole
                    # span at the transfer's median pace (first-byte latency
                    # alone is not a straggler).
                    slow = elapsed > self.settings["floor"] + self.settings["factor"] * rate * remaining
                else:
                    # Pace since the first byte, so the request's own latency
                    # does not make a fresh attempt look slow.
                    streaming = now - self.first_byte.get(span, self.started[span])
                    own = received / streaming if streaming > 0 else float("inf")
                    projected = remaining / own
                    slow = projected > self.settings["floor"] + self.settings["factor"] * rate * remaining
                if slow:
                    due.append((span, received))
            due = due[: self.limit - len(self.hedged)]
            for span, _ in due:
                self.hedged.append(span)
                self.attempts[span] += 1
            if due and self.hedge_pool is None:
                self.hedge_pool = ThreadPoolExecutor(max_workers=4)
        for span, offset in due:
            self.hedge_pool.submit(self._attempt, span, True, offset)

    def done(self):
        return all(slot.done() for slot in self.slots.values())

    def completed(self, poll=0.02):
        """Yield (span, result) as first responses arrive, hedging meanwhile."""
        pending = {self.slots[span]: span for span in self.spans}
        while pending:
            finished, _ = wait(list(pending), timeout=poll, return_when=FIRST_COMPLETED)
            for slot in finished:
                span = pending.pop(slot)
                yield span, slot.result()
            if pending:
                self.tick()

    def watch(self, poll=0.02):
        """Hedge from a background thread while a reader consumes slots itself."""
        if self.settings and self._watcher is None:
            def run():
                while not self.done():
                    self.tick()
                    sleep(poll)
            self._watcher = threading.Thread(target=run, daemon=True)
            self._watcher.start()

    def close(self):
        # A losing duplicate may still be reading; it is not waited for.
        for pool in (self.pool if self.own else None, self.hedge_pool):
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        self.pool = self.hedge_pool = None


# Compressed bytes one object's prefetch may hold for a decoder that filters as it reads.
PREFETCH_MAX_BYTES = 128 * 1024 * 1024


def footer_tail_bytes(source, obj):
    """An optional, bounded read-ahead hint for the footer of this immutable file.

    A stale or missing hint may cause another conditional range read. It never
    supplies the footer contents or changes any row-group admission decision.
    """
    explicit = source.get("footer_tail_bytes")
    if explicit is not None:
        return explicit
    lengths = source.get("footer_lengths")
    digest = obj.get("footer_sha256")
    if isinstance(lengths, dict) and isinstance(digest, str):
        size = lengths.get(digest)
        if type(size) is int and 8 <= size <= min(obj["bytes"], 4 * 1024**2):
            return size
    return None


def hinted_window(obj, source, columns):
    """The byte window the plan names for this key range of a join's original input (`read_ahead`), or None."""
    from .original_scd2 import projected_columns
    from .reader_knobs import range_label
    catalog = source.get("read_ahead")
    if not isinstance(catalog, dict) or not isinstance(obj.get("key_range"), dict):
        return None
    hint = catalog.get(obj.get("sha256"))
    if (not isinstance(hint, dict) or not obj.get("footer_sha256")
            or hint.get("footer") != obj["footer_sha256"] or hint.get("size") != obj["bytes"]
            or not isinstance(hint.get("windows"), dict) or not source.get("schema_adapter")
            or hint.get("columns") != sorted(projected_columns(source, columns))):
        return None
    span = hint["windows"].get(range_label(obj["key_range"]))
    if not (isinstance(span, (list, tuple)) and len(span) == 2 and all(type(x) is int for x in span)):
        return None
    a, b = span
    return (a, b) if 4 <= a < b <= obj["bytes"] - 8 else None


class RangeFile(io.RawIOBase):
    def __init__(
        self, obj, client, block_bytes=262144, cache_blocks=32, prefetch_workers=16, hedge=None,
        tail_bytes=None, span_bytes=None, gap_bytes=512 * 1024,
    ):
        self.prefetch_workers = prefetch_workers
        # Largest range one prefetch request covers (16 blocks = 4 MiB by default),
        # and the largest gap between needed ranges it reads through.
        self.span_bytes = int(span_bytes) if span_bytes else block_bytes * 16
        self.gap_bytes = int(gap_bytes)
        # The footer grows with the row-group count, which grows with the
        # object: one block for small objects, up to 4MB for the largest, so
        # the footer of any object costs one request without over-reading.
        self.tail_bytes = (
            int(tail_bytes) if tail_bytes is not None
            else max(block_bytes, min(4 * 1024 * 1024, int(obj["bytes"]) // 1024))
        )
        self.obj, self.client = obj, client
        self.position = 0
        self.cache = OrderedDict()
        self.prefetched = []
        self.prefetched_starts = []
        self.read_ahead = None
        self._pool = None
        self._transfer = None
        self.hedge = hedge
        self.hedged = 0
        self.transfer_profile = None
        self.block_bytes = block_bytes
        self.cache_blocks = cache_blocks
        self.bytes_read = 0
        self.requests = 0
        # Use the object URI, size, ETag and footer digest to identify a source.
        if type(obj.get("bytes")) is not int or obj["bytes"] < 0 or not isinstance(obj.get("etag"), str) or not obj["etag"]:
            raise NotAdmitted(
                "NATIVE_SNAPSHOT",
                "Range reads need the object's byte length and ETag",
            )
        self.etag = obj["etag"]
        self.bucket, self.key = obj["s3_uri"][5:].split("/", 1)

    def close(self):
        self._discard_transfer()
        super().close()

    def _discard_transfer(self):
        transfer = getattr(self, "_transfer", None)
        if transfer is not None:
            for _, _, data in self.prefetched:
                if not isinstance(data, (bytes, bytearray, memoryview)):
                    try:
                        body = data.result()
                        self.bytes_read += len(body)
                    except Exception:
                        pass
                    self.requests += 1
            self._finish_transfer()
        self.prefetched = []
        self.prefetched_starts = []

    def _finish_transfer(self):
        self.transfer_profile = self._transfer.profile()
        self.hedged += self._transfer.hedged_count
        self.requests += self._transfer.hedged_count
        self._transfer.close()
        self._transfer = None
        self._pool = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        target = (
            offset
            if whence == 0
            else self.position + offset
            if whence == 1
            else self.obj["bytes"] + offset
        )
        if whence not in (0, 1, 2) or target < 0:
            raise ValueError("Invalid seek")
        self.position = target
        return target

    def read(self, size=-1):
        end = (
            self.obj["bytes"]
            if size < 0
            else min(self.obj["bytes"], self.position + size)
        )
        if self.position >= end:
            return b""
        parts = []
        while self.position < end:
            # Only the opened footer can select a data page. Until the
            # independently computed ranges match, these slots are invisible.
            index = (-1 if self.read_ahead == "pending" else
                     bisect_right(self.prefetched_starts, self.position) - 1)
            if index >= 0:
                first, last, data = self.prefetched[index]
                if not isinstance(data, (bytes, bytearray, memoryview)):
                    data = data.result()
                    self.requests += 1
                    self.bytes_read += len(data)
                    self.prefetched[index] = (first, last, data)
                if self.position < last:
                    count = min(end, last) - self.position
                    offset = self.position - first
                    parts.append(data[offset:offset+count])
                    self.position += count
                    continue
            block = self.position // self.block_bytes
            if block not in self.cache:
                a = block * self.block_bytes
                last = min((end - 1) // self.block_bytes, block + self.cache_blocks - 1)
                b = min(self.obj["bytes"], (last + 1) * self.block_bytes) - 1
                first = block
                # A read that touches the end of the object is the Parquet
                # footer: take the whole tail in one request so a footer
                # larger than one block costs one round trip, not two.
                if b == self.obj["bytes"] - 1 and self.tail_bytes > b - a + 1:
                    first = max(0, self.obj["bytes"] - self.tail_bytes) // self.block_bytes
                    a = first * self.block_bytes

                def get():
                    result = self.client.get_object(
                        Bucket=self.bucket,
                        Key=self.key,
                        Range=f"bytes={a}-{b}",
                        IfMatch=self.etag,
                    )
                    body = result["Body"]
                    try:
                        return result, body.read()
                    finally:
                        body.close()

                # A lone block read (the footer) is hedged on a fixed floor.
                if self.hedge:
                    (result, data), duplicated = hedged_single(get, self.hedge["single"])
                else:
                    (result, data), duplicated = get(), False
                if len(data) != b - a + 1 or result.get("ETag", self.etag) != self.etag:
                    raise NotAdmitted(
                        "NATIVE_SNAPSHOT", "Conditional range differs from its object"
                    )
                self.bytes_read += len(data)
                self.requests += 1 + duplicated
                self.hedged += duplicated
                for part in range(first, last + 1):
                    offset = (part - first) * self.block_bytes
                    self.cache[part] = data[offset : offset + self.block_bytes]
                while len(self.cache) > self.cache_blocks:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(block)
            data = self.cache[block]
            offset = self.position % self.block_bytes
            count = min(end - self.position, len(data) - offset)
            parts.append(data[offset : offset + count])
            self.position += count
        return b"".join(parts)

    def readinto(self, target):
        data = self.read(len(target))
        target[: len(data)] = data
        return len(data)

    def start_hint(self, obj, source, columns, max_bytes):
        """Start one bounded, conditional window while the real footer opens."""
        span = hinted_window(obj, source, columns)
        if span is None:
            return
        a, b = span
        limit = min(PREFETCH_MAX_BYTES, (self.prefetch_workers-1)*self.span_bytes)
        if max_bytes is not None:
            limit = min(limit, max_bytes)
        if b-a <= limit:
            self.prefetch([(a, b)], max_bytes=limit, pipelined=True)
            self.read_ahead = "pending"

    def start_planned(self, spans, max_bytes):
        """Ask for the spans the plan names while the footer opens; `confirm_hint` compares them with the footer's."""
        self.prefetch(spans, max_bytes=max_bytes, pipelined=True)
        if self.prefetched:
            self.read_ahead = "pending"

    def confirm_hint(self, ranges):
        """Reconcile against the ordinary decoder's exact spans, including gaps."""
        if self.read_ahead != "pending":
            return False
        actual = coalesced_spans(ranges, self.gap_bytes, self.span_bytes)
        if actual == [(a, b) for a, b, _ in self.prefetched]:
            self.read_ahead = "matched"
            return True
        self._discard_transfer()
        self.read_ahead = "discarded"
        return False

    def prefetch(self, ranges, max_bytes=PREFETCH_MAX_BYTES, gap_bytes=None, pipelined=True):
        """Request the needed ranges in parallel spans ahead of the decoder.

        The fetched spans stay in memory until the file closes, so a caller
        that filters while it decodes bounds them with `max_bytes`: above it
        nothing is prefetched and the decoder's own reads fetch block by
        block, one request at a time. `max_bytes=None` is for a caller that
        decodes every needed range into one table, which is larger than the
        compressed ranges it is decoded from.
        """
        gap_bytes = self.gap_bytes if gap_bytes is None else gap_bytes
        # Skipped column chunks leave small gaps between needed ranges. Reading
        # across a gap up to `gap_bytes` costs less than a separate request, so
        # such neighbours share one range; bytes_read counts the padding.
        spans = []
        for a, b in sorted(ranges):
            if not 0 <= a <= b <= self.obj['bytes']:
                raise NotAdmitted('NATIVE_SNAPSHOT', 'Column range is outside the immutable object')
            if a == b:
                continue
            if spans and a <= spans[-1][1] + gap_bytes:
                spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
            else:
                spans.append((a, b))
        if not spans or (max_bytes is not None and sum(b-a for a,b in spans) > max_bytes):
            return
        limit = self.span_bytes
        spans = [(x, min(x+limit,b)) for a,b in spans for x in range(a,b,limit)]

        def fetch(span, progress=None):
            a, stop = span
            b = stop - 1
            response = self.client.get_object(
                Bucket=self.bucket,
                Key=self.key,
                Range=f"bytes={a}-{b}",
                IfMatch=self.etag,
            )
            data = read_body(response["Body"], progress)
            if len(data) != b - a + 1 or response.get("ETag", self.etag) != self.etag:
                raise NotAdmitted(
                    "NATIVE_SNAPSHOT", "Prefetched range differs from its object"
                )
            return data

        # Column-chunk spans are independent immutable ranges; fetch them with
        # enough connections to use the function's network bandwidth, and let
        # the Parquet reader consume early spans while later ones download.
        # A straggling request is hedged (HedgedTransfer) so one slow
        # connection does not hold the task at the stage barrier.
        self._transfer = HedgedTransfer(fetch, spans, workers=self.prefetch_workers, hedge=self.hedge)
        self._pool = self._transfer.pool
        self.prefetched = [(a, b, self._transfer.slots[(a, b)]) for a, b in spans]
        self.prefetched_starts = [a for a, _, _ in self.prefetched]
        if pipelined:
            self._transfer.watch()
        else:
            self.resolve_prefetch()

    def resolve_prefetch(self):
        """Finish every outstanding transfer before decoding.

        Heavy per-batch kernels contend with download threads on the function's
        few vCPUs; an eager reader takes the bytes first, then decodes.
        """
        if self._transfer is None:
            return
        resolved = []
        for span, _ in self._transfer.completed():
            pass
        for a, b, data in self.prefetched:
            if not isinstance(data, (bytes, bytearray, memoryview)):
                data = data.result()
                self.requests += 1
                self.bytes_read += len(data)
            resolved.append((a, b, data))
        self.prefetched = resolved
        self._finish_transfer()


def cohort_predicate(pk_columns, keys):
    """One membership test over the cohort instead of one equality per key.

    The exact string identity of every key column is preserved: columns are cast
    to their text form and, for composite keys, joined with a separator that the
    identity strings never contain, then tested with a hashed `is_in`.
    """
    if not keys:
        return pl.lit(False)
    if len(pk_columns) == 1:
        column = pk_columns[0]
        return pl.col(column).cast(pl.String).is_in([str(k[column]) for k in keys])
    joined = pl.concat_str([pl.col(c).cast(pl.String) for c in pk_columns], separator="\x1f")
    return joined.is_in(["\x1f".join(str(k[c]) for c in pk_columns) for k in keys])


def selected_keys(query):
    def keys(e):
        if e.op == "lit" and e.args[0] is False:
            return set()
        if (
            e.op == "eq"
            and e.args[0].op == "field"
            and e.args[0].args == ("key",)
            and e.args[1].op == "lit"
        ):
            return {e.args[1].args[0]}
        if e.op in ("and", "or"):
            a, b = map(keys, e.args)
            if e.op == "and":
                return b if a is None else a if b is None else a & b
            return None if a is None or b is None else a | b
        return None

    result = None
    for op in query.ops:
        if op.kind == "project":
            continue
        if op.kind != "select":
            break
        found = keys(op.expression)
        if found is not None:
            result = found if result is None else result & found
    if result is None:
        return None
    try:
        parsed = [json.loads(k) for k in result]
        return parsed if all(isinstance(k, dict) for k in parsed) else None
    except (ValueError, TypeError):
        return None


def bucket_metadata(obj):
    """Read hash-bucket metadata for a bucket-sorted object."""
    meta = obj.get('pk_bucket_index')
    if meta is None:
        legacy = obj.get('range_certificate') or {}
        meta = {k: legacy[k] for k in ('bucket_row_group_index', 'pk_bucket_modulus') if k in legacy}
    return meta


def _known_value(parquet, kept, source, projection, columns, descriptor):
    """Physical value column if its validity bitmap is provably constant.

    Never elide floats: a non-null value could still be NaN or infinite,
    which the reader must reject. The caller rules out other uses of the
    column, including key, group, sentinel and attribute bindings.
    """
    import pyarrow as pa
    from .key_ranges import non_null_columns
    from .original_scd2 import projected_columns

    value = source['value_column']
    if source.get('schema_adapter'):
        if projection is None or value != 'value':
            return None
        other = projected_columns(source, [k for k in projection if k != value])
        dropped = set(columns) - set(other)
        if len(dropped) != 1:
            return None
        value, = dropped
    if value not in columns or (descriptor and value in descriptor['columns']):
        return None
    if value not in non_null_columns(parquet.metadata, kept, [value]):
        return None
    dtype = parquet.schema_arrow.field(value).type
    if pa.types.is_integer(dtype) or (not source.get('schema_adapter') and pa.types.is_decimal128(dtype)):
        return value
    return None


def open_parquet_object(
    obj, source, *, client, columns, keys=None, pipelined_prefetch=True, prefetch_workers=16,
    start_transfer=True, project=False, prefetch_max_bytes=PREFETCH_MAX_BYTES, count_presence=False, want_ranges=False,
):
    """Read the footer, choose row groups, and start the column-chunk transfer.

    Opening is separate from decoding so a task with several certified objects
    (carry-in plus in-range) can have every transfer in flight while it decodes
    one object at a time; the decoder stays single-threaded and in order.

    `project`: an adapted source reads the physical columns of the requested
    logical columns only (`handle.projection` names them for the adapter).
    Without it an adapted source reads every physical column of its relation.

    `prefetch_max_bytes`: the bound of RangeFile.prefetch for this object;
    None when the caller decodes the kept row groups into one table.
    """
    import pyarrow.parquet as pq
    from time import perf_counter
    from .planned_reads import of as planned_read
    planned = planned_read(obj)         # (row groups, byte spans) the plan names for this object
    span_bytes, prefetch_workers, gap_bytes = transfer_settings(source, prefetch_workers)
    file = (
        RangeFile(
            obj, client, prefetch_workers=prefetch_workers, hedge=hedge_settings(source),
            tail_bytes=footer_tail_bytes(source, obj), span_bytes=span_bytes, gap_bytes=gap_bytes,
        )
        if client is not None
        else open(obj["local_path"], "rb")
    )
    try:
        opened_at = perf_counter()
        if client is not None and start_transfer and planned is not None and planned[1]:
            file.start_planned(planned[1], prefetch_max_bytes)
        elif (client is not None and start_transfer and project and keys is None
                and obj is source and source.get("read_ahead")):
            file.start_hint(obj, source, columns, prefetch_max_bytes)
        parquet = pq.ParquetFile(file)
        footer_seconds = perf_counter() - opened_at
        footer_requests = file.requests if client is not None else 0
        piece = obj.get('row_group_range')
        if piece is not None and (
            piece.get('total') != parquet.num_row_groups
            or any(not isinstance(piece.get(k), int) or isinstance(piece[k], bool) for k in ('start','stop','total'))
            or not 0 <= piece['start'] <= piece['stop'] <= parquet.num_row_groups
        ):
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Row-group piece differs from actual immutable footer')
        names = parquet.schema_arrow.names
        from .original_scd2 import OPEN_END_US
        from .row_group_time import int64_bounds, overlaps
        from .key_ranges import range_descriptor, range_group_selector
        descriptor = range_descriptor(obj, source)
        from .planned_reads import object_columns
        columns, projection = object_columns(source, columns, keys, project)
        if descriptor is not None:
            columns = list(dict.fromkeys([*columns, *descriptor['columns']]))
        columns = [c for c in columns if c in names]
        if planned is None:
            key_group_possible = range_group_selector(obj, source, parquet, file, remote=client is not None)
        else:
            # The planner chose the row groups by this footer's bounds: the footer is the one it read.
            from .key_ranges import check_footer_identity
            check_footer_identity(obj, parquet, file, remote=client is not None)
            if planned[0] and planned[0][-1] >= parquet.num_row_groups:
                raise NotAdmitted('SOURCE_OWNERSHIP', 'A planned row group is not in the immutable footer')
        bucket_meta = bucket_metadata(obj)
        bucket_index = bucket_meta.get('bucket_row_group_index')
        if bucket_index is not None:
            if ((bucket_index.get('source_sha256') is not None
                 and bucket_index.get('source_sha256') != obj.get('sha256'))
                or (bucket_index.get('source_footer_sha256') is not None
                    and bucket_index.get('source_footer_sha256') != obj.get('footer_sha256'))
                or bucket_index.get('source_bytes')!=obj['bytes']
                or bucket_index.get('modulus')!=bucket_meta.get('pk_bucket_modulus')
                or len(bucket_index.get('bounds',[]))!=parquet.num_row_groups
                or bucket_index.get('row_counts')!=[parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)]):
                raise NotAdmitted('NATIVE_INDEX','Bucket index differs from its input object')
        start, end = to_utc(source["start"]), to_utc(source["end"])
        # The bucket metadata records a page_id -> pk_bucket relation.
        # A finite key predicate also constrains that physical bucket column.
        # Raw page_id min/max alone is weak for a file sorted by hash buckets.
        key_buckets = None
        modulus = bucket_meta.get("pk_bucket_modulus")
        if keys is not None and modulus and "page_id" in source["pk_columns"]:
            try:
                key_buckets = {int(key["page_id"]) % int(modulus) for key in keys}
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                pass
        kept = []
        index = {name: j for j, name in enumerate(names)}
        metadata = parquet.metadata
        # physical_columns already validates the certified schema adapter.
        # Its endpoint columns are the ones recorded by the v5 sidecar; the
        # reader uses the existing footer directly, without fetching a sidecar.
        original_window = None
        if source.get('schema_adapter'):
            original_window = (
                (start - EPOCH) // timedelta(microseconds=1),
                (end - EPOCH) // timedelta(microseconds=1),
            )
        original_indices = index.get('sys_start'), index.get('sys_end')
        time_pruned = 0
        # Time bounds are compared on the columns' raw epoch integers (the
        # statistics' physical values) when From/To are INT64 timestamps, so
        # no datetime is built per row group; the window is converted once to
        # the column unit, rounded outward, which keeps every comparison exact.
        raw_bounds = {}
        for name, bound, outward in (("From", end, "ceil"), ("To", start, "floor")):
            if name not in index:
                continue
            field = parquet.schema_arrow.field(name).type
            unit = getattr(field, "unit", None)
            if str(field).startswith("timestamp") and unit in ("s", "ms", "us", "ns"):
                micros = (bound - EPOCH) // timedelta(microseconds=1)
                scale = {"s": -1_000_000, "ms": -1_000, "us": 1, "ns": 1_000}[unit]
                if scale > 0:
                    raw_bounds[name] = micros * scale
                else:
                    q, r = divmod(micros, -scale)
                    raw_bounds[name] = q + (1 if (outward == "ceil" and r) else 0)

        def stats(group, i, name):
            j = index.get(name)
            if j is None:
                return None
            s = group.column(j).statistics
            if s and s.has_min_max:return s
            if name=='pk_bucket' and bucket_index is not None:
                lo,hi=bucket_index['bounds'][i]
                if not 0<=lo<=hi<bucket_index['modulus']:
                    raise NotAdmitted('NATIVE_INDEX','Invalid bucket bounds')
                return SimpleNamespace(min=lo,max=hi)
            return None

        for i in range(parquet.num_row_groups) if planned is None else ():
            if piece is not None and not piece['start'] <= i < piece['stop']:
                continue
            if not key_group_possible(i):
                continue
            group = metadata.row_group(i)
            low, high = stats(group, i, "From"), stats(group, i, "To")
            if key_buckets is not None:
                bucket_stats = stats(group, i, "pk_bucket")
                if bucket_stats and not any(
                    bucket_stats.min <= b <= bucket_stats.max for b in key_buckets
                ):
                    continue
            if original_window is not None:
                bounds = int64_bounds(group, *original_indices, open_end=OPEN_END_US)
                if group.num_rows == 0 or not overlaps(bounds, *original_window):
                    time_pruned += 1
                    continue
            elif low:
                if "From" in raw_bounds and group.column(index["From"]).physical_type == "INT64":
                    if low.min_raw >= raw_bounds["From"]:
                        time_pruned += 1
                        continue
                elif low.min.replace(tzinfo=low.min.tzinfo or timezone.utc) >= end:
                    time_pruned += 1
                    continue
            if original_window is None and high:
                if "To" in raw_bounds and group.column(index["To"]).physical_type == "INT64":
                    if high.max_raw <= raw_bounds["To"]:
                        time_pruned += 1
                        continue
                elif high.max.replace(tzinfo=high.max.tzinfo or timezone.utc) <= start:
                    time_pruned += 1
                    continue
            if keys is not None and not source.get("schema_adapter"):
                possible = False
                for key in keys:
                    match = True
                    for name in source["pk_columns"]:
                        s = stats(group, i, name)
                        if s:
                            value = key[name]
                            try:
                                value = type(s.min)(value)
                            except (TypeError, ValueError):
                                pass
                            if value < s.min or value > s.max:
                                match = False
                                break
                    if match:
                        possible = True
                        break
                if not possible:
                    continue
            bucket = source.get("pk_bucket_partition")
            if (
                bucket
                and bucket_meta.get("pk_bucket_modulus")
                == bucket["bucket_count"]
            ):
                s = stats(group, i, "pk_bucket")
                m, p, j = bucket["bucket_count"], bucket["parts"], bucket["part"]
                lo = (j * m + p - 1) // p
                hi = ((j + 1) * m + p - 1) // p
                if s and (s.max < lo or s.min >= hi):
                    continue
            kept.append(i)
        if planned is not None:
            kept = [i for i in planned[0] if piece is None or piece['start'] <= i < piece['stop']]
        known_value = _known_value(parquet, kept, source, projection, columns, descriptor) if count_presence else None
        if known_value is not None:
            columns = [name for name in columns if name != known_value]
            if projection is not None:
                projection = [name for name in projection if name != source['value_column']]
        if client is not None or planned is not None or want_ranges:
            ranges = []
            for i in kept:
                for name in columns:
                    chunk = metadata.row_group(i).column(index[name])
                    a = min(
                        v
                        for v in (chunk.dictionary_page_offset, chunk.data_page_offset)
                        if v is not None and v >= 0
                    )
                    ranges.append((a, a + chunk.total_compressed_size))
        else:
            ranges = []
        handle = SimpleNamespace(
            obj=obj, source=source, client=client, file=file, parquet=parquet,
            kept=kept, columns=columns, projection=projection, names=names, start=start, end=end,
            known_value=known_value,
            row_groups_pruned=time_pruned,
            eager=not pipelined_prefetch, ranges=ranges,
            needed_bytes=sum(b - a for a, b in ranges), prefetch_max_bytes=prefetch_max_bytes,
            footer_seconds=footer_seconds, footer_requests=footer_requests,
            select_seconds=perf_counter() - opened_at - footer_seconds,
        )
        # Every decoded batch is checked against the dataset's declared value widths.
        from .width_contracts import WidthGuard
        handle.width_guard = WidthGuard(source.get('dataset'))
        if client is not None and start_transfer and not file.confirm_hint(ranges):
            start_range_transfer(handle)
        return handle
    except BaseException:
        file.close()
        raise


def width_metrics(handle):
    """Return the reader's check of the declared column widths."""
    guard = getattr(handle, 'width_guard', None)
    record = guard.metrics() if guard is not None else None
    return {'source_width_contract': record} if record else {}


def footer_binding_metrics(handle):
    """Read-setup detail, already included in the parent read timer."""
    from .key_ranges import BINDING_KIND, INDEX_KIND, prefix_rule_of
    footer=(handle.obj.get('key_range') or {}).get('footer') or {}
    kind=footer.get('kind') if isinstance(footer,dict) else None
    return dict(source_footer_seconds=handle.footer_seconds,
                source_footer_requests=handle.footer_requests,
                source_row_group_binding_seconds=handle.select_seconds,
                source_row_group_binding={BINDING_KIND:'footer_v1',INDEX_KIND:'footer_index'}.get(kind,'none'),
                # The footer key-bound rule the row-group selection used (leading or constant_prefix).
                source_key_bound_rule=prefix_rule_of(footer) if kind in (BINDING_KIND,INDEX_KIND) else None)


def start_range_transfer(handle):
    """Begin the column-chunk transfer of an opened object in the background;
    an eager handle waits for its own bytes just before decoding."""
    handle.file.prefetch(handle.ranges, max_bytes=getattr(handle, 'prefetch_max_bytes', PREFETCH_MAX_BYTES),
                         pipelined=True)


def download_object(obj, client, path, *, workers=16, part_bytes=8 * 1024 * 1024):
    """Copy an immutable object to a local file with parallel conditional range
    reads (the same ETag as column-range reads); returns request count."""
    etag = obj["etag"]
    bucket, key = obj["s3_uri"][5:].split("/", 1)
    size = int(obj["bytes"])
    spans = [(a, min(a + part_bytes, size)) for a in range(0, size, part_bytes)]

    def fetch(span):
        a, stop = span
        response = client.get_object(Bucket=bucket, Key=key, Range=f"bytes={a}-{stop - 1}", IfMatch=etag)
        body = response["Body"]
        try:
            data = body.read()
        finally:
            body.close()
        if len(data) != stop - a or response.get("ETag", etag) != etag:
            raise NotAdmitted("NATIVE_SNAPSHOT", "Downloaded range differs from its object")
        return a, data

    with open(path, "wb") as out:
        out.truncate(size)
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(spans)))) as pool:
            for a, data in pool.map(fetch, spans):
                out.seek(a)
                out.write(data)
    return len(spans)


def download_ranges(obj, client, path, spans, *, workers=16, extra=(), hedge=None, profile=None, footer=None, landed=None, pool=None):
    """Write the given byte spans of an immutable object into a sparse local
    file of the object's full size (same conditional range reads, same ETag).
    `extra` are (offset, bytes) pairs already in hand (e.g. the cached footer).
    Straggling requests are hedged per `hedge` (see HedgedTransfer).
    A `profile` dict receives the transfer's request timing and the seconds
    spent writing the copy. `footer`: one more range, asked for at the same
    time in a thread of its own; it is short, so its pace says nothing about
    a slow data request, and it has the duplicate rule of a lone request.
    `landed(a, b)` is called once the bytes of a range are in the copy, from
    the thread that wrote them: a reader may use them while others arrive.
    `pool`: the pool in which the spans' requests wait for their turn.
    Returns (request count including duplicates, bytes transferred, duplicates)."""
    etag = obj["etag"]
    bucket, key = obj["s3_uri"][5:].split("/", 1)
    size = int(obj["bytes"])

    def fetch(span, progress=None):
        a, stop = span
        response = client.get_object(Bucket=bucket, Key=key, Range=f"bytes={a}-{stop - 1}", IfMatch=etag)
        data = read_body(response["Body"], progress)
        if len(data) != stop - a or response.get("ETag", etag) != etag:
            raise NotAdmitted("NATIVE_SNAPSHOT", "Downloaded range differs from its object")
        return data

    transferred = 0
    hedged = 0
    writing = 0.0
    lone = None
    with open(path, "wb", buffering=0) as out:
        out.truncate(size)

        def write(offset, data):
            left, at = memoryview(data), offset
            while left:
                count = os.pwrite(out.fileno(), left, at)
                left, at = left[count:], at + count
            if landed is not None:
                landed(offset, offset + len(data))

        def tail_end():
            data, again = hedged_single(lambda: fetch(footer), hedge["single"]) if hedge else (fetch(footer), False)
            write(footer[0], data)
            return data, again
        try:
            if footer is not None:
                lone = ThreadPoolExecutor(max_workers=1)
                tail = lone.submit(tail_end)
            for offset, data in extra:
                write(offset, data)
            if spans:
                transfer = HedgedTransfer(fetch, spans, workers=workers, hedge=hedge, pool=pool)
                try:
                    for (a, _), data in transfer.completed():
                        wrote_at = monotonic()
                        write(a, data)
                        writing += monotonic() - wrote_at
                        transferred += len(data)
                finally:
                    hedged = transfer.hedged_count
                    if profile is not None:
                        profile.update(transfer.profile(), write_s=round(writing, 4))
                    transfer.close()
            if lone is not None:
                data, again = tail.result()
                transferred += len(data)
                hedged += bool(again)
        finally:
            if lone is not None:
                lone.shutdown(wait=True)        # its thread writes to the file that this block closes
    return len(spans) + (footer is not None) + hedged, transferred, hedged


def coalesced_spans(ranges, gap_bytes=512 * 1024, limit=16 * 262144):
    """Sorted, gap-merged, size-limited spans for a list of byte ranges."""
    spans = []
    for a, b in sorted(ranges):
        if a == b:
            continue
        if spans and a <= spans[-1][1] + gap_bytes:
            spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
        else:
            spans.append((a, b))
    return [(x, min(x + limit, b)) for a, b in spans for x in range(a, b, limit)]


def decode_parquet_object(handle, *, keys=None, transform=None, batch_rows=131072, observe=None):
    """Decode an opened object's kept row groups; closes the handle.

    `observe` sees every decoded raw batch (physical columns) before any
    filter or adapter, in stream order (the chunk contract's order check).
    """
    obj, source, client, file, parquet = (
        handle.obj, handle.source, handle.client, handle.file, handle.parquet
    )
    width_guard = getattr(handle, 'width_guard', None)
    if width_guard is not None:
        downstream_observe = observe

        def observe(frame):
            width_guard.observe(frame)
            if downstream_observe is not None:
                downstream_observe(frame)
    kept, columns, names, start, end = (
        handle.kept, handle.columns, handle.names, handle.start, handle.end
    )
    projection = getattr(handle, 'projection', None)
    measured = {}
    try:
        if client is not None and handle.eager:
            file.resolve_prefetch()
        from .key_ranges import range_descriptor, filter_key_range
        from .original_scd2 import adapter_relation, adapt_original
        descriptor = range_descriptor(obj, source)
        if descriptor is not None or adapter_relation(source) is not None:
            downstream_transform = transform
            def transform(frame):
                frame = adapt_original(filter_key_range(frame, descriptor), source, projection)
                frame = frame.filter((pl.col('From') < end) & (pl.col('To') > start))
                if keys is not None:
                    frame = frame.filter(cohort_predicate(source['pk_columns'], keys)) if keys else frame.head(0)
                return downstream_transform(frame) if downstream_transform is not None else frame
        if transform is None and keys is not None:
            # A small key cohort can intersect every broad footer range. Filter
            # decoded batches before retaining frames, including across carry
            # objects; never materialize the full object just to discard it.
            def transform(frame):
                frame=frame.filter((pl.col('From')<end)&(pl.col('To')>start))
                if not keys:
                    return frame.head(0)
                return frame.filter(cohort_predicate(source['pk_columns'], keys))
        if transform is not None:
            parts = []
            loaded = 0
            for batch in parquet.iter_batches(
                batch_size=batch_rows,
                row_groups=kept,
                columns=columns,
                use_threads=bool(source.get("arrow_threads", True)),
            ):
                part = pl.from_arrow(batch, rechunk=False)
                if observe is not None:
                    observe(part)
                loaded += part.height
                parts.append(transform(part))
            if not parts:
                parts = [
                    transform(
                        pl.from_arrow(parquet.read_row_groups([], columns=columns))
                    )
                ]
            frame = pl.concat(parts, how="vertical_relaxed")
            measured.update({
                **footer_binding_metrics(handle),
                **width_metrics(handle),
                "rows_loaded": loaded,
                "rows_after_scope": frame.height,
                "source_row_groups": parquet.num_row_groups,
                "source_row_groups_read": len(kept),
                "source_row_groups_pruned": getattr(handle, 'row_groups_pruned', 0),
                "native_source_bytes": file.bytes_read if client is not None else 0,
                "native_source_gets": file.requests if client is not None else 0,
                "native_hedged_gets": file.hedged if client is not None else 0,
            })
            return frame, measured
        table = parquet.read_row_groups(kept, columns=columns, use_threads=bool(source.get("arrow_threads", True)))
        frame = pl.from_arrow(table, rechunk=False)
        if observe is not None:
            observe(frame)
        loaded_rows = frame.height
        frame = frame.filter((pl.col("From") < end) & (pl.col("To") > start))
        if keys is not None:
            frame = frame.filter(cohort_predicate(source["pk_columns"], keys)) if keys else frame.head(0)
        bucket = source.get("pk_bucket_partition")
        if bucket:
            frame = frame.filter(
                (
                    (
                        pl.col(bucket["pk_column"]).cast(pl.Int64)
                        % bucket["bucket_count"]
                    )
                    * bucket["parts"]
                    // bucket["bucket_count"]
                )
                == bucket["part"]
            )
        measured.update({
            **footer_binding_metrics(handle),
            **width_metrics(handle),
            "rows_loaded": loaded_rows,
            "rows_after_scope": frame.height,
            "source_row_groups": parquet.num_row_groups,
            "source_row_groups_read": len(kept),
            "source_row_groups_pruned": getattr(handle, 'row_groups_pruned', 0),
            "native_source_bytes": file.bytes_read if client is not None else 0,
            "native_source_gets": file.requests if client is not None else 0,
            "native_hedged_gets": file.hedged if client is not None else 0,
        })
        return frame, measured
    finally:
        file.close()
        # A pipelined transfer is closed with the file; its profile exists from then on.
        if measured and getattr(file, 'transfer_profile', None):
            measured["native_transfer_profile"] = file.transfer_profile


def read_parquet_object(
    obj, source, *, client, columns, keys=None, transform=None, batch_rows=131072, pipelined_prefetch=True
):
    handle = open_parquet_object(
        obj, source, client=client, columns=columns, keys=keys, pipelined_prefetch=pipelined_prefetch
    )
    return decode_parquet_object(handle, keys=keys, transform=transform, batch_rows=batch_rows)
