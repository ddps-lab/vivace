"""Bounded object concurrency and opt-in request-wave pricing."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import ceil

READER_PARALLELISM = 8
KEY_READER_PARALLELISM = 16
WRITER_PARALLELISM = 16
# Concurrency for actual object reads and writes. The planner uses the request-wave widths above for
# estimates.
RUNTIME_READER_PARALLELISM = 32
RUNTIME_KEY_READER_PARALLELISM = 32
RUNTIME_WRITER_PARALLELISM = 32


# A delayed exchange request can issue a duplicate after the configured threshold. Both attempts are
# counted for billing.
HEDGE_STALL_SECONDS = {'get': 0.40, 'put': 0.80}
HEDGE_FLOOR_SECONDS = {'get': 0.15, 'put': 0.30}
HEDGE_MEDIAN_FACTOR = {'get': 3.0, 'put': 4.0}
HEDGE_FLOOR_READINGS = 3
HEDGE_MIN_BYTES_PER_SECOND = 20 * 1024 * 1024
HEDGE_MIN_SAMPLES = 3
HEDGE_BUDGET_FIXED = 4
HEDGE_BUDGET_SHARE = 0.1
_HEDGE_POOL = {'pool': None}

# Stream bytes into one PUT when possible. Multipart writes buffer each part until it is ready to send.
MULTIPART_MIN_BYTES = 16 * 1024 * 1024
MULTIPART_PART_BYTES = 8 * 1024 * 1024
MULTIPART_PART_WORKERS = 8
_PART_POOL = {'pool': None}


def _hedge_pool():
    if _HEDGE_POOL['pool'] is None:
        _HEDGE_POOL['pool'] = ThreadPoolExecutor(max_workers=64, thread_name_prefix='vivace-s3')
    return _HEDGE_POOL['pool']


def part_pool():
    """The process pool that sends multipart parts (its tasks wait on the hedge pool's requests)."""
    if _PART_POOL['pool'] is None:
        _PART_POOL['pool'] = ThreadPoolExecutor(max_workers=MULTIPART_PART_WORKERS, thread_name_prefix='vivace-part')
    return _PART_POOL['pool']


class RequestLog:
    """Per-invocation S3 request records: kind, seconds, SDK attempts, bytes, hedge outcome.

    `summary(since)` is the compact record a task commit carries (s3_requests).
    """

    def __init__(self, *, hedge=True):
        from threading import Lock
        self.hedge = hedge
        self.records = []
        self.hedges = 0
        self._lock = Lock()

    def mark(self):
        with self._lock:
            return len(self.records)

    def floor(self, kind, size):
        with self._lock:
            done = sorted(r[1] for r in self.records if r[0] == kind)
        floor = max(HEDGE_FLOOR_SECONDS[kind], (size or 0) / HEDGE_MIN_BYTES_PER_SECOND)
        if len(done) >= HEDGE_MIN_SAMPLES:
            floor = max(floor, HEDGE_MEDIAN_FACTOR[kind] * done[len(done) // 2])
        return floor

    def take_hedge(self):
        with self._lock:
            if not self.hedge or self.hedges >= HEDGE_BUDGET_FIXED + HEDGE_BUDGET_SHARE * len(self.records):
                return False
            self.hedges += 1
            return True

    def record(self, kind, seconds, attempts, size, hedged=False, duplicate_won=False, stalled=False):
        with self._lock:
            self.records.append((kind, seconds, attempts, size, hedged, duplicate_won, stalled))

    def summary(self, since=0):
        with self._lock:
            rows = self.records[since:]
        out = {}
        for kind in sorted({r[0] for r in rows}):
            mine = [r for r in rows if r[0] == kind]
            seconds = sorted(r[1] for r in mine)
            out[kind] = dict(n=len(mine), seconds_sum=round(sum(seconds), 4),
                             seconds_median=round(seconds[len(seconds) // 2], 4), seconds_max=round(seconds[-1], 4),
                             bytes=sum(r[3] or 0 for r in mine), retries=sum(max(0, r[2] - 1) for r in mine),
                             hedged=sum(1 for r in mine if r[4]), duplicate_won=sum(1 for r in mine if r[5]),
                             stall_hedged=sum(1 for r in mine if r[6]))
        slowest = sorted(rows, key=lambda r: -r[1])[:3]
        if slowest:
            out['slowest'] = [[r[0], round(r[1], 4), r[3], r[2], int(r[4]), int(r[5])] for r in slowest]
        return out


def timed_request(log, kind, size, call, *, hedge=True):
    """Run `call()` -> (value, SDK attempts), hedged once past the log's floor; record it; return value.

    `hedge=False` records the request without a duplicate (a request that is
    not idempotent, such as starting or completing a multipart upload).
    """
    from concurrent.futures import FIRST_COMPLETED, wait
    from time import perf_counter
    from .aws_meter import AwsMeter, request_scope
    origin = AwsMeter.current

    def owned_call(duplicate=False):
        with request_scope(origin, duplicate=duplicate):
            return call()

    began = perf_counter()
    if log is None:
        return call()[0]
    if not log.hedge or not hedge:
        value, attempts = call()
        log.record(kind, perf_counter() - began, attempts, size)
        return value
    pool = _hedge_pool()
    first = pool.submit(owned_call)
    done, waited = False, 0.0
    for _ in range(HEDGE_FLOOR_READINGS):
        floor = log.floor(kind, size)
        if floor <= waited:
            break
        if wait([first], timeout=floor - waited)[0]:
            done = True
            break
        waited = floor
    stalled = False
    if not done and not log.take_hedge():
        # The budget is spent: the request waits on, and is duplicated all the same once it has stalled.
        stall = max(HEDGE_STALL_SECONDS[kind], 2 * (size or 0) / HEDGE_MIN_BYTES_PER_SECOND)
        done = bool(wait([first], timeout=max(0.0, stall - (perf_counter() - began)))[0])
        stalled = not done
    if done:
        value, attempts = first.result()
        log.record(kind, perf_counter() - began, attempts, size)
        return value
    second = pool.submit(owned_call, True)
    done, _ = wait([first, second], return_when=FIRST_COMPLETED)
    winner = next(iter(done))
    try:
        value, attempts = winner.result()
    except BaseException:
        winner = second if winner is first else first
        value, attempts = winner.result()
    # The losing request finishes (or fails) on its own; the bytes it writes are identical.
    log.record(kind, perf_counter() - began, attempts, size, hedged=True, duplicate_won=winner is second, stalled=stalled)
    return value


def read_exact_range(store, reference, start, stop, digest):
    """Read a half-open byte range of an immutable exchange object and verify its contents."""
    from hashlib import sha256
    from .algebra import NotAdmitted
    # A null object size (a message header naming its payload inside a pack
    # that was still being written) bounds the range by its digest alone.
    total = reference['bytes']
    if (type(start) is not int or type(stop) is not int
            or not 0 <= start < stop or total is not None and stop > total):
        raise NotAdmitted('KEY_EXCHANGE_OFFSET', 'Range lies outside the committed object')
    if getattr(store, 'client', None) is not None:
        def call():
            response = store.client.get_object(Bucket=store.bucket, Key=store.key(reference['key']),
                                               Range=f'bytes={start}-{stop - 1}')
            body = response['Body']
            try:
                data = body.read()
            finally:
                body.close()
            expected = f"bytes {start}-{stop - 1}/"
            returned = response.get('ContentRange', expected + str(total))
            if not returned.startswith(expected) or total is not None and returned != expected + str(total):
                raise NotAdmitted('KEY_EXCHANGE_OFFSET', 'Object store returned a different byte range')
            from .s3_store import _attempts
            return data, _attempts(response)
        data = timed_request(getattr(store, 'requests', None), 'get', stop - start, call)
    else:
        with store.path(reference['key']).open('rb') as handle:
            handle.seek(start)
            data = handle.read(stop - start)
    # A null digest leaves verification to the caller (graph_parts.stage_frames
    # checks every frame of the block against the approved index).
    if len(data) != stop - start or digest is not None and sha256(data).hexdigest() != digest:
        raise NotAdmitted('OBJECT_DIGEST', 'Exchange span differs from its committed digest')
    return data


def ordered_map(function, items, max_workers):
    """Keep at most max_workers submitted objects and preserve input order."""
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError('Positive object I/O parallelism required')
    if max_workers == 1:
        yield from map(function, items)
        return
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending = deque()
        for _ in range(max_workers):
            try: pending.append(pool.submit(function, next(iterator)))
            except StopIteration: break
        while pending:
            yield pending.popleft().result()
            try: pending.append(pool.submit(function, next(iterator)))
            except StopIteration: pass


def request_waves(model, read_groups, write_groups):
    """Dependent header/payload rounds are separate (count, parallelism) groups."""
    read = sum(ceil(n / p) if model.parallel_exchange_io else n for n, p in read_groups)
    write = sum(ceil(n / p) if model.parallel_exchange_io else n for n, p in write_groups)
    return dict(get_waves=read, put_waves=write,
        read_request_seconds=read * model.object_request_seconds,
        write_request_seconds=write * model.object_request_seconds)
