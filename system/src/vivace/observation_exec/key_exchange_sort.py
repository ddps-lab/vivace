"""Bounded sorted runs on task-local disk for the opt-in key reducer.

Every file contains at most C rows. A merge keeps at most fan_in input
blocks, their selected prefixes and one bounded output block live. Native
Int128 sort keys are retained by Polars' local Parquet codec.
"""
from pathlib import Path
from contextlib import contextmanager
import heapq
from bisect import bisect_right
import shutil

import polars as pl

from .algebra import NotAdmitted


class Runs:
    def __init__(self, root, rows, fan_in, metrics, *, disk_limit_bytes):
        self.root, self.rows, self.fan_in = Path(root), rows, fan_in
        self.metrics, self.limit = metrics, disk_limit_bytes
        self.counter = self.live_bytes = 0

    def write(self, frame):
        if not 0 < frame.height <= self.rows:
            raise NotAdmitted('KEY_JOIN_CHUNK', 'Spill block exceeds the decode bound')
        path = self.root / (str(self.counter) + '.parquet')
        self.counter += 1
        frame.write_parquet(path, compression='zstd')
        size = path.stat().st_size
        self.live_bytes += size
        self.metrics['key_join_spill_write_bytes'] += size
        self.metrics['key_join_peak_spill_bytes'] = max(self.live_bytes,
            self.metrics['key_join_peak_spill_bytes'])
        if self.live_bytes > self.limit or shutil.disk_usage(self.root).free < 16 * 1024**2:
            raise NotAdmitted('KEY_JOIN_DISK', 'Sorted runs exceed task-local disk budget')
        return path

    def read(self, path):
        self.metrics['key_join_spill_read_bytes'] += path.stat().st_size
        table = pl.read_parquet(path)
        if table.height > self.rows:
            raise NotAdmitted('KEY_JOIN_CHUNK', 'A sorted run violates its chunk bound')
        return table

    def delete(self, run):
        for path in run:
            self.live_bytes -= path.stat().st_size
            path.unlink()

    def chunks(self, run):
        if isinstance(run,SortedStream):
            yield from run.batches
            return
        for path in run:
            yield self.read(path)

    @contextmanager
    def reserve(self,size):
        """Share the spill budget with live authenticated producer range files."""
        self.live_bytes+=size
        try:
            if self.live_bytes>self.limit:
                raise NotAdmitted('KEY_JOIN_DISK','Producer spools and sorted runs exceed task-local disk budget')
            self.metrics['key_join_peak_spill_bytes']=max(self.live_bytes,self.metrics['key_join_peak_spill_bytes'])
            yield
        finally:self.live_bytes-=size

    def merge(self, runs):
        cursors = [Cursor(self.chunks(run)) for run in runs]
        output = []
        while any(c.frame is not None for c in cursors):
            boundary = min(c.frame['_sort'][-1] for c in cursors if c.frame is not None)
            parts = [c.before(boundary, inclusive=True) for c in cursors if c.frame is not None]
            table = pl.concat([p for p in parts if p.height], how='vertical').sort('_sort')
            self.metrics['key_join_max_merge_rows'] = max(
                self.metrics['key_join_max_merge_rows'], table.height)
            for chunk in table.iter_slices(self.rows):
                output.append(self.write(chunk))
            del table, parts
            for cursor in cursors:
                cursor.refill()
        for run in runs:
            self.delete(run)
        return output

    def sort(self, batches):
        # Binary-level accumulation bounds open-run metadata and performs the
        # same f-way merge as the final pass. No whole relation is collected.
        levels = []
        for batch in batches:
            if not batch.height:
                continue
            if batch.height > self.rows:
                raise NotAdmitted('KEY_JOIN_CHUNK', 'Unbounded input batch')
            run, level = [self.write(batch.sort('_sort'))], 0
            while True:
                if level == len(levels):
                    levels.append([])
                levels[level].append(run)
                if len(levels[level]) < self.fan_in:
                    break
                run = self.merge(levels[level]); levels[level] = []
                level += 1
        pending = [run for level in levels for run in level]
        while len(pending) > 1:
            pending = [self.merge(pending[i:i+self.fan_in]) if len(pending[i:i+self.fan_in]) > 1
                       else pending[i] for i in range(0, len(pending), self.fan_in)]
        return pending[0] if pending else []


class Cursor:
    def __init__(self, batches, key='_sort'):
        self.batches, self.key, self.frame = iter(batches), key, None
        self.refill()

    def refill(self):
        while self.frame is None or not self.frame.height:
            self.frame = next(self.batches, None)
            if self.frame is None:
                break

    def before(self, boundary, *, inclusive=False):
        expression = pl.col(self.key) <= boundary if inclusive else pl.col(self.key) < boundary
        taken = self.frame.filter(expression)
        self.frame = self.frame.filter(~expression)
        return taken

    def key_chunks(self, key):
        while self.frame is not None and self.frame[self.key][0] == key:
            yield self.before(key, inclusive=True)
            self.refill()


class SortedStream:
    """A once-consumed sorted stream with no external-sort materialization."""
    def __init__(self,batches):self.batches=iter(batches)


def heap_merge(streams,rows,metrics):
    """Merge authenticated producer runs with at most one batch per producer.

    The heap selects the next run. A maximal ordered prefix is copied at a
    time; no concatenated batch is sorted and no left sort-run file is made.
    """
    streams=[iter(s) for s in streams]
    frames=[None]*len(streams);keys=[None]*len(streams)
    positions=[0]*len(streams);last=[None]*len(streams)
    heap=[]
    metrics.setdefault('key_join_heap_max_rows',0)
    metrics.setdefault('key_join_heap_pops',0)
    def refill(i):
        frame=next(streams[i],None)
        while frame is not None and not frame.height:frame=next(streams[i],None)
        frames[i]=frame;positions[i]=0
        if frame is None:return
        values=frame['_sort']
        if (frame.height>rows or not values.is_sorted()
                or last[i] is not None and values[0]<last[i]):
            raise NotAdmitted('KEY_EXCHANGE_ORDER','Producer run violates its sorted_by contract')
        last[i]=values[-1]
        keys[i]=values.to_list()
        heapq.heappush(heap,(keys[i][0],i))
        metrics['key_join_heap_max_rows']=max(metrics['key_join_heap_max_rows'],
            sum(f.height for f in frames if f is not None))
    try:
        for i in range(len(streams)):refill(i)
        parts=[];offsets={};indices=[];available=0
        while heap:
            _,i=heapq.heappop(heap);metrics['key_join_heap_pops']+=1
            frame=frames[i];start=positions[i]
            stop=frame.height if not heap else bisect_right(keys[i],heap[0][0],lo=start)
            stop=min(stop,start+rows-len(indices))
            if stop<=start:raise NotAdmitted('KEY_EXCHANGE_ORDER','Heap failed to advance a sorted producer')
            identity=id(frame)
            if identity not in offsets:
                offsets[identity]=available;available+=frame.height;parts.append(frame)
            offset=offsets[identity]
            indices.extend(range(offset+start,offset+stop));positions[i]=stop
            if len(indices)==rows:
                # Gather the heap's ordinal schedule. Each input frame is
                # referenced once even when keys interleave row by row.
                yield pl.concat(parts,how='vertical')[pl.Series(indices,dtype=pl.UInt32)]
                parts=[];offsets={};indices=[];available=0
            if stop==frame.height:refill(i)
            else:heapq.heappush(heap,(keys[i][stop],i))
        if parts:yield pl.concat(parts,how='vertical')[pl.Series(indices,dtype=pl.UInt32)]
    finally:
        for stream in streams:
            close=getattr(stream,'close',None)
            if close:close()


def sort_key(primary, secondary):
    """Lexicographic signed Int64 pair, exactly embedded in signed Int128."""
    return (pl.col(primary).cast(pl.Int128) * pl.lit(2**64, dtype=pl.Int128)
            + pl.col(secondary).cast(pl.Int128) + pl.lit(2**63, dtype=pl.Int128)).alias('_sort')


def intersection_batches(left, right, rows, metrics):
    """Merge two sorted key blocks; enumerate candidate pairs in blocks <= C."""
    if not left.height or not right.height:
        return
    lk, rk = left['_k'], right['_k']
    if lk[0] == lk[-1] == rk[0] == rk[-1]:
        # RHS intervals are sorted and disjoint within a hot key. Skip all
        # impossible temporal pairs before enumeration, preserving half-open
        # boundary semantics even when a key spans many spill blocks.
        lo = right['_to'].search_sorted(left['_from'], side='right').cast(pl.Int64)
        hi = right['_from'].search_sorted(left['_to'], side='left').cast(pl.Int64)
    else:
        lo, hi = rk.search_sorted(lk, side='left').cast(pl.Int64), rk.search_sorted(lk, side='right').cast(pl.Int64)
    counts = (hi-lo).clip(lower_bound=0)
    cumulative = counts.cum_sum()
    total = int(cumulative[-1])
    starts = cumulative-counts
    for offset in range(0, total, rows):
        ordinal = pl.int_range(offset, min(total, offset+rows), dtype=pl.Int64, eager=True)
        li = cumulative.search_sorted(ordinal, side='right')
        ri = (lo.gather(li) + ordinal - starts.gather(li)).cast(pl.UInt32)
        metrics['key_join_max_pair_batch_rows'] = max(metrics['key_join_max_pair_batch_rows'], len(li))
        metrics['key_join_candidate_pairs'] += len(li)
        frame = left[li].with_columns(
            right['_from'].gather(ri).rename('_rhs_from'), right['_to'].gather(ri).rename('_rhs_to'))
        frame = frame.with_columns(pl.max_horizontal('_from', '_rhs_from').alias('_from'),
            pl.min_horizontal('_to', '_rhs_to').alias('_to')).drop('_rhs_from', '_rhs_to')
        frame = frame.filter(pl.col('_from') < pl.col('_to'))
        metrics['key_join_output_rows'] += frame.height
        if frame.height:
            yield frame


def merge_join(runs, left, right, metrics):
    a, b = Cursor(runs.chunks(left), '_k'), Cursor(runs.chunks(right), '_k')
    while a.frame is not None and b.frame is not None:
        boundary = min(a.frame['_k'][-1], b.frame['_k'][-1])
        la, rb = a.before(boundary), b.before(boundary)
        yield from intersection_batches(la, rb, runs.rows, metrics)
        del la, rb
        a.refill(); b.refill()
        if a.frame is None or b.frame is None:
            break
        # At least one block ended at boundary. Spool that key's complete RHS
        # and replay bounded RHS blocks for each bounded LHS block.
        if a.frame['_k'][0] == b.frame['_k'][0] == boundary:
            hot = [runs.write(chunk) for chunk in b.key_chunks(boundary)]
            metrics['key_join_hot_key_spills'] += 1
            for chunk in a.key_chunks(boundary):
                for other in runs.chunks(hot):
                    yield from intersection_batches(chunk, other, runs.rows, metrics)
            runs.delete(hot)
        elif a.frame['_k'][0] == boundary:
            for _ in a.key_chunks(boundary):
                pass
        elif b.frame['_k'][0] == boundary:
            for _ in b.key_chunks(boundary):
                pass
