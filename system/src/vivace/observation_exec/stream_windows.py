"""Bounded source batches for row-local predicates returning temporal key windows."""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from itertools import accumulate
from time import perf_counter
import os
import polars as pl
from vivace.core.config import resolve_dataset_spec
from vivace.core.interval import _finalize_pre_materialized_intervals
from .coalesce import coalesce
from .algebra import NotAdmitted
from .native import to_utc
from .native_predicate import select_prefix, simple_filter
from .native_dependencies import ensure_arrow


def eligible(compilation, node, source):
    return (
        source.get("read_mode") == "certified_ranges"
        and node.interface.summary is None
        and node.interface.prefix == len(compilation.query.ops)
        and compilation.analysis.live[-1] == frozenset({"key"})
        and all(op.kind == "project" or (op.kind == "select" and simple_filter(op.expression))
                for op in compilation.query.ops)
    )


def whole_copy_bytes(storage_bytes=None):
    """Largest local copy of one source object: a quarter of the temporary
    storage (Lambda ephemeral storage), and at least 256 MiB."""
    if storage_bytes is None:
        import shutil
        import tempfile
        storage_bytes = shutil.disk_usage(tempfile.gettempdir()).total
    return max(256 * 1024 * 1024, int(storage_bytes) // 4)


def transfer_profiles(reads, limit=4):
    """Request timing of the first `limit` objects' transfers (native_range.HedgedTransfer.profile)."""
    return [r["native_transfer_profile"] for r in reads if r.get("native_transfer_profile")][:limit]


def row_group_slices(metadata, kept, limit):
    """(first row, rows) slices of a contiguous run of kept row groups, each at most `limit` rows.

    Offsets are relative to the first kept row group. Consecutive groups share
    a slice while it stays within `limit`; a group larger than `limit` is split
    into near-equal row slices of at most `limit` rows.
    """
    limit = max(1, int(limit))
    slices, first, rows = [], 0, 0
    for index in kept:
        count = metadata.row_group(index).num_rows
        if rows and rows + count > limit:
            slices.append((first, rows))
            first, rows = first + rows, 0
        if count > limit:
            parts = -(-count // limit)
            size = -(-count // parts)
            slices.extend((first + start, min(size, count - start)) for start in range(0, count, size))
            first += count
            continue
        rows += count
    if rows:
        slices.append((first, rows))
    return slices


def kept_runs(metadata, kept):
    """(first row in the file, rows of each row group) per run of consecutive kept row groups, in file order."""
    runs, offset, previous = [], 0, -1
    kept_set = set(kept)
    for index in range((max(kept) + 1) if kept else 0):
        rows = metadata.row_group(index).num_rows
        if index in kept_set:
            if runs and previous == index - 1:
                runs[-1][1].append(rows)
            else:
                runs.append((offset, [rows]))
            previous = index
        offset += rows
    return runs


def remove_later(path):
    """Delete a copy that has been read, in a thread of its own: freeing the 90 MB of one took 15 ms of a leaf that its
    stage was waiting for."""
    from threading import Thread

    def remove():
        try:
            os.unlink(path)
        except FileNotFoundError:       # the folder was removed first
            pass
    Thread(target=remove, daemon=True).start()


FLOWING_SLICE = 12 * 1024 * 1024


def flowing_slices(runs, ranges, width):
    """(first row, rows, first group, group after the last) slices of a copy that is read as it arrives: consecutive kept
    row groups of one run with about FLOWING_SLICE needed bytes. `ranges` are the needed chunks, `width` per group."""
    out, position = [], 0
    for row, counts in runs:
        rows = volume = 0
        first = position
        for count in counts:
            rows += count
            volume += sum(b - a for a, b in ranges[position * width:(position + 1) * width])
            position += 1
            if volume >= FLOWING_SLICE:
                out.append((row, rows, first, position))
                row, rows, volume, first = row + rows, 0, 0, position
        if rows:
            out.append((row, rows, first, position))
    return out


BATCH_SHARE, SLICE_ROWS, KERNEL_ROWS = 0.02, 1 << 20, 1 << 21


def roomy_rows(columns, memory_mb, most):
    """Rows of `columns` that take at most 2% of a function's memory, at 16 bytes a value, and at most `most`.

    The plan's admission counts a leaf's resident rows at the source's `batch_rows` and leaves a tenth of the memory
    free. A scan and a kernel call each have a cost of their own, so a function with room takes more rows at a time:
    - a scan opens the file and reads its footer again, 3 ms for an object of 400 row groups. In batches of 131,072
      rows, 5.9M rows of an Azure leaf took 45 scans and 1.0 s, against 0.3 s in slices of a million;
    - a group-by over a batch takes 5 ms before its first row, and the states of the batches are merged at the end
      (an h16 leaf with 3.9M rows: 0.90 s in batches of 524,288 rows, 0.74 s in batches of 2M).
    Decoding a slice and the kernel's work on a batch need up to three times their rows: 5 to 6% of the memory in all.
    """
    return min(most, int(BATCH_SHARE * int(memory_mb) * 1024 * 1024 / (16 * max(1, len(columns)))))


def copy_slices(handle, path, source, keys):
    """(runs of kept row groups, scan of a slice) of an object's sparse copy: the reader's projection, the rows of the
    key range, the adapter's columns and the key set, lazily."""
    from .key_ranges import filter_key_range, non_null_key_columns, range_descriptor
    from .native_range import cohort_predicate
    from .original_scd2 import adapt_original
    metadata = handle.parquet.metadata
    descriptor = range_descriptor(handle.obj, source)
    non_null = non_null_key_columns(metadata, handle.kept, descriptor)

    def adapted_slice(first, count):
        raw = pl.scan_parquet(str(path)).select(handle.columns).slice(first, count)
        raw = adapt_original(filter_key_range(raw, descriptor, non_null=non_null), source, handle.projection)
        if keys is not None:
            raw = raw.filter(cohort_predicate(source['pk_columns'], keys)) if keys else raw.limit(0)
        return raw

    return kept_runs(metadata, handle.kept), adapted_slice


def admitted_row_slices(counts, limit, target):
    """(first row, rows) slices over consecutive row groups of `counts` rows,
    sized as they are consumed.

    `target()` is read before every slice and gives the rows it should span, at
    least `limit`. Consecutive groups share a slice while it stays within that
    many rows; a larger group is split into near-equal slices. With a constant
    target of `limit` the slices are those of row_group_slices.
    """
    limit = max(1, int(limit))
    first, index = 0, 0
    while index < len(counts):
        want = max(limit, int(target()))
        count = counts[index]
        if count > want:
            parts = -(-count // want)
            size = -(-count // parts)
            for start in range(0, count, size):
                yield first + start, min(size, count - start)
            first += count
            index += 1
            continue
        rows = 0
        while index < len(counts) and rows + counts[index] <= want:
            rows += counts[index]
            index += 1
        yield first, rows
        first += rows


def iter_bounded_batches(handle, batch_rows, *, keys=None, guard=None):
    """Yield owned rows together with the number of rows decoded in each physical batch."""
    from .key_ranges import range_descriptor, filter_key_range
    from .original_scd2 import adapt_original
    from .native_range import cohort_predicate
    source = handle.source
    descriptor = range_descriptor(handle.obj, source)
    batches = handle.parquet.iter_batches(batch_size=batch_rows,
        row_groups=handle.kept, columns=handle.columns,
        use_threads=bool(source.get('arrow_threads', True)))
    for batch in batches:
        loaded = batch.num_rows
        raw = pl.from_arrow(batch, rechunk=False)
        if getattr(handle, 'width_guard', None) is not None:
            # Declared value widths are checked on every decoded batch.
            handle.width_guard.observe(raw)
        owned = filter_key_range(raw, descriptor)
        del raw
        if guard is not None:
            guard.observe(owned)
        frame = adapt_original(owned, source, getattr(handle, 'projection', None))
        del owned
        # A scope-empty batch may still contain the open key. Its physical
        # boundary is known before temporal/predicate filtering and must not
        # be mistaken for completion of that key's history.
        last_key = frame.select(source['pk_columns']).row(-1) if frame.height else None
        frame = frame.filter((pl.col('From') < handle.end) & (pl.col('To') > handle.start))
        if keys is not None:
            frame = frame.filter(cohort_predicate(source['pk_columns'], keys)) if keys else frame.head(0)
        bucket = source.get('pk_bucket_partition')
        if bucket:
            frame = frame.filter(((pl.col(bucket['pk_column']).cast(pl.Int64) % bucket['bucket_count'])
                                  * bucket['parts'] // bucket['bucket_count']) == bucket['part'])
        yield frame, loaded, last_key
        del frame, batch


def execute(
    compilation,
    node,
    source,
    *,
    s3_client=None,
    columnar_ready=False,
    partial_accumulator=None,
):
    from .native_objects import source_table
    from .fast import try_leaf

    dependency = ensure_arrow(s3_client)
    from .native_range import (
        open_parquet_object, decode_parquet_object, selected_keys, start_range_transfer,
        download_ranges, coalesced_spans, hedge_settings,
    )
    from .native_predicate import select_prefix_lazy
    from concurrent.futures import ThreadPoolExecutor

    ds = resolve_dataset_spec(source["dataset"])
    pk = list(ds.pk_columns)
    from .planned_reads import window_columns
    columns, needed, elide_identity, adapter_projection = window_columns(
        compilation, node, source,
        None if partial_accumulator is None else (partial_accumulator.index, node.actions[partial_accumulator.index]))
    # Native kernels count physical rows. The exact fallback creates private
    # row labels lazily; both paths end at this partial's group/all LIFT.
    consumer_source = {**source, "private_row_identity": elide_identity}
    admission_pk = [] if elide_identity else pk
    batch_coalesce = bool(source.get("batch_coalesce", True))
    stats = {
        "native_rows": 0,
        "native_rows_after_prefix": 0,
        "native_batches": 0,
        "native_max_batch_rows": 0,
        "native_frame_bytes": 0,
        "native_pointwise_seconds": 0,
        "native_admission_seconds": 0,
        "native_identity_elided": elide_identity,
        "native_source_columns": columns,
    }

    def transform(frame):
        admitted_at = perf_counter()
        if source.get("group_literal_value") is not None:
            frame = frame.with_columns(
                pl.lit(source["group_literal_value"]).alias(source["group_column"])
            )
        if source.get("pk_bucket_partition"):
            b = source["pk_bucket_partition"]
            frame = frame.filter(
                (
                    (pl.col(b["pk_column"]).cast(pl.Int64) % b["bucket_count"])
                    * b["parts"]
                    // b["bucket_count"]
                )
                == b["part"]
            )
        frame = _finalize_pre_materialized_intervals(
            ds,
            admission_pk,
            frame.lazy(),
            to_utc(source["start"]),
            to_utc(source["end"]),
            include_ceased=False,
            filter_sentinels=True,
            required_columns=needed,
        )
        if frame[source["group_column"]].null_count():
            raise NotAdmitted("GROUP_DOMAIN", "Known group required")
        for name in needed:
            if (
                frame.schema[name] in (pl.Float32, pl.Float64)
                and not frame[name].is_finite().all()
            ):
                raise NotAdmitted("NUMERIC_DOMAIN", "Finite native values required")
        stats["native_rows"] += frame.height
        stats["native_batches"] += 1
        stats["native_max_batch_rows"] = max(
            stats["native_max_batch_rows"], frame.height
        )
        stats["native_frame_bytes"] = max(
            stats["native_frame_bytes"], frame.estimated_size()
        )
        stats["native_admission_seconds"] += perf_counter() - admitted_at
        if partial_accumulator is not None:
            stats["native_rows_after_prefix"] += partial_accumulator.consume(
                frame, consumer_source
            )
            return pl.DataFrame()
        t = perf_counter()
        selected, prefix, offset = select_prefix(compilation, node, frame, source)
        if prefix != len(compilation.query.ops):
            raise NotAdmitted("NATIVE_BATCH", "Prefix could not be lowered exactly")
        stats["native_rows_after_prefix"] += selected.height
        result = selected.select([*pk, "From", "To"])
        if result.height and batch_coalesce:
            result = coalesce(result, pk, [])
        stats["native_pointwise_seconds"] += perf_counter() - t
        return result

    parts = []
    reads = []
    # Reader knobs travel with the certified source: batch size, whether decode
    # overlaps transfer, and whether each window batch coalesces before the
    # single final coalescing in the leaf kernel. Defaults keep prior behaviour.
    pipelined = source.get("pipelined_prefetch")
    if pipelined is None:
        pipelined = partial_accumulator is None
    stats["native_pipelined_prefetch"] = bool(pipelined)
    stats["native_batch_coalesce"] = batch_coalesce
    # Only open objects containing a row group assigned to this task.
    from .planned_reads import Copies, copyable, holding, opener
    listed = [*source.get("carry_sources", []), source]
    objects = holding(listed)
    if len(objects) != len(listed):
        stats["source_objects_listed"] = len(listed)
    keys = selected_keys(compilation.query)
    # 524288-row batches: per-batch admission/select/coalesce overhead is paid
    # 4x less often than at 131072 rows with no change in peak frame size that
    # matters at 5120MB (measured on AWS ICP Q1/Q3-U, read_knobs_v32/v33_q3u).
    from .leaf_batching import batch_rows as enforced_batch_rows
    batch_rows = enforced_batch_rows(source)
    # Several certified objects (carry-in plus in-range) are opened together so
    # every transfer is in flight while objects decode one at a time, in order.
    parallel_open = (
        s3_client is not None and len(objects) > 1 and bool(source.get("parallel_open", True))
    )
    stats["native_parallel_open"] = parallel_open
    # The function's S3 connection pool is shared by every object's transfer.
    prefetch_workers = max(2, min(16, 32 // len(objects))) if parallel_open else 16
    # Whole-object scan: when the footer shows most of an object is needed, the
    # object is copied with the same conditional range reads and scanned by the
    # native lazy Parquet reader (projection, statistics pruning, parallel
    # decode, streaming), with admission and the row-local prefix pushed into
    # the scan. Bounded by bytes (local copy) and rows (partial path frame).
    # A copy is removed once its object is consumed, and the copies on disk at
    # one time stay within the byte bound of one copy (below), so the bound
    # follows the function's ephemeral storage.
    reader_mode = source.get("reader_mode", "auto")
    if reader_mode not in ("auto", "ranges", "whole"):
        raise NotAdmitted("READER", "Unknown reader mode")
    whole_max_bytes = int(source.get("whole_max_bytes", whole_copy_bytes()))
    whole_max_rows = int(source.get("whole_max_rows", 16_000_000))
    stats["native_whole_objects"] = 0

    def opened(obj):
        opened_at = perf_counter()
        handle = open_parquet_object(
            obj,
            source,
            client=s3_client,
            columns=columns,
            keys=keys,
            # Partial-kernel batches are CPU-bound: transfer first, then decode.
            pipelined_prefetch=bool(pipelined),
            prefetch_workers=prefetch_workers,
            start_transfer=False,
            project=adapter_projection,
        )
        # Footer read and row-group selection, timed apart from the transfer
        # so a stalled lone request is attributable.
        handle.open_seconds = perf_counter() - opened_at
        return handle

    def copied_objects(tmp):
        """(rows, measurements) of every object, read from copies that the plan's spans fill in one transfer each."""
        copies = Copies(objects, source, s3_client, tmp, opener(source, columns, keys, adapter_projection),
                        max_bytes=whole_max_bytes, flowing=True)
        try:
            for index in range(len(objects)):
                flowing = copies.arriving(index)
                if flowing is not None:
                    handle, path, arrived, ended = flowing
                else:
                    handle, path, measured = copies.next(index)
                    arrived, ended = None, lambda measured=measured: measured
                try:
                    rows = sum(handle.parquet.metadata.row_group(i).num_rows for i in handle.kept)
                    if (partial_accumulator is None or source.get("whole_single_batch", False)) and rows > whole_max_rows:
                        raise NotAdmitted("NATIVE_BATCH", "A planned copy holds more rows than one frame may")
                    found = scan_whole(handle, path, ended, arrived)
                finally:
                    remove_later(path)
                yield found
        finally:
            stats["native_whole_prefetched"] = copies.together
            copies.close()

    def whole_eligible(handle):
        """Determine whether the selected Parquet chunks can be read from a sparse local copy using
        the cached footer."""
        if s3_client is None or reader_mode == "ranges" or not handle.kept:
            return False
        kept = handle.kept
        if reader_mode == "whole":
            return True
        if handle.needed_bytes > whole_max_bytes:
            return False
        # A partial consumer decodes the copy in slices of at most `batch_rows`
        # rows, so its resident rows do not depend on the object's row count.
        # The row limit bounds the frames that hold every admitted row: the
        # window path and the explicit single-batch reader.
        if partial_accumulator is not None and not source.get("whole_single_batch", False):
            return True
        kept_rows = sum(handle.parquet.metadata.row_group(i).num_rows for i in kept)
        return kept_rows <= whole_max_rows

    def admit_lazy(lazy):
        if source.get("group_literal_value") is not None:
            lazy = lazy.with_columns(
                pl.lit(source["group_literal_value"]).alias(source["group_column"])
            )
        if source.get("pk_bucket_partition"):
            b = source["pk_bucket_partition"]
            lazy = lazy.filter(
                (
                    (pl.col(b["pk_column"]).cast(pl.Int64) % b["bucket_count"])
                    * b["parts"]
                    // b["bucket_count"]
                )
                == b["part"]
            )
        return _finalize_pre_materialized_intervals(
            ds,
            admission_pk,
            lazy,
            to_utc(source["start"]),
            to_utc(source["end"]),
            include_ceased=False,
            filter_sentinels=True,
            required_columns=needed,
            collect=False,
        )

    def download_whole(handle, path, connections=None):
        """The sparse local copy of an object's kept column chunks and footer; returns what the transfer measured."""
        size = int(handle.obj["bytes"])
        # The footer was already read (and cached) when the object was opened.
        handle.file.seek(size - 8)
        footer_length = int.from_bytes(handle.file.read(4), "little")
        footer_offset = size - 8 - footer_length
        handle.file.seek(footer_offset)
        footer = handle.file.read(footer_length + 8)
        # Transfer shape for the sparse copy: 8MB parts on 8 connections had the
        # lowest worst-leaf read on AWS/CAISO objects (read_knobs_v41_transfer);
        # more, smaller requests only add tail latency.
        # `scan_gap_bytes`: the largest gap between needed column chunks that one
        # part reads through (default 512 KiB, as coalesced_spans).
        spans = coalesced_spans(handle.ranges, gap_bytes=int(source.get("scan_gap_bytes", 512 * 1024)),
                                limit=int(source.get("scan_part_bytes", 8 * 1024 * 1024)))
        # Few large parts: 8 connections; many small column-chunk spans (bucketed
        # objects): up to 16 so the request rounds, not bandwidth, stop mattering.
        # A copy is downloaded while it is the object being read; the other
        # open objects hold `prefetch_workers` connections each, and the copy
        # takes the rest of the function's 32 (12 objects: 10 instead of 2).
        share = max(prefetch_workers, 32 - prefetch_workers * (len(objects) - 1))
        workers = int(source.get("scan_workers", min(share, 8 if len(spans) <= 8 else 16)))
        # Copies downloaded together share the function's connections.
        if connections is not None:
            workers = max(1, min(workers, connections))
        # One slow connection would otherwise hold the task (and the stage
        # barrier) for the whole straggling request; see HedgedTransfer.
        transfer_at = perf_counter()
        transfer_profile = {}
        gets, transferred, hedged = download_ranges(
            handle.obj, s3_client, path, spans, workers=workers, extra=((footer_offset, footer),),
            hedge=hedge_settings(source), profile=transfer_profile,
        )
        transfer_seconds = perf_counter() - transfer_at
        handle.file.close()
        return gets, transferred, hedged, transfer_seconds, transfer_profile

    # Accumulate rows across runs and objects until a kernel batch is full.
    pending, pending_rows = [], 0

    def wait_for_batch(piece):
        nonlocal pending_rows
        pending.append(piece)
        pending_rows += piece.height

    def hand_over(limit=None):
        """The waiting rows to the partial consumer in batches of exactly `limit` rows; without it, all that are left."""
        nonlocal pending, pending_rows
        while pending_rows and (limit is None or pending_rows >= limit):
            frame = pending[0] if len(pending) == 1 else pl.concat(pending)
            piece = frame if limit is None else frame.head(limit)
            rest = frame.slice(piece.height)
            pending, pending_rows = ([rest] if rest.height else []), rest.height
            stats["native_batches"] += 1
            stats["native_max_batch_rows"] = max(stats["native_max_batch_rows"], piece.height)
            stats["native_rows_after_prefix"] += partial_accumulator.consume(piece, consumer_source)

    def scan_whole(handle, path, ended, arrived=None):
        """Same rows as the batch path: admission over every row, then the prefix. `ended()` gives what the transfer
        measured; with `arrived` it still runs, and `arrived(first, last)` waits for those of the kept row groups."""
        runs, adapted_slice = copy_slices(handle, path, source, keys)
        stats["native_scan_runs"] = stats.get("native_scan_runs", 0) + len(runs)
        if arrived is not None:
            stats["native_scan_flowing"] = stats.get("native_scan_flowing", 0) + 1
        # The runs in file order, as the range path decodes them. One run keeps the single slice.
        slices = [adapted_slice(offset, sum(counts)) for offset, counts in runs]
        lazy = slices[0] if len(slices) == 1 else pl.concat(slices, how="vertical")
        lazy = admit_lazy(lazy)
        schema = lazy.collect_schema()
        admitted_at = perf_counter()
        floats = [n for n in needed if schema[n] in (pl.Float32, pl.Float64)]
        if partial_accumulator is None:
            # Domain checks cover every admitted row, as the batch path does,
            # before the pushed-down prefix drops rows. `admission_pass`:
            # "fused" (default) streams the admitted rows once, checking the
            # domain and evaluating the prefix in the same pass; "separate"
            # runs a check aggregate over the scan and then the prefix scan.
            checks = [pl.len().alias("_rows"), pl.col(source["group_column"]).null_count().alias("_null_group")]
            checks += [(~pl.col(n).is_finite()).sum().alias(f"_nonfinite_{i}") for i, n in enumerate(floats)]
            fused = source.get("admission_pass", "fused") == "fused"

            def checked(lazy):
                """(admitted rows, those of the prefix) of a scan; None for the rows when they are read in a pass of their own."""
                lowered, prefix, offset = select_prefix_lazy(compilation, node, lazy, source)
                if prefix != len(compilation.query.ops):
                    raise NotAdmitted("NATIVE_BATCH", "Prefix could not be lowered exactly")
                selected = None
                if fused:
                    # One streaming pass: the check aggregate and the prefix
                    # selection share the scan and admission (common subplan).
                    summary_frame, selected = pl.collect_all(
                        [lazy.select(checks), lowered.select([*pk, "From", "To"])], engine="streaming"
                    )
                    summary = summary_frame.row(0, named=True)
                else:
                    summary = lazy.select(checks).collect(engine="streaming").row(0, named=True)
                if summary["_null_group"]:
                    raise NotAdmitted("GROUP_DOMAIN", "Known group required")
                if any(summary[f"_nonfinite_{i}"] for i in range(len(floats))):
                    raise NotAdmitted("NUMERIC_DOMAIN", "Finite native values required")
                return int(summary["_rows"]), selected, lowered
            if arrived is None or not fused:
                if arrived is not None:
                    arrived(0, len(handle.kept))
                admitted_rows, selected, lowered = checked(lazy)
            else:
                # Decode and filter the first groups while the remaining groups arrive.
                admitted_rows, found = 0, []
                for row, count, first, last in flowing_slices(runs, handle.ranges, len(handle.columns)):
                    arrived(first, last)
                    rows, selected, _ = checked(admit_lazy(adapted_slice(row, count)))
                    admitted_rows += rows
                    found.append(selected)
                stats["native_scan_slices"] = stats.get("native_scan_slices", 0) + len(found)
                selected = pl.concat(found)
            stats["native_admission_seconds"] += perf_counter() - admitted_at
            t = perf_counter()
            if not fused:
                selected = lowered.select([*pk, "From", "To"]).collect(engine="streaming")
            stats["native_rows_after_prefix"] += selected.height
            result = selected
            if result.height and batch_coalesce:
                result = coalesce(result, pk, [])
            stats["native_pointwise_seconds"] += perf_counter() - t
        elif bool(source.get("whole_single_batch", False)):
            if arrived is not None:
                arrived(0, len(handle.kept))
            # Opt-in reader knob: the whole admitted frame is one batch for a
            # period fold (one group_by, the per-batch fixed costs paid once).
            # Its resident rows are the object's rows, which the memory
            # admission does not price (it charges `batch_rows`, see below).
            frame = lazy.collect(engine="streaming")
            if frame[source["group_column"]].null_count():
                raise NotAdmitted("GROUP_DOMAIN", "Known group required")
            if any(not frame[n].is_finite().all() for n in floats):
                raise NotAdmitted("NUMERIC_DOMAIN", "Finite native values required")
            admitted_rows = frame.height
            stats["native_frame_bytes"] = max(stats["native_frame_bytes"], frame.estimated_size())
            stats["native_admission_seconds"] += perf_counter() - admitted_at
            # An instant aggregate turns every row into two signed endpoint
            # events, so its batches stay within `whole_event_batch_rows` and
            # the event frame is bounded by the batch, not by the object
            # (a 9.8M-row AWS tile in one batch peaked at 5.1 GB).
            step = frame.height
            if partial_accumulator.sweeps_events:
                step = min(step, int(source.get("whole_event_batch_rows", 2_097_152)))
            for offset_rows in range(0, frame.height, max(step, 1)):
                piece = frame.slice(offset_rows, step)
                stats["native_batches"] += 1
                stats["native_max_batch_rows"] = max(stats["native_max_batch_rows"], piece.height)
                stats["native_rows_after_prefix"] += partial_accumulator.consume(piece, consumer_source)
            result = pl.DataFrame()
        else:
            # Bound the number of rows held by the reader and its consumer at the same time.
            limit = batch_rows
            memory_mb = os.environ.get("AWS_LAMBDA_FUNCTION_MEMORY_SIZE")
            wide = source.get("batch_rule", "roomy") == "roomy"
            if wide and memory_mb:      # the size of the function that runs the task; unknown elsewhere
                limit = max(limit, roomy_rows(handle.columns, memory_mb, KERNEL_ROWS))
            if partial_accumulator.sweeps_events:
                limit = min(limit, int(source.get("whole_event_batch_rows", 2_097_152)))
            # Aim for `limit` admitted rows per slice. When few source rows
            # overlap the window, increase the scan up to `scan_slice_factor`
            # times that limit. Use the larger of the cumulative and most
            # recent admission rates. Kernel batches keep their original size.
            factor = max(1, int(source.get("scan_slice_factor", 8)))
            # The kernel's batches stay at `limit` rows; the scan may decode more rows at a time.
            least = max(limit, roomy_rows(handle.columns, memory_mb or 5120, SLICE_ROWS)) if wide else limit
            admitted_rows = scanned_rows = 0
            last_share = 1.0

            def wanted_rows():
                if not scanned_rows:
                    return least
                share = max(admitted_rows / scanned_rows, last_share)
                return max(least, min(factor * limit, limit / share) if share > 0 else factor * limit)

            # A slice lies within one run; the admitted rows waiting for a
            # full batch and the admitted share carry over from run to run, so
            # a short run (one boundary group) does not make a batch of its own.
            position = 0                # of the run's first group among the kept ones
            for row_offset, counts in runs:
                until = list(accumulate(counts))
                for first, count in admitted_row_slices(counts, limit, wanted_rows):
                    if arrived is not None:
                        arrived(position + bisect_right(until, first), position + bisect_left(until, first + count) + 1)
                    sliced_at = perf_counter()
                    piece = admit_lazy(
                        adapted_slice(row_offset + first, count)
                    ).collect(engine="streaming")
                    if piece[source["group_column"]].null_count():
                        raise NotAdmitted("GROUP_DOMAIN", "Known group required")
                    if any(not piece[n].is_finite().all() for n in floats):
                        raise NotAdmitted("NUMERIC_DOMAIN", "Finite native values required")
                    stats["native_admission_seconds"] += perf_counter() - sliced_at
                    stats["native_scan_slices"] = stats.get("native_scan_slices", 0) + 1
                    admitted_rows += piece.height
                    scanned_rows += count
                    last_share = piece.height / count if count else 1.0
                    if not piece.height:
                        continue
                    stats["native_frame_bytes"] = max(stats["native_frame_bytes"], piece.estimated_size())
                    wait_for_batch(piece)
                    del piece
                    hand_over(limit)
                position += len(counts)
            result = pl.DataFrame()
        stats["native_rows"] += admitted_rows
        stats["native_batches"] += 1 if partial_accumulator is None else 0
        stats["native_whole_objects"] += 1
        gets, transferred, hedged, transfer_seconds, transfer_profile = ended()
        return result, {
            "rows_loaded": admitted_rows,
            "rows_after_scope": admitted_rows,
            "source_row_groups": handle.parquet.num_row_groups,
            "source_row_groups_read": len(handle.kept),
            "source_row_groups_pruned": getattr(handle, 'row_groups_pruned', 0),
            "native_source_bytes": transferred + handle.file.bytes_read,
            "native_source_gets": gets + handle.file.requests,
            "native_hedged_gets": hedged + handle.file.hedged,
            "native_open_seconds": handle.open_seconds,
            "native_footer_seconds": handle.footer_seconds,
            "native_footer_gets": handle.footer_requests,
            "native_select_seconds": handle.select_seconds,
            "native_transfer_seconds": transfer_seconds,
            "native_transfer": "sparse_scan",
            "native_transfer_profile": transfer_profile or None,
        }

    from tempfile import TemporaryDirectory

    read_at = perf_counter()
    handles = []
    # Prefetch at most the bytes reserved for local copies, including when a range spans several
    # objects.
    whole_prefetch = bool(source.get("whole_prefetch", True))
    downloads, download_pool = {}, None
    stats["native_whole_prefetched"] = 0

    def start_downloads(first):
        """Start the copies from object `first` on that fit one copy's byte bound together (at least one)."""
        nonlocal download_pool
        group, total = [], 0
        for index in range(first, len(handles)):
            if not whole[index]:
                continue
            if group and (not whole_prefetch or total + handles[index].needed_bytes > whole_max_bytes):
                break
            group.append(index)
            total += handles[index].needed_bytes
        # Sixteen requests in flight at most, as one copy's download has: the parts held in memory during a
        # transfer do not grow with the number of copies.
        if download_pool is None:
            download_pool = ThreadPoolExecutor(max_workers=max(1, min(16, sum(whole))))
        for index in group:
            path = f"{tmp}/{index}.parquet"
            downloads[index] = (download_pool.submit(
                download_whole, handles[index], path, max(1, 16 // len(group)) if len(group) > 1 else None), path)
        stats["native_whole_prefetched"] = max(stats["native_whole_prefetched"], len(group))

    with TemporaryDirectory(prefix="vivace-whole-") as tmp:
        try:
            planned = (s3_client is not None and reader_mode != "ranges"
                       and copyable(objects, source, whole_max_bytes))
            if planned:
                for parts_frame, measured in copied_objects(tmp):
                    parts.append(parts_frame)
                    reads.append(measured)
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
            whole = [whole_eligible(h) for h in handles]        # (no handle where planned copies served the task)
            for handle, is_whole in zip(handles, whole):
                if s3_client is not None and not is_whole:
                    start_range_transfer(handle)
            for index, (handle, is_whole) in enumerate(zip(handles, whole)):
                if is_whole:
                    if index not in downloads:
                        start_downloads(index)
                    download, copy = downloads.pop(index)
                    try:
                        downloaded = download.result()
                        parts_frame, measured = scan_whole(handle, copy, lambda: downloaded)
                    finally:
                        # Every branch of scan_whole collects before it returns.
                        remove_later(copy)
                else:
                    parts_frame, measured = decode_parquet_object(
                        handle, keys=keys, transform=transform, batch_rows=batch_rows
                    )
                    measured["native_transfer"] = "ranges" if s3_client is not None else "local"
                    measured["native_open_seconds"] = getattr(handle, "open_seconds", 0)
                    measured["native_footer_seconds"] = getattr(handle, "footer_seconds", 0)
                    measured["native_footer_gets"] = getattr(handle, "footer_requests", 0)
                    measured["native_select_seconds"] = getattr(handle, "select_seconds", 0)
                parts.append(parts_frame)
                reads.append(measured)
        finally:
            # A failed object leaves downloads of its group behind: they end before the directory goes.
            for download, _ in downloads.values():
                download.cancel()
            if download_pool is not None:
                download_pool.shutdown(wait=True)
            for handle in handles:
                handle.file.close()
        hand_over()
    reader_seconds = perf_counter() - read_at
    if partial_accumulator is not None:
        in_reader_kernel = partial_accumulator.kernel_seconds
        result = partial_accumulator.finish(columnar_ready=columnar_ready)
        return result, {
            **dependency,
            **stats,
            "native_binding_seconds": partial_accumulator.binding_seconds,
            "native_kernel_seconds": partial_accumulator.kernel_seconds,
            "native_partial_lift_seconds": partial_accumulator.lift_seconds,
            "native_partial_merge_seconds": partial_accumulator.merge_seconds,
            "native_read_seconds": reader_seconds - in_reader_kernel,
            "native_source_bytes": sum(r["native_source_bytes"] for r in reads),
            "native_source_gets": sum(r["native_source_gets"] for r in reads),
            "native_hedged_gets": sum(r.get("native_hedged_gets", 0) for r in reads),
            "native_open_seconds": sum(r.get("native_open_seconds", 0) for r in reads),
            "native_footer_seconds": sum(r.get("native_footer_seconds", 0) for r in reads),
            "native_footer_gets": sum(r.get("native_footer_gets", 0) for r in reads),
            "native_select_seconds": sum(r.get("native_select_seconds", 0) for r in reads),
            "native_transfer_seconds": sum(r.get("native_transfer_seconds", 0) for r in reads),
            "source_object_count": len(reads),
            "native_transfer_profile": transfer_profiles(reads),
            "native_peak_partial_records": partial_accumulator.peak_partial_records,
            "native_event_state_rows": partial_accumulator.event_state_rows,
            "native_event_peak_merge_rows": partial_accumulator.event_peak_merge_rows,
            "native_event_merge_count": partial_accumulator.event_merge_count,
            "native_kernel_trace_groups": list(partial_accumulator.kernel_trace_groups.values()),
            **({'native_kernel_trace':partial_accumulator.final_kernel_trace}
               if partial_accumulator.final_kernel_trace else {}),
            "native_binding_included_in_kernel": True,
            "native_read_mode": "bounded_partial_batches",
            "source_row_groups": sum(r["source_row_groups"] for r in reads),
            "source_row_groups_read": sum(r["source_row_groups_read"] for r in reads),
            "source_row_groups_pruned": sum(r.get("source_row_groups_pruned", 0) for r in reads),
        }
    bind_at = perf_counter()
    result_frame = pl.concat(parts, how="vertical_relaxed")
    table, header = source_table(result_frame, source, {"key"})
    bind_seconds = perf_counter() - bind_at
    kernel_at = perf_counter()
    result = try_leaf(
        compilation,
        replace(node, actions=()),
        table,
        header,
        columnar_ready=columnar_ready,
        initial_prefix=node.interface.prefix,
    )
    if result is None:
        from .kernels import execute_node
        from .planner import Interface

        if table.height:
            raise NotAdmitted(
                "NATIVE_BATCH", "Window output requires exact native encoding"
            )
        result = execute_node(
            compilation,
            replace(node, actions=()),
            initial=(Interface(node.interface.prefix), []),
        )
    return result, {
        **dependency,
        **stats,
        "native_binding_seconds": bind_seconds,
        "native_kernel_seconds": perf_counter()
        - kernel_at
        + stats["native_pointwise_seconds"],
        "native_read_seconds": reader_seconds - stats["native_pointwise_seconds"],
        "native_source_bytes": sum(r["native_source_bytes"] for r in reads),
        "native_source_gets": sum(r["native_source_gets"] for r in reads),
        "native_hedged_gets": sum(r.get("native_hedged_gets", 0) for r in reads),
        "native_open_seconds": sum(r.get("native_open_seconds", 0) for r in reads),
        "native_footer_seconds": sum(r.get("native_footer_seconds", 0) for r in reads),
        "native_footer_gets": sum(r.get("native_footer_gets", 0) for r in reads),
        "native_select_seconds": sum(r.get("native_select_seconds", 0) for r in reads),
        "native_transfer_seconds": sum(r.get("native_transfer_seconds", 0) for r in reads),
        "source_object_count": len(reads),
        "native_transfer_profile": transfer_profiles(reads),
        "source_transfer_and_digest_seconds": reader_seconds
        - stats["native_pointwise_seconds"]
        - stats["native_admission_seconds"],
        "native_read_mode": "bounded_window_batches",
        "source_row_groups": sum(r["source_row_groups"] for r in reads),
        "source_row_groups_read": sum(r["source_row_groups_read"] for r in reads),
        "source_row_groups_pruned": sum(r.get("source_row_groups_pruned", 0) for r in reads),
    }
