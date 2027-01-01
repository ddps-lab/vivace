"""Exact columnar state objects with measured reads/writes and checksums."""

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import lcm
from pathlib import Path
import io, json
import uuid
import gzip
from collections import defaultdict
from contextlib import contextmanager
import polars as pl

from .algebra import Record, NotAdmitted
from .kernels import Message
from .serde import encode, decode, encode_cells


def compress_control(name, body):
    if name.startswith("jobs/") and name.endswith(".json") and len(body) > 1024:
        compressed = gzip.compress(body, 1, mtime=0)    # (level 9 took three times as long for a quarter fewer bytes)
        if len(compressed) < len(body):
            return name + ".gz", compressed
    return name, body


def decompress_control(name, body):
    if name.endswith((".json.xz", ".json.zz")):
        from .graph_parts import decompress
        return decompress(body)
    return gzip.decompress(body) if name.endswith(".json.gz") else body


# Use the same Parquet encoding for inline and stored messages.
MESSAGE_PARQUET = dict(compression="zstd", compression_level=1, statistics=False)
# An inline message includes the complete frame and avoids a separate object read.
INLINE_ENCODE_FACTOR = 64
# Rows from which a state-change payload stores its instants as differences
# (stored_differences).
DIFFERENCE_MIN_ROWS = 1024


def stored_differences(table, description):
    """(table as stored, [columns stored as differences]).

    A state-change payload holds one row per instant, in time order within
    its group, so neighbouring instants are close. Its column of instants is
    stored as each row's difference from the row before (the first row keeps
    its instant): the differences repeat far more often than the instants and
    compress to a fraction of the plain column (the 64 inputs of an h16
    time-exchange reducer, 13.9M rows: 62.4 MB plain, 9.2 MB as differences).
    The running sum of the stored column is the column, exactly and for any
    row order, while every difference fits Int64: the column must be Int64
    without NULLs and span less than 2**62. Any other table is stored as it
    is. The header lists the columns under `stored.difference`; `records`
    describes the table the writer was given, and the readers of this store
    (read_table, payload_table, iter_table_batches) return that table.
    """
    if description.get('encoding') != 'state_changes' or table.height < DIFFERENCE_MIN_ROWS:
        return table, []
    time = (description.get('fields') or {}).get('__event_time') or {}
    column = time.get('column')
    if time.get('kind') != 'scaled' or table.schema.get(column) != pl.Int64:
        return table, []
    series = table[column]
    if series.null_count() or series.max() - series.min() >= 2**62:
        return table, []
    return table.with_columns(series.diff().fill_null(series[0]).alias(column)), [column]


def stored_header(differences):
    """The header entry of a payload's stored form; no entry for a plain payload."""
    return {'stored': {'difference': list(differences)}} if differences else {}


def restore_stored(table, header):
    """The table its writer was given: the running sums of the columns stored as differences."""
    stored = header.get('stored')
    if not stored:
        return table
    if not isinstance(stored, dict) or set(stored) != {'difference'} or not isinstance(stored['difference'], list):
        raise NotAdmitted('PAYLOAD_STORAGE', 'Unknown stored form of a payload')
    if any(table.schema.get(column) != pl.Int64 for column in stored['difference']):
        raise NotAdmitted('PAYLOAD_STORAGE', 'A column stored as differences is an Int64 column of its payload')
    return table.with_columns(pl.col(column).cum_sum() for column in stored['difference'])


def restore_stored_batches(batches, header):
    """`restore_stored` over consecutive batches of one payload: each batch continues the running sums."""
    if not header.get('stored'):
        yield from batches
        return
    last = {}
    for batch in batches:
        batch = restore_stored(batch, header)
        if last:
            batch = batch.with_columns(pl.col(column) + value for column, value in last.items())
        if batch.height:
            last = {column: int(batch[column][-1]) for column in header['stored']['difference']}
        yield batch


def note_write(store, **values):
    """Accumulate output-write metrics for this store."""
    profile = getattr(store, "write_profile", None)
    if profile is None:
        profile = store.write_profile = {}
    for key, value in values.items():
        profile[key] = profile.get(key, 0) + value


def write_profile_since(store, mark):
    """The output-write profile accumulated since `mark` (a copy of an earlier profile)."""
    profile = getattr(store, "write_profile", None) or {}
    return {k: round(v - mark.get(k, 0), 6) if isinstance(v, float) else v - mark.get(k, 0)
            for k, v in sorted(profile.items()) if v != mark.get(k, 0)}


def write_profile_mark(store):
    return dict(getattr(store, "write_profile", None) or {})


class _Tee:
    """File-like sink for a Parquet writer: forwards to an object writer, digests and counts the payload."""

    def __init__(self, writer):
        self.writer, self.digest, self.size = writer, sha256(), 0

    def write(self, data):
        self.digest.update(data)
        self.size += len(data)
        return self.writer.write(data)

    def flush(self):
        pass

    def close(self):
        pass

    def tell(self):
        return self.size

    def seekable(self):
        return False

    def writable(self):
        return True

    def readable(self):
        return False


class LocalObjectWriter:
    """Write a local object incrementally while producing its bytes."""

    def __init__(self, store, name):
        if name.endswith(".json"):
            raise NotAdmitted("OBJECT_STREAM", "Control documents are written whole")
        self.store, self.name = store, name
        self.path = store.path(name)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temp = self.path.with_suffix(self.path.suffix + "." + uuid.uuid4().hex + ".tmp")
        self.handle = self.temp.open("wb")
        self.digest = sha256()
        self.size = 0
        self.reference = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if self.reference is None:
            self.abort()
        return False

    def write(self, data):
        self.handle.write(data)
        self.digest.update(data)
        self.size += len(data)
        return len(data)

    def close(self):
        from time import perf_counter
        if self.reference is not None:
            return self.reference
        waited = perf_counter()
        self.handle.close()
        self.temp.replace(self.path)
        self.store.write_bytes += self.size
        self.store.puts += 1
        self.reference = {"key": self.name, "bytes": self.size, "sha256": self.digest.hexdigest()}
        note_write(self.store, objects=1, parts=1, bytes=self.size, put_wait_seconds=perf_counter() - waited)
        return self.reference

    def abort(self):
        if self.reference is None:
            self.handle.close()
            self.temp.unlink(missing_ok=True)


def numeric_column(values, name):
    normalized = [
        None if v is None else v if isinstance(v, F) else F(v) for v in values
    ]
    nonnull = [v for v in normalized if v is not None]
    if not nonnull:
        return [], {"kind": "null"}
    scale = 1
    for v in nonnull:
        scale = lcm(scale, v.denominator)
        if scale.bit_length() > 120:
            break
    if scale.bit_length() <= 120:
        numbers = [
            None if v is None else v.numerator * (scale // v.denominator)
            for v in normalized
        ]
        if max(abs(n) for n in numbers if n is not None) < 2**127:
            dtype = (
                pl.Int64
                if max(abs(n) for n in numbers if n is not None) < 2**63
                else pl.Int128
            )
            return [pl.Series(name, numbers, dtype=dtype)], {
                "kind": "scaled",
                "column": name,
                "scale": str(scale),
            }
    return [
        pl.Series(
            name + "_n",
            [None if v is None else str(v.numerator) for v in normalized],
            dtype=pl.String,
        ),
        pl.Series(
            name + "_d",
            [None if v is None else str(v.denominator) for v in normalized],
            dtype=pl.String,
        ),
    ], {"kind": "fraction", "numerator": name + "_n", "denominator": name + "_d"}


def encode_records(records):
    data = {}
    state_width = 0
    for r in records:
        if "__state__" in r.data:
            state_width = len(r.data["__state__"])
            break
    names = sorted(set().union(*(set(r.data) - {"__state__"} for r in records)))
    for n in names:
        data[n] = [r.data.get(n) for r in records]
    for i in range(state_width):
        data[f"$s{i}"] = [r.data["__state__"][i] for r in records]
    temporal = bool(records and records[0].start is not None)
    if temporal:
        data["$from"] = [r.start for r in records]
        data["$to"] = [r.end for r in records]
    series = [pl.Series("_row", range(len(records)), dtype=pl.Int64)]
    descriptors = {}
    for i, (name, values) in enumerate(data.items()):
        physical = f"c{i}"
        known = [v for v in values if v is not None]
        if (
            known
            and len(known) == len(values)
            and isinstance(known[0], (bool, str))
            and all(v == known[0] for v in values)
        ):
            descriptors[name] = {"kind": "literal", "value": known[0]}
        elif known and all(isinstance(v, bool) for v in known):
            series.append(pl.Series(physical, values, dtype=pl.Boolean))
            descriptors[name] = {"kind": "bool", "column": physical}
        elif known and all(isinstance(v, str) for v in known):
            series.append(pl.Series(physical, values, dtype=pl.String))
            descriptors[name] = {"kind": "string", "column": physical}
        else:
            columns, description = numeric_column(values, physical)
            series.extend(columns)
            descriptors[name] = description
    return pl.DataFrame(series), {
        "rows": len(records),
        "temporal": temporal,
        "state_width": state_width,
        "has_state": any("__state__" in r.data for r in records),
        "fields": descriptors,
    }


def decode_records(table, description):
    if description["rows"] == 0:
        return []
    values = {}
    for name, d in description["fields"].items():
        if d["kind"] == "null":
            values[name] = [None] * table.height
        elif d["kind"] == "literal":
            values[name] = [d["value"]] * table.height
        elif d["kind"] in ("bool", "string"):
            values[name] = table[d["column"]].to_list()
        elif d["kind"] == "json_struct":
            values[name] = table[d["column"]].struct.json_encode().to_list()
        elif d["kind"] == "scaled":
            scale = int(d["scale"])
            cache = {}
            values[name] = [
                None if x is None else cache[x] if x in cache else cache.setdefault(x, F(x, scale))
                for x in table[d["column"]].to_list()
            ]
        else:
            values[name] = [
                None if n is None else F(int(n), int(den))
                for n, den in zip(table[d["numerator"]], table[d["denominator"]])
            ]
    out = []
    for i in range(table.height):
        data = {n: xs[i] for n, xs in values.items() if not n.startswith("$")}
        if description.get("has_state", bool(description["state_width"])):
            data["__state__"] = tuple(
                values[f"$s{j}"][i] for j in range(description["state_width"])
            )
        out.append(
            Record(
                values["$from"][i] if description["temporal"] else None,
                values["$to"][i] if description["temporal"] else None,
                data,
            )
        )
    return out


def event_records(records):
    """Exact changes of completed nonnegative/Boolean partial traces.

    Encoding changes is transport only: reconstruction precedes the aggregate
    merge, so signed changes are never passed through OR or count saturation.
    """
    if not records or records[0].start is None or "__state__" not in records[0].data:
        return None
    bools = tuple(isinstance(x, bool) for x in records[0].data["__state__"])
    width = len(bools)
    events = {}
    for r in records:
        state = r.data["__state__"]
        if any(v is None or not isinstance(v, (F, int, bool)) for v in state):
            return None
        metadata = tuple(sorted((k, v) for k, v in r.data.items() if k != "__state__"))
        for t, sign in ((r.start, 1), (r.end, -1)):
            values = events.setdefault((metadata, t), [0] * (width + 1))
            for i, v in enumerate(state):
                values[i] += sign * int(v) if isinstance(v, bool) else sign * v
            values[-1] += sign
    result = [
        Record(
            None,
            None,
            {
                **dict(meta),
                "__event_time": t,
                "__active": v[-1],
                "__state__": tuple(v[:-1]),
            },
        )
        for (meta, t), v in sorted(events.items(), key=repr)
        if any(v)
    ]
    # A positive numeric coordinate determines trace presence. This produces
    # the ordinary time/count-delta carrier for positive count traces, while
    # preserving the same decoded full state as the interval representation.
    positive = next(
        (
            i
            for i, b in enumerate(bools)
            if not b and all(r.data["__state__"][i] > 0 for r in records)
        ),
        None,
    )
    constants = {
        i: records[0].data["__state__"][i]
        for i, b in enumerate(bools)
        if b
        and all(
            r.data["__state__"][i] == records[0].data["__state__"][i] for r in records
        )
    }
    kept = [i for i in range(width) if i not in constants]
    # Verify the disjoint trace premise before encoding away the active count.
    counts = defaultdict(int)
    for (meta, t), v in sorted(
        events.items(), key=lambda item: (repr(item[0][0]), item[0][1])
    ):
        counts[meta] += v[-1]
        if counts[meta] not in (0, 1):
            return None
    compact_events = []
    for record in result:
        data = dict(record.data)
        data["__state__"] = tuple(data["__state__"][i] for i in kept)
        if positive is not None:
            data.pop("__active")
        compact_events.append(Record(None, None, data))
    return compact_events, {
        "booleans": bools,
        "kept": kept,
        "constants": {str(k): v for k, v in constants.items()},
        "positive": positive,
    }


def restore_events(records, bools):
    if isinstance(bools, dict):
        layout = bools
        bools = layout["booleans"]
        kept = layout["kept"]
        constants = {int(k): v for k, v in layout["constants"].items()}
        positive = layout["positive"]
    else:
        kept = list(range(len(bools)))
        constants = {}
        positive = None
    groups = defaultdict(list)
    for r in records:
        meta = tuple(
            sorted(
                (k, v)
                for k, v in r.data.items()
                if k not in ("__state__", "__event_time", "__active")
            )
        )
        groups[meta].append(r.data)
    out = []
    for meta, events in groups.items():
        state = [F(0)] * len(bools)
        active = 0
        events.sort(key=lambda e: e["__event_time"])
        for i, event in enumerate(events):
            for j, delta in zip(kept, event["__state__"]):
                state[j] += delta
            active = (
                int(state[positive] > 0)
                if positive is not None
                else active + event["__active"]
            )
            for j, value in constants.items():
                state[j] = int(value) * active
            if active not in (0, 1):
                raise NotAdmitted("EVENT_OWNERSHIP", "Overlapping state traces")
            if active and i + 1 < len(events):
                if any(state[j] not in (0, 1) for j, b in enumerate(bools) if b):
                    raise NotAdmitted("EVENT_BOOLEAN", "Invalid reconstructed Boolean")
                value = tuple(bool(x) if b else x for x, b in zip(state, bools))
                out.append(
                    Record(
                        event["__event_time"],
                        events[i + 1]["__event_time"],
                        {**dict(meta), "__state__": value},
                    )
                )
        if active or any(state):
            raise NotAdmitted("EVENT_CLOSURE", "Unclosed state trace")
    return out


def header_witnesses(header):
    return {int(k): frozenset(v) for k, v in (header.get("witnesses") or {}).items()}


@dataclass
class ObjectStore:
    root: Path
    read_bytes: int = 0
    write_bytes: int = 0
    gets: int = 0
    puts: int = 0

    def __post_init__(self):
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    def reference(self, name, body):
        """The reference `put(name, body)` returns, computed without writing:
        the stored name and bytes are the deterministic compression of the body."""
        name, body = compress_control(name, body)
        return {"key": name, "bytes": len(body), "sha256": sha256(body).hexdigest()}

    def put(self, name, body):
        name, body = compress_control(name, body)
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + "." + uuid.uuid4().hex + ".tmp")
        temp.write_bytes(body)
        temp.replace(path)
        self.write_bytes += len(body)
        self.puts += 1
        return {"key": name, "bytes": len(body), "sha256": sha256(body).hexdigest()}

    def writer(self, name):
        """A streamed write of object `name` (LocalObjectWriter; S3ObjectStore streams to S3)."""
        return LocalObjectWriter(self, name)

    def put_pack(self, name, segments):
        """Write ordered segments to one object, returning the object reference and a byte range for
        each label."""
        labels, spans, position = set(), [], 0
        with self.writer(name) as writer:
            for label, blob in segments:
                if label in labels:
                    raise NotAdmitted('OBJECT_PACK', 'Pack segment labels must be distinct')
                if not blob:
                    raise NotAdmitted('OBJECT_PACK', 'Pack segments must be nonempty')
                labels.add(label)
                spans.append((label, position, position + len(blob), sha256(blob).hexdigest()))
                writer.write(blob)
                position += len(blob)
            stored = writer.close()
        if stored['key'] != name or stored['bytes'] != position:
            raise NotAdmitted('OBJECT_PACK', 'Pack object differs from its segments')
        return stored, {label: {'key': name, 'bytes': stop - start, 'sha256': digest,
                                'segment': [start, stop, position]}
                        for label, start, stop, digest in spans}

    def put_pack_objects(self, name, segments, *, max_object_bytes, min_object_bytes, tail_bytes=0):
        """Group segments into objects that fit a single PUT. The estimated remaining bytes determine
        when to start the next object."""
        from time import perf_counter
        from .object_packs import closes
        labels, objects, spans, pending = set(), [], [], []
        buffer, position, sizes = [], 0, {}

        def close():
            nonlocal buffer, position
            index = len(objects)
            object_name = name if index == 0 else f'{name}.{index}'
            body = b''.join(blob for _, blob, _ in buffer)
            sizes[object_name] = len(body)
            spans.extend((label, object_name, start, start + len(blob), sha256(blob).hexdigest())
                         for label, blob, start in buffer)
            objects.append(object_name)
            pending.append((object_name, self._send_object(object_name, body)))
            buffer, position = [], 0

        try:
            for label, blob, after in segments:
                if label in labels:
                    raise NotAdmitted('OBJECT_PACK', 'Pack segment labels must be distinct')
                if not blob:
                    raise NotAdmitted('OBJECT_PACK', 'Pack segments must be nonempty')
                labels.add(label)
                buffer.append((label, blob, position))
                position += len(blob)
                if closes(position, after, max_object_bytes, min_object_bytes, tail_bytes):
                    close()
        except BaseException:
            # Objects already sent finish before the caller's error is raised;
            # no commit references them (their names are this attempt's).
            for _, sent in pending:
                sent.exception()
            raise
        waited = perf_counter()
        if not labels:
            raise NotAdmitted('OBJECT_PACK', 'A pack needs at least one segment')
        if buffer:
            close()
        stored = []
        put_seconds = 0.0
        for object_name, sent in pending:
            reference, seconds = sent.result()
            if reference['key'] != object_name or reference['bytes'] != sizes[object_name]:
                raise NotAdmitted('OBJECT_PACK', 'Pack object differs from its segments')
            stored.append(reference)
            put_seconds += seconds
        note_write(self, objects=len(stored), multipart_objects=0, parts=len(stored),
                   bytes=sum(sizes.values()), put_wait_seconds=perf_counter() - waited,
                   part_seconds_sum=put_seconds, segments=len(spans))
        return stored, {label: {'key': object_name, 'bytes': stop - start, 'sha256': digest,
                                'segment': [start, stop, sizes[object_name]]}
                        for label, object_name, start, stop, digest in spans}

    def _send_object(self, name, body):
        """A finished future of (put reference, seconds): a local put is synchronous."""
        from concurrent.futures import Future
        from time import perf_counter
        began = perf_counter()
        future = Future()
        future.set_result((self.put(name, body), perf_counter() - began))
        return future

    def register_inline(self, reference, body):
        """Resolve an object reference to the bytes carried in its producer's commit."""
        if len(body) != reference["bytes"] or sha256(body).hexdigest() != reference["sha256"]:
            raise NotAdmitted("OBJECT_DIGEST", reference["key"])
        self.__dict__.setdefault("inline_objects", {})[reference["key"]] = bytes(body)

    def inline_object(self, key):
        return (self.__dict__.get("inline_objects") or {}).get(key)

    def get(self, reference):
        if reference.get("segment") is not None:
            from .object_packs import read_segment
            return read_segment(self, reference)
        inline = self.inline_object(reference["key"])
        if inline is not None:
            from .object_packs import inline_bytes
            return decompress_control(reference["key"], inline_bytes(inline, reference))
        body = self.path(reference["key"]).read_bytes()
        self.read_bytes += len(body)
        self.gets += 1
        if (
            len(body) != reference["bytes"]
            or sha256(body).hexdigest() != reference["sha256"]
        ):
            raise NotAdmitted("OBJECT_DIGEST", reference["key"])
        return decompress_control(reference["key"], body)

    def path(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise NotAdmitted("OBJECT_KEY", name)
        return path

    def write_message(self, name, message, *, inline_max_bytes=0):
        """Persist a message of records: a payload object and a header object.

        A message whose one-object form (the Parquet payload, the header JSON
        and a length trailer, as write_columnar_message frames it) is at most
        `inline_max_bytes` bytes is not stored; the reference carries its
        bytes (`inline`) to the commit, exactly as an inline columnar message.
        """
        table, description = encode_records(message.records)
        payload = io.BytesIO()
        table.write_parquet(payload, compression="zstd")
        description["encoding"] = "intervals"
        if message.interface.summary:
            events = event_records(message.records)
            if events is not None:
                event_table, event_description = encode_records(events[0])
                event_payload = io.BytesIO()
                event_table.write_parquet(event_payload, compression="zstd")
                if event_payload.tell() < payload.tell():
                    payload = event_payload
                    description = event_description
                    description.update(
                        encoding="state_changes",
                        event_layout=events[1],
                        decoded_rows=len(message.records),
                    )
        metadata = {
            "owner": message.owner,
            "cells": encode_cells(message.cells),
            "query_id": message.query_id,
            "snapshot": message.snapshot,
            "interface": encode(message.interface),
            "records": description,
        }
        if message.witnesses:
            metadata["witnesses"] = {str(k): sorted(v) for k, v in message.witnesses.items()}
        if inline_max_bytes and payload.tell() < inline_max_bytes:
            from .object_packs import message_suffix
            body, key = payload.getvalue(), name + ".msg"
            segment = {"key": key, "bytes": len(body), "sha256": sha256(body).hexdigest(),
                       "segment": [0, len(body), None]}
            framed = body + message_suffix({**metadata, "payload": segment})
            if len(framed) <= inline_max_bytes:
                note_write(self, inline_objects=1, inline_bytes=len(framed))
                return {"key": key, "bytes": len(framed), "sha256": sha256(framed).hexdigest(),
                        "payload_bytes": len(body), "message_bytes": len(framed), "message_object": True,
                        "inline": framed}
        # the header names the payload by its size and digest, which are known before it is stored, so the two
        # objects are written together; neither can be read before the task commits.
        body = payload.getvalue()
        data = self.reference(name + ".parquet", body)
        metadata["payload"] = data
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            header = pool.submit(self.put, name + ".json",
                                 json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
            if self.put(name + ".parquet", body) != data:
                raise NotAdmitted("OBJECT_REFERENCE", "The stored payload differs from its computed reference")
            header = header.result()
        return {**header, "payload_bytes": data["bytes"]}

    def write_result_part(self, name, table, description, metadata):
        """Stream a final part and publish its small digest-bound header separately.

        The barrier closer reads only the header; the client reads the payload.
        Paths and encodings match ordinary .parquet/.json message objects.
        """
        from concurrent.futures import ThreadPoolExecutor
        from time import perf_counter
        began = perf_counter()
        with self.writer(name + '.parquet') as writer:
            table.write_parquet(writer, **MESSAGE_PARQUET)
            encoded = perf_counter()
            # every byte of the payload has been produced, so its reference is known and the header goes out
            # while the payload's last bytes are stored; neither can be read before the task commits.
            payload = {'key': name + '.parquet', 'bytes': writer.size, 'sha256': writer.digest.hexdigest()}
            with ThreadPoolExecutor(max_workers=1) as pool:
                header = pool.submit(self.put, name + '.json', json.dumps(
                    {**metadata, 'records': description, 'payload': payload},
                    sort_keys=True, separators=(',', ':')).encode())
                if writer.close() != payload:
                    raise NotAdmitted('OBJECT_REFERENCE', 'The stored payload differs from its computed reference')
                header = header.result()
        note_write(self, encode_seconds_sum=encoded - began, segments=1)
        return {**header, 'payload_bytes': payload['bytes'],
                'message_bytes': header['bytes'] + payload['bytes']}

    def read_tables(self, references, max_workers=None):
        """Read committed child tables concurrently and yield them in plan order."""
        references = list(references)
        if len(references) <= 1:
            return [self.read_table(r) for r in references]
        from concurrent.futures import ThreadPoolExecutor
        from .exchange_io import RUNTIME_READER_PARALLELISM

        width = max_workers or RUNTIME_READER_PARALLELISM
        with ThreadPoolExecutor(max_workers=min(width, len(references))) as pool:
            tables = list(pool.map(self.read_table, references))
        from .runtime_common import mark_rss
        mark_rss('read')
        mark_rss('decode')
        return tables

    def read_messages(self, references, max_workers=8):
        references = list(references)
        if len(references) <= 1:
            return [self.read_message(r) for r in references]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(max_workers, len(references))) as pool:
            return list(pool.map(self.read_message, references))

    def read_table(self, reference):
        if 'time_partition' in reference:
            from .time_exchange_objects import read_partition
            return read_partition(self,reference)
        from .object_packs import is_message, split_message
        body = self.get(reference)
        if is_message(body):
            # A single byte range covers the segment header and payload.
            header, payload = split_message(body)
            return restore_stored(pl.read_parquet(io.BytesIO(payload)), header), header
        header = json.loads(body)
        if header.get("encoding") == "ready_union":
            from .terminal_delivery import read_union

            return read_union(self, header)
        return self.payload_table(header), header

    def payload_table(self, header):
        """The table of a stored message whose header the caller holds: its payload object or its chunk parts."""
        if header.get('encoding') == 'columnar_parts':
            return pl.concat(list(self.iter_table_batches(header)), how='vertical_relaxed')
        return restore_stored(pl.read_parquet(io.BytesIO(self.get(header["payload"]))), header)

    def read_payload_tables(self, headers, max_workers=None):
        """Read message payloads in order using the validated headers supplied by the caller."""
        headers = list(headers)
        if len(headers) <= 1:
            return [self.payload_table(h) for h in headers]
        from concurrent.futures import ThreadPoolExecutor
        from .exchange_io import RUNTIME_READER_PARALLELISM

        with ThreadPoolExecutor(max_workers=min(max_workers or RUNTIME_READER_PARALLELISM, len(headers))) as pool:
            return list(pool.map(self.payload_table, headers))

    def read_header(self, reference):
        """The JSON header of a committed message object or message segment."""
        from .object_packs import is_message, split_message
        body = self.get(reference)
        return split_message(body)[0] if is_message(body) else json.loads(body)

    def write_message_pack(self, name, items, *, max_workers=1):
        """Columnar messages [(label, table, description, metadata)] as message segments of one object.

        Returns (pack reference, {label: segment reference}, payload bytes).
        Each segment's header names its payload's own range in this pack
        (`payload.segment`, object size null), so a streaming reader can open
        the payload alone; every other field is the header write_columnar_message
        writes.
        """
        from time import perf_counter
        from .object_packs import message_segment
        from .exchange_io import ordered_map
        def encoded(item):
            label, table, description, metadata = item
            began = perf_counter()
            payload = io.BytesIO()
            table, differences = stored_differences(table, description)
            table.write_parquet(payload, **MESSAGE_PARQUET)
            return (label, payload.getvalue(), description, {**metadata, **stored_header(differences)},
                    perf_counter() - began)
        totals = dict(position=0, payload=0, encode=0.0)

        def segments():
            # Segments stream into the pack as the ordered encodes finish.
            for label, payload, description, metadata, seconds in ordered_map(encoded, items, max_workers):
                position = totals['position']
                data = {"key": name, "bytes": len(payload), "sha256": sha256(payload).hexdigest(),
                        "segment": [position, position + len(payload), None]}
                segment = message_segment(payload, {**metadata, "records": description, "payload": data})
                totals.update(position=position + len(segment), payload=totals['payload'] + len(payload),
                              encode=totals['encode'] + seconds)
                yield label, segment
        stored, references = self.put_pack(name, segments())
        note_write(self, encode_seconds_sum=totals['encode'], segments=len(references))
        return stored, references, totals['payload']

    def write_message_segments(self, name, items, *, max_workers, max_object_bytes, min_object_bytes, tail_bytes=0,
                               compact=False):
        """Write columnar messages as individually addressable segments of an exchange object."""
        from time import perf_counter
        from .object_packs import closes, message_segment
        from .exchange_io import ordered_map
        items = list(items)
        if not items:
            raise NotAdmitted('OBJECT_PACK', 'A message pack needs at least one segment')
        remaining, rows = [], sum(table.height for _, table, _, _ in items)
        for _, table, _, _ in items:
            rows -= table.height
            remaining.append(rows)

        def encoded(item):
            label, table, description, metadata = item
            began = perf_counter()
            payload = io.BytesIO()
            if compact:
                table, differences = stored_differences(table, description)
                metadata = {**metadata, **stored_header(differences)}
            table.write_parquet(payload, **MESSAGE_PARQUET)
            return label, payload.getvalue(), description, metadata, table.height, perf_counter() - began
        totals = dict(position=0, index=0, payload=0, encode=0.0, rows=0, bytes=0)

        def segments():
            for number, (label, payload, description, metadata, height, seconds) in enumerate(
                    ordered_map(encoded, items, max_workers)):
                position, index = totals['position'], totals['index']
                key = name if index == 0 else f'{name}.{index}'
                data = {"key": key, "bytes": len(payload), "sha256": sha256(payload).hexdigest(),
                        "segment": [position, position + len(payload), None]}
                segment = message_segment(payload, {**metadata, "records": description, "payload": data})
                totals.update(payload=totals['payload'] + len(payload), encode=totals['encode'] + seconds,
                              rows=totals['rows'] + height, bytes=totals['bytes'] + len(segment))
                after = remaining[number] * totals['bytes'] / totals['rows'] if totals['rows'] else 0
                end = position + len(segment)
                # put_pack_objects closes the object after this segment by the same rule.
                if closes(end, after, max_object_bytes, min_object_bytes, tail_bytes):
                    totals.update(position=0, index=index + 1)
                else:
                    totals['position'] = end
                yield label, segment, after
        stored, references = self.put_pack_objects(name, segments(), max_object_bytes=max_object_bytes,
                                                   min_object_bytes=min_object_bytes, tail_bytes=tail_bytes)
        note_write(self, encode_seconds_sum=totals['encode'], segments=len(references))
        return stored, references, totals['payload']

    @contextmanager
    def open_payload(self, reference):
        """Verify an immutable payload with bounded buffers, then expose a seekable file."""
        if reference.get('segment') is not None:
            from .object_packs import read_segment
            yield io.BytesIO(read_segment(self, reference))
            return
        inline = self.inline_object(reference['key'])
        if inline is not None:
            from .object_packs import inline_bytes
            yield io.BytesIO(inline_bytes(inline, reference))
            return
        with self.path(reference['key']).open('rb') as handle:
            digest = sha256()
            size = 0
            while block := handle.read(1024 * 1024):
                digest.update(block)
                size += len(block)
            self.read_bytes += size
            self.gets += 1
            if size != reference['bytes'] or digest.hexdigest() != reference['sha256']:
                raise NotAdmitted('OBJECT_DIGEST', reference['key'])
            handle.seek(0)
            yield handle

    def iter_table_batches(self, header, *, batch_rows=65536):
        """Read a committed Parquet payload by row group/batch, without a bytes copy."""
        if not isinstance(batch_rows, int) or isinstance(batch_rows, bool) or batch_rows < 1:
            raise ValueError('Positive Parquet batch size required')
        if header.get('encoding') == 'columnar_parts':
            total = 0
            if not header.get('fragments'):
                raise NotAdmitted('CHUNK_PARTS', 'Chunk message requires a typed empty part')
            for reference in header['fragments']:
                part = self.read_header(reference)
                expected = {k: v for k, v in header['records'].items() if k != 'rows'}
                actual = {k: v for k, v in part['records'].items() if k != 'rows'}
                if part.get('encoding') or actual != expected:
                    raise NotAdmitted('CHUNK_PARTS', 'Chunk part differs from its message schema')
                table = restore_stored(pl.read_parquet(io.BytesIO(self.get(part['payload']))), part)
                if table.height != part['records']['rows']:
                    raise NotAdmitted('CHUNK_PARTS', 'Chunk part row count differs')
                total += table.height
                # Parts are bounded by the producer's decode/output budgets.
                yield from table.iter_slices(batch_rows) if table.height else (table,)
            if total != header['records']['rows']:
                raise NotAdmitted('CHUNK_PARTS', 'Concatenated chunk row count differs')
            return
        from .native_dependencies import ensure_arrow
        ensure_arrow(getattr(self, 'client', None))
        import pyarrow.parquet as pq

        with self.open_payload(header['payload']) as handle:
            parquet = pq.ParquetFile(handle)
            yield from restore_stored_batches(
                (pl.from_arrow(batch) for batch in parquet.iter_batches(batch_size=batch_rows, use_threads=False)),
                header)

    def write_columnar_message(self, name, table, description, metadata, *, inline_max_bytes=0):
        """Persist a validated columnar result without converting it to Python rows. Small messages
        can travel with the task commit."""
        from time import perf_counter
        from .object_packs import message_suffix
        key = name + ".msg"
        table, differences = stored_differences(table, description)
        metadata = {**metadata, **stored_header(differences)}
        if inline_max_bytes and table.estimated_size() <= INLINE_ENCODE_FACTOR * inline_max_bytes:
            began = perf_counter()
            buffer = io.BytesIO()
            table.write_parquet(buffer, **MESSAGE_PARQUET)
            payload = buffer.getvalue()
            encoded = perf_counter()
            data = {"key": key, "bytes": len(payload), "sha256": sha256(payload).hexdigest(),
                    "segment": [0, len(payload), None]}
            body = payload + message_suffix({**metadata, "records": description, "payload": data})
            framed = perf_counter()
            note_write(self, encode_seconds_sum=encoded - began, frame_seconds=framed - encoded, segments=1)
            if len(body) <= inline_max_bytes:
                note_write(self, inline_objects=1, inline_bytes=len(body))
                return {"key": key, "bytes": len(body), "sha256": sha256(body).hexdigest(),
                        "payload_bytes": len(payload), "message_bytes": len(body), "message_object": True,
                        "inline": body}
            # Encoded but too large to carry: the same bytes are stored.
            with self.writer(key) as writer:
                writer.write(body)
                stored = writer.close()
            return {**stored, "payload_bytes": len(payload), "message_bytes": stored["bytes"], "message_object": True}
        # The Parquet encoder streams into the object writer, so a large result goes up in parts while
        # it is still being encoded.
        with self.writer(key) as writer:
            began = perf_counter()
            payload = _Tee(writer)
            table.write_parquet(payload, **MESSAGE_PARQUET)
            encoded = perf_counter()
            data = {"key": key, "bytes": payload.size, "sha256": payload.digest.hexdigest(),
                    "segment": [0, payload.size, None]}
            writer.write(message_suffix({**metadata, "records": description, "payload": data}))
            framed = perf_counter()
            stored = writer.close()
        note_write(self, encode_seconds_sum=encoded - began, frame_seconds=framed - encoded, segments=1)
        return {**stored, "payload_bytes": payload.size, "message_bytes": stored["bytes"], "message_object": True}

    def read_message(self, reference):
        table, header = self.read_table(reference)
        records = decode_records(table, header["records"])
        if header["records"].get("encoding") == "state_changes":
            records = restore_events(
                records,
                header["records"].get(
                    "event_layout", header["records"].get("booleans")
                ),
            )
        return Message(
            header["owner"],
            decode(header["cells"]),
            header["query_id"],
            header["snapshot"],
            decode(header["interface"]),
            records,
            header_witnesses(header),
        )

    def metrics(self):
        return {
            "object_bytes_read": self.read_bytes,
            "object_bytes_written": self.write_bytes,
            "get_requests": self.gets,
            "put_requests": self.puts,
        }
