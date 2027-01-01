"""Canonical answer checks shared by the local and cloud drivers."""

import hashlib
import json
from types import SimpleNamespace
from datetime import datetime, timezone
from fractions import Fraction as F
from vivace.observation_exec.algebra import Record
from vivace.observation_exec.native_identity import native_key
from reproduction.common import require, unique
from evaluation.scope import paper
from support.workload import COHORTS
from vivace.observation_exec.algebra import canonical, jsonable
from vivace.observation_exec.codec import decode_records
from vivace.observation_exec.native_results import result_frame
from vivace.observation_exec.ready_merge import ColumnarReady


def frame_result(frame, query, provider):
    """Coincident boundaries can disappear during key-wise coalescing."""
    from types import SimpleNamespace

    import polars as pl

    from vivace.observation_exec.native_results import (
        canonical_submitted_frame,
        result_frame,
    )

    kind = {"S1": "q1", "S2": "q3_i", "S3": "q3_u", "S4": "q3_d", "S6": "q4"}[query]
    pk = list(json.loads(COHORTS[provider][0]))
    spec = SimpleNamespace(group_column="Region", aggregation_value_column="SpotPrice")
    schema = result_frame([], kind, spec, pk, None).schema
    if not isinstance(frame, pl.DataFrame):
        frame = pl.from_arrow(frame.fetch_arrow_table())
    height = frame.height
    fields = {k.lower(): k for k in frame.columns}
    columns = []
    for k, typ in schema.items():
        col = pl.col(fields[k.lower()])
        if isinstance(typ, pl.Datetime):
            col = col.dt.replace_time_zone("UTC")
        columns.append(col.cast(typ, strict=True).alias(k))
    projected = frame.select(columns)
    del frame
    require(not any(projected.null_count().row(0)), query + " NULL output")
    normalized = canonical_submitted_frame(projected, kind, spec, pk)
    compact = normalized.select(sorted(normalized.columns)).with_columns(
        pl.col(k).dt.epoch("us") for k, typ in normalized.schema.items() if isinstance(typ, pl.Datetime)
    )
    basis = [(k, str(typ)) for k, typ in compact.schema.items()]
    h = hashlib.sha256(b"vivace_spotlake_exact_frame_csv_v1\n")
    h.update(json.dumps(basis, separators=(",", ":")).encode() + b"\n")
    # Preserve one CSV header while keeping the peak independent of the
    # total encoded byte size of the return value.
    for i, piece in enumerate(compact.iter_slices(64_000)):
        h.update(
            piece.write_csv(include_header=i == 0, quote_style="always", line_terminator="\n").encode()
        )
    return height, normalized.height, h.hexdigest()


def decoded(answer):
    if isinstance(answer, ColumnarReady):
        for block in answer.table.iter_slices(65536):
            yield from decode_records(block, dict(answer.description, rows=block.height))
    else:
        yield from answer


def compact(value):
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def integer(x):
    require(x == int(x), "Expected an exact integer")
    return int(x)


def orders(query, result):
    """Match the SQL units and preserve all eight R7 fields."""
    if query == "R7":

        def row(item):
            r = item.data
            part, supplier = map(int, json.loads(r["key"])["key"].split("/"))
            return (
                part,
                supplier,
                *[
                    integer(r[field])
                    for field in (
                        "supplycost",
                        "original_app_start",
                        "original_app_end",
                        "prev_original_app_start",
                        "prev_original_app_end",
                        "prev_supplycost",
                    )
                ],
            )

        digest = hashlib.sha256()
        values = sorted(row(r) for r in decoded(result))
        for fields in values:
            digest.update(("\t".join(map(str, fields)) + "\n").encode())
        return len(values), digest.hexdigest()
    data = [r.data for r in decoded(result)]
    if query == "R1":
        value = sorted(int(json.loads(r["key"])["key"]) for r in data)
        require(len(set(value)) == len(value), "Repeated customer")
    elif query == "R4":
        value = [
            [json.loads(r["key"])["key"], str(r["value"])] for r in sorted(data, key=lambda z: z["rank"])
        ]
    else:
        (one,) = data
        x = one["value"]
        if query == "R2" and x is not None:
            x *= 10**6  # the SQL reference records microseconds
        value = None if x is None else str(x)
    return len(data), compact(value)


def verify(case, result):
    k, q = case["case"], case["query"]
    if q.startswith("R"):
        n, digest = orders(q, result)
    elif q in ("S1", "S2", "S3", "S4", "S6"):
        kind = {"S1": "q1", "S2": "q3_i", "S3": "q3_u", "S4": "q3_d", "S6": "q4"}[q]
        provider = case["source"].lower()
        spec = SimpleNamespace(group_column="Region", aggregation_value_column="SpotPrice")
        params = json.loads(unique(paper("bindings"), "case")[k]["parameters"])
        frame = result_frame(
            result, kind, spec, list(json.loads(COHORTS[provider][0])), params["window_start"]
        )
        _, n, digest = frame_result(frame, q, provider)
    else:
        rows = canonical(list(decoded(result)))
        n, digest = len(rows), compact(jsonable(rows))
    target = unique(paper("answers"), "case")[k]
    require(
        n == int(target["canonical_rows"]) and target["answer_sha256"] == digest,
        (k, q, n, digest, "canonical result differs"),
    )
    return n, digest


def canonical_digest(db, text, name, native=False):
    if name == "R7":
        # The benchmark compares all eight returned integer fields as a bag.
        cursor = db.execute(f"SELECT * FROM ({text.rstrip(';')}) ORDER BY ALL")
        digest = hashlib.sha256()
        count = 0
        while rows := cursor.fetchmany(8192):
            for row in rows:
                require(len(row) == 8, "R7 schema")
                digest.update(("\t".join(str(int(x)) for x in row) + "\n").encode())
            count += len(rows)
        return count, digest.hexdigest()
    rows = db.execute(text).fetchall()
    if name == "R1":
        output = sorted(int(x[0]) for x in rows)
        require(len(set(output)) == len(output), "R1 duplicates")
    elif name == "R4":
        if native:
            rows = [(key.removeprefix("ps").replace("_", "|"), value) for key, value in rows]
        output = [[key, str(F(value))] for key, value in rows]
    elif name == "R2":
        ((micros, n),) = rows
        output = str(F(micros) / int(n)) if n else None
    else:
        ((value,),) = rows
        output = None if value is None else str(F(value) / (100 if name in ("R3b", "R6") else 1))
    return len(rows), hashlib.sha256(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def normalize(records, query, binding, provider):
    origin = datetime.fromisoformat(binding["start"])
    fields = list(json.loads(COHORTS[provider][0]))

    def when(value):
        delta = value.replace(tzinfo=timezone.utc) - origin
        return F(delta.days * 86400 + delta.seconds) + F(delta.microseconds, 10**6)

    out = []
    for a, b, *payload in records:
        if query == "S7":
            data = {"value": F(payload[0])}
        else:
            if query == "S8":
                *parts, value = payload
                rank = 1
            elif query == "S9":
                rank, value, *parts = payload
            else:
                raise ValueError(query)
            key = native_key(dict(zip(fields, parts, strict=True)), fields)
            data = {"key": key, "value": F(str(value)), "rank": F(rank)}
        out.append(Record(when(a), when(b), data))
    answer = canonical(out)
    raw = json.dumps(jsonable(answer), ensure_ascii=False, separators=(",", ":")).encode()
    return len(answer), hashlib.sha256(raw).hexdigest()
