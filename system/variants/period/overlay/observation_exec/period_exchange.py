"""Physical key-range exchange for aligned, clipped, immutable Parquet periods.

A collection is a planning index. A task always reads the actual Parquet
files, checking each object's own footer, ETag and range. A common customer
partition owns all years. This makes the full-window witness rule sound.
"""

from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import perf_counter

from .algebra import NotAdmitted
from .key_ranges import INDEX_KIND, digest_bounds, key_source_identity, validate_footer
from .runtime_common import json_bytes

PARALLEL_FILES = 6
COMMON = (
    "dataset",
    "format",
    "pk_columns",
    "group_column",
    "value_column",
    "schema_adapter",
    "epoch",
    "time_unit",
    "extra_columns",
)


def require(ok, reason):
    if not ok:
        raise NotAdmitted("PERIOD_EXCHANGE", reason)


def token(x):
    return sha256(json_bytes(x)).hexdigest()


def collection(members):
    """Return the file-set identity and a union index for the range cost model.

    Every group is represented exactly once, including groups overlapping
    another object's range. The union digest never substitutes for a member's
    footer during a read.
    """
    from .native import to_utc
    from .original_scd2 import raw_key_columns

    require(bool(members), "Empty collection")
    first = members[0]["source"]
    cols = raw_key_columns(first)
    require(
        len(cols) == 1 and first["format"] == "native_scd2",
        "One native SCD2 key required",
    )
    ids = set()
    groups = []
    last = None
    group_id = []
    for m in members:
        z = m["source"]
        ft = m["footer"]
        obj_id = key_source_identity(z)
        require(
            obj_id and obj_id not in ids, "An original object must belong to one period"
        )
        ids.add(obj_id)
        require(
            all(z.get(k) == first.get(k) for k in COMMON),
            "All original columns, epoch and units must match",
        )
        require(
            not any(
                z.get(k)
                for k in (
                    "carry_sources",
                    "key_range",
                    "row_group_range",
                    "period_objects",
                    "join_inputs",
                    "forms",
                )
            ),
            "The file list must be flat and unsliced",
        )
        require(
            to_utc(z["start"]) < to_utc(z["end"])
            and (last is None or last == to_utc(z["start"])),
            "Period gaps and overlaps are not admissible",
        )
        last = to_utc(z["end"])
        require(
            validate_footer(ft, z, cols) == ("int",) and ft["kind"] == INDEX_KIND,
            "Full integer primary-key footer required",
        )
        require(
            m.get("bounds_us") == [epoch_us(z["start"]), epoch_us(z["end"])],
            "Intervals must be certified clipped to their period",
        )
        group_id.append(
            [
                obj_id,
                z["sha256"],
                z["etag"],
                z["bytes"],
                ft["footer_sha256"],
                ft["key_bounds_sha256"],
                m["bounds_us"],
            ]
        )
        groups.extend(ft["row_groups"])
    if len(members) == 1:
        return first, members[0]["footer"]
    rows = sum(t["rows"] for t in groups)
    size = sum(t["source"]["bytes"] for t in members)
    fid = token(["union-of-footers", group_id])
    digest = token(["clipped-partitions-v1", group_id])
    src = {k: first[k] for k in COMMON if k in first}
    src.update(
        sha256=digest,
        bytes=size,
        footer_sha256=fid,
        start=first["start"],
        end=members[-1]["source"]["end"],
        read_mode="certified_ranges",
        period_objects=members,
    )
    ordered = sorted(groups, key=lambda row: (row["key_min"], row["key_max"]))
    indexed = [dict(g, index=i) for i, g in enumerate(ordered)]
    bounds = [[i, g["rows"], g["key_min"], g["key_max"]] for i, g in enumerate(indexed)]
    header = {
        "kind": INDEX_KIND,
        "footer_key_column": cols[0],
        "key_columns": cols,
        "key_types": ["int"],
        "rows": rows,
        "bytes": size,
        "etag": None,
        "footer_sha256": fid,
        "key_bounds_sha256": digest_bounds(bounds),
        "row_group_count": len(indexed),
        "row_groups": indexed,
    }
    validate_footer(header, src, cols)
    return src, header


def epoch_us(text):
    from .metadata_bounds import epoch_us as parse

    return parse(text)


def bind(source, footer, cuts, columns):
    """Rebind the index to all physical files before compiling the graph."""
    from .native_objects import key_range_manifest

    members = source["period_objects"]
    reconstructed, idx = collection(members)
    require(
        reconstructed == source and idx == footer,
        "Period membership, ordering or a row group has changed",
    )
    physical = [m["source"] for m in members]
    # The catalog has the complete index. Tasks require the binding only,
    # as each physical reader rechecks the bounds from its own Parquet footer.
    from .key_ranges import binding

    indices = {key_source_identity(m["source"]): binding(m["footer"]) for m in members}
    return key_range_manifest(physical, indices, cuts, columns=columns)


def read_intervals(source, rule, *, left, s3_client):
    """Use the release's projection and exact reader separately on each owned range."""
    import polars as pl

    from .coalesce import coalesce
    from .compact_join import read_intervals as read_single
    from .compact_join import shape

    if not source.get("carry_sources"):
        return read_single(source, rule, left=left, s3_client=s3_client)
    began = perf_counter()
    common = {k: v for k, v in source.items() if k != "carry_sources"}
    group = [{**common, **it} for it in source["carry_sources"]] + [common]
    # The own range and every earlier-file range are validated by the caller.
    records = [
        tuple(
            tuple(t.get("key_range", {}).get(c) or []) for c in ("columns", "lo", "hi")
        )
        for t in group
    ]
    require(
        all(k == records[0] for k in records) and records[0][0],
        "All objects of a task must share its exact key range",
    )

    def one(z):
        return read_single(z, rule, left=left, s3_client=s3_client)

    with ThreadPoolExecutor(max_workers=min(len(group), PARALLEL_FILES)) as pool:
        results = list(pool.map(one, group))
    frames = [item[0] for item in results]
    info = [item[2] for item in results]
    raw = pl.concat(frames, rechunk=False)
    del results, frames
    wall = perf_counter() - began
    if left and "identity" in raw.columns:
        raw = coalesce(
            raw,
            ["identity"],
            ["route"] + (["value"] if "value" in raw.columns else []),
            from_column="start",
            to_column="end",
        )
    elif not left:
        raw = coalesce(raw, ["route"], from_column="start", to_column="end")
    # The snapshot bag preserves multiplicity, including equal-valued orders.
    rel = "history" if left else rule["right_input"]
    sums = (
        "native_rows",
        "native_rows_after_prefix",
        "native_source_bytes",
        "native_source_gets",
        "source_row_groups_read",
        "source_row_groups_pruned",
        "source_hedges",
        "native_dependency_bytes",
        "native_dependency_seconds",
    )
    metrics = {k: sum(t.get(k, 0) or 0 for t in info) for k in sums}
    metrics.update(
        native_read_seconds=wall,
        native_kernel_seconds=perf_counter() - began - wall,
        compact_join_rule=rule["mode"],
        native_kernel_trace=info[0].get("native_kernel_trace", {}),
        period_files=len(group),
        period_rows=[z["native_rows"] for z in info],
        period_read_bytes=[z["native_source_bytes"] for z in info],
    )
    return raw, {"records": shape(rule, rel, raw.height)}, metrics


def time_edges(source, parts):
    """Epoch microseconds for each evenly subdivided physical period."""
    members = source.get("period_objects") or ()
    if len(members) < 2 or parts < len(members) or parts % len(members):
        return None
    each = parts // len(members)
    result = []
    for member in members:
        a, b = member["bounds_us"]
        require(b - a >= each, "Finer than the source clock")
        result.extend(a + (b - a) * i // each for i in range(each))
    result.append(members[-1]["bounds_us"][1])
    return result


def time_cuts(spec, source, parts):
    from fractions import Fraction

    from .time_tiling import window_cuts

    edges = time_edges(source, parts)
    if not edges:
        return window_cuts(spec, parts, microseconds=True)
    zero = epoch_us(source["epoch"])
    cuts = tuple(Fraction(e - zero, 1000000) for e in edges)
    require(
        cuts[0] == spec.cuts[0]
        and cuts[-1] == spec.cuts[-1]
        and all(a < b for a, b in itertools.pairwise(cuts)),
        "Mismatched period grid",
    )
    return cuts
