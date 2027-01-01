"""Bind audited native storage/layout manifests to explicit key/time ownership."""

from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from vivace.core.config import resolve_dataset_spec, resolve_query_spec
from .algebra import NotAdmitted
from .runtime_common import json_bytes
from .native import to_utc
from .native_objects import _microseconds, validate_sources
from .planner import layout
from .serde import encode


OBJECT_FIELDS = ("local_path", "s3_uri", "bytes", "sha256", "etag", "footer_sha256")


def object_identity(shard):
    """Return the source URI, size, ETag and footer identity for a manifest shard."""
    for name in ("local_path", "s3_uri", "bytes"):
        if name not in shard:
            raise NotAdmitted("NATIVE_MANIFEST", "Manifest shard lacks " + name)
    return {k: shard[k] for k in OBJECT_FIELDS if shard.get(k) not in (None, "")}


def _month_end(start):
    return start.replace(
        year=start.year + (start.month == 12), month=start.month % 12 + 1
    )


def interval_manifest(
    path,
    *,
    dataset,
    start,
    end,
    group_column=None,
    value_column=None,
    extra_columns=(),
    key_shards=1,
    key_bucket_count=None,
    group_literal_value=None,
):
    """Use layout-declared periods, including nonmonthly pressure-bounded atoms.

    SCD2 owns source-month rows and may contain carry-in from any earlier object.
    ICP owns the explicit layout periods. Native PK buckets retain the existing
    single-integer-PK modulo partition, rather than centrally preparing new rows.
    """
    manifest = json.loads(Path(path).read_text())
    form = manifest["form"]
    if form not in ("icp", "scd2"):
        raise NotAdmitted("NATIVE_MANIFEST", "Expected SCD2 or ICP")
    ds = resolve_dataset_spec(dataset)
    qs = resolve_query_spec(ds)
    start, end = to_utc(start), to_utc(end)
    if start >= end:
        raise NotAdmitted("WINDOW", "Expected a nonempty query window")
    if (
        not isinstance(key_shards, int)
        or isinstance(key_shards, bool)
        or key_shards < 1
    ):
        raise NotAdmitted("OWNERSHIP", "Expected positive key shard count")
    value_column = value_column or qs.aggregation_value_column
    group_column = group_column or qs.group_column
    ds.require_interval_stable_columns(
        [value_column, *extra_columns], operation="native query binding"
    )
    periods = []
    bucket_counts = set()
    if form == "icp":
        layout_path = Path(manifest["layout_manifest"])
        body = layout_path.read_bytes()
        if (
            manifest.get("layout_manifest_sha256")
            and sha256(body).hexdigest() != manifest["layout_manifest_sha256"]
        ):
            raise NotAdmitted(
                "NATIVE_MANIFEST", "Layout digest differs from storage manifest"
            )
        metadata = json.loads(body)
        period_map = {p["period_id"]: p for p in metadata["periods"]}
        for shard in manifest["shards"]:
            p = period_map[shard["atom_id"]]
            a, b = to_utc(p["start"]), to_utc(p["end"])
            if a < end and b > start:
                periods.append((max(a, start), min(b, end), shard))
                if key_shards > 1:
                    pressure = p["pressure"]
                    if (
                        pressure.get("pk_bucket_method") != "single_int_pk_mod"
                        or len(ds.pk_columns) != 1
                    ):
                        raise NotAdmitted(
                            "NATIVE_BUCKET",
                            "A declared single-PK modulo layout is required",
                        )
                    bucket_counts.add(pressure["pk_bucket_count"])
    else:
        if key_shards > 1:
            if (
                len(ds.pk_columns) != 1
                or not isinstance(key_bucket_count, int)
                or isinstance(key_bucket_count, bool)
                or key_bucket_count < key_shards
            ):
                raise NotAdmitted(
                    "NATIVE_BUCKET", "Declare an integer-PK bucket modulus for SCD2"
                )
            # Partition is evaluated from the original PK, not from an
            # unverified stored bucket column. Its ranges cover every integer
            # PK exactly once, across all earlier source-month carry inputs.
            bucket_counts.add(key_bucket_count)
        for shard in manifest["shards"]:
            a = to_utc(shard["atom_id"] + "-01")
            b = _month_end(a)
            if a < end and b > start:
                periods.append((max(a, start), min(b, end), shard))
    periods.sort(key=lambda p: p[0])
    if (
        not periods
        or periods[0][0] != start
        or periods[-1][1] != end
        or any(x[1] != y[0] for x, y in zip(periods, periods[1:]))
    ):
        raise NotAdmitted(
            "SOURCE_COVERAGE", "Declared native periods do not cover the query window"
        )
    cuts = tuple(
        F(_microseconds(t - start), 1_000_000)
        for t in [start, *(p[1] for p in periods)]
    )
    if key_shards > 1:
        if len(bucket_counts) != 1 or key_shards > next(iter(bucket_counts)):
            raise NotAdmitted(
                "NATIVE_BUCKET", "One consistent bucket modulus is required"
            )
        modulus = next(iter(bucket_counts))
        spec = replace(
            layout(
                tuple(f"b{i}" for i in range(key_shards)), cuts, "TK", shards=key_shards
            ),
            native_bucket_partition=(ds.pk_columns[0], modulus, key_shards),
        )
    else:
        spec = replace(
            layout(("all-native-keys",), cuts, "T"),
            universal_key_unit="all-native-keys",
        )
    sources = {}
    for tile in spec.tiles:
        unit, ti = next(iter(tile.cells))
        a, b, shard = periods[ti]
        source = {
            "dataset": dataset,
            "format": "native_" + form,
            **object_identity(shard),
            "rows_before_admission": shard["rows"],
            "start": a.isoformat(),
            "end": b.isoformat(),
            "epoch": start.isoformat(),
            "group_column": group_column,
            "value_column": value_column,
            "pk_columns": list(ds.pk_columns),
            "extra_columns": {n: n for n in extra_columns},
            "storage_manifest_sha256": sha256(Path(path).read_bytes()).hexdigest(),
        }
        if form == "scd2":
            source["carry_sources"] = [
                object_identity(s)
                for s in manifest["shards"]
                if s["atom_id"] < shard["atom_id"]
            ]
        if group_literal_value is not None:
            source["group_literal_value"] = group_literal_value
        if key_shards > 1:
            source["pk_bucket_partition"] = {
                "pk_column": ds.pk_columns[0],
                "bucket_count": modulus,
                "parts": key_shards,
                "part": int(unit[1:]),
            }
        sources[tile.name] = source
    spec = replace(
        spec,
        snapshot=sha256(
            json_bytes({"sources": sources, "layout": encode(spec)})
        ).hexdigest(),
    )
    spec.validate()
    validate_sources(spec, sources)
    return spec, sources
