"""Validate graph options that control how a worker reads the same immutable objects. Reader options
cannot change input identity or ownership."""
from .algebra import NotAdmitted


READER_IDENTITY_KEYS = frozenset({
    "bytes", "sha256", "s3_uri", "local_path", "dataset", "format", "start", "end", "epoch",
    "pk_columns", "group_column", "value_column", "extra_columns", "etag", "footer_sha256",
    "key_range", "range_certificate", "pk_bucket_index",
    "storage_manifest_sha256", "carry_sources", "read_mode", "row_group_range", "owner_unit",
    "pk_bucket_partition", "group_literal_value", "rows_before_admission",
})


def checked_reader(reader):
    """A graph's reader knobs as a dict; a knob can never rename or replace what identifies a source."""
    if reader is not None and not isinstance(reader, dict):
        raise NotAdmitted("READER", "Reader knobs are a mapping")
    reader = dict(reader or {})
    if any(not isinstance(k, str) or k in READER_IDENTITY_KEYS for k in reader):
        raise NotAdmitted("READER", "Reader knobs cannot rename or replace source identity")
    return reader


def range_label(descriptor):
    """Read scheduling uses the native bounds, never a task or dataset name."""
    import json
    return json.dumps([descriptor.get(k) for k in ("columns", "lo", "hi")], separators=(",", ":"))


def bind_reader(source, reader):
    """Overlay execution-only reader knobs on a certified source descriptor.

    The snapshot digest covers the descriptor as certified; knobs such as batch
    size, transfer mode, or per-batch coalescing change how the same immutable
    object is read, never which object or which rows, so they travel on the
    graph and are applied only when a task binds its inputs.
    """
    if not reader:
        return source
    bound = {**source, **reader}
    if source.get("carry_sources"):
        bound["carry_sources"] = [{**c, **reader} for c in source["carry_sources"]]
    return bound
