"""Registration and pricing of the ordered period members of an exchange."""

from __future__ import annotations

import numpy as np
from vivace.observation_exec.period_exchange import PARALLEL_FILES

from vivace.observation_exec import key_ranges as kr

from . import terms


def requests(catalog, query, *, rules, lefts):
    from dataclasses import replace

    from .layouts import join_requests

    files = catalog["contract"]["left_source"].get("period_objects") or ()
    if len(files) > 1:
        counts = set(rules.join_time_parts)
        sub = len(files)
        while sub <= max(rules.join_time_parts):
            counts.add(sub)
            sub *= 2
        rules = replace(rules, join_time_parts=tuple(sorted(counts)))
    for request in join_requests(catalog, query, rules=rules, lefts=lefts):
        # A broadcast graph has no range owner for histories with several files.
        if catalog.get("period_range") and request["exchange_kinds"] != ["range"]:
            continue
        yield request


def io_geometry(request, side, manifest):
    """Price every member's physical GETs and a wave of concurrent reads."""
    members = request[side + "_source"].get("period_objects", ())
    if not members:
        return None
    readings = []
    for m in members:
        footer = m["footer"]
        groups = footer["row_groups"]
        overhead = footer["bytes"] - sum(g["compressed_bytes"] for g in groups)
        assert overhead >= 0
        counts = []
        # Output group routing always follows the native footer, even for
        # ranges that do not appear in one period.
        for piece in manifest["ranges"]:
            span = piece["key_range"]
            lo, hi = span["lo"], span["hi"]
            counts.append(
                overhead
                + sum(
                    g["compressed_bytes"]
                    for g in groups
                    if (lo is None or g["key_max"] >= lo[0])
                    and (hi is None or g["key_min"] < hi[0])
                )
            )
        readings.append(counts)
    reads = np.array(readings, dtype=float)
    gets, waves = terms.byte_rule_profile(reads)
    batches = (len(reads) + PARALLEL_FILES - 1) // PARALLEL_FILES
    return (
        gets.sum(axis=0),
        np.maximum.reduceat(
            waves, np.arange(0, len(reads), PARALLEL_FILES), axis=0
        ).sum(axis=0),
        batches,
    )


def hints(reader, store, join, attach):
    """Apply the same per-object prefetch policy on both layouts."""
    if not join["left_source"].get("period_objects"):
        return attach(reader, store, join)
    if "read_ahead" in reader or "footer_tail_bytes" in reader:
        return
    windows = {}
    lengths = dict(reader.get("footer_lengths", {}))
    source_lists = [
        join[side + "_source"]["period_objects"] for side in ("left", "right")
    ]
    for a, b in zip(*source_lists, strict=True):
        part = dict(join)
        for side, member in [("left", a), ("right", b)]:
            part[side + "_source"] = member["source"]
            part[side + "_manifest"] = kr.footer_range_manifest(
                member["footer"], join[side + "_manifest"]["cuts"]
            )
        hints = {}
        attach(hints, store, part)
        windows.update(hints.get("read_ahead", {}))
        lengths.update(hints.get("footer_lengths", {}))
    if lengths:
        reader["footer_lengths"] = lengths
    if windows:
        reader["read_ahead"] = windows
