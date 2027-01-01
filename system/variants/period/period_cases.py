"""An order spanning two periods contributes once to R5 and at every active instant to R6."""

from __future__ import annotations

import hashlib
import io
from copy import deepcopy
from datetime import UTC, datetime
from fractions import Fraction
from types import SimpleNamespace

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vivace.observation_exec import compact_join as compact
from vivace.observation_exec import key_ranges as kr
from vivace.observation_exec import period_exchange as px
from vivace.observation_exec.algebra import NotAdmitted
from vivace.observation_exec.native_objects import (
    key_range_manifest,
    validate_sources,
)


def year(y):
    return datetime(y, 1, 1, tzinfo=UTC).isoformat()


def entry(y=2000):
    lo, hi = px.epoch_us(year(y)), px.epoch_us(year(y + 1))
    data = pa.table(
        {
            "orderkey": [1, 2, 3, 4],
            "custkey": [11, 12, 11, 17],
            "status": ["O", "O", "O", "F"],
            "totalprice_cents": [1001, 2001, 3001, 7000],
            "sys_start": [lo] * 4,
            "sys_end": [hi] * 4,
        }
    )
    raw = io.BytesIO()
    pq.write_table(data, raw, row_group_size=2)
    b = raw.getvalue()
    h = hashlib.sha256(b).hexdigest()
    ft = kr.index_from_parquet(
        pq.ParquetFile(io.BytesIO(b)),
        ["orderkey"],
        footer_sha256=kr.footer_digest(io.BytesIO(b)),
        object_bytes=len(b),
        etag=h,
    )
    src = {
        "format": "native_scd2",
        "dataset": "tpcbih_orders_state",
        "schema_adapter": {"kind": "tpcbih_scd2_v1", "relation": "orders_state"},
        "epoch": year(2000),
        "start": year(y),
        "end": year(y + 1),
        "sha256": h,
        "etag": h,
        "bytes": len(b),
        "footer_sha256": ft["footer_sha256"],
        "s3_uri": "s3://local-calendar.invalid/orders/" + str(y),
        "pk_columns": ["key"],
        "group_column": "group",
        "value_column": "value",
        "read_mode": "certified_ranges",
    }
    return {"source": src, "footer": ft, "bounds_us": [lo, hi]}


def paired():
    return px.collection([entry(), entry(2001)])


def test_rebinds_physical_members_with_shared_bounds():
    source, footer = paired()
    assert footer["rows"] == 8
    layout, sources = key_range_manifest(
        [source], {kr.key_source_identity(source): footer}, [[3]]
    )
    validate_sources(layout, sources)
    assert len(sources) == 2
    for src in sources.values():
        assert len(src["carry_sources"]) == 1
        other = src["carry_sources"][0]
        assert [src["key_range"][k] for k in ("lo", "hi")] == [
            other["key_range"][k] for k in ("lo", "hi")
        ]
        assert src["sha256"] != other["sha256"]
        assert src["key_range"]["footer"]["kind"] == kr.BINDING_KIND
        assert src["start"] == year(2000) and src["end"] == year(2002)


def test_window_start_stop_fraction_and_leap_year():
    s, _ = paired()
    size = Fraction(px.epoch_us(year(2002)) - px.epoch_us(year(2000)), 10**6)
    spec = SimpleNamespace(cuts=(Fraction(0), size))
    assert px.time_cuts(spec, s, 2) == (0, 366 * 86400, size)
    assert px.time_edges(s, 4)[2] == px.epoch_us(year(2001))
    assert px.time_edges(s, 3) is None
    assert px.time_edges({}, 8) is None
    with pytest.raises(NotAdmitted):
        px.time_cuts(SimpleNamespace(cuts=(0, size - 1)), s, 2)


@pytest.mark.parametrize(
    "name", ["overlap", "gap", "mixed", "replacement", "nested", "clock", "unbound"]
)
def test_bad_registration(name):
    a, b = entry(), entry(2001)
    if name == "overlap":
        b["source"]["start"] = year(2000)
    elif name == "gap":
        b = entry(2002)
    elif name == "mixed":
        b["source"]["schema_adapter"]["relation"] = "customer_balance_state"
    elif name == "replacement":
        b["source"]["s3_uri"] = a["source"]["s3_uri"]
    elif name == "nested":
        b["source"]["carry_sources"] = [a["source"]]
    elif name == "clock":
        b["source"]["epoch"] = year(2001)
    elif name == "unbound":
        b["bounds_us"][1] += 1
    with pytest.raises(NotAdmitted):
        px.collection([a, b])


def test_object_or_merged_stats_not_substitutable():
    source, footer = paired()
    bad = deepcopy(footer)
    bad["row_groups"][0]["rows"] += 1
    with pytest.raises(NotAdmitted):
        px.bind(source, bad, [[2]], None)
    source["period_objects"][0]["source"]["sha256"] = "0" * 64
    with pytest.raises(NotAdmitted):
        px.bind(source, footer, [[2]], None)


def test_cross_year_witness_and_snapshot_multiplicity():
    witness = pl.DataFrame(
        {
            "identity": [1, 1, 2, 2],
            "route": [11, 11, 11, 11],
            "start": [0, 10, 0, 10],
            "end": [10, 20, 10, 20],
        }
    )
    right = pl.DataFrame({"route": [11, 11], "start": [5, 10], "end": [10, 17]})
    assert set(compact.witness_identities(witness, right).to_list()) == {1, 2}
    annual = sum(
        compact.witness_identities(
            witness.filter(pl.col("start") == lo), right
        ).n_unique()
        for lo in [0, 10]
    )
    assert annual == 4
    bag = witness.drop("identity").with_columns(
        pl.lit(30, dtype=pl.Int64).alias("value")
    )
    clipped = compact.qualifying_pieces(bag, right)
    assert clipped.height == 4
    totals = [
        sum(
            v
            for v, l, u in clipped.select("value", "start", "end").iter_rows()
            if l <= t < u
        )
        for t in (4, 5, 9, 10, 16, 17)
    ]
    assert totals == [0, 60, 60, 60, 60, 0]


@pytest.mark.parametrize("side", ["customer", "order_identity", "order_value"])
def test_reader_merges_only_identifiable_rows(monkeypatch, side):
    """The per-file compact representation determines what can be merged across years."""
    span = {"columns": ["orderkey"], "lo": [1], "hi": [10]}
    source = {
        "key_range": span,
        "offset": 10,
        "carry_sources": [{"offset": 0, "key_range": deepcopy(span)}],
    }
    rule = {
        "route": "group",
        "mode": "witness" if side == "order_identity" else "snapshot_bag",
        "right_input": "customers",
    }

    def physical_file(obj, contract, *, left, s3_client):
        assert left == (side != "customer") and contract == rule and s3_client is None
        start = obj["offset"]
        n = 1 if side == "customer" else 2
        cols = {"route": [88] * n, "start": [start] * n, "end": [start + 10] * n}
        if side == "order_value":
            cols["value"] = [300, 300]
        elif side == "order_identity":
            cols["identity"] = [1, 2]
        return (
            pl.DataFrame(cols),
            {},
            {
                "native_rows": n,
                "native_source_bytes": 5 + start,
                "native_source_gets": 1,
            },
        )

    monkeypatch.setattr(compact, "read_intervals", physical_file)
    data, shape, m = px.read_intervals(
        source, rule, left=side != "customer", s3_client=None
    )
    assert (m["period_files"], m["native_source_bytes"], m["native_source_gets"]) == (
        2,
        20,
        2,
    )
    assert m["period_read_bytes"] == [5, 15]
    assert shape["records"]["rows"] == data.height
    if side == "order_value":
        assert data.height == 4
        assert [
            sum(data.filter((pl.col("start") <= t) & (t < pl.col("end")))["value"])
            for t in (0, 9, 10, 19, 20)
        ] == [600, 600, 600, 600, 0]
    else:
        assert data.height == (1 if side == "customer" else 2)
        assert set(data["start"]) == {0} and set(data["end"]) == {20}


def test_rejects_routing_mismatch_before_read(monkeypatch):
    span = {"columns": ["custkey"], "lo": [1], "hi": [10]}
    source = {"key_range": span, "carry_sources": [{"key_range": {**span, "lo": [2]}}]}

    def unexpected(*args, **kwargs):
        pytest.fail("read started with inconsistent bounds")

    monkeypatch.setattr(compact, "read_intervals", unexpected)
    with pytest.raises(NotAdmitted):
        px.read_intervals(source, {"mode": "snapshot_bag"}, left=True, s3_client=None)
