"""A two-range orders file. The physical columns and immutable footer drive both paths."""

import io
import threading
from hashlib import sha256

import polars as pl

from vivace.observation_exec.key_ranges import footer_index
from vivace.observation_exec.native_range import open_parquet_object
from vivace.observation_exec.original_scd2 import OPEN_END_US, projected_columns
from vivace.observation_exec.reader_knobs import range_label

WANTED = ["key", "value", "From", "To", "custkey", "status"]


class Object:
    def __init__(self, data, barrier=False, wrong_etag=False):
        self.body = data
        self.calls = []
        self.barrier = threading.Barrier(2, timeout=4) if barrier else None
        self.etag = '"other"' if wrong_etag else '"frozen"'

    def get_object(self, **query):
        assert query["IfMatch"] == '"frozen"'
        a, b = map(int, query["Range"][6:].split("-"))
        self.calls.append((a, b + 1))
        if self.barrier:
            self.barrier.wait()
        return {"Body": io.BytesIO(self.body[a : b + 1]), "ETag": self.etag}


def registered(tmp_path):
    path = tmp_path / "join.parquet"
    start = 946684800000000
    data = pl.DataFrame(
        dict(
            sys_start=[start] * 6,
            sys_end=[OPEN_END_US] * 6,
            orderkey=[1, 2, 3, 4, 5, 6],
            custkey=[2, 3, 1, 4, 1, 2],
            status=["O"] * 6,
            totalprice_cents=[11, 12, 13, 14, 15, 16],
        )
    )
    data.write_parquet(path, row_group_size=3)
    raw = path.read_bytes()
    footer = footer_index(path, ["orderkey"], etag='"frozen"')
    desc = dict(columns=["orderkey"], lo=None, hi=[4], footer=footer)
    source = dict(
        dataset="tpcbih_orders_state",
        format="native_scd2",
        pk_columns=["key"],
        group_column="group",
        value_column="value",
        local_path=str(path),
        s3_uri="s3://example.invalid/join",
        bytes=len(raw),
        sha256=sha256(raw).hexdigest(),
        key_range=desc,
        read_mode="certified_ranges",
        schema_adapter=dict(kind="tpcbih_scd2_v1", relation="orders_state"),
        etag='"frozen"',
        start="2000-01-01T00:00:00+00:00",
        end="2010-01-01T00:00:00+00:00",
        epoch="2000-01-01T00:00:00+00:00",
        footer_sha256=footer["footer_sha256"],
    )
    source["read_ahead"] = {
        source["sha256"]: dict(
            size=len(raw),
            footer=source["footer_sha256"],
            columns=sorted(projected_columns(source, WANTED)),
            windows={range_label(desc): [4, len(raw) - 8 - int.from_bytes(raw[-8:-4], "little")]},
        )
    }
    return source, raw


def opened(source, client):
    h = open_parquet_object(source, source, columns=WANTED, client=client, project=True)
    try:
        frame = pl.from_arrow(h.parquet.read_row_groups(h.kept, columns=h.columns))
        return frame, h
    finally:
        h.file.close()
