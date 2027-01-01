"""Execute the running example through the native Parquet reader and local DAG."""

import json
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    from support.offline import install

    install()

import polars as pl
from reproduction.common import require
from support.workload import histories, statement

from vivace.interval_sql import Planned, SQLSession
from vivace.observation_exec import planner, time_exchange
from vivace.observation_exec.co_partition import (
    HASH_FUNCTION,
    CoPartition,
    shard_of,
)
from vivace.observation_exec.cost import CostModel
from vivace.observation_exec.key_ranges import footer_digest
from vivace.observation_exec.runtime_common import json_bytes
from vivace.observation_exec.serde import encode
from vivace.planner_fast.entry import Result

# The same endpoint ordering as the four orders in the paper, after clipping.
# To make equal-width physical time partitions, use ticks 0 through 6.
# The peak is invariant to this relabeling. Durations would be different.
ORDERS = (((0, 3, 10), (4, 6, 20)), ((0, 1, 30), (2, 6, 10)))


def materialize(folder, *, bind=None):
    """Create two shards and bind storage locations before computing the layout snapshot."""
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)

    def stamp(n):
        return epoch + timedelta(seconds=n)

    layout = replace(
        planner.layout(("b0", "b1"), (0, 6), "K", 2), co_partition=CoPartition((("history", "key"),), 2)
    )
    sources = {}
    for bucket, tile in enumerate(layout.tiles):
        # Allocate two distinct IDs in the declared physical bucket.
        ids = [
            str(i)
            for i in range(1, 100)
            if shard_of(json.dumps({"key": str(i)}, separators=(",", ":")), 2) == bucket
        ][:2]
        orders = ORDERS[bucket]
        file = folder / f"file{bucket + 1}.parquet"
        pl.DataFrame(
            {
                "key": ids,
                "group": ["all"] * 2,
                "From": [stamp(s) for s, _, _ in orders],
                "To": [stamp(e) for _, e, _ in orders],
                "price": [float(v) for _, _, v in orders],
                "status": ["O"] * 2,
                "custkey": ["c1", "c2"],
            }
        ).write_parquet(file)
        body = file.read_bytes()
        digest = sha256(body).hexdigest()
        with file.open("rb") as f:
            footer = footer_digest(f)
        sources[tile.name] = dict(
            dataset="tpcbih_orders_state",
            format="native_icp",
            local_path=str(file),
            s3_uri=f"s3://example.invalid/{file.name}",
            bytes=len(body),
            sha256=digest,
            etag=f'"{digest[:32]}"',
            footer_sha256=footer,
            rows_before_admission=2,
            epoch=epoch.isoformat(),
            start=stamp(0).isoformat(),
            end=stamp(6).isoformat(),
            pk_columns=["key"],
            group_column="group",
            value_column="price",
            extra_columns={"status": "status", "custkey": "custkey"},
            co_partition=dict(
                function=HASH_FUNCTION,
                modulus=2,
                field="key",
                shard=bucket,
                verified_sha256=digest,
                verified_rows=2,
                validation="all_rows_and_immutable_identity_v1",
            ),
        )
        if bind is not None:
            uri, etag = bind(file.name, body)
            # Remote graphs carry a relative file label and the ETag returned by S3.
            sources[tile.name].update(local_path=file.name, s3_uri=uri, etag=etag)
    signature = sha256(json_bytes({"sources": sources, "layout": encode(layout)})).hexdigest()
    return replace(layout, snapshot=signature), sources


def fixture(tmp, *, bind=None):
    """Build a two-file query with the two-month exchange fixed."""
    layout, sources = materialize(Path(tmp), bind=bind)
    sql, args = statement("R3b", window=(0, 6))
    prepared = SQLSession(histories()).prepare(sql, args)
    compiled = planner.compile_query(prepared.query, layout)
    # Fix the routing to exercise the two reducers. A cost comparison of
    # these tiny files would have little to say about the measured inputs.
    facts = dict(
        records=4, keys=4, groups=1, endpoints=8, object_rows={r["sha256"]: 2 for r in sources.values()}
    )
    fixture = CostModel(
        memory_tiers_mb=(5120,),
        kernel_seconds=(1e-7,) * 5,
        exchange_coefficients=(1e-9, 1e-7, 1e-7, 1e-7, 1e-7),
        fused_root=False,
    )
    options = time_exchange.candidates(compiled, sources, facts, fixture, 2, "input")
    return prepared, options[0]


def check():
    with TemporaryDirectory(prefix="vivace-dag-") as tmp:
        prepared, candidate = fixture(tmp)
        fixed = Planned(prepared, Result(candidate, None, None))
        with redirect_stdout(StringIO()):
            data, receipt = fixed.run_local_dag(Path(tmp) / "objects")
        require(receipt["runtime_mode"] == "local_dag" and receipt["status"] == "complete", "DAG status")
        require(data == [{"peak_amount": 40}], data)
        require(receipt["task_count"] == 5, receipt["task_count"])
        traces = receipt["tasks"]
        readers = sorted(
            (x["source_row_groups_read"], x["native_rows"], x["rows"]) for x in traces if "native_rows" in x
        )
        sums = sorted(
            (x["native_partial_input_rows"], x["native_partial_decoded_rows"], x["rows"])
            for x in traces
            if "native_partial_input_rows" in x
        )
        require(readers == [(1, 2, 5), (1, 2, 6)], ("reads", readers))
        require(sums == [(5, 2, 1), (6, 3, 1)], ("reducers", sums))
        roots = [x for x in traces if "native_fold_merged_rows" in x]
        require(len(roots) == 1 and roots[0]["rows"] == 1, "root")
        print("Query Q  2 leaves, 2 reducers, 1 root. Peak total value of open orders is $40.")
        print("         The monthly reducers received 6 and 5 rows, built 3 and 2 totals, and sent one maximum each.")
        return receipt


if __name__ == "__main__":
    check()
