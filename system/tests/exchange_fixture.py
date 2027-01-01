"""Time restriction, certified two-stage exchange, and barrier replay laws."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction as F
from hashlib import sha256

import polars as pl

from vivace.lambda_exec.dag_async import LocalAsyncJobStore, LocalAsyncTaskQueue
from vivace.observation_exec.algebra import (
    Op,
    Query,
    Row,
    canonical,
    expr,
    field,
    lit,
)
from vivace.observation_exec.async_backend import (
    graph_for,
    handle_task,
    object_reference,
    submit,
)
from vivace.observation_exec.co_partition import (
    HASH_FUNCTION,
    CoPartition,
    shard_of,
)
from vivace.observation_exec.codec import (
    ObjectStore,
)
from vivace.observation_exec.cost import CostModel
from vivace.observation_exec.key_ranges import footer_digest
from vivace.observation_exec.planner import compile_query, layout
from vivace.observation_exec.runtime_common import json_bytes
from vivace.observation_exec.serde import decode, encode
from vivace.observation_exec.time_exchange import candidates


def native_case(tmp_path):
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    spec = replace(
        layout(("b0", "b1"), (0, 10), "K", 2), co_partition=CoPartition((("history", "key"),), 2)
    )
    sources = {}
    rows = []
    for bucket, tile in enumerate(spec.tiles):
        raw = next(
            str(i)
            for i in range(1, 100)
            if shard_of(json.dumps({"key": str(i)}, separators=(",", ":")), 2) == bucket
        )
        identity = json.dumps({"key": raw}, separators=(",", ":"))
        values = [(0, 3, 1 + bucket * 2), (3, 7, None if bucket == 0 else 5), (7, 10, 7 - bucket)]
        frame = pl.DataFrame(
            {
                "key": [raw] * 3,
                "group": ["g"] * 3,
                "From": [epoch + timedelta(seconds=a) for a, b, v in values],
                "To": [epoch + timedelta(seconds=b) for a, b, v in values],
                "value": [float(v) if v is not None else None for a, b, v in values],
            }
        )
        path = tmp_path / f"shard{bucket}.parquet"
        frame.write_parquet(path)
        body = path.read_bytes()
        digest = sha256(body).hexdigest()
        with path.open("rb") as stream:
            footer = footer_digest(stream)
        sources[tile.name] = dict(
            dataset="tpcbih_orders_state",
            format="native_icp",
            local_path=str(path),
            s3_uri=f"s3://example.invalid/{path.name}",
            bytes=len(body),
            sha256=digest,
            etag=f'"{digest[:32]}"',
            footer_sha256=footer,
            rows_before_admission=3,
            epoch=epoch.isoformat(),
            start=epoch.isoformat(),
            end=(epoch + timedelta(seconds=10)).isoformat(),
            pk_columns=["key"],
            group_column="group",
            value_column="value",
            co_partition=dict(
                function=HASH_FUNCTION,
                modulus=2,
                field="key",
                shard=bucket,
                verified_sha256=digest,
                verified_rows=3,
                validation="all_rows_and_immutable_identity_v1",
            ),
        )
        rows.extend(Row(identity, "g", F(a), F(b), F(v) if v is not None else None) for a, b, v in values)
    spec = replace(
        spec, snapshot=sha256(json_bytes({"sources": sources, "layout": encode(spec)})).hexdigest()
    )
    profile = dict(
        records=6, keys=2, groups=1, endpoints=5, object_rows={s["sha256"]: 3 for s in sources.values()}
    )
    return spec, sources, rows, profile


def test_exchange_reads_each_source_once_and_matches_oracle(
    tmp_path, mode, parts, continuation, empty, fused
):
    from vivace.observation_exec.native_planning import tier_variants
    from vivace.observation_exec.oracle import evaluate

    spec, sources, rows, profile = native_case(tmp_path)
    threshold = expr("le", field(), lit(4))
    tail = (
        (Op("map", expression=threshold), Op("fold", "mean", "group"))
        if continuation == "duration"
        else (Op("select", expression=threshold), Op("project", columns=("group",)))
    )
    prefix = (Op("select", expression=expr("lt", field(), lit(0))),) if empty else ()
    q = Query((*prefix, Op("at", "mean", "group"), *tail))
    comp = compile_query(q, spec, observer_mode=mode)
    model = CostModel(
        memory_tiers_mb=(1769, 5120),
        kernel_seconds=(1e-7,) * 5,
        exchange_coefficients=(1e-9, 1e-7, 1e-7, 1e-7, 1e-7),
    )
    choices = candidates(comp, sources, profile, model, parts, "input")
    assert choices
    chosen = next(c for c in tier_variants(choices) if set(c.estimate["node_memory_mb"].values()) == {5120})
    c, p = chosen.compilation, chosen.plan
    graph = graph_for(
        c,
        p,
        {"layout": encode(c.layout), "sources": chosen.sources},
        memory_mb=5120,
        node_memory_mb=chosen.estimate["node_memory_mb"],
        exchange_time=chosen.execution["exchange_time"],
        fused_root=fused,
    )
    assert len(graph["node_stage"]) == 2 + parts + 1 == chosen.estimate["task_count"]
    # The remote submit path rebuilds the logical plan and the physical
    # exchange from immutable source metadata, without trusting supplied nodes.
    certified = compile_query(
        q,
        decode(graph["layout"]),
        observer_mode=graph["observer_mode"],
        witness_rounds=graph["witness_rounds"],
    )
    same = next(p for p in certified.plans if p.fingerprint == graph["plan_id"])
    rebuilt = graph_for(
        certified,
        same,
        {"layout": graph["layout"], "sources": chosen.sources},
        memory_mb=5120,
        node_memory_mb=graph["node_memory_mb"],
        exchange_time={**graph["exchange_time"], "sources": graph["sources"]},
        fused_root=fused,
        job_id=graph["job_id"],
    )
    for member in ("stages", "node_stage", "exchange_routes", "exchange_producers", "node_memory_mb"):
        assert graph[member] == rebuilt[member]
    store = ObjectStore(tmp_path / "objects")
    jobs = LocalAsyncJobStore()
    queue = LocalAsyncTaskQueue()
    submit(graph, store, jobs, queue)
    executed = 0
    while len(queue):
        for message in reversed(queue.drain()):
            handle_task(message, store, jobs, queue)
            handle_task(message, store, jobs, queue)  # committed duplicate delivery
            executed += 1
    job = jobs.get_job(job_id=graph["job_id"])
    assert job["status"] == "complete", job
    actual = store.read_message(object_reference(store, job["final_results"]["message"])).records
    assert canonical(actual) == canonical(evaluate(q, rows, F(0), F(10)))
    if parts == 3 and not empty and not fused:
        from vivace.observation_exec.time_exchange_transport import execute_local

        local, local_metrics = execute_local(
            c,
            p,
            chosen.sources,
            chosen.execution["exchange_time"],
            node_memory_mb=chosen.estimate["node_memory_mb"],
        )
        assert canonical(local.records) == canonical(actual)
        assert len(local_metrics) == 2 + parts + 1
    commits = list(jobs.commits.values())
    assert len(commits) == 2 + parts + 1
    assert executed <= len(commits)
    assert sum(x["metrics"].get("native_source_bytes", 0) for x in commits) == sum(
        s["bytes"] for s in sources.values()
    )
