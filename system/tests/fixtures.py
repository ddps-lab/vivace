"""Small synthetic datasets for the worker tests."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256

import polars as pl

from vivace.observation_exec.algebra import Op, Query, Row, expr, field, lit
from vivace.observation_exec.async_backend import graph_for
from vivace.observation_exec.dag import prepare
from vivace.observation_exec.native_objects import monthly_manifest
from vivace.observation_exec.planner import compile_query, layout
from vivace.observation_exec.serde import decode


def eager(comp, tree, observation):
    choices = [p for p in comp.plans if p.node == tree and bool(p.compression) == observation]

    def observation_spans(node):
        return sum(
            a.summary.end - a.summary.at
            for a in node.actions
            if a.rule == "LIFT" and a.summary.observation
        ) + sum(observation_spans(c) for c in node.children)

    return max(choices, key=lambda p: (observation_spans(p), p.schedule_score, p.fingerprint))


@dataclass(frozen=True)
class Choice:
    state_choices: frozenset
    schedule_score: int
    fingerprint: str


def case(tmp_path, **options):
    rows = [
        Row(k, "g", F(t), F(t + 1), F(v))
        for k, vs in [("a", [0, 20]), ("b", [20, 0])]
        for t, v in enumerate(vs)
    ]
    source = prepare(tmp_path, rows, layout("ab", (0, 1, 2), "TK", 2))
    query = Query(
        (
            Op("at", "mean", "group"),
            Op("map", expression=expr("le", field(), lit(10))),
            Op("fold", "mean", "group"),
        )
    )
    comp = compile_query(query, decode(source["layout"]))
    plan = eager(comp, "time_first", True)
    base = graph_for(comp, plan, source, fused_root=False)
    tiers = {n: 5120 for n in base["node_stage"]}
    tiers[base["root"]] = 512
    graph = graph_for(comp, plan, source, fused_root=False, node_memory_mb=tiers, **options)
    return graph, query, rows


def fixture(tmp_path):
    points = [datetime(2026, m, 1, tzinfo=timezone.utc) for m in (1, 2, 3)]
    shards, rows = [], []
    for i, (start, end) in enumerate(zip(points, points[1:])):
        data = {
            "InstanceType": ["a", "b", "sentinel", "ceased"],
            "Region": ["g"] * 4,
            "AZ": ["z"] * 4,
            "From": [start] * 4,
            "To": [end] * 4,
            "SpotPrice": [float(i + 1), 0.0, -1.0, 999.0],
            "SPS": [1] * 4,
            "IF": [1.0] * 4,
            "Savings": [1] * 4,
            "Ceased": [False, False, False, True],
        }
        path = tmp_path / f"{i}.parquet"
        pl.DataFrame(data).write_parquet(path)
        body = path.read_bytes()
        shards.append(
            {
                "atom_id": start.strftime("%Y-%m"),
                "local_path": str(path),
                "s3_uri": "s3://example.invalid/" + path.name,
                "bytes": len(body),
                "sha256": sha256(body).hexdigest(),
                "rows": 4,
            }
        )
        for key, value in [("a", i + 1), ("b", 0)]:
            identity = json.dumps({"InstanceType": key, "Region": "g", "AZ": "z"}, separators=(",", ":"))
            rows.append(
                Row(
                    identity,
                    "g",
                    F(int((start - points[0]).total_seconds())),
                    F(int((end - points[0]).total_seconds())),
                    F(value),
                )
            )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"form": "scd2", "dataset_id": "spotlake_aws", "shards": shards}))
    return *monthly_manifest(manifest), rows


class _MultiObjectS3:
    def __init__(self, bodies):
        self.bodies, self.calls = bodies, []

    def get_object(self, **kw):
        import io

        assert kw["IfMatch"] == '"frozen"'
        self.calls.append(kw)
        body = self.bodies[kw["Key"]]
        a, b = map(int, kw["Range"][6:].split("-"))
        return {"Body": io.BytesIO(body[a : b + 1]), "ETag": '"frozen"'}


def _certified(sources):
    from pathlib import Path

    bodies = {}
    for s in sources.values():
        for o in [*s.get("carry_sources", []), s]:
            o["etag"] = '"frozen"'
            bodies[o["s3_uri"][5:].split("/", 1)[1]] = Path(o["local_path"]).read_bytes()
        s["read_mode"] = "certified_ranges"
    return bodies


def _two_run_fixture(tmp_path):
    """The native fixture with the first month's object in one-row row groups, its first and third rows (keys of
    their own) still valid in the second month: the second month's leaf keeps row groups 0 and 2 of its carry-in
    object, two runs with a pruned group between them."""
    import json
    from datetime import datetime, timezone
    from hashlib import sha256
    from pathlib import Path

    import polars as pl

    from vivace.observation_exec.native_objects import monthly_manifest

    fixture(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    path = Path(manifest["shards"][0]["local_path"])
    frame = pl.read_parquet(path)
    later = datetime(2026, 3, 1, tzinfo=timezone.utc)
    order = {"a": 0, "sentinel": 1, "b": 2, "ceased": 3}
    frame = frame.sort(pl.col("InstanceType").replace_strict(order, return_dtype=pl.Int64)).with_columns(
        pl.when(pl.col("InstanceType").is_in(["a", "b"]))
        .then(pl.lit(later, dtype=frame.schema["To"]))
        .otherwise(pl.col("To"))
        .alias("To"),
        pl.col("InstanceType").replace({"a": "c", "b": "d"}),
    )
    frame.write_parquet(path, row_group_size=1)
    body = path.read_bytes()
    manifest["shards"][0].update(bytes=len(body), sha256=sha256(body).hexdigest())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return monthly_manifest(tmp_path / "manifest.json")
