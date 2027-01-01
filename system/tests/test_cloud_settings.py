"""No service calls. The existing client and the worker must resolve the same exchange store."""

import importlib.util
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from cloud import configure

CLOUD = Path(configure.__file__).resolve().parent
EXAMPLE = json.loads((CLOUD / "deployment.example.json").read_bytes())


def test_worker_manifest():
    evidence = json.loads((CLOUD / "worker-inputs.json").read_bytes())
    from vivace.observation_exec.runtime_options import planner_identity

    runtime = "vivace/observation_exec/"
    modules = sorted(name for name in evidence["sources"] if name.startswith(runtime))
    identity = sha256()
    for name in modules:
        identity.update(Path(name).name.encode() + b"\0" + bytes.fromhex(evidence["sources"][name]))
    assert "observation_exec-sha256:" + identity.hexdigest() == planner_identity()
    loaded = json.loads((CLOUD / "trace/order.json").read_bytes())["order"]
    imports = {
        f.removesuffix(".py").replace("/", ".").removesuffix(".__init__") for f in evidence["sources"]
    }
    assert {name for name in loaded if name.startswith("vivace.")} <= imports
    for root, inventory in [(CLOUD.parent / "src", "sources"), (CLOUD, "bootstrap")]:
        for rel, expected in evidence[inventory].items():
            assert sha256((root / rel).read_bytes()).hexdigest() == expected, rel


def test_separate_stores():
    runtime, workers = configure.configure(EXAMPLE)
    assert runtime["runtime_mode"] == "async_dag_remote"
    for size, document in workers.items():
        v = document["Variables"]
        assert runtime["bucket"] == v["OBSERVATION_EXCHANGE_BUCKET"] == EXAMPLE["exchange_bucket"]
        assert v["OBSERVATION_BUCKET"] == EXAMPLE["source_bucket"] != runtime["bucket"]
        assert v["POLARS_MAX_THREADS"] == ("6" if size == "10240" else "3")
        assert v["RT_KEY"] == runtime["prefix"] + "/packages/libraries.bin"
        assert json.loads(v["OBSERVATION_FUNCTIONS"]) == runtime["functions"]
        assert json.loads(v["OBSERVATION_QUEUES"]) == runtime["queues"]


@pytest.mark.parametrize(
    "key,bad",
    [
        ("source_bucket", EXAMPLE["exchange_bucket"]),
        ("exchange_bucket", "ordinary"),
        ("zone_id", "usw2-az2"),
        ("versions", dict(EXAMPLE["versions"], **{"512": "$LATEST"})),
        ("versions", {"512": "1"}),
        ("prefix", "../other"),
        ("prefix", "/absolute"),
        ("prefix", "prefix/../other"),
        ("prefix", "jobs//example"),
        ("prefix", ""),
        ("prefix", "jobs/."),
        ("region", "us-east-1"),
    ],
)
def test_wrong_deployment_is_rejected(key, bad):
    with pytest.raises(ValueError):
        configure.configure({**EXAMPLE, key: bad})


def test_deployment_region_is_configurable():
    target = dict(EXAMPLE, region="ap-northeast-2", zone_id="apne2-az3",
                  exchange_bucket="example-vivace--apne2-az3--x-s3",
                  queue_url="https://sqs.ap-northeast-2.amazonaws.com/ACCOUNT_ID/vivace-failures")
    target["prefix"] = "my-lab/trials_1.2"
    runtime, workers = configure.configure(target)
    assert runtime["region"] == target["region"]
    assert workers["5120"]["Variables"]["OBSERVATION_EXCHANGE_BUCKET"] == target["exchange_bucket"]


def test_directory_bucket_host_and_session(monkeypatch):
    spec = importlib.util.spec_from_file_location("worker_adapter", CLOUD / "aws/boto3/__init__.py")
    sdk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sdk)
    worker = sdk._S3.__new__(sdk._S3)
    worker.region = EXAMPLE["region"]
    assert worker._host("ordinary") == "ordinary.s3.us-west-2.amazonaws.com"
    host = worker._host(EXAMPLE["exchange_bucket"])
    assert host == EXAMPLE["exchange_bucket"] + ".s3express-usw2-az1.us-west-2.amazonaws.com"
    asked = []
    monkeypatch.setattr(worker, "_session", lambda key: asked.append(key) or "zonal")
    monkeypatch.setattr(sdk, "_signed", lambda *args: (args[0], args[-1]))
    assert worker._sign("GET", host, "/object", "", {}, "content") == ("s3express", "zonal")
    assert asked == [host]


def test_remote_graph_is_built_from_public_sources_offline(tmp_path):
    from support.catalog_io import Catalog
    from cloud import session
    from planner_fast import environment
    from support.planning_checks import fingerprint
    from reproduction.common import read, unique

    environment.preload()
    groups = json.loads((CLOUD.parent / "catalog/groups.json").read_bytes())
    key = "q38"
    catalog = Catalog(CLOUD.parent / "catalog" / groups[key], tmp_path)
    # Registration and evaluation have distinct latency budgets. Applying one
    # to a copy must leave the profile check for incoming catalogs intact.
    raw = catalog.registered.arms["planner"]["select_options"]
    active = catalog.setup.arms["planner"]["select_options"]
    assert raw is not active and raw["latency_bound_factor"] == 1.10
    assert active["latency_bound_factor"] == 1.15
    assert catalog.setup.arms["cost_first"]["select_options"]["latency_bound_factor"] == 2
    selected = session.select(catalog.query(key), catalog.store, catalog.registered, catalog.paths, "L")
    assert raw["latency_bound_factor"] == 1.10
    config, graph = session.prepare(selected, EXAMPLE)
    expected = unique(read("selections"), "choice")[key + "L"]
    assert graph["deployment_versions"] == config["versions"]
    assert graph["plan_id"] == expected["plan"]
    assert fingerprint(graph["node_memory_mb"]) == expected["memory_hash"]
    with pytest.raises(ValueError, match="provisioned"):
        session.execute(selected, EXAMPLE, SimpleNamespace(region_name=EXAMPLE["region"]))


def test_no_cloud_reads_for_completed_result(monkeypatch):
    from time import perf_counter

    from cloud import session

    graph = dict(job_id="obs-test", stages={"0": ["reader"], "1": ["root"]}, root="root")
    seen = []
    status = dict(status="complete", final_results=dict(message={"key": "answer"}))
    jobs = SimpleNamespace(get_job=lambda **kw: status)
    store = SimpleNamespace(read_message=lambda ref: SimpleNamespace(records=[42]))

    def reference(store, message):
        seen.append(message)
        return message

    monkeypatch.setattr(session.receive, "object_reference", reference)
    records, seconds = session.receive.receive(
        graph, {}, store, jobs, None, perf_counter(), 5, lambda _: None
    )
    assert records == [42] and seconds >= 0 and seen == [{"key": "answer"}]


def test_terminal_failure_is_reported():
    from time import perf_counter

    from cloud import session

    graph = dict(job_id="obs-test", stages={"0": ["reader"]}, root="reader")
    jobs = SimpleNamespace(get_job=lambda **kw: dict(status="failed"))
    with pytest.raises(RuntimeError, match="failed"):
        session.receive.receive(graph, {}, object(), jobs, None, perf_counter(), 5, lambda _: None)
