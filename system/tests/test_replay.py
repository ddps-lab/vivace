"""The repeat-measurement entry points can be checked without a service account."""

from fractions import Fraction
import io
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cloud import athena, benchmark, duck, single
from evaluation.scope import case_ids, workload, paper
from support.locations import sources, local
from support.offline import BASE
from reproduction.common import EvidenceError, read

TARGET = json.loads((BASE / "cloud/deployment.example.json").read_bytes())


def test_workload_registration(tmp_path):
    cases = workload()
    objects = benchmark.files(TARGET, sources(list(cases.values())))
    assert len(objects) == 70
    assert len({r["local_file"] for r in objects}) == 70
    assert all(r["key"] == TARGET["prefix"] + "/inputs/" + r["local_file"] for r in objects)
    athena.tables(TARGET, list(cases), tmp_path / "definitions")
    files = list((tmp_path / "definitions/athena-inputs").glob("**/symlink.txt"))
    assert len(files) == 70
    expected = {"s3://" + TARGET["source_bucket"] + "/" + i["key"] for i in objects}
    assert {p.read_text().strip() for p in files} == expected
    names = set(
        re.findall("CREATE EXTERNAL TABLE ([a-z0-9_]+)", (tmp_path / "definitions/create.sql").read_text())
    )
    actual = set()
    for r in paper("athena"):
        sql = (BASE.parent / "queries/athena" / (r["case"] + "-" + r["form"] + ".sql")).read_text()
        actual.update(re.findall(r"\bvivace_[a-z0-9_]+\b", sql))
    assert actual == names and len(names) == 27
    azure = [r["local_file"] for r in objects if r["local_file"].startswith("azure/")]
    assert len(azure) == 12 and "azure/2025-03_INTERVAL.parquet" in azure
    ddl = (tmp_path / "definitions/create.sql").read_text()
    assert "atom_id='2025-03'" in ddl and "atom_id='2025-03_INTERVAL.parquet'" not in ddl


def test_alias_rebinding_requires_identity(tmp_path):
    (r,) = sources([workload()["q69"]])
    path = tmp_path / r["name"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"other")
    with pytest.raises(EvidenceError, match="differs"):
        local(tmp_path, [r])
    with pytest.raises(EvidenceError, match="ETag"):
        benchmark.validate_inputs(
            type("Stub", (), {"head_object": lambda *_a, **_kw: dict(ContentLength=1, ETag="other")})(),
            TARGET["source_bucket"],
            benchmark.files(TARGET, [r]),
        )
    with pytest.raises(EvidenceError, match="real deployment"):
        benchmark.run(TARGET, ["q69"], "L", None, True, tmp_path / "unused", 0)


def test_unload_and_receive():
    name = "s3://results.invalid/one/"
    payload = io.BytesIO()
    pq.write_table(pa.table({"answer": [32590787690003]}), payload)

    class Client:
        def start_query_execution(self, **kw):
            assert kw["QueryString"].startswith("UNLOAD (")
            assert not kw["ResultReuseConfiguration"]["ResultReuseByAgeConfiguration"]["Enabled"]
            return dict(QueryExecutionId="sample")

        def get_query_execution(self, **kw):
            return dict(
                QueryExecution=dict(
                    Status=dict(State="SUCCEEDED"),
                    Statistics=dict(
                        DataManifestLocation=name + "manifest",
                        EngineExecutionTimeInMillis=10,
                        DataScannedInBytes=123,
                    ),
                )
            )

        def get_object(self, Bucket, Key):
            assert Bucket == "results.invalid"
            return dict(
                Body=io.BytesIO(
                    (name + "block\n").encode() if Key == "one/manifest" else payload.getvalue()
                )
            )

    table, receipt = athena.run(Client(), Client(), "example", "demo", "SELECT 1", name)
    assert receipt["table_rows"] == 1
    athena.validate("q69", table)
    with pytest.raises(EvidenceError):
        athena.validate("q68", table)


def test_region_means():
    rows = [r for r in read("s5-rational") if r["case"] == "q08"]
    data = pa.table(
        dict(
            region=[r["region"] for r in rows],
            price=[float(Fraction(r["mean"])) for r in rows],
            duration=[int(r["seconds"]) for r in rows],
            minimum=[float(Fraction(r["minimum"])) for r in rows],
            maximum=[float(Fraction(r["maximum"])) for r in rows],
            count=[1] * len(rows),
        )
    )
    athena.validate("q08", data)
    with pytest.raises(EvidenceError):
        athena.validate("q08", data.slice(1))


def test_single_reader_transport(tmp_path):
    src = tmp_path / "orders.parquet"
    pq.write_table(
        pa.table(
            dict(
                orderkey=[1, 2],
                custkey=[1, 1],
                status=["O", "O"],
                totalprice_cents=[1000, 2200],
                sys_start=[946684800000000] * 2,
                sys_end=[1262304000000000] * 2,
            )
        ),
        src,
    )
    spec = duck.spec(workload()["q69"], TARGET)
    spec["sources"] = {"orders_state": str(src)}
    report = single.run_query(spec, tmp_path, local=True)
    assert report["rows"] == 1
    assert int(pq.read_table(tmp_path / "result.parquet")["answer"][0].as_py()) == 3200
    digest = duck.verify("q69", "R3b", [(32590787690003,)])
    assert len(digest) == 64
    assert case_ids(["h1/R3b", "azure/s7"]) == ["q69", "q18"]


def test_editable_orders_example(tmp_path):
    from query_example import evaluate

    sql = BASE.parent / "queries/vivace/R3b.sql"
    original = BASE / "orders.csv"
    assert evaluate(original, sql, "2001-02-01", "2001-04-01") == [{"peak_amount": 40}]
    assert evaluate(original, sql, "2001-03-01", "2001-04-01") == [{"peak_amount": 30}]
    changed = tmp_path / "changed.csv"
    changed.write_text(original.read_text().replace("c3,O,30,", "c3,O,75.50,"))
    assert evaluate(changed, sql, "2001-02-01", "2001-04-01") == [{"peak_amount": Fraction(171, 2)}]


def test_azure_dataset_key():
    from support.workload import histories
    from vivace.core.config import get_query_spec, get_registered_dataset_spec

    spec = get_registered_dataset_spec("Azure")
    history = histories("azure")["spot"]
    query = get_query_spec(spec.id)
    assert spec.id == query.dataset_id == history.dataset == "azure"
    assert query.secondary_condition_column == "Savings" and "Savings" in history.attributes


def test_azure_directory_names(tmp_path):
    from support.locations import LEGACY_AZURE_DIRECTORY, input_file, relative
    from checks.verify_data import folder_for

    label = "azure/2025-03_INTERVAL.parquet"
    assert relative(label) == relative(f"{LEGACY_AZURE_DIRECTORY}/2025-03") == label
    for name in (LEGACY_AZURE_DIRECTORY, "azure"):
        folder = tmp_path / name
        folder.mkdir()
        assert folder_for(tmp_path, "azure") == folder
        assert input_file(tmp_path, label) == folder / "2025-03_INTERVAL.parquet"
