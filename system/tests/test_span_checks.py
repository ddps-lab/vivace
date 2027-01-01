"""Build the optional psql workload without a database connection."""

from pathlib import Path

import pytest
from evaluation.scope import ORDERS
from checks.prepare_spans import prepare


@pytest.mark.parametrize("timings", [False, True])
def test_native_comparison(tmp_path, timings):
    prepare(tmp_path, None, timings=timings)
    script = (tmp_path / "check.sql").read_text()
    assert "pg_backend_pid()" in script
    assert script.count("DROP TABLE pg_temp.") == 5
    assert script.count("EXCEPT ALL") == 16
    assert script.count("ROLLBACK;") == 1
    assert script.count(r"\timing on") == (8 if timings else 0)
    folder = Path(__file__).resolve().parents[2] / "queries" / "mobilitydb"
    for name in ORDERS:
        statement = (folder / (name + ".sql")).read_text().strip().removesuffix(";")
        assert script.count(statement) == (5 if timings else 1)
        assert (tmp_path / f"answer-{name}.csv").is_file()
        if timings:
            assert script.index(r"\echo " + name + " 3") < script.index(r"\echo Checking R1")
