"""The training targets are disjoint at both dataset and query-template levels."""

import pytest
from checks.calibration_fit import observations
from evaluation.scope import workload, main_records, paper
from reproduction.common import unique, EvidenceError
from checks.transfer import train


def test_train_on_one_workload():
    actual = train(workload())
    saved = unique(paper("transfer-profiles"), "held_out")
    assert saved.keys() == actual.keys() == {"SpotLake", "TPC-BiH"}
    for k, row in actual.items():
        assert row == pytest.approx(
            {name: float(val) for name, val in saved[k].items() if name != "held_out"}
        )


def test_no_repeated_tasks_or_unlisted_runs():
    rows = main_records("calibration", workload())
    assert len(rows) == 1759
    keys = {r["case"] for r in rows}
    assert len(keys) == 33
    stages, _, _ = observations(rows, keys)
    assert sum(s.eligible.sum() for s in stages) == len(rows)
    with pytest.raises(EvidenceError):
        observations(rows + [rows[-1]], keys)
    with pytest.raises(EvidenceError):
        observations(rows + [dict(rows[0], case="q39")], keys)
