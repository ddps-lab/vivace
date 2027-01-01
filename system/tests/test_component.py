"""Execute the controlled payload and root variants on the four-order example."""

import sys
from contextlib import redirect_stdout
from io import StringIO
from types import ModuleType

from local_example import Planned, Result, fixture

from vivace.observation_exec import ready_merge


def test_component_messages_use_the_same_inputs_and_result(tmp_path, monkeypatch):
    # Substituting a blank boot module keeps the Lambda-only loader out of the local test.
    monkeypatch.setitem(sys.modules, "boot", ModuleType("boot"))
    from cloud.control import shim
    from checks.controlled_plans import reroute

    before = ready_merge.try_merge_then_leaf
    monkeypatch.setattr(ready_merge, "try_merge_then_leaf", before)
    shim.patch()
    prepared, original = fixture(tmp_path)
    for label in ("A", "C", "D"):
        candidate = original if label == "A" else reroute(original, label)
        fixed = Planned(prepared, Result(candidate, None, None))
        with redirect_stdout(StringIO()):
            data, receipt = fixed.run_local_dag(tmp_path / label)
        assert data == [{"peak_amount": 40}] and receipt["status"] == "complete"
        assert receipt["task_count"] == 5
        if label == "D":
            assert any(info.get("stream_max_rows") == 5 for info in receipt["tasks"])
