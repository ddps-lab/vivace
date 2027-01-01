"""Cross-check the measured streamed receiver on exact integer inputs."""

import ctypes
import importlib.util
import random
import shutil

import pytest
from variants.ablation.build import build


@pytest.fixture
def library(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("The optional streamed receiver requires a C++17 compiler")
    engine = build(tmp_path / "runtime", compiler)
    spec = importlib.util.spec_from_file_location(
        "vivace.observation_exec.stream_test", engine / "stage_stream.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.library()


def test_streamed_maximum(library):
    rng = random.Random(92)
    trials = [
        [],
        [(1, 2, -20)],
        [(0, 2, 20), (2, 4, 30)],
        [(1, 2, 7), (1, 2, 7)],
        [(1, 3, 10), (1, 3, -10)],
        [(1, 2, -30), (4, 6, -22)],
        [(0, 10, 2**62), (0, 10, -(2**62)), (0, 10, 5)],
    ]
    for _ in range(240):
        trials.append(
            [
                (a, a + rng.randint(1, 7), rng.randint(-1000, 1000))
                for a in (rng.randint(-10, 10) for _ in range(rng.randint(1, 65)))
            ]
        )
    for intervals in trials:
        times = {v for row in intervals for v in row[:2]}
        expected = max(
            (sum(current) for t in times if (current := [x for a, b, x in intervals if a <= t < b])),
            default=None,
        )
        for _ in range(3):
            rng.shuffle(intervals)
            acc = library.create_accumulator()
            assert acc
            try:
                i = 0
                while i < len(intervals):
                    chunk = intervals[i : i + rng.randint(1, 12)]
                    cols = [(ctypes.c_int64 * len(chunk))(*values) for values in zip(*chunk)]
                    assert library.ingest(acc, *cols, len(chunk)) == 1
                    i += len(chunk)
                result = ctypes.c_int64()
                flag = library.finish_max(acc, ctypes.byref(result))
                assert flag == int(expected is not None)
                assert (result.value if flag else None) == expected
                assert library.points(acc) == len(times)
            finally:
                library.free_accumulator(acc)
