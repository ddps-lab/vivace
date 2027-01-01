"""The planner counts the requests of a planned read as the worker makes them (observation_exec.planned_reads)."""

import random

import numpy as np
import pytest

from vivace.observation_exec import planned_reads
from vivace.planner_fast import reads, terms


def chunks(rng, groups, columns):
    """Column chunk ranges of a file: [row group, column], with a gap here and there."""
    start, stop = np.empty((groups, columns), dtype=np.int64), np.empty((groups, columns), dtype=np.int64)
    at = 4
    for g in range(groups):
        for c in range(columns):
            at += rng.choice([0, 0, 0, 40_000, 900_000])
            start[g, c] = at
            at += rng.choice([1_000, 60_000, 700_000, 3_000_000, 9_000_000])
            stop[g, c] = at
    return start, stop


def worker(start, stop, groups):
    """The requests of the worker's copy of the row groups: its spans in pieces, and the footer."""
    if not len(groups):
        return 0.0
    spans = reads.spans(start, stop, np.asarray(groups))
    volume = sum(b - a for a, b in spans)
    limit = planned_reads.piece_bytes({}, volume)
    if volume >= planned_reads.FLOW_BYTES:
        limit = min(limit, planned_reads.PIECE_FLOWING)
    return 1.0 + len(planned_reads.pieces(spans, limit))


@pytest.mark.parametrize("seed", range(6))
def test_requests_of_planned_reads(seed):
    rng = random.Random(seed)
    start, stop = chunks(rng, 24, rng.randint(1, 4))
    sets = [
        np.array(sorted(rng.sample(range(24), rng.randint(0, 24))), dtype=np.int64) for _ in range(9)
    ] + [np.zeros(0, dtype=np.int64)]
    wanted = [worker(start, stop, groups) for groups in sets]
    assert terms.planned_requests(start, stop, sets).tolist() == wanted
    assert terms.planned_requests(start, stop, sets, spans=None).tolist() == wanted
    assert terms.planned_requests(start, stop, sets[:1]).tolist() == wanted[:1]
