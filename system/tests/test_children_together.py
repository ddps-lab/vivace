"""Children of an all-group merge that are taken together give the merge of the children taken one by one."""

import random
from fractions import Fraction as F
from types import SimpleNamespace

import polars as pl
import pytest

from vivace.observation_exec import partial_columnar as pc
from vivace.observation_exec import runtime_common
from vivace.observation_exec.algebra import NotAdmitted

SPAN = [(F(0), F(100))]


def summary_of(dimensions, flags):
    fields = tuple(range(dimensions + flags))
    return SimpleNamespace(
        observation=SimpleNamespace(
            projection=SimpleNamespace(fields=fields, basis=fields[:dimensions], cap=None)
        )
    )


def child(rng, *, positive, flag, time_scale, scale, whole, big=1, dtype=pl.Int64):
    """One closed trace of `value[, flag]`: active on [first, last), or with gaps where `whole` is false."""
    n = rng.randint(1, 9)
    ticks = sorted(rng.sample(range(1, 100), n - 1)) if n > 1 else []
    first, last = (0, 100) if whole or rng.random() < 0.5 else (rng.randint(0, 40), rng.randint(60, 100))
    times = [first, *[t for t in ticks if first < t < last], last]
    states = []
    for i in range(len(times) - 1):
        gap = not whole and i and rng.random() < 0.3
        value = 0 if gap else rng.randint(1 if positive else -9, 30) * big
        states.append((value, 0 if gap else rng.randint(0, 1), 0 if gap else 1))
    states.append((0, 0, 0))
    before = (0, 0, 0)
    rows = []
    for t, state in zip(times, states):
        rows.append((t * time_scale, *(b - a for a, b in zip(before, state))))
        before = state
    layout = {
        "booleans": [False, True][: 1 + (flag is not None)],
        "kept": [0],
        "constants": {},
        "positive": 0 if positive else None,
    }
    data = {
        "_ev_t": pl.Series([r[0] for r in rows], dtype=pl.Int64),
        "_ev0": pl.Series([r[1] for r in rows], dtype=dtype),
    }
    fields = {
        "__event_time": {"kind": "scaled", "column": "_ev_t", "scale": str(time_scale)},
        "$s0": {"kind": "scaled", "column": "_ev0", "scale": str(scale)},
    }
    if flag == "column":
        layout["kept"].append(1)
        data["_ev1"] = pl.Series([r[2] for r in rows], dtype=pl.Int32)
        fields["$s1"] = {"kind": "scaled", "column": "_ev1", "scale": "1"}
    elif flag is not None:
        layout["constants"] = {"1": flag}
    if not positive:
        data["_ev_active"] = pl.Series([r[3] for r in rows], dtype=pl.Int8)
        fields["__active"] = {"kind": "scaled", "column": "_ev_active", "scale": "1"}
    table = pl.DataFrame(data)
    return (
        table,
        {
            "rows": table.height,
            "temporal": False,
            "state_width": len(layout["kept"]),
            "has_state": True,
            "encoding": "state_changes",
            "fields": fields,
            "event_layout": layout,
        },
        SPAN,
    )


def both(monkeypatch, summary, children, processors):
    """(together, one by one), and how many children were taken together."""
    monkeypatch.setattr(runtime_common, "processors", lambda: processors)
    taken = []
    real = pc._changes_together

    def count(mine, form):
        part = real(mine, form)
        taken.extend(mine if part is not None else ())
        return part

    with monkeypatch.context() as m:
        m.setattr(pc, "_changes_together", count)
        together = pc._merge_changes(summary, children, "all", {}, checks=False)
    with monkeypatch.context() as m:
        m.setattr(pc, "_form", lambda *_: None)
        single = pc._merge_changes(summary, children, "all", {}, checks=False)
    return together, single, len(taken)


def same(together, single):
    assert together[0].schema == single[0].schema
    assert together[0].equals(single[0])
    assert together[1:3] == single[1:3]
    assert all(
        a >= b for a, b in zip(together[3], single[3], strict=True)
    )  # an upper bound, no smaller than the exact one


@pytest.mark.parametrize("processors", [1, 3])
@pytest.mark.parametrize("flags", [None, "mixed"])
@pytest.mark.parametrize("whole", [True, False])
def test_children_taken_together_merge_as_one_by_one(monkeypatch, processors, flags, whole):
    rng = random.Random(f"{processors}{flags}{whole}")
    for _ in range(25):
        kinds = [None] if flags is None else [True, False, "column"]
        children = [
            child(
                rng,
                positive=rng.random() < 0.5,
                flag=rng.choice(kinds),
                time_scale=rng.choice([1, 2, 5]),
                scale=rng.choice([1, 10]),
                whole=whole or rng.random() < 0.5,
            )
            for _ in range(rng.randint(1, 12))
        ]
        together, single, taken = both(
            monkeypatch, summary_of(1, int(flags is not None)), children, processors
        )
        same(together, single)
        assert taken == len(children)


def test_a_flag_that_all_children_share_needs_no_column(monkeypatch):
    rng = random.Random(5)
    for value in (True, False):
        children = [
            child(rng, positive=True, flag=value, time_scale=1, scale=1, whole=True) for _ in range(6)
        ]
        together, single, taken = both(monkeypatch, summary_of(1, 1), children, 3)
        same(together, single)
        assert taken == 6 and together[0]["_s1"].unique().to_list() == [value]


def test_changes_beyond_int64_sums_are_taken_one_by_one(monkeypatch):
    rng = random.Random(6)
    summary = summary_of(1, 0)
    near = [
        child(rng, positive=False, flag=None, time_scale=1, scale=1, whole=True, big=2**50)
        for _ in range(5)
    ]
    together, single, taken = both(monkeypatch, summary, near, 1)
    same(together, single)
    assert taken == 5  # the changes themselves add up to less than 2**62
    beyond = [
        child(rng, positive=False, flag=None, time_scale=1, scale=1, whole=True, big=2**57)
        for _ in range(5)
    ]
    together, single, taken = both(monkeypatch, summary, beyond, 1)
    same(together, single)
    assert taken == 0


def test_an_open_or_unordered_child_is_taken_alone(monkeypatch):
    rng = random.Random(7)
    summary = summary_of(1, 0)
    children = [child(rng, positive=True, flag=None, time_scale=1, scale=1, whole=True) for _ in range(3)]
    table, desc, spans = children[1]
    children[1] = table.reverse(), desc, spans
    together, single, taken = both(monkeypatch, summary, children, 3)
    same(together, single)
    assert taken == 2
    opened = table.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.col("_ev0") + 1)
        .otherwise(pl.col("_ev0"))
        .alias("_ev0")
    )
    assert pc._changes_together([(opened, desc, spans)], pc._form(opened, desc, spans, 1)) is None


def test_a_state_outside_its_cells_is_refused_together_as_well():
    rng = random.Random(8)
    table, desc, _ = child(rng, positive=True, flag=None, time_scale=1, scale=1, whole=True)
    inside = table, desc, SPAN
    outside = table, desc, [(F(0), F(99))]
    with pytest.raises(NotAdmitted, match="STATE_SCOPE"):
        pc._changes_together([inside, outside], pc._form(*inside, 1))


@pytest.mark.parametrize("processors", [1, 2, 3, 6])
def test_the_running_sum_in_parts_is_the_running_sum(monkeypatch, processors):
    monkeypatch.setattr(runtime_common, "processors", lambda: processors)
    for n in (0, 1, 2**18 - 1, 2**18, 2**18 + 5, 700_001):
        values = ((pl.int_range(0, n, eager=True) * 7919) % 1001 - 500).cast(pl.Int64).alias("_d0")
        got = pc._running_sum(values)
        assert got.equals(values.cum_sum()) and got.name == "_d0" and got.dtype == pl.Int64
