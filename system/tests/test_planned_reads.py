"""Check that each task opens only the planned objects and reads their footers and row groups together."""

from fractions import Fraction as F
from pathlib import Path

import pytest

from vivace.observation_exec import planned_reads as reads
from vivace.observation_exec.algebra import (
    NotAdmitted,
    Op,
    Query,
    canonical,
    expr,
    field,
    lit,
)
from vivace.observation_exec.native_objects import execute_serial
from vivace.observation_exec.native_range import (
    coalesced_spans,
    open_parquet_object,
    selected_keys,
)
from vivace.observation_exec.planner import compile_query
from vivace.observation_exec.runtime_common import leaf_nodes

from .fixtures import _certified, _MultiObjectS3, _two_run_fixture

QUERIES = {
    "windows": Query(
        (Op("select", expression=expr("le", field(), lit(1))), Op("project", columns=("key",)))
    ),
    "mean": Query((Op("select", expression=expr("ge", field(), lit(0))), Op("fold", "mean", "group"))),
    "count": Query((Op("at", "count_all", "group"),)),
    "nested": Query(
        (
            Op("select", expression=expr("gt", field(), lit(F(1, 2)))),
            Op("at", "sum", "group"),
            Op("fold", "mean", "group"),
        )
    ),
}
RELATION = {"whole relation": dict(reader_mode="ranges")}


def footers(sources):
    """Record what registration records: every object's footer digest and length."""
    from vivace.observation_exec.key_ranges import footer_digest

    lengths = {}
    for source in sources.values():
        for obj in [*source.get("carry_sources", []), source]:
            with open(obj["local_path"], "rb") as stream:
                obj["footer_sha256"] = footer_digest(stream)
                stream.seek(-8, 2)
                lengths[obj["footer_sha256"]] = int.from_bytes(stream.read(4), "little") + 8
    for source in sources.values():
        source["footer_lengths"] = lengths
    return lengths


def name_reads(comp, plan, sources, *, spans=True):
    """The planner's part: row groups and spans of each object, here from the reader's own choice on the local files."""
    entries = {}
    keys = selected_keys(comp.query)
    for node in leaf_nodes(plan):
        for name in node.sources:
            source = sources[name]
            columns = reads.leaf_columns(comp, node, source)[0]
            for obj in [*source.get("carry_sources", []), source]:
                handle = open_parquet_object(
                    {**obj, "read": None},
                    source,
                    client=None,
                    columns=columns,
                    keys=keys,
                    start_transfer=False,
                )
                handle.file.close()
                index = {n: j for j, n in enumerate(handle.names)}
                ranges = []
                for g in handle.kept:
                    for c in columns:
                        if c in index:
                            chunk = handle.parquet.metadata.row_group(g).column(index[c])
                            a = min(
                                x
                                for x in (chunk.dictionary_page_offset, chunk.data_page_offset)
                                if x is not None and x >= 0
                            )
                            ranges.append((a, a + chunk.total_compressed_size))
                entry = dict(groups=[[g, g + 1] for g in handle.kept])
                if spans and handle.kept:
                    entry["spans"] = [list(s) for s in coalesced_spans(ranges, limit=1 << 40)]
                entries.setdefault(name, []).append(entry)
    return entries


def run(comp, plan, sources, bodies, reader_mode="auto"):
    for source in sources.values():
        source["reader_mode"] = reader_mode
    client = _MultiObjectS3(bodies)
    result, metrics = execute_serial(comp, plan, sources, s3_client=client)
    return canonical(result.records), client.calls, metrics


def leaf_plans(comp):
    plans = [p for p in comp.plans if p.node == "direct" and all(c.interface.prefix for c in p.children)]
    assert plans
    return plans


@pytest.mark.parametrize("mode", ["auto", "ranges"])
@pytest.mark.parametrize("name", QUERIES)
def test_the_named_reads_give_the_same_rows_with_fewer_requests(tmp_path, name, mode):
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    lengths = footers(sources)
    comp = compile_query(QUERIES[name], spec)
    for plan in leaf_plans(comp):
        expected, before, _ = run(comp, plan, sources, bodies, mode)
        entries = name_reads(comp, plan, sources)
        planned = reads.attach(sources, entries)
        found, after, metrics = run(comp, plan, planned, bodies, mode)
        assert found == expected and expected
        assert len(after) <= len(before)
        empty = {
            obj["s3_uri"][5:].split("/", 1)[1]
            for s, e in entries.items()
            for obj, x in zip([*sources[s].get("carry_sources", []), sources[s]], e)
            if not x["groups"]
        }
        used = {
            obj["s3_uri"][5:].split("/", 1)[1]
            for s, e in entries.items()
            for obj, x in zip([*sources[s].get("carry_sources", []), sources[s]], e)
            if x["groups"]
        }
        assert not {c["Key"] for c in after} & (empty - used)
        if mode == "auto" and any(m.get("native_whole_objects") for m in metrics):
            tails = {(len(bodies[k]) - n) for k in bodies for n in lengths.values()}
            assert any(
                int(c["Range"][6:].split("-")[0]) in tails for c in after
            )  # the footer, by its known length


def test_a_named_span_that_misses_a_needed_chunk_is_not_trusted(tmp_path):
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    footers(sources)
    for name, mode in (("mean", "auto"), ("windows", "auto"), ("mean", "ranges")):
        comp = compile_query(QUERIES[name], spec)
        plan = leaf_plans(comp)[0]
        expected, _, _ = run(comp, plan, sources, bodies, mode)
        entries = name_reads(comp, plan, sources)
        for listed in entries.values():
            for entry in listed:
                if entry.get("spans"):
                    a, b = entry["spans"][0]
                    entry["spans"] = [[a, a + max(1, (b - a) // 2)]]
        found, _, metrics = run(comp, plan, reads.attach(sources, entries), bodies, mode)
        assert found == expected
        if mode == "auto":
            profiles = [p for m in metrics for p in (m.get("native_transfer_profile") or [])]
            assert any(p.get("planned_spans") == "missed" for p in profiles)


def test_groups_without_spans_are_read_by_the_ordinary_transfer(tmp_path):
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    footers(sources)
    for name in QUERIES:
        comp = compile_query(QUERIES[name], spec)
        plan = leaf_plans(comp)[0]
        expected, _, _ = run(comp, plan, sources, bodies)
        assert (
            run(comp, plan, reads.attach(sources, name_reads(comp, plan, sources, spans=False)), bodies)[0]
            == expected
        )


def test_a_task_without_a_row_group_opens_one_object_and_returns_nothing(tmp_path):
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    footers(sources)
    for name in ("windows", "mean", "count"):
        comp = compile_query(QUERIES[name], spec)
        plan = leaf_plans(comp)[0]
        nothing = {
            s: [dict(groups=[]) for _ in range(1 + len(v.get("carry_sources", [])))]
            for s, v in sources.items()
        }
        found, calls, _ = run(comp, plan, reads.attach(sources, nothing), bodies)
        assert not found and len(calls) == len(sources)  # the footer that gives the column types


def test_a_planned_read_is_bound_to_the_registered_footer(tmp_path):
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    footers(sources)
    comp = compile_query(QUERIES["mean"], spec)
    plan = leaf_plans(comp)[0]
    entries = name_reads(comp, plan, sources)
    beyond = {s: [dict(x, groups=[[90, 91]]) for x in e] for s, e in entries.items()}
    with pytest.raises(NotAdmitted, match="not in the immutable footer"):
        run(comp, plan, reads.attach(sources, beyond), bodies)
    other = reads.attach(sources, entries)
    for source in other.values():
        for obj in [*source.get("carry_sources", []), source]:
            lengths = {**source["footer_lengths"], "0" * 64: source["footer_lengths"][obj["footer_sha256"]]}
            obj.update(footer_sha256="0" * 64)
            source["footer_lengths"] = lengths
    with pytest.raises(NotAdmitted, match="footer"):
        run(comp, plan, other, bodies)


@pytest.mark.parametrize(
    "entry",
    [
        dict(groups=[[2, 1]]),
        dict(groups=[[1, 3], [2, 4]]),
        dict(groups=[[True, 2]]),
        dict(groups=[[0, 1]], spans=[[0, 4]]),
        dict(spans=[[4, 8]]),
        dict(groups=[], more=1),
        [],
    ],
)
def test_a_malformed_planned_read_is_refused(entry):
    with pytest.raises(NotAdmitted):
        reads.of(dict(read=entry))


def test_small_pieces():
    assert reads.of({}) is None
    assert reads.of(dict(read=dict(groups=[[0, 2], [5, 6]], spans=[[4, 9]]))) == ([0, 1, 5], [(4, 9)])
    assert reads.pieces([(4, 9), (20, 41)], 10) == [(4, 9), (20, 30), (30, 40), (40, 41)]
    assert reads.covers([(4, 9), (20, 41)], [(5, 9), (20, 41), (7, 7)])
    assert (
        not reads.covers([(4, 9)], [(5, 10)])
        and not reads.covers([(4, 9)], [(1, 5)])
        and not reads.covers([], [(1, 2)])
    )
    held = [dict(read=dict(groups=[])), dict(read=dict(groups=[[0, 1]]))]
    assert (
        reads.holding(held) == held[1:]
        and reads.holding(held[:1]) == held[:1]
        and reads.holding([{}, *held]) == [{}, *held]
    )
    with pytest.raises(NotAdmitted):
        reads.attach({"a": dict(carry_sources=[{}])}, {"a": [dict(groups=[])]})


def test_the_builder_puts_each_read_into_its_own_source_record(tmp_path):
    from vivace.observation_exec.async_backend import graph_for
    from vivace.observation_exec.serde import encode

    spec, sources = _two_run_fixture(tmp_path)
    comp = compile_query(QUERIES["mean"], spec)
    plan = leaf_plans(comp)[0]
    entries = {
        s: [dict(groups=[[0, 1]]) for _ in range(1 + len(v.get("carry_sources", [])))]
        for s, v in sources.items()
    }
    manifest = dict(layout=encode(spec), sources=sources)
    plain = graph_for(comp, plan, manifest, reader=dict(batch_rows=7))
    named = graph_for(comp, plan, manifest, reader=dict(batch_rows=7, reads=entries))
    assert named["reader"] == plain["reader"] == dict(batch_rows=7)
    for name, source in named["sources"].items():
        objects = [*source.get("carry_sources", []), source]
        assert all(reads.of(obj) == ([0], []) for obj in objects)
        assert "read" not in sources[name]
    assert {
        k: v for k, v in named.items() if k not in ("sources", "job_id", "submitted_at_epoch_s", "binding")
    } == {
        k: v for k, v in plain.items() if k not in ("sources", "job_id", "submitted_at_epoch_s", "binding")
    }


# ---------------------------------------------------------------- a join's original inputs


def join_input(tmp_path, left=True):
    from vivace.observation_exec.reader_knobs import bind_reader

    from .registered import registered

    obj, data = registered(tmp_path)
    with open(obj["local_path"], "rb") as stream:
        stream.seek(-8, 2)
        lengths = {obj["footer_sha256"]: int.from_bytes(stream.read(4), "little") + 8}
    return bind_reader(obj, dict(footer_lengths=lengths)), data


@pytest.mark.parametrize("piece", [0, 1, 2])
def test_a_join_input_from_its_window_is_the_one_the_range_reader_gives(tmp_path, piece):
    from .registered import WANTED, Object, opened

    source, data = join_input(tmp_path)
    ordinary = Object(data)
    expected, _ = opened(dict(source, read_ahead={}), ordinary)
    if piece == 0:
        client = Object(data, barrier=True)  # the footer and the window are asked for together
        handle, frame, measured = reads.windowed(source, WANTED, client)
        assert frame.equals(expected) and frame.columns == handle.columns
        assert measured["gets"] == len(client.calls) == len(ordinary.calls)
        assert measured["bytes"] == sum(b - a for a, b in client.calls)
        assert reads.windowed(source, WANTED, None) is None
    from vivace.observation_exec.reader_knobs import range_label

    windows = source["read_ahead"][source["sha256"]]["windows"]
    label = range_label(source["key_range"])
    if piece == 1:
        windows[label] = [windows[label][0] + 1, windows[label][1]]
        assert (
            reads.windowed(source, WANTED, Object(data)) is None
        )  # the footer needs more: the range reader serves it
    if piece == 2:
        del windows[label]
        assert reads.windowed(source, WANTED, Object(data)) is None
        with pytest.raises(NotAdmitted):
            source, data = join_input(
                tmp_path / "again" if (tmp_path / "again").mkdir() is None else tmp_path
            )
            reads.windowed(source, WANTED, Object(data, wrong_etag=True))


def test_the_request_size_follows_what_is_moved_together():
    mb = 1024 * 1024
    assert [reads.piece_bytes({}, v * mb) // mb for v in (1, 8, 16, 32, 64, 500)] == [2, 2, 2, 4, 8, 8]
    assert reads.piece_bytes(dict(scan_part_bytes=3 * mb), 500 * mb) == 3 * mb


# ---------------------------------------------------------------- how many rows a scan and a kernel call take


def test_a_function_with_room_takes_more_rows_at_a_time():
    from vivace.observation_exec.stream_windows import (
        KERNEL_ROWS,
        SLICE_ROWS,
        roomy_rows,
    )

    five, nine = ["c"] * 5, ["c"] * 9
    assert (
        roomy_rows(five, 10240, KERNEL_ROWS) == KERNEL_ROWS
        and roomy_rows(five, 10240, SLICE_ROWS) == SLICE_ROWS
    )
    assert roomy_rows(nine, 5120, KERNEL_ROWS) == int(0.02 * 5120 * 2**20 / 144) == 745_654
    assert roomy_rows(nine, 1024, KERNEL_ROWS) < 150_000


@pytest.mark.parametrize("name", ["mean", "count", "nested"])
def test_batches_of_any_size_give_the_same_state(tmp_path, monkeypatch, name):
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    footers(sources)
    comp = compile_query(QUERIES[name], spec)
    plan = leaf_plans(comp)[0]
    planned = reads.attach(sources, name_reads(comp, plan, sources))
    seen = {}
    for label, memory, rows, rule in (
        ("row by row", None, 1, "fixed"),
        ("unknown memory", None, 1, "roomy"),
        ("roomy", "5120", 1, "roomy"),
        ("fixed", "5120", 2, "fixed"),
    ):
        monkeypatch.delenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", raising=False)
        if memory:
            monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", memory)
        for s in planned.values():
            s.update(batch_rows=rows, batch_rule=rule)
        found, _, metrics = run(comp, plan, planned, bodies)
        seen[label] = found
        largest = max(m.get("native_max_batch_rows", 0) for m in metrics)
        assert largest <= rows or label == "roomy" and largest > rows
    assert len({repr(v) for v in seen.values()}) == 1 and seen["roomy"]


# ---------------------------------------------------------------- key ranges over several files


def _ranged_months(tmp_path):
    """Two monthly files under one contract of key ranges; the second month's file holds no key below 'b'."""
    from copy import deepcopy

    import polars as pl

    from vivace.observation_exec.key_ranges import footer_index
    from vivace.observation_exec.native_objects import (
        key_range_manifest,
        validate_sources,
    )

    from .fixtures import fixture as monthly_fixture

    _, monthly, _ = monthly_fixture(tmp_path)
    originals, proofs = [], {}
    for i, item in enumerate(monthly.values()):
        source = deepcopy(item)
        source.pop("carry_sources", None)
        path = Path(source["local_path"])
        data = pl.read_parquet(path).sort(source["pk_columns"])
        if i == 0:
            data = data.filter(pl.col("InstanceType") >= "b")
        data.write_parquet(path, row_group_size=2)
        source.pop("sha256", None)
        proofs[source["s3_uri"]] = footer_index(path, source["pk_columns"])
        source.update(bytes=path.stat().st_size, footer_sha256=proofs[source["s3_uri"]]["footer_sha256"])
        originals.append(source)
    spec, sources = key_range_manifest(originals, proofs, (("b",),), columns=("InstanceType",))
    validate_sources(spec, sources)
    return spec, sources


@pytest.mark.parametrize(
    "query",
    [Query((Op("fold", "mean", "key"),)), Query((Op("at", "count_all", "all"), Op("fold", "max", "all")))],
)
def test_a_task_lists_only_the_files_that_hold_something_for_it(tmp_path, query):
    from copy import deepcopy

    from vivace.observation_exec.native_objects import validate_source_task

    spec, sources = _ranged_months(tmp_path)
    comp = compile_query(query, spec)
    for plan in (p for p in comp.plans if p.node == "direct"):
        expected = canonical(execute_serial(comp, plan, deepcopy(sources))[0].records)
        planned = reads.attach(sources, name_reads(comp, plan, sources))
        listed = {name: len(s["carry_sources"]) for name, s in planned.items()}
        assert sorted(listed.values()) == [0, 1] and all(
            len(s["carry_sources"]) == 1 for s in sources.values()
        )
        assert canonical(execute_serial(comp, plan, planned)[0].records) == expected
        for leaf in plan.children:
            source = planned[leaf.sources[0]]
            validate_source_task(comp, leaf, source)
            if source["carry_sources"]:
                continue
            unplanned = {k: v for k, v in source.items() if k != "read"}
            with pytest.raises(
                NotAdmitted, match="SOURCE_COVERAGE"
            ):  # a file is missing and no plan says why
                validate_source_task(comp, leaf, unplanned)
            other = deepcopy(sources[leaf.sources[0]]["carry_sources"][0])
            for changes in (
                dict(key_range={**other["key_range"], "hi": ["a"]}),
                dict(
                    key_range={
                        **other["key_range"],
                        "footer": {**other["key_range"]["footer"], "footer_sha256": "0" * 64},
                    }
                ),
            ):
                foreign = {**source, "carry_sources": [{**other, **changes, "read": dict(groups=[[0, 1]])}]}
                with pytest.raises(NotAdmitted):
                    validate_source_task(comp, leaf, foreign)


# ---------------------------------------------------------------- a leaf's last steps


def test_the_pieces_of_a_row_give_a_transition_the_same_events():
    """A transition compares a row with the one that ends where it starts: how a row is split does not change that."""
    import random

    from vivace.observation_exec.algebra import Record, Transition
    from vivace.observation_exec.coalesce import split_invariant_chain
    from vivace.observation_exec.planner import Action, layout
    from vivace.observation_exec.transitions import events

    op = Transition(fields=("value",), time="time", prefix="prev_")
    spec = layout(("a", "b", "c"), (0, 50, 100))
    rng = random.Random(7)
    for _ in range(60):
        whole, pieces = [], []
        for key in "abc":
            t = rng.randrange(0, 20)
            while t < 95:
                end, value = min(100, t + rng.randrange(1, 25)), rng.randrange(3)
                cuts = sorted({t, end, *(rng.randrange(t, end + 1) for _ in range(rng.randrange(3)))})
                whole.append(Record(F(t), F(end), {"key": key, "value": F(value)}))
                pieces += [
                    Record(F(x), F(y), {"key": key, "value": F(value)}) for x, y in zip(cuts, cuts[1:])
                ]
                t = end + rng.choice((0, 0, 0, 5))
        rng.shuffle(pieces)
        cells = {(k, u) for k in "abc" for u in (0, 1)}
        found = [canonical(events(list(r), op, spec, cells)) for r in (whole, pieces)]
        assert found[0] == found[1]
    query = Query(
        (Op("gate", by="key", expression=expr("gt", field(), lit(0))), op, Op("project", columns=("key",)))
    )
    after = [Action("TRANSITION", 1), Action("POINTWISE", 2)]
    assert split_invariant_chain(query, 1, after) and not split_invariant_chain(
        query, 1, [Action("LIFT", 1)]
    )


def test_repeats_and_the_few_a_rank_keeps():
    import polars as pl

    from vivace.observation_exec.scalar_kernels import repeats

    assert (
        not repeats(pl.Series(["a", "b", "c"]))
        and not repeats(pl.Series(["c", "a", "b"]))
        and not repeats(pl.Series([None, "a"]))
    )
    assert (
        repeats(pl.Series(["a", "b", "b"]))
        and repeats(pl.Series(["b", "a", "b"]))
        and repeats(pl.Series([None, None, "a"]))
    )


@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("rows", [1, 500_000])
def test_a_ranking_leaf_agrees_with_the_exact_kernel(tmp_path, descending, rows):
    """One batch or one per row: groups, ties by name, and the rows without a value."""
    from copy import deepcopy

    spec, sources = _two_run_fixture(tmp_path)
    query = Query((Op("fold", "mean", "key"), Op("rank", k=2, descending=descending)))
    comp = compile_query(query, spec)
    plans = [p for p in comp.plans if p.node in ("direct", "key_first")] or comp.plans
    seen = set()
    for plan in plans[:4]:
        mine = deepcopy(sources)
        for s in mine.values():
            s.update(batch_rows=rows, batch_rule="fixed")
        seen.add(repr(canonical(execute_serial(comp, plan, mine)[0].records)))
    assert len(seen) == 1


# ---------------------------------------------------------------- the slices of a time exchange as several objects


def test_a_pack_object_ends_where_the_rule_says():
    from vivace.observation_exec.object_packs import closes

    mb = 1 << 20
    rule = lambda position, after: closes(position, after, 3 * mb, 3 * mb, mb)
    assert not rule(2 * mb, 9 * mb) and rule(3 * mb, 9 * mb) and rule(3 * mb, 0)
    assert not rule(3 * mb, mb // 2)  # what is left would be too small for an object of its own
    assert closes(mb, mb, 8 * mb, mb) and not closes(
        mb, 2 * mb, 8 * mb, mb
    )  # the key exchange's rule is as before


@pytest.mark.parametrize("limit,objects", [(1, 13), (10**9, 1)])
@pytest.mark.parametrize("continuation", ["duration", "windows"])
def test_slices_in_several_objects_reach_their_reducers(
    tmp_path, monkeypatch, limit, objects, continuation
):
    from vivace.observation_exec import time_exchange_transport as transport

    from .exchange_fixture import (
        test_exchange_reads_each_source_once_and_matches_oracle as exchange,
    )

    monkeypatch.setattr(transport, "TIME_OBJECT_BYTES", limit)
    monkeypatch.setattr(transport, "TIME_TAIL_BYTES", 1)
    exchange(tmp_path, "finite", 13, continuation, False, False)
    packs = [p.name for p in (tmp_path / "objects").rglob("*.time.pack*")]
    assert len(packs) == 2 * objects  # two producers, whose thirteen slices go to as many reducers


class _SlowS3(_MultiObjectS3):
    """Answers after a delay of its own per request, so the ranges of a copy arrive in any order; `fail` raises for one."""

    def __init__(self, bodies, seed, fail=None):
        super().__init__(bodies)
        import itertools
        import random

        self.random, self.fail, self.number = random.Random(seed), fail, itertools.count()

    def get_object(self, **request):
        import time

        number = next(self.number)
        time.sleep(self.random.choice((0.0, 0.001, 0.004, 0.012)))
        if self.fail is not None and number == self.fail:
            raise ConnectionError("one request failed")
        return super().get_object(**request)


def _flow(monkeypatch, piece=700, slice_bytes=1500):
    from vivace.observation_exec import stream_windows

    monkeypatch.setattr(reads, "FLOW_BYTES", 1)
    monkeypatch.setattr(reads, "PIECE_FLOWING", piece)
    monkeypatch.setattr(stream_windows, "FLOWING_SLICE", slice_bytes)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("name", QUERIES)
def test_a_copy_read_as_it_arrives_gives_the_same_rows(tmp_path, monkeypatch, name, seed):
    """The rows of the first row groups are decoded while later ranges are missing from the file: every slice waits for its
    own column chunks, whatever the order of the answers (one object: as it arrives; several: object by object)."""
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    footers(sources)
    comp = compile_query(QUERIES[name], spec)
    flowed = 0
    for plan in leaf_plans(comp):
        expected, _, _ = run(comp, plan, sources, bodies)
        _flow(monkeypatch, piece=300 + 400 * seed, slice_bytes=(1, 1500, 1 << 30)[seed % 3])
        planned = reads.attach(sources, name_reads(comp, plan, sources))
        for source in planned.values():
            source.update(
                reader_mode="auto", batch_rows=(4096, 16384)[seed % 2], scan_flowing=(1, 3, 12)[seed % 3]
            )
        client = _SlowS3(bodies, seed)
        result, metrics = execute_serial(comp, plan, planned, s3_client=client)
        assert canonical(result.records) == expected and expected
        flowed += sum(m.get("native_scan_flowing") or 0 for m in metrics)
        for source in planned.values():
            source["scan_flowing"] = 0
        result, metrics = execute_serial(comp, plan, planned, s3_client=_SlowS3(bodies, seed))
        assert canonical(result.records) == expected and not any(
            m.get("native_scan_flowing") for m in metrics
        )
    assert flowed or all(len(reads.holding([*s.get("carry_sources", []), s])) > 1 for s in planned.values())


def test_the_error_of_a_request_reaches_the_task_that_waits_for_its_bytes(tmp_path, monkeypatch):
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    footers(sources)
    for name in ("mean", "windows"):
        comp = compile_query(QUERIES[name], spec)
        plan = leaf_plans(comp)[0]
        _flow(monkeypatch)
        planned = reads.attach(sources, name_reads(comp, plan, sources))
        for source in planned.values():
            source.update(reader_mode="auto", hedge=False)
        whole = _SlowS3(bodies, 0)
        execute_serial(comp, plan, planned, s3_client=whole)
        for fail in range(len(whole.calls)):
            with pytest.raises(ConnectionError):
                execute_serial(comp, plan, planned, s3_client=_SlowS3(bodies, fail, fail=fail))


def test_a_copy_whose_footer_asks_for_more_is_made_again_before_it_is_read(tmp_path, monkeypatch):
    spec, sources = _two_run_fixture(tmp_path)
    bodies = _certified(sources)
    footers(sources)
    for name in ("mean", "windows"):
        comp = compile_query(QUERIES[name], spec)
        plan = leaf_plans(comp)[0]
        expected, _, _ = run(comp, plan, sources, bodies)
        _flow(monkeypatch)
        entries = name_reads(comp, plan, sources)
        for listed in entries.values():
            for entry in listed:
                if entry.get("spans"):
                    a, b = entry["spans"][0]
                    entry["spans"] = [[a, a + max(1, (b - a) // 2)]]
        found, _, metrics = run(comp, plan, reads.attach(sources, entries), bodies)
        assert found == expected and not any(m.get("native_scan_flowing") for m in metrics)


def test_what_has_arrived():
    from concurrent.futures import Future
    from threading import Thread

    arrival = reads.Arrival()
    for a, b in ((10, 20), (30, 40), (20, 25)):
        arrival.landed(a, b)
    assert arrival.spans == [(10, 25), (30, 40)]
    arrival.wait([(12, 25), (30, 30), (31, 40)])
    waiting = Thread(target=arrival.wait, args=([(24, 31)],))
    waiting.start()
    arrival.landed(24, 30)
    waiting.join(5)
    assert not waiting.is_alive() and arrival.spans == [(10, 40)]
    done = Future()
    done.set_result(None)
    arrival.end(done)
    with pytest.raises(NotAdmitted):
        arrival.wait([(40, 41)])
    failed = Future()
    failed.set_exception(ConnectionError("gone"))
    arrival.end(failed)
    with pytest.raises(ConnectionError):
        arrival.wait([(40, 41)])


@pytest.mark.parametrize("distinct,rows", [(1, 5), (3, 400), (40, 400), (400, 400), (2, 1), (1, 0)])
def test_key_texts_by_run_are_those_of_every_row(distinct, rows):
    import random

    import polars as pl

    from vivace.observation_exec.fast import key_texts

    rng = random.Random(distinct * 1000 + rows)
    values = [
        (
            rng.choice(["a", 'b"', "c\\d", None, "e\u00e9"]),
            rng.choice(["x", None, "y"]),
            rng.randrange(max(1, distinct // 6 + 1)),
        )
        for _ in range(distinct)
    ]
    for ordered in (True, False):
        picked = [values[rng.randrange(distinct)] for _ in range(rows)]
        if ordered:
            picked = [v for i, v in sorted((values.index(v), v) for v in picked)] if rows else []
        frame = pl.DataFrame(picked, schema={"p": pl.String, "q": pl.String, "r": pl.Int64}, orient="row")
        keys = frame.select(pl.struct(pl.all()).alias("k")).to_series()
        want = pl.DataFrame({"k": keys}).select(pl.col("k").struct.json_encode()).to_series()
        assert key_texts(keys).to_list() == want.to_list()


def test_the_largest_absolute_value_is_that_of_the_column():
    import polars as pl

    from vivace.observation_exec.native import largest

    for values in ([], [None], [0], [-7, 3], [5, None, -2], [-9, None], [2**62, -(2**62) - 1]):
        for kind in (pl.Int64, pl.Int128):
            column = pl.Series(values, dtype=kind)
            assert largest(column) == max((abs(v) for v in values if v is not None), default=0)
