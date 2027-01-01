"""Executable checks for the invariant in Section 4 of the supplement."""

from collections import Counter

from vivace.observation_exec import planner, kernels, algebra, oracle
from vivace.observation_exec.side_witness import complete_witnesses
from checks import examples


def partial(comp, node, rows, inputs):
    def materialize(_, other, tree):
        return kernels.execute(other, tree, rows, inputs=inputs)[0]

    comp = complete_witnesses(comp, node, materialize)
    resolve = kernels.row_binding(comp, rows, inputs) if comp.query.inputs else None

    def visit(t):
        return kernels.execute_node(
            comp, t, rows=rows, messages=[visit(x) for x in t.children], inputs=resolve
        )

    return visit(node)


def compare(case, spec, earliest):
    query = case["query"]
    rows = case["rows"]
    inputs = case.get("inputs")
    comp = planner.compile_query(query, spec, earliest=earliest)
    expected = algebra.canonical(oracle.evaluate(query, rows, *case["window"], inputs))
    direct = {}
    checked = set()
    counts = Counter()

    def verify(t):
        if not t.children or t.fingerprint in checked:
            return
        checked.add(t.fingerprint)
        for child in t.children:
            verify(child)
        # Construct one reader for the same cells. Match both the completed
        # prefix and the partial representation, including deferred tests.
        if t.cells not in direct:
            names = tuple(x.name for x in spec.tiles if x.cells <= t.cells)
            assert frozenset().union(*(x.cells for x in spec.tiles if x.name in names)) == t.cells
            one = planner.Tree("whole", t.cells, sources=names)
            direct[t.cells] = planner._search_trees(
                query, spec, comp.analysis, (one,), witness_rounds=True, earliest=earliest
            )[0][0]
        reference = partial(comp, direct[t.cells][t.interface][0], rows, inputs)
        result = partial(comp, t, rows, inputs)
        assert (reference.interface, reference.cells, reference.witnesses) == (
            result.interface,
            result.cells,
            result.witnesses,
        )
        assert algebra.canonical(reference.records) == algebra.canonical(result.records), (
            case["id"],
            t.node,
            t.interface,
        )
        counts["comparisons"] += 1
        counts["subtrees"] += int(t.cells != spec.universe)
        counts["pending"] += int(bool(t.interface.summary))

    for plan in comp.plans:
        assert algebra.canonical(kernels.execute(comp, plan, rows, inputs=inputs)[0]) == expected
        counts["plans"] += 1
        verify(plan)
    return counts


def test_partial_plans():
    for earliest, expected in [(True, (312, 426, 122, 64)), (False, (579, 803, 212, 64))]:
        counts = Counter()
        for case in examples.CASES:
            for spec in case["layouts"].values():
                counts += compare(case, spec, earliest)
        assert tuple(counts[k] for k in ("plans", "comparisons", "subtrees", "pending")) == expected


def test_aligned_pair_bound(tmp_path):
    """Disjoint validity per identity. Equal endpoints do not overlap."""
    import polars as pl
    from vivace.planner_v5 import source_stats

    # One key has two left identities. Another has no right version.
    a = [(1, "A", 0, 2), (1, "A", 2, 5), (1, "B", 1, 7), (2, "C", 0, 1), (3, "D", 0, 2)]
    b = [(1, 0, 3), (1, 3, 6), (1, 6, 8), (2, 1, 2), (4, 2, 4)]
    left, right = tmp_path / "left.parquet", tmp_path / "right.parquet"
    pl.DataFrame(a, schema=["k", "id", "lo", "hi"], orient="row").write_parquet(left)
    pl.DataFrame(b, schema=["k", "lo", "hi"], orient="row").write_parquet(right)
    for size in (1, 2, 4):
        sketch = source_stats.join_key_sketch(left, "k", identity_columns=["id"], buckets=size)
        got = source_stats.aligned_counts(
            sketch, right, "k", left_path=left, left_column="k", left_identity_columns=["id"]
        )
        # Key 1 permits min(3·3,3+2·3)=9. Key 2 permits min(1·1,1+1·1)=1.
        assert sum(got["join_upper"]) == 10
        for piece, limit in zip(sketch["buckets"], got["join_upper"], strict=True):
            n = sum(
                k == j and start < end2 and start2 < end
                for k, _, start, end in a
                if piece["lo"] <= k and (piece["hi"] is None or k < piece["hi"])
                for j, start2, end2 in b
            )
            assert n <= limit
