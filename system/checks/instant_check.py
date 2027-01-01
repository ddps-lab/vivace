"""Figure 11a. Check memory admission with and without interval distribution histograms."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

from contextlib import contextmanager
from unittest.mock import patch

from support.offline import BASE, install

install()
import numpy as np
from plan import catalogs
from planner_fast import entry, facts, layouts, candidates, join, model_enum
from support.planning_checks import MEASURED, compare, decision
from reproduction.common import near, number, require, unique
from evaluation.scope import paper, workload
from checks.study_checks import configuration

from vivace.observation_exec import axis_statistics


@contextmanager
def without_histograms(paths):
    original = layouts.condition
    evidence = facts._row_bound_evidence

    def from_footer(source, count=None):
        # The private catalog referred to a local file. In this release the
        # same verified footer is held in a sparse local file at a new path.
        # The exact key filter in S7 needs its column bounds in both runs.
        return evidence(dict(source, local_path=paths.data(source)), count)

    read_range = facts.FileTable.add_range

    def make(*args, **kwargs):
        c = original(*args, **kwargs)
        for layout in c.layouts:
            if layout.declared:
                layout.declared = {
                    k: v
                    for k, v in layout.declared.items()
                    if k not in ("carrier_statistics", "physical_statistics")
                }
        c.select_options = dict(c.select_options, endpoint_statistics="footer")
        return c

    def bind(table, source, statistics=None):
        return read_range(table, {k: v for k, v in source.items() if k != "range_statistics"}, None)

    def reject(*args, **kwargs):
        raise ValueError("Unexpected histogram access in the footer control")

    with (
        patch.object(facts, "_row_bound_evidence", from_footer),
        patch.object(facts, "_instants", lambda _: None),
        patch.object(facts.FileTable, "add_range", bind),
        patch.object(layouts, "condition", make),
        patch.object(axis_statistics, "source_range_statistics", reject),
    ):
        yield


def all_endpoints(setup, request, parts):
    # Without per-period counts every endpoint of both histories could be in
    # the same slice. The rest of the join's key bounds are held constant.
    return np.full(parts, 2.0 * sum(request[s + "_manifests"][0]["rows"] for s in ("left", "right")))


def footer_plan(catalog, doc):
    store = facts.FileStore(data_path=catalog.paths.data)
    store.documents = catalog.store.documents
    with without_histograms(catalog.paths), patch.object(join, "_piece_events", all_endpoints):
        plan = entry.plan(
            doc,
            store,
            catalog.setup,
            arm="planner",
            locations=catalog.paths,
            rules=MEASURED,
            prune=False,
            bound=False,
        )
    require(
        all(
            getattr(t, "instants", None) is None and not getattr(t, "declared", None)
            for t in store.tables.loaded.values()
        ),
        "Left-over endpoint statistics",
    )
    return plan.planner


def shape(planner, p):
    layout = p.extra.get("ownership") or planner.condition.layouts[p.layout].name
    if "join" in p.extra:
        actions = p.extra["kind"], p.extra["parts"]
    else:
        actions = getattr(p.shape, "key", p.shape)
    return layout, actions, tuple(tuple(level.names) for level in p.levels)


def fixed(pl, p, allocation, selected):
    """Apply memory admission using the original per-worker memory allocation."""
    ready = selected.delivery == "ready_union"
    stages = p.levels[: p.extra["ready"]["keep"]] if ready else p.levels
    require({n for level in stages for n in level.names} == allocation.keys(), "Different logical tasks")
    tiers = [np.array([[allocation[n] for n in stage.names]], dtype=float) for stage in stages]
    if "join" in p.extra:
        setup = pl.join_setup
        cont = selected.label.endswith("+root_continuation")
        if setup.timed and p.extra["kind"] == "range":
            estimate = join._temporal(setup, tiers, p.extra["features"], "round", continuation=cont)
            return float(estimate["peak"][0]) / 2**30, bool(estimate["headroom"][0])
        memory = p.extra["memory"]
        _, _, flags = join._legacy(
            setup, tiers, memory, [join._required(setup, x) for x in memory], continuation=cont
        )
    else:
        if "exchange" in p.extra:
            levels = [
                dict(
                    envelope=q.envelope,
                    unbounded=q.unbounded,
                    memory=c.memory,
                    required=model_enum.required_bytes(pl.ctx, c),
                )
                for c, q in zip(p.cost, p.quant, strict=True)
            ]
        else:
            levels = pl._admission_levels(p)
        m = pl.condition.model
        common = dict(
            runtime_bytes=pl.runtime_bytes,
            memory_limit_bytes=pl.memory_limit,
            floors=pl.floors,
            headroom=pl.headroom,
            coefficient=m.memory_coefficients[0],
            safety=m.memory_safety_factor,
        )
        if ready:
            _, flags = candidates.ready_admission(
                tiers, levels[: len(stages)], p.extra["ready"]["extra"], **common
            )
        else:
            _, flags = candidates.admission(tiers, levels, fused_root=m.fused_root, **common)
    return float(flags["round:required"][0]) / 2**30, bool(flags["round"][0])


def check(k, catalog, doc, ref, obs, *, selection=None):
    result, summary, allocation = selection if selection is not None else decision(catalog, doc, "L", bound=False)
    compare(summary, ref[k + "L"])
    selected = result.row
    require(configuration(result.planner, selected) == obs["config"], (k, "configuration"))
    estimate, ok = fixed(result.planner, selected.plan, allocation, selected)
    require(ok, (k, "L admission"))
    # Compare the GiB values reported by this command. Admission remains exact.
    near(estimate, round(number(obs["histogram_gib"]), 3), (k, "with histograms"), digits=3)
    control = footer_plan(catalog, doc)
    token = shape(result.planner, selected.plan)
    same = [x for x in control.plans if shape(control, x) == token]
    require(len(same) == 1, (k, "Matching fixed graph", len(same)))
    baseline, accepted = fixed(control, same[0], allocation, selected)
    near(baseline, round(number(obs["footer_gib"]), 3), (k, "without histograms"), digits=3)
    require(accepted == bool(int(obs["footer_admits_fixed"])), (k, "fixed plan"))
    require(bool(control.rows) == bool(int(obs["footer_admits_any"])), (k, "all candidates"))
    print(
        f"{k}  Estimated peak worker memory · without histograms {baseline:.3f} GiB · with histograms {estimate:.3f} GiB · "
        f"{len(control.rows)} candidates pass memory admission using only Parquet footers",
        flush=True,
    )


def run(keys=None):
    observations = unique(paper("estimates"), "case")
    require(observations.keys() == workload().keys(), "Estimate coverage")
    requested = keys or sorted(observations)
    for k, catalog, doc, ref, _ in catalogs(BASE / "catalog", requested):
        check(k, catalog, doc, ref, observations[k])
    print(f"{len(requested)} fixed memory allocations and searches using only Parquet footers verified.")


if __name__ == "__main__":
    import argparse
    from evaluation.scope import case_ids

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    run(case_ids(args.cases) if args.cases else None)
