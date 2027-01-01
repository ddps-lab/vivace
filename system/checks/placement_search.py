"""Compare the operator placement choices in the local planner.

The original join path prices one output per time slice. These two alternatives
are for planning only. Never construct a graph by substituting the default
schedule for a different winner.
"""
import inspect
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from planner_fast import join
from vivace.observation_exec import planner

SEARCH = planner._search_trees
CONTRACTS = join._contract_plans
TREES = {"direct", "time_first", "key_first", "read_time_first", "read_key_first", "read_all"}


def signature(plan):
    """One sequence of interfaces and actions per level for a uniform plan."""
    child = signature(plan.children[0]) if plan.children else None
    return repr(plan.interface), repr(plan.actions), child


def uniform(options, earliest=False):
    alternatives = []
    for group in options:
        by_path = {signature(p): p for p in group}
        if len(by_path) != len(group):
            raise ValueError("Duplicate placement in a child")
        alternatives.append(by_path)
    common = set(alternatives[0]).intersection(*(other.keys() for other in alternatives[1:]))
    for key in sorted(common, key=repr):
        yield tuple(paths[key] for paths in alternatives)


def _all_search():
    # Reuse exactly the shipped validity tests and duplicate elimination.
    # Change only retention and the composition of child representatives.
    src = inspect.getsource(SEARCH)
    start = src.index("        ps.append(plan)\n") + len("        ps.append(plan)\n")
    stop = src.index("    def retained(table):", start)
    if [s.strip().split("#")[0].strip() for s in src[start:stop].splitlines() if s.strip()] != [
        "if len(ps) > 1:", "_in_schedule_order(ps)", "del ps[0 if earliest else 1:-1]"
    ]:
        raise RuntimeError("The placement control requires the default retention rule")
    ns = dict(vars(planner), representative_children=uniform)
    exec(compile(src[:start] + "\n" + src[stop:], "<uniform placement control>", "exec"), ns)
    return ns["_search_trees"]


ALL = _all_search()


def all_single(query, spec, analysis, forest, **kwargs):
    forest = tuple(forest)
    ordinary = all(t.name in TREES or t.name.startswith("read_bundle_") for t in forest)
    find = ALL if ordinary and not query.inputs else SEARCH
    return find(query, spec, analysis, forest, **kwargs)


def alternatives(setup, original):
    """The two other suffixes of the one-group instant SUM followed by MAX.

    Keep the input tasks, join, distribution of SUM states and all resource
    policies fixed. All changes below concern the time reducers and root.
    """
    x = original.extra
    if x.get("kind") != "range" or x["parts"] == 1:
        return
    ops = setup.c.query.ops
    if (
        tuple(op.kind for op in ops) != ("aligned_join", "select", "at", "fold")
        or (ops[2].aggregate, ops[3].aggregate) != ("sum", "max")
        or ops[2].by != "all" or ops[3].by != "all"
        or setup.planner.row_bounds != "declared_v2"
        or x["roles"] != ["producer", "key", "time", "root"]
    ):
        raise ValueError("Unsupported post-join placement family")
    events = join._piece_events(setup, x["request"], x["parts"])
    contributors = x["right"].count
    incoming = events + 2 * contributors
    # The unmodified model charges for receiving the states and sending one row.
    estimated_in = x["work"][2]["rows"] - 1
    if not np.array_equal(incoming, x["features"][2]["rows"]) or np.min(estimated_in) < 1:
        raise ValueError("Unexpected time-reducer quantities")
    scalar = x["widths"]["scalar"]
    state = join._state_payload(setup)
    for suffix in ("history", "partial"):
        finishes_sum = suffix == "partial"
        width = state if finishes_sum else 3 * scalar  # two timestamps and the SUM
        clean_width = state if finishes_sum else scalar
        # One initial interval, or two boundary events for the merged state.
        sent = events + (2 if finishes_sum else 1)
        received = float(sent.sum())
        built = received if finishes_sum else 1.0
        estimate = np.minimum(estimated_in, sent)

        # Keep the default memory estimate for the initial tier enumeration.
        guard = np.full(x["parts"], float(x["shape"].state.sum()) + 2 * contributors)
        total = float(guard.sum())
        coarse_build = total if finishes_sum else 1.0
        coarse_state = guard * x["widths"]["state"]
        reducer_memory = join._memory(
            setup, dict(merge=guard, timeline_cleanup=guard, encode=guard),
            dict(merge=coarse_state, timeline_cleanup=coarse_state, encode=guard * width),
        )
        root_memory = join._memory(
            setup, dict(merge=total, timeline_cleanup=coarse_build, encode=1.0),
            dict(merge=total * width, timeline_cleanup=coarse_build * clean_width, encode=scalar),
        )
        # Histogram-based memory check. Charge the same temporal workspace
        # for the reducer. A root that finishes SUM also needs this workspace.
        reducer = dict(
            kind="time", rows=incoming, payload=2 * incoming * state + sent * width,
            workspace=join._workspace(setup, 0.0, incoming, incoming, sent),
        )
        root = dict(
            kind="time" if finishes_sum else "other",
            rows=np.array([received if finishes_sum else 0.0]),
            payload=np.array([received * width + built * clean_width + scalar]),
            workspace=np.array([join._workspace(setup, 0.0, received, built, 1.0)]),
        )
        work = [
            dict(x["work"][2], rows=estimated_in + estimate),
            dict(x["work"][3], rows=np.array([float(estimate.sum()) + 1.0])),
        ]
        changed = dict(
            x, placement=suffix,
            memory=[*x["memory"][:2], reducer_memory, np.array([root_memory])],
            features=[*x["features"][:2], reducer, root],
            work=[*x["work"][:2], *work],
            population=[*x["population"][:2], *(dict(rows=w["rows"]) for w in work)],
        )
        yield replace(original, variants=None, extra=changed)


def all_joins(setup, pick):
    # Called in both the complete census and the production latency-bound
    # search. Verify the shape family independently in placement_audit.py.
    if not setup.timed:
        return CONTRACTS(setup, pick)
    extra = []

    def include(plan):
        # The original input-fit check alone decides which finer splits exist.
        extra.extend(alternatives(setup, plan))
        pick(plan)

    CONTRACTS(setup, include)
    setup.planner.census["extra_placements"] += len(extra)
    for plan in extra:
        pick(plan)


def _template(pl, plan):
    if "placement" in plan.extra:
        raise RuntimeError("A control-only placement would require a different execution graph")
    return ORIGINAL_TEMPLATE(pl, plan)


ORIGINAL_TEMPLATE = join.engine_template


@contextmanager
def placements(expanded, *, is_join):
    """Install the control in one single-threaded offline planning call."""
    if not expanded:
        yield
    elif is_join:
        with patch.object(join, "_contract_plans", all_joins), patch.object(join, "engine_template", _template):
            yield
    else:
        with patch.object(planner, "_search_trees", all_single):
            yield
