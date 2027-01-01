"""Completed gate witnesses published to a later plan as side inputs.

A period existence gate followed by an operator that merges its identities
(for example an aggregate grouped by another field) cannot defer: the gate's
decision needs the whole period and contribution scope, which on time tiles
only the root owns, and the merging operator would lose the identities the
decision filters. A separate plan over the same snapshot completes the
decision first. It is an ordinary query (the gate's prefix, its witness
predicate, one existence fold by the gate identity), so it uses every rule
the planner has, including side inputs of its own. Membership in the
completed set is row-local, so the gated plan applies it where rows are read
(WITNESS) and forms the continuation's states below the merging operator.

The side input is the side plan's final message. Its header names the
witness query, the snapshot, the coverage and the interface it completed; a
consumer recomputes these from its own query and layout before using the set.
"""

from dataclasses import replace
from functools import lru_cache
import json

from .algebra import Op, Query, NotAdmitted


def witness_query(query, at):
    """Identities with a witness row for the gate at `at`, over its full scope."""
    gate = query.ops[at]
    if gate.kind != "gate" or gate.by == "all":
        raise NotAdmitted("SIDE_INPUT", "Only an identity gate publishes a witness set")
    return Query(
        query.ops[:at]
        + (
            Op("select", expression=gate.expression),
            Op("fold", "count_all", gate.by, domain="observed"),
        ),
        input_types=query.input_types,
        inputs=query.inputs,
    )


def witness_positions(plan):
    positions = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        positions.update(a.at for a in node.actions if a.rule == "WITNESS")
        stack.extend(node.children)
    return sorted(positions)


def can_slice_witness(query, layout, at):
    """Raw identity stays in its certified immutable-field owner shard.

    The witness is keyed by the row identity, which need not be the hashed
    field (orders use custkey). Preserve owner cells through the side plan;
    hashing the witness identity would assert a different ownership law.
    """
    return (layout.co_partition is not None and len(layout.keys) > 1
            and query.ops[at].kind == 'gate' and query.ops[at].by == 'key'
            and all(op.kind in ('map', 'select', 'extend', 'project') for op in query.ops[:at]))


def is_witness_union(compilation, plan):
    """Complete, disjoint key-owned witness results, one per hash shard."""
    from .terminal_delivery import eligible
    from .planner import missing_axes
    query, layout = compilation.query, compilation.layout
    return (layout.co_partition is not None and bool(query.ops)
            and query.ops[-1] == Op('fold', 'count_all', 'key', domain='observed')
            and all(op.kind in ('map', 'select', 'extend', 'project') for op in query.ops[:-1])
            and eligible(query, layout, plan)
            and plan.cells == layout.universe
            and len(plan.children) == len(layout.keys)
            and all(len({k for k, _ in c.cells}) == 1 and not missing_axes(c.cells, {'T'}, layout)
                    for c in plan.children))


@lru_cache(maxsize=64)
def side_plan(query, layout, at, observer_mode, read_bundle_sizes=(), tree_name='direct'):
    """The compilation and default plan of the witness query of gate `at`."""
    from .planner import compile_query, preferred_plan

    side = compile_query(witness_query(query, at), layout, observer_mode=observer_mode,
                         read_bundle_sizes=read_bundle_sizes)
    if can_slice_witness(query, layout, at):
        partitioned = [p for p in side.plans if is_witness_union(side, p)]
        if partitioned:
            return side, preferred_plan(partitioned)
    direct = [p for p in side.plans if p.node == tree_name] or side.plans
    return side, preferred_plan(direct)


def side_plans(compilation, plan):
    """The plan that completes each witness set `plan` consumes and the
    compilation does not already carry."""
    return {
        at: side_plan(compilation.query, compilation.layout, at, compilation.analysis.observer_mode,
                      compilation.read_bundle_sizes,
                      plan.node if plan.node.startswith('read_bundle_') else 'direct')
        for at in witness_positions(plan)
        if at not in compilation.witness_sets
    }


def round_plans(compilation, plan, scope=""):
    """(scope, compilation, plan, side roots) for each dependent witness round.

    Side roots name the scoped root task whose final message a gate reads.
    This graph traversal is shared by costing and execution adapters.
    """
    sides = side_plans(compilation, plan)
    yield scope, compilation, plan, {
        str(at): f"{scope}witness{at}/{side_plan.node}" for at, (_, side_plan) in sides.items()
    }
    for at, (side, side_plan) in sides.items():
        yield from round_plans(side, side_plan, f"{scope}witness{at}/")


def witness_set(records, by):
    return frozenset(r.data[by] for r in records)


def with_witnesses(compilation, sets):
    return replace(compilation, witness_sets={**compilation.witness_sets, **sets})


def complete_witnesses(compilation, plan, run):
    """Run each missing side plan with `run(at, side_compilation, side_plan)
    -> records` and return the compilation carrying the completed sets."""
    sets = {
        at: witness_set(run(at, side, witness_plan), compilation.query.ops[at].by)
        for at, (side, witness_plan) in side_plans(compilation, plan).items()
    }
    return with_witnesses(compilation, sets) if sets else compilation


def _validate_side(compilation, at, identifier, snapshot, cells, interface, *, expected_cells=None):
    from .kernels import query_id
    from .planner import Interface, missing_axes

    if expected_cells is not None and (
        not can_slice_witness(compilation.query, compilation.layout, at)
        or not expected_cells or not expected_cells <= compilation.layout.universe
        or missing_axes(expected_cells, {'T'}, compilation.layout)
    ):
        raise NotAdmitted('SIDE_INPUT', 'A witness slice needs a complete co-partitioned key scope')

    side = witness_query(compilation.query, at)
    if (
        identifier != query_id(side)
        or snapshot != compilation.layout.snapshot
        or cells != (compilation.layout.universe if expected_cells is None else expected_cells)
        or interface != Interface(len(side.ops))
    ):
        raise NotAdmitted(
            "SIDE_INPUT", "Witness message differs from this gate, snapshot or coverage"
        )

def read_side_message(compilation, at, message):
    """The witness set in a side plan's complete output over this snapshot."""
    _validate_side(compilation, at, message.query_id, message.snapshot, message.cells, message.interface)
    return witness_set(message.records, compilation.query.ops[at].by)


def read_side_table(compilation, at, table, header, *, expected_cells=None):
    """Validate the same final-message boundary and read only its identities.

    The published wire format remains the exact Parquet result of the side
    plan. Consumers need no per-row Record or Fraction for its unused value.
    The returned frozenset is also accepted by the general exact executor.
    """
    from .codec import decode_records
    from .serde import decode

    _validate_side(compilation, at, header['query_id'], header['snapshot'],
                   decode(header['cells']), decode(header['interface']), expected_cells=expected_cells)
    description = header['records']
    if not description['rows']:
        return frozenset()
    by = compilation.query.ops[at].by
    field = description['fields'][by]
    if field['kind'] == 'literal':
        return frozenset({field['value']})
    if field['kind'] == 'string':
        return frozenset(table[field['column']])
    if field['kind'] == 'json_struct':
        return frozenset(table[field['column']].struct.json_encode())
    return witness_set(decode_records(table, description), by)


def read_side_reference(compilation, at, reference, store, cells):
    """Read just the complete witness fragments intersecting this node's K scope."""
    from .serde import decode, encode
    from .planner import Compilation
    before = store.metrics()
    partitioned, fragments = False, 1
    header = store.read_header(reference) if can_slice_witness(compilation.query, compilation.layout, at) else None
    if header is not None and header.get('encoding') == 'ready_union':
        expected = witness_query(compilation.query, at)
        _validate_side(compilation, at, header['query_id'], header['snapshot'],
                       decode(header['cells']), decode(header['interface']))
        if header.get('query') != encode(expected) or header.get('layout') != encode(compilation.layout):
            raise NotAdmitted('SIDE_INPUT', 'Witness union differs from its query or hash contract')
        node = decode(header['node'])
        side = Compilation(expected, compilation.layout, [], [], compilation.analysis)
        if (not is_witness_union(side, node) or len(header['fragments']) != len(node.children)
                or header['owner'] != node.node or not cells <= compilation.layout.universe
                or len({(r['key'], r['sha256']) for r in header['fragments']}) != len(node.children)):
            raise NotAdmitted('SIDE_INPUT', 'Witness fragments do not prove complete shard ownership')
        # Check the declared cover before selecting payloads. write_union also
        # validates every committed child header at publication time.
        seen = set()
        for child in node.children:
            if seen & child.cells:
                raise NotAdmitted('SIDE_INPUT', 'Witness shard coverage overlaps')
            seen.update(child.cells)
        if seen != compilation.layout.universe:
            raise NotAdmitted('SIDE_INPUT', 'Witness shards do not cover the history')
        units = {k for k, _ in cells}
        values, fragments = set(), 0
        for child, ref in zip(node.children, header['fragments']):
            if not units & {k for k, _ in child.cells}:
                continue
            table, child_header = store.read_table(ref)
            if child_header['owner'] != child.node:
                raise NotAdmitted('SIDE_INPUT', 'Witness fragment owner differs from its manifest')
            values.update(read_side_table(compilation, at, table, child_header, expected_cells=child.cells))
            fragments += 1
        values, partitioned = frozenset(values), True
        global_keys = header['records']['rows']
    else:
        table, header = store.read_table(reference)
        values = read_side_table(compilation, at, table, header)
        global_keys = len(values)
    after = store.metrics()
    return values, {'side_input_keys': len(values), 'side_input_global_keys': global_keys,
        'side_input_fragments': fragments, 'side_input_partitioned': partitioned,
        'side_input_read_bytes': after['object_bytes_read'] - before['object_bytes_read'],
        'side_input_gets': after['get_requests'] - before['get_requests']}


def published(compilation, at):
    try:
        return compilation.witness_sets[at]
    except KeyError:
        raise NotAdmitted(
            "SIDE_INPUT", f"The completed witness set of gate {at} is not supplied"
        ) from None
