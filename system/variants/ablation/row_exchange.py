"""Offline Vivace ablation: time routing of ready interval rows.

Use time_exchange.rows_variant and its overlap rule.
The shipping planner and worker files are never modified.
"""

from dataclasses import replace
import numpy as np
from planner_fast import exchange as ex, model_enum as me, model_struct as ms
from vivace.observation_exec import time_exchange as tx


def clipped_shape(sh):
    """Move only the first LIFT. Preserve pointwise predicates and the suffix."""
    root = tx.rows_variant(sh.root)
    if root is None:
        # A merge that only forwards an unfinalized state cannot consume raw rows.
        assert not any(a.rule == "FINALIZE" for a in sh.reducer.actions)
        return None
    reducer = root.children[0]
    alias = reducer.children[0]
    assert alias.interface.summary is None and sh.producer.actions[-1].rule == "LIFT"
    assert alias.actions == sh.producer.actions[:-1]
    producer = replace(sh.producer, interface=alias.interface, actions=alias.actions)
    assert reducer.actions[1] == sh.producer.actions[-1]
    assert reducer.actions[2:] == sh.reducer.actions[1:] and root.actions == sh.root.actions
    return replace(sh, producer=producer, alias=alias, reducer=reducer, root=root)


def _reader(p, plan):
    """Price a producer using the projected columns of the ready prefix."""
    ev = p.evals[plan.layout]
    ctx = ev.ctx
    sh = plan.shape
    assert not ev.legacy and ctx.carrier_metadata
    rule = ex._rules(p, plan.family, ev, sh, "producer")[0]
    positions = np.arange(ev.grid.n, dtype=np.int64)
    groups = ev.groups(positions, positions)
    shape = replace(
        ev.shape,
        keys=np.minimum(ev.shape.keys, ctx.profile["keys"]),
        groups=ev.shape.groups if groups is None else groups,
    )
    assert rule.bound_ranges and rule.summary is None
    src = ev.source
    g = ev.request_profiles(
        rule.columns,
        workers=src.get("prefetch_workers"),
        tail_bytes=src.get("footer_tail_bytes"),
        partial_accumulation=rule.selected,
    )
    span = (*g[:4], ev.grid_input.objects.astype(np.float64))
    price = me.leaf_stage(ctx, rule, ev.facts, ev.profile, shape, span, fractions=None, outgoing=True)
    return price, rule, groups


def _split(p, plan):
    """Match observation_exec.time_exchange._rows_candidate, including re-encoding at each crossed cut."""
    ev = p.evals[plan.layout]
    ref = plan.extra["exchange"]
    price, rule, groups = _reader(p, plan)
    model = ev.ctx.model
    # _rows_candidate caps each ready-row slice by its own immutable overlap.
    # The inherited row-local select can only remove intervals.
    alias = ex._alias_facts(p, ev, ref)
    piece = np.minimum(price.rows[ref.parent], alias["shape"].rows)
    sent = np.bincount(ref.parent, weights=piece, minlength=ev.grid.n)
    row_bytes = rule.width + (16 if rule.temporal else 8)
    assert rule.temporal
    extra_rows = np.maximum(0.0, sent - price.rows)
    overhead = np.maximum(0.0, ref.counts - 1)
    extra_bytes = 512 * overhead + extra_rows * row_bytes
    extra_requests = 2 * overhead + 1
    cpu = price.cpu + price.rows * model.kernel_seconds[0] + sent * model.exchange_coefficients[1]
    io = (
        price.io
        + extra_bytes * model.exchange_coefficients[0]
        + extra_requests * model.object_request_seconds
    )
    memory = price.memory + price.bytes + sent * row_bytes
    produce = replace(
        price,
        cpu=cpu,
        io=io,
        memory=memory,
        resident=memory,
        kernel=(price.kernel[0] + sent, *price.kernel[1:]),
        serialized=price.serialized + extra_rows,
        extra=dict(price.extra, repriced=True),
    )
    # _costs uses 2*groups for the two boundary state rows. Raw intervals need none.
    plan.extra["producers"] = dict(
        cost=produce,
        rule=rule,
        price=price,
        groups=np.zeros_like(sent),
        carrier=row_bytes,
        declared=True,
        tile_groups=groups,
    )
    ex._costs(p, plan)
    assert np.array_equal(plan.extra["alias_cost"].rows, piece)
    assert np.array_equal(plan.cost[1].decoded, np.add.reduceat(piece[ref.order], ref.starts))
    return piece


def _memory(p, plan, piece):
    """Re-evaluate the physical reader, ready slices, reducers and root with the stock memory coefficients."""
    ev = p.evals[plan.layout]
    lg = ev.grid_input
    sh = plan.shape
    ref = plan.extra["exchange"]
    base = dict(
        time_scale=ev.time_scale,
        runtime_bytes=p.runtime_bytes,
        kernel_bytes=p.kernel_bytes,
    )
    q = p.condition.query
    idx = np.arange(ev.grid.n, dtype=np.int64)
    ix = np.arange(ref.count, dtype=np.int64)

    def contract(role):
        rule = ex._rules(p, plan.family, ev, sh, role)[1]
        return rule, p.rule_contracts(rule, ev, plan.family)

    def leaf(role, facts, shape, bits, source_indices, offsets, override=None):
        rule, entry = contract(role)
        inp = (
            facts["kept"]
            if rule.time_pruning
            else ev.facts.get("decoded_footer", ev.facts["decoded"])[source_indices]
        )
        args = dict(
            input_rows=inp,
            batch_rows=lg.batch_rows[source_indices],
            starts=offsets,
            row_width=None if entry["row_width"] is None else entry["row_width"][source_indices],
            rounding=entry["rounding"][source_indices],
            input_reasons=entry["input_reasons"],
        )
        widths = ms.WidthRule.union(entry["widths"], source_indices, offsets)
        return rule, ms.node_quantities(
            rule,
            q,
            shape,
            time_bits=bits,
            is_root=False,
            leaf=args,
            width=widths,
            override=override,
            **base,
        )

    alias = ex._alias_facts(p, ev, ref)
    shape = replace(ev.shape, temporal=True)
    _, whole = leaf("producer", ev.facts, shape, lg.time_bits.astype(np.float64), idx, idx)
    _, virtual = leaf("alias", alias["facts"], alias["shape"], ref.time_bits, ref.parent, ix)
    # Memory and transport have the same unit here, one interval row for each nonempty overlap.
    sent = np.minimum(virtual.sent, whole.sent[ref.parent])
    assert np.array_equal(sent, piece)
    total = np.bincount(ref.parent, weights=sent, minlength=ev.grid.n)
    # Both the unsliced ready batch and every clipped batch may coexist until publication.
    prod_rule, producers = leaf(
        "producer",
        ev.facts,
        shape,
        lg.time_bits.astype(np.float64),
        idx,
        idx,
        override=dict(sent=whole.sent + total, no_completion=True),
    )
    assert np.array_equal(producers.sent, whole.sent + total)
    # Ready rows do not use delta-map or distinct-endpoint bounds for the receive buffers.
    order, starts = ref.order, ref.starts
    red_rule, entry = contract("reducer")
    a = alias["shape"]
    ordered = ex.ShapeArr(
        a.rows[order],
        a.endpoints[order],
        a.keys[order],
        a.groups[order],
        a.group_endpoints[order],
        True,
        a.starts[order],
    )
    red_shape = ms.capped_union(ordered, starts, None, None)
    bits = np.maximum.reduceat(ref.time_bits[order], starts)
    rwidth = ms.WidthRule.union(entry["widths"], ref.parent[order], starts)
    children = ex._reorder(replace(virtual, sent=sent), order)
    red = ms.node_quantities(
        red_rule,
        q,
        red_shape,
        time_bits=bits,
        is_root=False,
        children=children,
        starts=starts,
        width=rwidth,
        **base,
    )
    assert np.array_equal(red.received, plan.cost[1].decoded)
    root_rule, entry = contract("root")
    zero = np.zeros(1, dtype=np.int64)
    rootshape = ms.capped_union(red_shape, zero, None, None)
    root = ms.node_quantities(
        root_rule,
        q,
        rootshape,
        time_bits=np.array([bits.max()]),
        is_root=True,
        children=red,
        starts=zero,
        width=ms.WidthRule.union(entry["widths"], idx, zero),
        **base,
    )
    plan.quant = [producers, red, root]
    plan.extra.update(
        alias_quant=virtual,
        struct_rules=(prod_rule, red_rule, root_rule),
        clipped=piece,
        unsplit=whole.sent,
        delivered=total,
        initial_aggregation=sh.alias.interface.prefix,
    )
    assert total.sum() == red.received.sum()


def stripped(p, source):
    new = clipped_shape(source.shape)
    if new is None:
        return None
    ref = source.extra["exchange"]
    x = ex._plan(p, source.family, source.layout, ref, new)
    x.extra.update(transport="clipped", parent=source)
    piece = _split(p, x)
    _memory(p, x, piece)
    admitted = ex._admit(p, x)
    if admitted is not None and len(admitted):
        work = ex._work(p, x)
        # There are no step-state endpoints on the wire. Use the actual overlap upper bound.
        assert np.all(work[1]["rows"] >= x.quant[1].received)
        work[0]["narrowed"] = (x.cost[0].kernel_input_rows, x.cost[0].serialized)
        work[1]["narrowed"] = (x.cost[1].decoded, x.cost[1].rows)
        work[2]["narrowed"] = (x.cost[2].decoded, x.cost[2].rows)
        ex._request(p, x, work, x.cost[2].rows, admitted)
    return x
