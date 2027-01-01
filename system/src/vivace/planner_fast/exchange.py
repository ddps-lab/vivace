"""Time exchange plans (`observation_exec.time_exchange`) on stage arrays.

A time exchange reads every source tile once (one producer task per tile), sends the
at-state of each time slice to one reducer per slice and merges the reducers in a
root.  The plan shape (producer prefix, slice state, reducer and root actions) is
derived once per layout family with the engine's own derivation on the family's
smallest layout and smallest slice count; every layout and slice count of the family
is then three stage arrays: producers, reducers, root.

The slices of a producer ("aliases") are not tasks.  They carry the row bounds of the
restricted states between the producer and its reducers, as in the engine:
`time_exchange.candidates` for the enumeration estimate,
`axis_memory.derive_exchange_quantities` for the structural quantities and
`planner_v5.row_bounds.routed_reducer_upper` for the declared row bounds.

Two kinds of layout are covered.  Over objects without a storage descriptor the
enumeration estimate has no carrier statistics: a slice gets its producer's rows by the
slice's share of the time atom.  Over descriptor-bound objects with declared range
statistics (`model.carrier_bounds == 'metadata'`) the estimate takes the group count of
the at-state and the row bound of every slice from the declared statistics inside the
slice's window, and the producers read by their footer ranges.

The slice counts of a layout are its `exchange_time_parts` option; every listed count is
priced.  By rule (`layouts.Rules.exchange_time_parts`) they are the powers of two 2..64 for
every kind of object.  The engine's own pools price 4 and 16 over objects without a
descriptor and, over descriptor-bound objects, search 2, 4, ..., 64 up to the first count
whose reducers fit a tier (`axis_planning.exchange_candidates`); that search is not followed:
a count whose reducers fit no tier drops out at memory admission.
"""
from dataclasses import dataclass, replace
from datetime import timedelta
from math import lcm

import numpy as np

from .engine import engine
from .record_text import Texts
from . import candidates as cd
from . import exchange_graph
from . import model_enum as me
from . import reader_memory
from . import model_struct as ms
from . import row_bounds as rb
from . import terms
from .shape_arrays import ShapeArr
from .stages import Level

MIB = 1024**2


@dataclass
class ExchangeShape:
    """One exchange plan shape: representative nodes of the producer, a slice, a reducer and the root."""
    producer: object
    alias: object
    reducer: object
    root: object
    index: int

    @property
    def key(self):
        return (repr(self.alias.interface), repr(self.reducer.actions), repr(self.root.actions),
                repr(self.producer.actions))


@dataclass
class Refined:
    """The time refinement of one layout for one slice count (time_tiling.refine_native_time as arrays)."""
    parts: int
    cuts: tuple
    parent: np.ndarray        # alias -> original tile
    slice: np.ndarray         # alias -> refined time index
    start: np.ndarray         # alias window in microseconds
    end: np.ndarray
    fraction: np.ndarray      # share of the parent's time atom
    time_bits: np.ndarray
    group: np.ndarray         # alias -> reducer
    order: np.ndarray         # aliases sorted by reducer
    starts: np.ndarray        # first alias (in `order`) of each reducer
    counts: np.ndarray        # aliases per producer
    count: int                # number of aliases (slices of all producers)
    reducers: int
    safe_scale: bool


def shapes(planner, family):
    """Exchange shapes of a layout family (one engine derivation on its representative), or []."""
    if hasattr(family, 'exchange'):
        return family.exchange
    e = engine()
    c = planner.condition
    tx = __import__('vivace.observation_exec.time_exchange', fromlist=['derive'])
    candidates = [c.layouts[i] for i in family.members if eligible(planner, c.layouts[i])]
    family.exchange = []
    if candidates:
        rep = min(candidates, key=lambda l: len(l.spec.tiles))
        if rep.origin is not None:
            # a generated layout has no snapshot digest yet; the engine's derivation checks it
            from . import layouts as layout_module
            rep = layout_module.seal(rep)
            comp = None
        else:
            comp = family.compilation if rep is c.layouts[family.rep] and family.compilation.layout == rep.spec else None
        if comp is None:
            comp = e.planner.Compilation(c.query, rep.spec, [], [], family.compilation.analysis, witness_rounds=True,
                                         read_bundle_sizes=tuple(family.compilation.read_bundle_sizes))
        for parts in sorted(set(p for l in candidates for p in parts_of(l))):
            found = tx.derive(comp, rep.sources, parts)
            if found:
                leaf_nodes = __import__('vivace.observation_exec.runtime_common', fromlist=['leaf_nodes']).leaf_nodes
                for _, root, _, producers, routes, _ in found:
                    alias = next(iter(leaf_nodes(root)))
                    family.exchange.append(ExchangeShape(producers[routes[alias.node]], alias, root.children[0], root,
                                                         len(family.exchange)))
                break
    return family.exchange


def parts_of(layout):
    return tuple(layout.options.get('exchange_time_parts', (4, 16)) or ())


def eligible(planner, layout):
    """time_exchange.derive's layout conditions."""
    c = planner.condition
    spec = layout.spec
    # the slice state of an exchange is the partial of an `at` operator after a row-local prefix: a query
    # without one has no exchange plan (terms.time_exchange_position)
    return bool(parts_of(layout) and not spec.contribution_partition and len(spec.keys) >= 2 and not c.query.inputs
                and terms.time_exchange_position(c.query.ops) is not None
                and c.model.exchange_coefficients is not None and c.model.memory_tiers_mb)


def refine(planner, ev, layout, parts):
    """The refined slices of a layout, or None when the grid adds no cut."""
    key = ('refined', parts)
    if key in ev.cache:
        return ev.cache[key]
    e = engine()
    tt = __import__('vivace.observation_exec.time_tiling', fromlist=['window_cuts'])
    to_utc = __import__('vivace.observation_exec.native', fromlist=['to_utc']).to_utc
    spec = layout.spec
    cuts = tt.window_cuts(spec, parts, microseconds=True)
    result = None
    if cuts != spec.cuts:
        if 'tile_atoms' not in ev.cache:
            epochs = {to_utc(s['epoch']) for s in layout.sources.values()}
            if len(epochs) != 1:
                raise me.Unsupported('sources of one layout with different epochs')
            atoms = []
            for tile in spec.tiles:
                times = {t for _, t in tile.cells}
                if len(times) != 1:
                    raise me.Unsupported('a time exchange over tiles of several time atoms')
                atoms.append(times.pop())
            scales = [1 if s.get('time_unit') == 'microseconds' else 1_000_000 for s in layout.sources.values()]
            ev.cache['tile_atoms'] = (e.metadata_bounds.epoch_us(epochs.pop().isoformat()),
                                      np.array(atoms, dtype=np.int64), lcm(*scales))
        epoch_us, atoms, source_scale = ev.cache['tile_atoms']
        # the slices inside each time atom of the layout (the same for every tile of that atom)
        inside = {}
        for old in np.unique(atoms).tolist():
            low, high = spec.cuts[old], spec.cuts[old + 1]
            rows = []
            for t, (a, b) in enumerate(zip(cuts, cuts[1:])):
                if not low <= a < b <= high:
                    continue
                s, f = epoch_us + int(a * 1_000_000), epoch_us + int(b * 1_000_000)
                rows.append((t, s, f, float((b - a) / (high - low)),
                             max(1, max(abs(s - epoch_us), abs(f - epoch_us), abs(f - s)).bit_length())))
            inside[old] = tuple(np.array(column, dtype=kind) for column, kind in
                                zip(zip(*rows), (np.int64, np.int64, np.int64, np.float64, np.float64)))
        sizes = np.array([len(inside[old][0]) for old in atoms.tolist()], dtype=np.int64)
        column = lambda i: np.concatenate([inside[old][i] for old in atoms.tolist()])
        index = column(0)
        parent = np.repeat(np.arange(len(atoms), dtype=np.int64), sizes)
        _, first = np.unique(index, return_index=True)
        seen = {int(t): position for position, t in enumerate(index[np.sort(first)].tolist())}
        group = np.array([seen[t] for t in index.tolist()], dtype=np.int64)
        order = np.argsort(group, kind='stable')
        members = np.bincount(group, minlength=len(seen))
        scale = lcm(source_scale, *(t.denominator for t in cuts))
        result = Refined(parts=parts, cuts=cuts, parent=parent, slice=index, start=column(1), end=column(2),
                         fraction=column(3), time_bits=column(4), group=group, order=order,
                         starts=np.concatenate(([0], np.cumsum(members)[:-1])).astype(np.int64),
                         counts=sizes.astype(np.float64), count=len(index), reducers=len(seen),
                         safe_scale=all(abs(t * scale) < 2**63 for t in cuts))
    ev.cache[key] = result
    return result


def _alias_facts(planner, ev, refined):
    """Structural tile facts of the slices (declared statistics inside each slice window)."""
    key = ('alias_facts', refined.parts)
    if key not in ev.cache:
        lg = ev.grid_input
        windows = {}
        index = np.array([windows.setdefault((int(s), int(f)), len(windows))
                          for s, f in zip(refined.start, refined.end)], dtype=np.int64)
        ws = np.array([w[0] for w in windows], dtype=np.int64)
        we = np.array([w[1] for w in windows], dtype=np.int64)
        files, ranges = lg.file[refined.parent], lg.range[refined.parent]
        names = ('overlap', 'ep', 'gep', 'inside', 'kept')
        facts = {k: np.empty(len(index), dtype=np.float64) for k in names}
        occurrences = np.empty(len(index), dtype=np.float64)
        instants = np.empty(len(index), dtype=np.float64)
        declared = np.zeros(len(index), dtype=bool)
        for f, table in ev.tables.items():
            mask = files == f
            tables = table.window_tables(ws, we)
            for k in names:
                facts[k][mask] = tables[k][ranges[mask], index[mask]]
            found = table.tile_instants(ws, we)
            if found is not None:
                occurrences[mask], instants[mask] = found[0][index[mask]], found[1][index[mask]]
                declared[mask] = True
        facts.update(stat_keys=ev.facts['stat_keys'][refined.parent], stat_groups=ev.facts['stat_groups'][refined.parent])
        received = None
        if declared.all():
            # every object of the layout has a registered endpoint-instant document: a slice holds no more endpoints
            # than the instants (grouped: the endpoint occurrences) declared in the bins that meet it.  The footer
            # statistics of an object bound by a descriptor give every slice the rows of its whole key range.
            facts['ep'] = np.minimum(facts['ep'], instants)
            facts['gep'] = np.minimum(facts['gep'], occurrences)
            # per slice window and sender count: the rows the senders of a slice hold together (facts.received_instants)
            from .facts import received_instants

            def received(first, last, senders):
                total = np.zeros(len(first), dtype=np.float64)
                for table in ev.tables.values():
                    total += received_instants(table.instants, first, last, senders)
                return total
        ev.cache[key] = dict(facts=facts, shape=me.tile_shape(facts), occurrences=occurrences, instants=instants,
                             declared=declared, window=index, received=received)
    return ev.cache[key]


class _Nodes:
    """A pseudo-shape for stage rules that are not levels of an ownership tree."""

    def __init__(self, xshape):
        self.nodes = dict(producer=xshape.producer, alias=xshape.alias, reducer=xshape.reducer, root=xshape.root)


def _rules(planner, family, ev, xshape, role):
    """(enumeration rule, structural rule) of one exchange stage on one layout."""
    node = getattr(xshape, role)
    c = planner.condition
    key = ('exchange', id(family), repr(node.interface), repr(node.actions), role, ev.token(),
           ev.source.get('local_path'), id(ev.source.get('schema_width_bytes')))
    if key not in planner.rules:
        reader = not node.children
        cost_rule = me.StageRule(ev.ctx, family.compilation, node, ev.source if reader else None,
                                 reader=planner.reader)
        derivation = planner.layout_derivation(ev, family)
        struct_rule = ms.StructRule(ev.ctx, derivation, cost_rule, node, ev.source if reader else None, c.query,
                                    planner.probe_cache, per_tile=True, reader=planner.reader)
        planner.rules[key] = (cost_rule, struct_rule)
    return planner.rules[key]


def _plan(planner, family, index, refined, xshape):
    """PlanArrays-like record of one exchange plan: three levels of tasks."""
    from .pipeline import PlanArrays
    ev = planner.evals[index]
    grid = ev.grid
    one = np.ones(1, dtype=np.int64)
    producers = Level('leaf', ['exchange/' + name for name in grid.names], parent=None, cells=grid.cells,
                      key_cells=grid.key_cells, time_cells=grid.time_cells,
                      tiles=np.arange(grid.n, dtype=np.int64), starts=np.arange(grid.n, dtype=np.int64))
    count = refined.reducers
    reducers = Level('reducer', [f'time_first/{i}' for i in range(count)], parent=np.zeros(count, dtype=np.int64),
                     cells=np.bincount(refined.group, minlength=count), key_cells=np.full(count, grid.key_units),
                     time_cells=np.ones(count, dtype=np.int64))
    root = Level('root', ['time_first'], parent=None, cells=one * refined.count, key_cells=one * grid.key_units,
                 time_cells=one * count, child_starts=np.zeros(1, dtype=np.int64))
    plan = PlanArrays(index, xshape, family, [producers, reducers, root])
    layout = planner.condition.layouts[index]
    plan.extra.update(exchange=refined, ownership=f'{layout.name}/exchange_time/{refined.parts}')
    return plan


def _producers(planner, plan):
    """The producers of a time exchange with their split work (the first stage of `_costs`).

    Returns what the stages above read as well: the producers' estimate before the split work, the groups of the
    at-state, the carrier width and the declared shapes.
    """
    ev = planner.evals[plan.layout]
    family, xshape, refined = plan.family, plan.shape, plan.extra['exchange']
    ctx, model = ev.ctx, ev.ctx.model
    grid = ev.grid
    prod_rule = _rules(planner, family, ev, xshape, 'producer')[0]
    key = ('exchange_producer', xshape.key[0], xshape.key[3])
    declared = not ev.legacy
    every = np.arange(grid.n, dtype=np.int64)
    if declared:
        # carrier_bounds.Bounds over the producers: the declared shape of every tile
        tile_groups = ev.groups(every, every)
        shape0 = ShapeArr(ev.shape.rows, ev.shape.endpoints, np.minimum(ev.shape.keys, ctx.profile['keys']),
                          ev.shape.groups if tile_groups is None else tile_groups, ev.shape.group_endpoints, True,
                          ev.shape.starts)
    if key not in ev.cache:
        if declared:
            span = None
            if prod_rule.bound_ranges:
                source = ev.source
                g = ev.request_profiles(prod_rule.columns, workers=source.get('prefetch_workers'),
                                        tail_bytes=source.get('footer_tail_bytes'),
                                        partial_accumulation=prod_rule.selected)
                span = (g[0], g[1], g[2], g[3], ev.grid_input.objects.astype(np.float64))
            ev.cache[key] = me.leaf_stage(ctx, prod_rule, ev.facts, ev.profile, shape0, span, fractions=None,
                                          outgoing=True)
        else:
            facts = dict(ev.facts, row_width=planner.row_width(family, ev, xshape.producer))
            if ev.sums is not None:
                facts['decoded_objects'] = ev.sums['decoded']       # every object of a tile (model_enum.leaf_stage)
            fractions = (grid.key_cells / grid.key_units, grid.time_cells / grid.time_atoms)
            ev.cache[key] = me.leaf_stage(ctx, prod_rule, facts, ev.profile, None, None, fractions=fractions,
                                          outgoing=True)
    price = ev.cache[key]
    n = refined.counts
    groups = ctx.profile['groups']
    if declared:
        # the groups of the at-state from the declared shape before the `at` operator
        at = xshape.producer.interface.summary.at
        before = me.prefix_shapes(shape0, ctx.query)[at]
        groups = (np.maximum(1., groups) if before is None else me.group_count(before, ctx.ops[at].by)) + np.zeros(grid.n)
    carrier = prod_rule.width + (16 if prod_rule.temporal else 8)
    extra_rows = 2 * groups * np.maximum(0., n - 1)
    extra_bytes = 512 * np.maximum(0., n - 1) + extra_rows * carrier
    extra_requests = 2 * np.maximum(0., n - 1) + 1
    cpu = price.cpu + price.rows * model.kernel_seconds[0]
    cpu = cpu + extra_rows * model.exchange_coefficients[1]
    io = price.io + extra_bytes * model.exchange_coefficients[0] + extra_requests * model.object_request_seconds
    memory = price.memory + 2 * price.bytes
    producers = me.StageCost(rows=price.rows, bytes=price.bytes, support=price.support, memory=memory, resident=memory,
                             envelope=None, cpu=cpu, io=io,
                             kernel=(price.kernel[0] + price.rows, *price.kernel[1:]),
                             source_read_bytes=price.source_read_bytes, source_gets=price.source_gets,
                             decoded=price.decoded, serialized=price.serialized + extra_rows,
                             kernel_input_rows=price.kernel_input_rows, task_cpu=price.task_cpu,
                             source_object_cpu=price.source_object_cpu, extra=dict(price.extra, repriced=True))
    return dict(cost=producers, rule=prod_rule, price=price, groups=groups, carrier=carrier, declared=declared,
                tile_groups=tile_groups if declared else None)


def _costs(planner, plan):
    """time_exchange.candidates: producers with their split work, slices as materialized inputs, reducers, root."""
    ev = planner.evals[plan.layout]
    family, xshape, refined = plan.family, plan.shape, plan.extra['exchange']
    ctx = ev.ctx
    made = plan.extra.get('producers')
    if made is None:
        made = plan.extra['producers'] = _producers(planner, plan)
    producers, prod_rule, price, groups, carrier = (made[k] for k in ('cost', 'rule', 'price', 'groups', 'carrier'))
    declared, tile_groups = made['declared'], made['tile_groups']
    red_shape = root_shape = None
    if declared:
        # slices: the whole producer's rows plus two clip boundaries per group, capped by the declared
        # row bound of the slice's interface inside its window (carrier_bounds.Bounds over the slices)
        rows = price.rows[refined.parent] + 2 * groups[refined.parent]
        a = _alias_facts(planner, ev, refined)['shape']
        slice_groups = a.groups if tile_groups is None else tile_groups[refined.parent]
        shapes = me.prefix_shapes(ShapeArr(a.rows, a.endpoints, np.minimum(a.keys, ctx.profile['keys']), slice_groups,
                                           a.group_endpoints, True, a.starts), ctx.query)
        cap = me._interface_cap(shapes, xshape.alias.interface.prefix, xshape.alias.interface.summary, ctx.ops)
        if cap is not None:
            rows = np.minimum(rows, cap)
        order = refined.order
        ordered = ShapeArr(a.rows[order], a.endpoints[order], a.keys[order], a.groups[order], a.group_endpoints[order],
                           True, a.starts[order])
        union = lambda starts: me.union_shape(ordered, starts, keys_cap=ctx.profile['keys'],
                                              groups=ev.groups(refined.parent[order], starts))
        red_shape, root_shape = union(refined.starts), union(np.zeros(1, dtype=np.int64))
    else:
        # slices: uniform time density plus boundary carries (no carrier statistics in the estimate)
        rows = price.rows[refined.parent] * refined.fraction + 2 * groups
    size = 512 + rows * carrier
    zero = np.zeros(len(rows))
    alias = me.StageCost(rows=rows, bytes=size, support=zero, memory=zero, resident=zero, envelope=None, cpu=zero,
                         io=zero, kernel=(zero,) * 5, source_read_bytes=zero, source_gets=zero, decoded=zero,
                         serialized=zero, kernel_input_rows=zero, task_cpu=zero, source_object_cpu=zero, extra={})
    red_rule = _rules(planner, family, ev, xshape, 'reducer')[0]
    root_rule = _rules(planner, family, ev, xshape, 'root')[0]
    slices = len(refined.cuts) - 1
    counts = np.diff(np.concatenate((refined.starts, [len(rows)]))).astype(np.float64)
    reducers = me.merge_stage(ctx, red_rule, _take(alias, refined.order), refined.starts, counts, red_shape,
                              fractions=(np.ones(refined.reducers), np.full(refined.reducers, 1. / slices)),
                              is_root=False)
    root = me.merge_stage(ctx, root_rule, reducers, np.zeros(1, dtype=np.int64), np.array([float(refined.reducers)]),
                          root_shape, fractions=(np.ones(1), np.ones(1)), is_root=True)
    plan.cost = [producers, reducers, root]
    plan.rules = [prod_rule, red_rule, root_rule]
    plan.extra['alias_cost'] = alias


def _take(cost, order):
    pick = lambda v: v[order] if isinstance(v, np.ndarray) and v.shape[:1] == cost.rows.shape else v
    return me.StageCost(rows=pick(cost.rows), bytes=pick(cost.bytes), support=pick(cost.support),
                        memory=pick(cost.memory), resident=pick(cost.resident), envelope=None, cpu=pick(cost.cpu),
                        io=pick(cost.io), kernel=tuple(pick(k) for k in cost.kernel),
                        source_read_bytes=pick(cost.source_read_bytes), source_gets=pick(cost.source_gets),
                        decoded=pick(cost.decoded), serialized=pick(cost.serialized),
                        kernel_input_rows=pick(cost.kernel_input_rows), task_cpu=pick(cost.task_cpu),
                        source_object_cpu=pick(cost.source_object_cpu), extra={})


def _quantities(planner, plan):
    """axis_memory.derive_exchange_quantities: producers, reducers and root."""
    ev = planner.evals[plan.layout]
    c = planner.condition
    query, ops = c.query, c.query.ops
    family, xshape, refined = plan.family, plan.shape, plan.extra['exchange']
    lg = ev.grid_input
    common = dict(time_scale=ev.time_scale, runtime_bytes=planner.runtime_bytes, kernel_bytes=planner.kernel_bytes)
    every = np.arange(ev.grid.n, dtype=np.int64)
    alias_every = np.arange(refined.count, dtype=np.int64)
    whole = ev.facts.get('decoded_footer', ev.facts['decoded'])

    def contract(role):
        rule = _rules(planner, family, ev, xshape, role)[1]
        return rule, planner.rule_contracts(rule, ev, family)

    def leaf_args(rule, entry, tiles, rows_in, starts):
        leaf = dict(input_rows=rows_in, batch_rows=lg.batch_rows[tiles], starts=starts,
                    row_width=None if entry['row_width'] is None else entry['row_width'][tiles],
                    rounding=entry['rounding'][tiles], input_reasons=entry['input_reasons'])
        return leaf

    # the producer as the standalone root of its prefix plan
    prod_rule, prod_entry = contract('producer')
    shape0 = ShapeArr(ev.shape.rows, ev.shape.endpoints, ev.shape.keys, ev.shape.groups, ev.shape.group_endpoints,
                      True, ev.shape.starts)
    bits0 = lg.time_bits.astype(np.float64)
    prod_width = ms.WidthRule.union(prod_entry['widths'], every, every)
    rows_in = (ev.facts['kept'] if prod_rule.time_pruning else whole)
    prod_leaf = leaf_args(prod_rule, prod_entry, every, rows_in, every)
    memo = {}
    before = ms.node_quantities(prod_rule, query, shape0, time_bits=bits0, is_root=True, leaf=prod_leaf,
                                width=prod_width, memo=memo, **common)
    # the slices: the same state restricted to each slice window (virtual leaves of the reducers)
    alias = _alias_facts(planner, ev, refined)
    alias_rule, alias_entry = contract('alias')
    alias_width = ms.WidthRule.union(alias_entry['widths'], refined.parent, alias_every)
    alias_rows_in = (alias['facts']['kept'] if alias_rule.time_pruning else whole[refined.parent])
    alias_leaf = leaf_args(alias_rule, alias_entry, refined.parent, alias_rows_in, alias_every)
    virtual = ms.node_quantities(alias_rule, query, alias['shape'], time_bits=refined.time_bits, is_root=False,
                                 leaf=alias_leaf, width=alias_width, **common)
    op = ops[xshape.producer.interface.summary.at]
    groups = np.ones(ev.grid.n) if op.by == 'all' else np.maximum(1., ev.shape.groups)
    sent = 2 * np.minimum(virtual.sent, before.sent[refined.parent]) + 2 * groups[refined.parent]
    total = np.bincount(refined.parent, weights=sent, minlength=ev.grid.n)
    completes = any(a.rule in ('FINALIZE', 'COMPLETE', 'APPLY', 'TRANSITION') for a in xshape.producer.actions)
    override = dict(sent=2 * before.sent + total)
    if not completes:
        override['no_completion'] = True
    producers = ms.node_quantities(prod_rule, query, shape0, time_bits=bits0, is_root=True, leaf=prod_leaf,
                                   width=prod_width, memo=memo, override=override, **common)
    producers.final_output_rows = np.zeros(ev.grid.n)
    # exact integer accumulator of the transport: the counted or certified value bits plus the row count
    if producers.count_value:
        value_bits = np.frexp(np.maximum(1., ev.shape.rows))[1].astype(np.float64)
        safe = (value_bits + np.frexp(np.maximum(1., producers.sent))[1]) < 126
    else:
        # another aggregate: the numeric domain of its certified wire width, lifted to one common denominator
        numeric = None if producers.wire is None else producers.extra.get('numeric')
        if numeric is None or numeric.common is None or int(numeric.common) <= 0:
            safe = np.zeros(ev.grid.n, dtype=bool)
        else:
            bits = numeric.numerator + max(0, (int(numeric.common) - 1).bit_length())
            safe = (bits + np.frexp(np.maximum(1., producers.sent))[1]) < 126
    unsafe = ~(safe & refined.safe_scale)
    producers.unbounded = producers.unbounded | unsafe
    # reducers: the virtual derivation over the slices, then the transmitted rows of the slices
    red_rule, red_entry = contract('reducer')
    order, starts = refined.order, refined.starts
    alias_shape = alias['shape']
    ordered = ShapeArr(alias_shape.rows[order], alias_shape.endpoints[order], alias_shape.keys[order],
                       alias_shape.groups[order], alias_shape.group_endpoints[order], True, alias_shape.starts[order])
    red_shape = ms.capped_union(ordered, starts, None, None)
    red_bits = np.maximum.reduceat(refined.time_bits[order], starts)
    red_width = ms.WidthRule.union(red_entry['widths'], refined.parent[order], starts)
    children = _reorder(virtual, order)
    transmitted = np.add.reduceat(sent[order], starts)
    if alias.get('received') is not None and op.by == 'all':
        # The time-slice task as a whole: its senders (one per key range) hold together at most the rows the
        # registered instants allow, plus two boundary rows each.  The senders' rows are scaled to that sum (the
        # largest sender keeps its own bound); the transmitted rows (twice the state rows and two per sender) follow.
        fan = np.diff(np.append(starts, len(order))).astype(np.float64)
        caps = alias['received'](refined.start[order][starts], refined.end[order][starts], fan) + 2 * fan
        held = np.asarray(children.sent, dtype=np.float64)
        total = np.add.reduceat(held, starts)
        if (total > caps).any():
            scaled = held.copy()
            for node in np.flatnonzero(total > caps):
                a, b = int(starts[node]), int(starts[node] + fan[node])
                part = held[a:b]
                big = int(np.argmax(part))
                top, others = min(part[big], caps[node]), part.sum() - part[big]
                part = part * ((caps[node] - top) / others) if others > 0 else part * 0.
                part[big] = top
                scaled[a:b] = part
            children = replace(children, sent=scaled)
        transmitted = np.minimum(transmitted, 2 * caps + 2 * fan)
    reducers = ms.node_quantities(red_rule, query, red_shape, time_bits=red_bits, is_root=False, children=children,
                                  starts=starts, width=red_width, override=dict(received=transmitted), **common)
    inherited = np.logical_or.reduceat(unsafe[refined.parent][order], starts)
    reducers.unbounded = reducers.unbounded | inherited
    root_rule, root_entry = contract('root')
    root_shape = ms.capped_union(red_shape, np.zeros(1, dtype=np.int64), None, None)
    root_width = ms.WidthRule.union(root_entry['widths'], every, np.zeros(1, dtype=np.int64))
    root = ms.node_quantities(root_rule, query, root_shape, time_bits=np.array([red_bits.max()]), is_root=True,
                              children=reducers, starts=np.zeros(1, dtype=np.int64), width=root_width, **common)
    plan.quant = [producers, reducers, root]
    plan.extra['alias_quant'] = virtual
    plan.extra['struct_rules'] = (prod_rule, red_rule, root_rule)


def _reorder(q, order):
    pick = lambda v: v[order] if isinstance(v, np.ndarray) and v.shape[:1] == q.sent.shape else v
    return ms.StageQuantity(input_rows=pick(q.input_rows), resident_rows=pick(q.resident_rows),
                            received=pick(q.received), output=pick(q.output), sent=pick(q.sent),
                            completion=pick(q.completion), wire=pick(q.wire), payload=pick(q.payload),
                            envelope=pick(q.envelope), final_output_rows=pick(q.final_output_rows), extra={},
                            unbounded=pick(q.unbounded), wire_reasons=q.wire_reasons, count_value=q.count_value,
                            has_payload=q.has_payload)


def _producer_work(planner, plan):
    """The work record of the producers of a time exchange (the first stage of `_work`)."""
    ev = planner.evals[plan.layout]
    refined = plan.extra['exchange']
    made = plan.extra['producers']
    producers, first_rule = made['cost'], made['rule']
    count = ev.grid.n
    zero = np.zeros(count)
    if ev.plain:
        gets, waves = terms.byte_rule_profile(producers.source_read_bytes)
        runtime = gets
    else:
        # the footer ranges of each producer's key range in its object (planner_v5.model._request_profile)
        rule, source = first_rule, ev.source
        if not rule.bound_ranges:
            raise me.Unsupported('request profile of an unbound source read')
        options = dict(partial_accumulation=rule.selected, workers=source.get('prefetch_workers'),
                       tail_bytes=source.get('footer_tail_bytes'))
        g = ev.request_profiles(rule.columns, **options)
        gets, waves = g[0], g[1]
        # the billed requests under the executor's reader path (model._runtime_gets)
        runtime = ev.runtime_requests(rule.columns, streaming=rule.streaming, partial=rule.selected and not rule.single,
                                      **options)
    # time form: two request rounds of the producer's source read, and the rows of its batched event read
    event = terms.event_read(first_rule, planner.condition.query.ops)
    events = producers.kernel_input_rows
    if event and getattr(planner.condition.constants, 'event_count', 'rows') == 'summed':
        counts = planner._event_counts(plan)        # per producer: distinct instants and pairs of its read
        if counts is not None:
            events = np.maximum(0., counts[0] - counts[1])
    return dict(rows=producers.kernel_input_rows + producers.serialized, source_bytes=producers.source_read_bytes + zero,
                source_gets=gets, exchange_gets=zero, request_waves=waves, output_bytes=zero, output_objects=1.,
                output_refs=float(refined.reducers),
                read_rounds=np.where(producers.source_read_bytes + zero > 0, 2., 0.),
                event_rows=(events if event else 0.) + zero,
                runtime_source_gets=runtime + zero)


def _work(planner, plan):
    """planner_v5.model.work_from_candidate for a time exchange (routed producers, reducers, root)."""
    ev = planner.evals[plan.layout]
    refined = plan.extra['exchange']
    producers, reducers, root = plan.cost
    count = ev.grid.n
    first = plan.extra.get('producer_work')
    if first is None:
        first = plan.extra['producer_work'] = _producer_work(planner, plan)
    work = [first]
    for cost, received in ((reducers, float(count)), (root, float(refined.reducers))):
        n = np.zeros(len(cost.rows))
        work.append(dict(rows=cost.decoded + cost.rows, source_bytes=n, source_gets=n, exchange_gets=n + received,
                         request_waves=n + np.ceil(received / 8), output_bytes=1024 + 24 * cost.rows,
                         output_objects=1.))
    return work


def _narrow(planner, plan, work):
    """row_bounds.narrow_general for a time exchange; returns the root's narrowed output rows."""
    ev = planner.evals[plan.layout]
    refined = plan.extra['exchange']
    ops = planner.condition.query.ops
    producers, reducers, root = plan.cost
    work[0]['narrowed'] = (producers.kernel_input_rows, producers.serialized)
    # a reducer receives the step states of every producer inside its slice: at most the declared
    # endpoint occurrences and distinct instants of the slice, plus two boundary states per producer
    alias = _alias_facts(planner, ev, refined)
    nin = reducers.decoded
    if any(op.kind == 'at' for op in ops):
        order, starts = refined.order, refined.starts
        files = ev.grid_input.file[refined.parent]
        token = files * (int(alias['window'].max()) + 1) + alias['window']      # one object and window
        upper = np.zeros(refined.reducers)
        known = np.logical_and.reduceat(alias['declared'][order], starts)
        ends = np.concatenate((starts[1:], [len(order)]))
        for i, (a, b) in enumerate(zip(starts, ends)):
            members = order[a:b]
            if not known[i]:
                continue
            values, first, k = np.unique(token[members], return_index=True, return_counts=True)
            occurrences, instants = alias['occurrences'][members][first], alias['instants'][members][first]
            upper[i] = float((np.minimum(occurrences, k * instants) + 2 * k).sum())
        nin = np.where(known, np.minimum(nin, upper), nin)
    red_rule, root_rule = plan.rules[1], plan.rules[2]
    merged = rb.merge_output_upper(planner.ctx, red_rule, nin)
    nout = reducers.rows if merged is None else np.minimum(reducers.rows, merged)
    rows = nin + nout
    work[1]['rows'] = np.where(rows > work[1]['rows'] + 1e-9, work[1]['rows'], rows)
    work[1]['narrowed'] = (nin, nout)
    received = np.array([nout.sum()])
    nin = np.minimum(root.decoded, received)
    merged = rb.merge_output_upper(planner.ctx, root_rule, nin)
    nout = root.rows if merged is None else np.minimum(root.rows, merged)
    rows = nin + nout
    work[2]['rows'] = np.where(rows > work[2]['rows'] + 1e-9, work[2]['rows'], rows)
    work[2]['narrowed'] = (nin, nout)
    return nout


def candidates(planner, family, index):
    """The time exchange plans of one layout in the order they are evaluated (plan records without stage arrays)."""
    c = planner.condition
    layout = c.layouts[index]
    if not eligible(planner, layout):
        return
    ev = planner.evals[index]
    if ev.legacy:
        if not ev.plain or ev.ctx.carrier_metadata:
            raise me.Unsupported('time exchange over carry objects or with carrier statistics of plain objects')
    elif not ev.ctx.carrier_metadata:
        raise me.Unsupported('time exchange over descriptor-bound objects without carrier statistics')
    for parts in parts_of(layout):
        refined = refine(planner, ev, layout, parts)
        if refined is None:
            continue
        for xshape in shapes(planner, family):
            yield _plan(planner, family, index, refined, xshape)


def _admit(planner, plan):
    """Tier variants and memory admission of one exchange plan; the admitted variants, or None when the binding
    of its routes withholds them."""
    e = engine()
    c = planner.condition
    v5 = e.v5
    ev = planner.evals[plan.layout]
    refined = plan.extra['exchange']
    levels = [dict(envelope=q.envelope, unbounded=q.unbounded, memory=cost.memory,
                   required=me.required_bytes(planner.ctx, cost)) for cost, q in zip(plan.cost, plan.quant)]
    reader_memory.read_workspace(levels[0], plan.cost[0], plan.quant[0], plan.levels[0], planner.ctx)
    variants = plan.variants = cd.tier_variants(planner.ctx, plan.cost,
        stage_floors=c.extra.get("stage_floors") == "all", **(
        dict(levels=levels, headroom=planner.headroom, floor=planner.floors['round'],
             runtime_bytes=planner.runtime_bytes)
        if c.extra.get('start_tier') == 'admission_with_headroom' else {}))
    (values, requireds, unbounded), flags = cd.admission(
        variants.tiers, levels, fused_root=c.model.fused_root, runtime_bytes=planner.runtime_bytes,
        memory_limit_bytes=planner.memory_limit, floors=planner.floors, headroom=planner.headroom,
        coefficient=c.model.memory_coefficients[0], safety=c.model.memory_safety_factor)
    retained = flags['default:plain'] | flags['round:plain']
    plan.extra.update(values=values, requireds=requireds, unbounded=unbounded, flags=flags, retained=retained,
                      ready_reason='exchange_transport_requires_delivery_admission')
    count = variants.tiers[0].shape[0]
    planner.census['candidates'] += count
    planner.census['retained'] += int(retained.sum())
    admitted = np.flatnonzero(flags['round'])
    planner.census['admitted'] += len(admitted)
    if planner.either:
        planner.census['ready_union:exchange_transport_requires_delivery_admission'] += count
    # model.binding_admissible: a producer stage of at most 16 tasks whose routes overflow one ledger item
    if (refined.count * v5.ROUTE_LEDGER_BYTES > v5.LEDGER_ITEM_BUDGET_BYTES
            and ev.grid.n <= v5.SMALL_LEDGER_TASKS):
        planner.census['binding_withheld'] += len(admitted)
        return None
    return admitted


def _request(planner, plan, work, root_output, admitted):
    """The price request of the admitted variants of one exchange plan (priced with the other plans of the query)."""
    from .pipeline import Row
    e = engine()
    c = planner.condition
    v5 = e.v5
    variants = plan.variants
    tiers = [t[admitted] for t in variants.tiers]
    client = gets = None
    if planner.either:
        physical = e.model_physical.PHYSICAL
        root_q, root_c = plan.quant[-1], plan.cost[-1]
        result = np.minimum(root_q.output, root_c.rows)[0]
        if root_output is not None:
            result = min(result, root_output[0])
        width = (root_q.wire[0] if root_q.wire is not None else 0) or planner.kernel_bytes['encode']
        client, gets = terms.materialized_client(result, width, constants=c.constants, physical=physical)

    def finish(priced, plan=plan, variants=variants, admitted=admitted, client=client, gets=gets):
        seconds, usd = priced['seconds'], priced['usd']
        if client is not None:
            seconds = seconds + client
            usd = usd + gets * planner.prices['exchange_get']
        made = []
        for j, v in enumerate(admitted):
            if priced['max_invocation'][j] > planner.timeout:
                planner.census['duration_withheld'] += 1
                continue
            made.append(Row(plan, int(v), variants.labels[v], float(seconds[j]), float(usd[j]),
                            float(priced['max_invocation'][j])))
        return made
    # priced with the other plans of the query (pipeline.Planner.pricer); the rows keep this order
    planner.pricer().add(tiers, work, finish, fused_root=c.model.fused_root)


def evaluate(planner, family, index, *, prune):
    """Every time exchange plan of one layout: stage arrays, admission and price.  Returns (plans, rows).

    A plan whose stage arrays cannot be made (`Unsupported`) is counted and left out; the other plans of the
    layout are evaluated.  What a layout as a whole lacks (`candidates`) is raised to the caller.
    """
    plans, rows = [], []
    for plan in candidates(planner, family, index):
        try:
            _costs(planner, plan)
            _quantities(planner, plan)
            admitted = _admit(planner, plan)
            plans.append(plan)
            if admitted is None or not len(admitted):
                continue
            work = _work(planner, plan)
            root_output = _narrow(planner, plan, work) if planner.row_bounds == 'declared_v2' else None
            _request(planner, plan, work, root_output, admitted)
        except me.Unsupported as error:
            planner.skipped['unsupported:' + str(error)] += 1
    return plans, rows


def first_floor(planner, plan):
    """The floors of an exchange plan from its producers alone (pipeline.Planner.selection_floors)."""
    plan.extra['producers'] = _producers(planner, plan)
    first = plan.extra['producer_work'] = _producer_work(planner, plan)
    plan.extra['producer_parts'] = planner.floor_rule_of().stage_parts(plan.levels[0].count, first)
    return planner.selection_floors(plan, [plan.extra['producer_parts']], fuse=planner.condition.model.fused_root)


def work_records(planner, plan):
    """The work records of the stages above the producers, and with them the floors of the whole plan
    (pipeline.Planner._work_records): they read the enumeration estimate only."""
    _costs(planner, plan)
    work = _work(planner, plan)
    root_output = _narrow(planner, plan, work) if planner.row_bounds == 'declared_v2' else None
    if planner.bound_mode != 'first_stage':
        rule = planner.floor_rule_of()
        parts = [plan.extra['producer_parts']] + [rule.stage_parts(plan.levels[depth].count, work[depth], work[depth - 1])
                                                  for depth in (1, 2)]
        plan.extra['floors'] = [planner.selection_floors(plan, parts, fuse=planner.condition.model.fused_root)]
    plan.extra['records'] = work, root_output
    return True


def finish(planner, plan):
    """The rows of an exchange plan the floors have not left out (structural quantities, tier assignments, admission
    and price).  Returns whether the plan reached its admission."""
    work, root_output = plan.extra.pop('records')
    _quantities(planner, plan)
    admitted = _admit(planner, plan)
    if admitted is not None and len(admitted):
        _request(planner, plan, work, root_output, admitted)
    return True


def engine_candidate(planner, row):
    """The selected exchange plan as engine objects (one engine derivation of that layout and slice count)."""
    e = engine()
    c = planner.condition
    plan = row.plan
    layout = c.layouts[plan.layout]
    refined = plan.extra['exchange']
    root, routes, sources = engine_plan(planner, plan)
    comp = plan.extra['engine_comp']
    tiers = {}
    for level, tier in zip(plan.levels, plan.variants.tiers):
        tiers.update(zip(level.names, tier[row.variant].astype(int).tolist()))
    serde = __import__('vivace.observation_exec.serde', fromlist=['encode'])
    execution = {'exchange_time': dict(source_layout=serde.encode(layout.spec), sources=layout.sources,
                                       parts=refined.parts),
                 'exchange_routes': routes, 'worker_chain': True}
    estimate = dict(node_memory_mb=tiers, plan_id=root.fingerprint)
    contracts = {}
    for rule in plan.extra.get('struct_rules', ()):
        for declared in (planner.rule_contracts(rule, planner.evals[plan.layout], plan.family).get('declared') or ()):
            if declared:
                contracts[declared['dataset']] = declared['sha256']
    if contracts:
        estimate['declared_width_contracts'] = dict(sorted(contracts.items()))
    return e.native_planning.NativeCandidate(plan.extra['ownership'], comp, sources, root, estimate, model=c.model,
                                             execution=execution)


_START, _END = '@@vivace-slice-start@@', '@@vivace-slice-end@@'


def refine_time(spec, sources, cuts, *, digest=True):
    """`time_tiling.refine_native_time` for a layout the planner made: (layout, sources, parent of each source).

    The engine's function validates the given sources, makes one source record per (tile, time
    slice) with the slice window, takes the snapshot digest of the refined layout over the JSON
    text of every record, and validates the refined records.  This follows the same steps
    without the two validations (the records are the planner's own registered ones with another
    window; the submission validates them again), and writes the JSON text of a tile's record
    once: the records of one tile differ in the two window values only, so the text of each is
    the tile's text with those values replaced.  The digest is taken over the same bytes.
    Without `digest` the snapshot is `layouts.REPLACED`.
    """
    import json
    from datetime import timedelta
    from fractions import Fraction
    from hashlib import sha256
    e = engine()
    to_utc = __import__('vivace.observation_exec.native', fromlist=['to_utc']).to_utc
    refuse = e.algebra.NotAdmitted
    spec.validate()
    raw = tuple(cuts)
    if any(not isinstance(t, (int, Fraction)) or isinstance(t, bool) for t in raw):
        raise refuse('TIME_REFINEMENT', 'Time cuts must be exact rationals')
    cuts = tuple(Fraction(t) for t in raw)
    if (len(cuts) < 2 or any(a >= b for a, b in zip(cuts, cuts[1:])) or cuts[0] != spec.cuts[0]
            or cuts[-1] != spec.cuts[-1] or not set(spec.cuts) <= set(cuts)):
        raise refuse('TIME_REFINEMENT', 'Refinement must preserve all old cuts and the window')
    if spec.contribution_partition:
        raise refuse('TIME_REFINEMENT', 'Row-piece coverage needs its own refinement certificate')
    epochs = {to_utc(source['epoch']) for source in sources.values()}
    if len(epochs) != 1:
        raise refuse('TIME_REFINEMENT', 'Native sources must share one epoch')
    epoch = epochs.pop()
    if any((t * 1_000_000).denominator != 1 for t in cuts):
        raise refuse('TIME_REFINEMENT', 'Native cuts must be representable in microseconds')

    def window(source, start, end):
        if to_utc(source['epoch']) != epoch:
            raise refuse('TIME_REFINEMENT', 'Co-located source epoch differs')
        result = {**source, 'start': start, 'end': end}
        if 'join_inputs' in source:
            result['join_inputs'] = {name: window(child, start, end) for name, child in source['join_inputs'].items()}
        return result

    text = Texts().text
    instants = [(epoch + timedelta(microseconds=int(t * 1_000_000))).isoformat() for t in cuts]
    Tile = e.planner.Tile
    tiles, refined, parents, records = [], {}, {}, {}
    for tile in spec.tiles:
        times = {t for _, t in tile.cells}
        if len(times) != 1:
            raise refuse('TIME_REFINEMENT', 'Native refinement needs one original time tile per source')
        old = times.pop()
        keys = {k for k, _ in tile.cells}
        source = sources[tile.name]
        # the record's text with both window values left open
        pieces, marks = [], []
        for part in () if not digest else text(window(source, _START, _END)).split('"' + _START + '"'):
            inner = part.split('"' + _END + '"')
            for position, piece in enumerate(inner):
                pieces.append(piece)
                marks.append(1)
            marks[-1] = 0
        marks = marks[:-1]
        for t, (a, b) in enumerate(zip(cuts, cuts[1:])):
            if not spec.cuts[old] <= a < b <= spec.cuts[old + 1]:
                continue
            name = f'{tile.name}/time/{t}'
            start, end = instants[t], instants[t + 1]
            tiles.append(Tile(name, frozenset((k, t) for k in keys)))
            refined[name] = window(source, start, end)
            parents[name] = tile.name
            values = ('"' + start + '"', '"' + end + '"')
            records[name] = (pieces, marks, values)
    made = replace(spec, cuts=cuts, tiles=tuple(tiles), snapshot='reference-v1')
    made.validate()
    if not digest:
        from .layouts import REPLACED
        return replace(made, snapshot=REPLACED), refined, parents
    digest = sha256()
    digest.update(('{"layout":' + text(e.serde.encode(made)) + ',"sources":{').encode())
    for position, name in enumerate(sorted(records)):
        pieces, marks, values = records[name]
        out = [',' if position else '', text(name), ':', pieces[0]]
        for mark, piece in zip(marks, pieces[1:]):
            out.append(values[mark])
            out.append(piece)
        digest.update(''.join(out).encode())
    digest.update(b'}}')
    return replace(made, snapshot=digest.hexdigest()), refined, parents


def exchange_proof(query, analysis, spec, sources, parts, xshape, *, read_bundle_sizes=()):
    """What a recipe holds of one time exchange: (compilation, root plan, refined sources, routes).

    `time_exchange.derive` refines the layout, searches the plans of the refined layout
    (K producers x T slices), and compiles the prefix plan of every producer.  The plan shape
    of the exchange is already known (`ExchangeShape`, from the engine's derivation on the
    family's representative), so the root is built on the refined layout from that shape and
    the routes follow the parent of each slice; no plan search runs.  `check_exchange_proof.py`
    compares the result with the engine's derivation.
    """
    from types import SimpleNamespace
    from . import materialize
    e = engine()
    tt = __import__('vivace.observation_exec.time_tiling', fromlist=['window_cuts'])
    leaf_nodes = __import__('vivace.observation_exec.runtime_common', fromlist=['leaf_nodes']).leaf_nodes
    refined_spec, refined, parents = refine_time(spec, sources, tt.window_cuts(spec, parts, microseconds=True),
                                                 digest=spec.key_range_ownership is None)
    level = lambda node: SimpleNamespace(interface=node.interface, actions=node.actions)
    shape = SimpleNamespace(kind='time_first', levels=(level(xshape.alias), level(xshape.reducer), level(xshape.root)))
    root = materialize.stamp_fingerprints(materialize.build_plan(refined_spec, shape))
    routes = {leaf.node: 'exchange/' + parents[leaf.sources[0]] for leaf in leaf_nodes(root)}
    comp = e.planner.Compilation(query, refined_spec, [root], [], analysis, witness_rounds=False,
                                 read_bundle_sizes=tuple(read_bundle_sizes))
    return comp, root, refined, routes


def engine_plan(planner, plan):
    """(root plan, routes, refined sources) of an exchange plan, built from its shape (`exchange_proof`)."""
    if 'engine_plan' not in plan.extra:
        c = planner.condition
        layout = c.layouts[plan.layout]
        comp, root, sources, routes = exchange_proof(
            c.query, plan.family.compilation.analysis, layout.spec, layout.sources, plan.extra['exchange'].parts,
            plan.shape, read_bundle_sizes=plan.family.compilation.read_bundle_sizes)
        exchange_graph.attach(root, plan.shape.producer)
        plan.extra.update(engine_plan=(root, routes, sources), engine_comp=comp)
    return plan.extra['engine_plan']
