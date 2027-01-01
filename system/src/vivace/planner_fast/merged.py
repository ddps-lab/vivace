"""The source-reading stages of many layouts of one family, priced in one pass.

The first pass of the bounded evaluation (pipeline.Planner._evaluate_bounded) needs the work
record of the source-reading stage of every plan, and most layouts are left out right after
it.  That record is a function of the stage's tiles, one by one or summed per node, so the
layouts of a family that share a reader contract are laid one after another, priced by the
same functions as one long layout, and cut apart again.  `fill` puts every layout's part
where the per-layout functions keep theirs (`leaf_costs`, `leaf_work`); a stage that cannot be
priced this way is left to them.
"""
import numpy as np

from .shape_arrays import ShapeArr
from .stages import Level

CONTRACT = ('read_mode', 'reader_mode', 'whole_single_batch', 'whole_event_batch_rows', 'identity_elision', 'batch_rows',
            'pk_bucket_partition', 'prefetch_workers', 'footer_tail_bytes', 'format', 'time_unit', 'schema_adapter')


class _Arrays:
    """Attributes of a grid or a layout grid, laid one after another."""

    def __init__(self, **values):
        self.__dict__.update(values)


def _joined(values, sizes):
    """Per-tile arrays end to end; a value that is one number everywhere stays one number."""
    if all(isinstance(v, np.ndarray) and v.shape == (n,) for v, n in zip(values, sizes)):
        return np.concatenate(values)
    first = values[0]
    if any(isinstance(v, np.ndarray) for v in values) or any(v != first for v in values):
        raise ValueError('a layout value that is neither per tile nor shared')
    return first


def _records(dicts, sizes):
    if any(d.keys() != dicts[0].keys() for d in dicts):
        raise ValueError('layouts with different facts')
    return {k: _joined([d[k] for d in dicts], sizes) for k in dicts[0]}


def contract(planner, ev):
    """Layouts with equal contracts read their tiles by the same rule and under the same caps."""
    from .pipeline import _binding
    source = ev.source
    layout = planner.condition.layouts[ev.index]
    declared = layout.declared or {}
    return (id(ev.ctx), ev.plain, ev.legacy, ev.parts is None, ev.sums is None, ev.whole is None, ev.group_values is None,
            planner.store.key(source), source.get('local_path'), id(source.get('schema_width_bytes')), _binding(source),
            tuple(repr(source.get(k)) for k in CONTRACT), bool(source.get('carry_sources')), ev.time_scale,
            id(declared.get('value_histograms')), tuple(sorted(ev.facts)), tuple(sorted(ev.profile)),
            None if ev.caps is None else tuple(np.asarray(a).tobytes() for a in ev.caps))


def join(planner, evals):
    """One evaluation object over the tiles of `evals` (pipeline.LayoutEval), in their order."""
    from .pipeline import LayoutEval
    sizes = [ev.grid.n for ev in evals]
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    first = evals[0]
    out = object.__new__(LayoutEval)
    out.planned_reads = evals[0].planned_reads
    out.index, out.store, out.ctx, out.source = first.index, first.store, first.ctx, first.source
    out.plain, out.legacy, out.time_scale, out.caps = first.plain, first.legacy, first.time_scale, first.caps
    grids = [ev.grid_input for ev in evals]
    lg = _Arrays(**{k: np.concatenate([getattr(g, k) for g in grids])
                    for k in ('file', 'range', 'window', 'rows_before', 'batch_rows', 'time_bits', 'object_bytes', 'objects')})
    lg.sources = [g.sources[name] for g, ev in zip(grids, evals) for name in ev.grid.names]
    lg.files = sorted({f for g in grids for f in g.files})
    lg.parts, out.parts, out.sums = None, None, None
    if first.parts is not None:
        counts = [len(g.parts['tile']) for g in grids]
        lg.parts = dict(tile=np.concatenate([g.parts['tile'] + o for g, o in zip(grids, offsets)]),
                        file=np.concatenate([g.parts['file'] for g in grids]),
                        range=np.concatenate([g.parts['range'] for g in grids]))
        lg.first = np.concatenate(([0], np.cumsum(lg.objects)[:-1]))
        lg.part_records = [record for g in grids for record in g.part_records]
        out.parts = _records([ev.parts for ev in evals], counts)
        out.sums = _records([ev.sums for ev in evals], sizes)
    else:
        lg.part_records = None
    out.grid_input = lg
    out.tables = {f: planner.catalog.tables[f] for f in lg.files}
    out.table = out.tables[lg.files[0]] if len(lg.files) == 1 else None
    if (out.table is None) != (first.table is None) or any((ev.table is None) != (first.table is None) for ev in evals):
        raise ValueError('layouts over one object and over several')
    # cell counts as shares of their own layout
    out.grid = _Arrays(n=int(offsets[-1]), names=range(int(offsets[-1])), key_units=1, time_atoms=1,
                       key_cells=np.concatenate([np.broadcast_to(ev.grid.key_cells / ev.grid.key_units, (n,)) for ev, n in zip(evals, sizes)]),
                       time_cells=np.concatenate([np.broadcast_to(ev.grid.time_cells / ev.grid.time_atoms, (n,)) for ev, n in zip(evals, sizes)]))
    out.facts = _records([ev.facts for ev in evals], sizes)
    out.profile = _records([ev.profile for ev in evals], sizes)
    shapes = [ev.shape for ev in evals]
    if any(s.temporal != shapes[0].temporal or s.active or (s.starts is None) != (shapes[0].starts is None) for s in shapes):
        raise ValueError('layouts with different tile shapes')
    names = ('rows', 'endpoints', 'keys', 'groups', 'group_endpoints') + (() if shapes[0].starts is None else ('starts',))
    out.shape = ShapeArr(temporal=shapes[0].temporal, **{k: np.concatenate([getattr(s, k) for s in shapes]) for k in names})
    out.whole = None
    if first.whole is not None:
        plain = _records([{k: v for k, v in ev.whole.items() if k != 'grouped'} for ev in evals], sizes)
        out.whole = dict(plain, grouped=tuple(np.concatenate([ev.whole['grouped'][i] for ev in evals]) for i in (0, 1)))
    out.group_values = None
    if first.group_values is not None:
        declared = [out.tables[int(f)].range_rows[int(r)].get('group_values') for f, r in zip(lg.file, lg.range)]
        vocabulary = {value: j for j, value in enumerate(sorted({v for values in declared for v in values}, key=repr))}
        out.group_values = np.zeros((out.grid.n, max(1, len(vocabulary))), dtype=bool)
        for i, values in enumerate(declared):
            out.group_values[i, [vocabulary[v] for v in values]] = True
    out.levels, out.leaf_cache, out.cache = {}, {}, {}
    out.members, out.offsets = evals, offsets
    return out


def leaf_level(out, kind, fits):
    """(the source-reading level of a tree kind over the members `fits`, the first node of each of them)."""
    where = tuple(ev.index for ev in fits)
    if kind not in out.levels:
        parts = [ev.tree(kind)[0] for ev in fits]
        reads = np.cumsum([0] + [len(p.tiles) for p in parts])
        at = {id(ev): o for ev, o in zip(out.members, out.offsets)}
        share = lambda name, unit: np.concatenate([np.broadcast_to(getattr(p, name) / getattr(ev.grid, unit), (p.count,))
                                                   for p, ev in zip(parts, fits)])
        level = Level(parts[0].role, range(sum(p.count for p in parts)), parent=None, cells=None,
                      key_cells=share('key_cells', 'key_units'), time_cells=share('time_cells', 'time_atoms'),
                      tiles=np.concatenate([p.tiles + at[id(ev)] for p, ev in zip(parts, fits)]),
                      starts=np.concatenate([p.starts + o for p, o in zip(parts, reads)]))
        out.levels[kind] = level, np.cumsum([0] + [p.count for p in parts]), where
    if out.levels[kind][2] != where:
        raise ValueError('plans of one tree kind over different layouts')
    return out.levels[kind][:2]


def _cut(value, total, a, b):
    if isinstance(value, np.ndarray) and value.ndim:
        if value.shape != (total,):
            raise ValueError('a stage value that is not per node')
        return value[a:b]
    if isinstance(value, tuple):
        return tuple(_cut(v, total, a, b) for v in value)
    return value


def fill(planner, family):
    """Price the source-reading stages of the family's layouts and keep each layout's part with the layout."""
    from . import model_enum as me
    from .pipeline import PlanArrays
    if any(op.kind == 'transition' for op in planner.condition.query.ops):
        return                      # a transition also reads the previous object of each tile
    groups = {}
    for index in family.members:
        ev = planner.evals[index]
        groups.setdefault(contract(planner, ev), []).append(ev)
    for evals in groups.values():
        if len(evals) < 2:
            continue
        stages = {}                 # leaf key -> (a shape with it, the layouts that have it)
        for ev in evals:
            for shape in planner._layout_shapes(family, ev.index):
                if shape.witness:
                    continue
                try:
                    key = planner._leaf_key(planner._levels(family, ev, shape))
                except me.Unsupported:
                    continue
                found = stages.setdefault(key, (shape, []))[1]
                if not found or found[-1] is not ev:
                    found.append(ev)
        try:
            out = join(planner, evals)
        except ValueError:
            continue
        token = ('joined', id(family), evals[0].index)
        planner.evals[token] = out
        for key, (shape, fits) in stages.items():
            if len(fits) < 2:
                continue
            try:
                level, nodes = leaf_level(out, shape.kind, fits)
                plan = PlanArrays(token, shape, family, [level] + [None] * (len(shape.levels) - 1))
                costs, rules = planner._leaf_costs(plan, out)
                plan.cost, plan.rules = costs, rules
                work, outputs = planner._leaf_work(plan)
                total = level.count
                reads = np.concatenate((level.starts, [len(level.tiles)])).tolist()
                spans = list(zip(nodes[:-1].tolist(), nodes[1:].tolist()))
                # the work record of every layout is read for its floor, its cost only when the plan is evaluated: the
                # first layout's part is cut now, and shows that the stage can be cut
                a, b = spans[0]
                parts = [((cut_cost(costs[0], a, b, (reads[a], reads[b])), rules[0]) if i == 0
                          else Later(costs[0], a, b, (reads[a], reads[b]), rules[0]),
                          [{k: _cut(v, total, a, b) for k, v in work.items()}, _cut(outputs, total, a, b), None])
                         for i, (a, b) in enumerate(spans)]
            except (me.Unsupported, ValueError):
                continue            # the per-layout functions price this stage, or report why they cannot
            for ev, (cost, record) in zip(fits, parts):
                ev.cache[('leaf_costs',) + key] = cost
                ev.cache[('leaf_work',) + key] = record
        del planner.evals[token]


class Later:
    """The cost of one layout's part of a joined stage, cut out when it is first asked for (pipeline._leaf_costs)."""
    __slots__ = ('cost', 'a', 'b', 'reads', 'rule')

    def __init__(self, cost, a, b, reads, rule):
        self.cost, self.a, self.b, self.reads, self.rule = cost, a, b, reads, rule

    def now(self):
        return cut_cost(self.cost, self.a, self.b, self.reads), self.rule


def cut_cost(cost, a, b, reads=None):
    """The nodes a to b of a StageCost; `reads` are the positions, in read order, of the tiles those nodes read."""
    from . import model_enum as me
    n = cost.rows.shape

    def pick(value, name=None):
        if isinstance(value, me.StageCost):
            # inside a bundle: its leaves have one entry per tile, its reducer one per node
            if name == 'internal_leaves' and reads is not None:
                return cut_cost(value, *reads)
            if name == 'internal_root':
                return cut_cost(value, a, b)
            raise ValueError('an unknown stage inside a stage')
        if isinstance(value, np.ndarray) and value.ndim:
            if value.shape[:1] != n:
                raise ValueError('a stage estimate that is not per node')
            return value[a:b]
        return value
    parts = {name: getattr(cost, name) for name in me.StageCost.__dataclass_fields__}
    parts.update(kernel=tuple(pick(v) for v in cost.kernel), extra={k: pick(v, k) for k, v in cost.extra.items()})
    if 'plain_nodes' in parts['extra'] and not parts['extra']['plain_nodes'].any():
        del parts['extra']['plain_nodes']       # nodes of a single tile are in other layouts only
    return me.StageCost(**{name: value if name in ('kernel', 'extra') else pick(value) for name, value in parts.items()})
