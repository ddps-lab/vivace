"""Plan shapes of a layout family, derived once on its smallest layout.

`planner.compile_query` enumerates the plans of a layout over ownership trees.  Inside
one layout family (same ownership contract, same key/time split) the derivation
depends on the tile count only through the number of nodes: every plan is a tree kind
plus one (interface, actions) pair per tree level.  A shape records exactly that, so
the plans of every layout of the family are the shapes applied to the layout's grid.

Plans whose nodes of one level carry different (interface, actions) pairs are the
mixed representatives of `planner.representative_children`: all children but one use
one partial state and the remaining child the other, and which child is the odd one
is decided by the order of the children's fingerprints.  They are reported in
`Family.mixed` and not enumerated (see README: a mixed plan is priced between the
two uniform plans it is built from and needs both states admitted).
"""
from dataclasses import dataclass, field
from functools import cached_property

from .engine import engine
from .stages import Grid, known_tree


@dataclass(frozen=True)
class StageSig:
    """What every node of one tree level does: its outgoing interface and its actions."""
    interface: object
    actions: tuple
    reads: bool          # a source-reading node
    bundle: bool         # reads more than one tile (serial bundle)

    @cached_property
    def key(self):
        return (repr(self.interface), repr(self.actions), self.reads, self.bundle)


@dataclass
class Shape:
    kind: str                       # tree kind (the root node's name)
    levels: tuple                   # StageSig per level, source-reading level first
    internal: tuple | None = None   # (leaf StageSig, root StageSig) of a bundle's serial refinement
    internal_plan: object = None    # the representative bundle's serial refinement (engine plan)
    plan: object = None             # the representative layout's plan (reference only)
    witness: bool = False           # consumes a witness set (an earlier round)
    index: int = -1
    multi: bool = False             # a source-reading node reads several tiles
    delivery: str | None = None     # terminal_delivery.delivery_kind of the plan ('union', 'single_part' or None)

    @cached_property
    def key(self):
        return (self.kind, tuple(s.key for s in self.levels),
                None if self.internal is None else tuple(s.key for s in self.internal))

    @cached_property
    def leaf_key(self):
        """What the source-reading stage depends on within a layout (pipeline.Planner._leaf_key)."""
        return (self.kind, self.levels[0].key, None if self.internal is None else tuple(s.key for s in self.internal),
                len(self.levels) > 1)


@dataclass
class Family:
    key: tuple
    representative: str
    shapes: list
    mixed: list = field(default_factory=list)
    compilation: object = None
    seconds: float = 0.


def family_key(spec, sources, options):
    """Layouts that share a derivation: same ownership contract and key/time split."""
    grid = Grid(spec)
    contract = tuple(type(getattr(spec, name)).__name__ for name in
                     ('co_partition', 'key_range_ownership', 'key_buckets'))
    flags = (bool(spec.inputs), spec.contribution_partition, spec.universal_key_unit is not None,
             bool(spec.entity_partition), spec.partition_modulus > 0,
             spec.native_bucket_partition is not None, spec.native_hash_partition is not None)
    forms = tuple(sorted({(s.get('format'), s.get('read_mode'), bool(s.get('carry_sources')),
                           bool(s.get('prepared_events')), bool(s.get('forms')), bool(s.get('join_inputs')),
                           bool(s.get('row_group_range')), bool(s.get('schema_adapter')))
                          for s in sources.values()}))
    return (grid.family, contract, flags, forms, tuple(sorted((k, repr(v)) for k, v in options.items()
                                                              if k in ('observer_mode', 'read_bundle_sizes'))))


def shortened(spec, read_bundle_sizes=()):
    """The first time tiles of a layout of one key unit: as few as have every tree of the whole layout.

    The plan trees of such a layout treat its tiles alike, so the stages of the trees do not depend on how many there
    are, as long as there are several, and more than the smallest read bundle holds (the condition the representative
    of a family is chosen by).  A layout of another form is returned as it is.
    """
    from dataclasses import replace
    sizes = [n for n in read_bundle_sizes if n > 1]
    count = max(2, min(sizes) + 1 if sizes else 2)
    if (len(spec.keys) != 1 or len(spec.tiles) <= count or len(spec.cuts) != len(spec.tiles) + 1
            or any(tile.cells != frozenset({(spec.keys[0], t)}) for t, tile in enumerate(spec.tiles))):
        return spec
    return replace(spec, cuts=spec.cuts[:count + 1], tiles=spec.tiles[:count])


def _levels(plan):
    """Nodes of a plan by height above the source-reading level (uniform-depth trees only)."""
    levels = []

    def visit(node):
        height = 0 if not node.children else 1 + max(visit(c) for c in node.children)
        while len(levels) <= height:
            levels.append([])
        levels[height].append(node)
        return height
    visit(plan)
    return levels


def derive(query, spec, *, observer_mode='finite', read_bundle_sizes=(), template=None):
    """(compilation, shapes, mixed plans) of one representative layout.

    `template` is an earlier compilation of the same query and options: its analysis is
    reused (`planner.recompile_layout`), so the query is analyzed once per condition.
    """
    e = engine()
    if (template is not None and template.query == query and template.analysis.observer_mode == observer_mode
            and tuple(template.read_bundle_sizes) == tuple(sorted(set(read_bundle_sizes)))):
        comp = e.planner.recompile_layout(template, spec)
    else:
        comp = e.planner.compile_query(query, spec, observer_mode=observer_mode,
                                       read_bundle_sizes=read_bundle_sizes, earliest=True)
    shapes, mixed = [], []
    refinements, searched = {}, {}
    for plan in comp.plans:
        if not known_tree(plan.node):
            mixed.append((plan, 'unsupported_tree_kind'))
            continue
        levels = _levels(plan)
        sigs, uniform = [], True
        for nodes in levels:
            first = nodes[0]
            if any(n.interface != first.interface or n.actions != first.actions for n in nodes[1:]):
                uniform = False
                break
            sigs.append(StageSig(first.interface, first.actions, not first.children, len(first.sources) > 1))
        if not uniform:
            mixed.append((plan, 'mixed_level'))
            continue
        internal, inner = None, None
        leaf = levels[0][0]
        witness = any(a.rule == 'WITNESS' for sig in sigs for a in sig.actions)
        if witness:
            # a witness-round plan is not evaluated: no serial refinement is needed for it
            shapes.append(Shape(kind=plan.node, levels=tuple(sigs), plan=plan, witness=True, index=len(shapes)))
            continue
        if len(leaf.sources) > 1:
            # one serial refinement per distinct bundle stage (the engine keys it the same way)
            token = (plan.node, leaf.interface, leaf.actions)
            if token not in refinements:
                refinements[token] = e.planner.refine_source_bundle(comp, leaf, searched)
            inner = refinements[token]
            inner_levels = _levels(inner)
            if len(inner_levels) != 2 or len({(n.interface, n.actions) for n in inner_levels[0]}) != 1:
                mixed.append((plan, 'mixed_bundle_refinement'))
                continue
            a, b = inner_levels[0][0], inner_levels[1][0]
            internal = (StageSig(a.interface, a.actions, True, False), StageSig(b.interface, b.actions, False, False))
        shapes.append(Shape(kind=plan.node, levels=tuple(sigs), internal=internal, internal_plan=inner,
                            plan=plan, witness=False, index=len(shapes), multi=len(leaf.sources) > 1,
                            delivery=e.terminal_delivery.delivery_kind(query, spec, plan)))
    return comp, shapes, mixed
