"""Composition of local rules over ownership trees; no query-specific templates."""

from __future__ import annotations
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import product
from functools import cached_property

from .algebra import F, Query, Summary, NotAdmitted, infer, keeps_repr, raw_inputs_of
from .analysis import Analysis, analyze
from .co_partition import CoPartition, certified_joins
from .broadcast_join import BroadcastCoPartition
from .key_exchange import RangeCoPartition
from .key_ranges import KeyRangeOwnership
from .key_buckets import KeyBuckets


@dataclass(frozen=True)
class Tile:
    name: str
    cells: frozenset[tuple[str, int]]


@dataclass(frozen=True)
class Layout:
    keys: tuple[str, ...]
    cuts: tuple[F, ...]
    tiles: tuple[Tile, ...]
    snapshot: str = "reference-v1"
    entity_partition: tuple[tuple[str, str], ...] = ()
    partition_modulus: int = 0
    entity_count: int = 0
    universal_key_unit: str | None = None
    contribution_partition: bool = False
    native_bucket_partition: tuple[str, int, int] | None = None
    native_hash_partition: (
        tuple[tuple[str, ...], tuple[tuple[str, str], ...], int] | None
    ) = None
    # Names of join inputs stored under the same key/time ownership as the
    # history, so every tile holds each input's rows for exactly its cells.
    inputs: tuple[str, ...] = ()
    co_partition: CoPartition | RangeCoPartition | BroadcastCoPartition | None = None
    key_range_ownership: KeyRangeOwnership | None = None
    # Reducer cells of a time-to-key exchange: bucket x time tile, each published by the producer of its
    # time tile (bucket_exchange).
    key_buckets: KeyBuckets | None = None

    @cached_property
    def entity_map(self):
        return dict(self.entity_partition)

    def unit_of(self, key, owner_unit=None, *, values=None, relation='history'):
        if self.key_buckets is not None:
            if owner_unit is not None:
                raise NotAdmitted('OWNERSHIP', 'Key buckets have no row-owner annotation')
            return self.key_buckets.unit_of(key)
        if self.key_range_ownership is not None:
            if owner_unit is not None:
                raise NotAdmitted('OWNERSHIP', 'Key ranges have no row-owner annotation')
            return self.key_range_ownership.unit_of(key)
        if self.co_partition is not None:
            if owner_unit is not None:
                raise NotAdmitted('OWNERSHIP', 'Hash field owners have no row-owner annotation')
            return self.co_partition.unit_of({'key': key, **(values or {})}, relation)
        if self.native_hash_partition is not None:
            import json

            columns, constants, modulus = self.native_hash_partition
            values = {**dict(constants), **json.loads(key)}
            if owner_unit is not None:
                raise NotAdmitted(
                    "OWNERSHIP", "Hash key owners have no row-owner annotation"
                )
            text = "\x1f".join(str(values[c]) for c in columns)
            return f"b{int.from_bytes(sha256(text.encode()).digest()[:8], 'big') % modulus}"
        if self.native_bucket_partition is not None:
            import json

            column, modulus, parts = self.native_bucket_partition
            try:
                number = int(json.loads(key)[column])
            except (ValueError, TypeError, KeyError):
                raise NotAdmitted(
                    "OWNERSHIP", "Native bucket key is not an integer primary key"
                ) from None
            if owner_unit is not None:
                raise NotAdmitted(
                    "OWNERSHIP", "Key buckets have no row-owner annotation"
                )
            return f"b{(number % modulus) * parts // modulus}"
        if self.contribution_partition:
            if owner_unit not in self.keys:
                raise NotAdmitted(
                    "OWNERSHIP", "A contribution partition requires its row owner"
                )
            return owner_unit
        if owner_unit is not None:
            raise NotAdmitted(
                "OWNERSHIP", "Row owner annotations require a contribution partition"
            )
        if self.universal_key_unit is not None:
            return self.universal_key_unit
        if self.partition_modulus:
            if not key.isdigit() or not 0 <= int(key) < self.entity_count:
                raise NotAdmitted(
                    "OWNERSHIP", "Entity id is outside the input manifest"
                )
            return f"b{int(key) % self.partition_modulus}"
        return self.entity_map.get(key, key)

    @property
    def universe(self):
        return frozenset((k, t) for k in self.keys for t in range(len(self.cuts) - 1))

    def validate(self):
        if self.key_buckets is not None:
            if not isinstance(self.key_buckets, KeyBuckets):
                raise NotAdmitted('OWNERSHIP', 'Invalid key-bucket contract')
            self.key_buckets.validate(self.keys)
            if (self.inputs or self.key_range_ownership is not None or self.co_partition is not None
                    or self.native_hash_partition is not None or self.native_bucket_partition is not None
                    or self.universal_key_unit is not None or self.contribution_partition
                    or self.entity_partition or self.partition_modulus):
                raise NotAdmitted('OWNERSHIP', 'Use one physical ownership contract')
        if self.key_range_ownership is not None:
            if not isinstance(self.key_range_ownership, KeyRangeOwnership):
                raise NotAdmitted('OWNERSHIP', 'Invalid native key-range contract')
            self.key_range_ownership.validate(self.keys)
            if self.inputs:
                raise NotAdmitted('SOURCE_OWNERSHIP', 'Key ranges certify one history relation, not join colocation')
            if (self.co_partition is not None or self.native_hash_partition is not None
                    or self.native_bucket_partition is not None or self.universal_key_unit is not None
                    or self.contribution_partition or self.entity_partition or self.partition_modulus):
                raise NotAdmitted('OWNERSHIP', 'Use one physical ownership contract')
        if self.co_partition is not None:
            self.co_partition.validate(self.keys, self.inputs)
            if (self.native_hash_partition is not None or self.native_bucket_partition is not None
                    or self.universal_key_unit is not None or self.contribution_partition
                    or self.entity_partition or self.partition_modulus):
                raise NotAdmitted('CO_PARTITION', 'Use one physical ownership contract')
        if self.native_hash_partition is not None:
            columns, constants, modulus = self.native_hash_partition
            if (
                not columns
                or len(set(columns)) != len(columns)
                or not isinstance(modulus, int)
                or isinstance(modulus, bool)
                or modulus < 1
                or self.keys != tuple(f"b{i}" for i in range(modulus))
                or self.native_bucket_partition is not None
                or self.universal_key_unit is not None
                or self.contribution_partition
                or self.entity_partition
                or self.partition_modulus
                or not set(dict(constants)) <= set(columns)
            ):
                raise NotAdmitted("OWNERSHIP", "Invalid native hash partition")
        if self.native_bucket_partition is not None:
            column, modulus, parts = self.native_bucket_partition
            if (
                not column
                or not isinstance(modulus, int)
                or not isinstance(parts, int)
                or isinstance(modulus, bool)
                or isinstance(parts, bool)
                or not 1 <= parts <= modulus
                or self.keys != tuple(f"b{i}" for i in range(parts))
                or self.universal_key_unit is not None
                or self.contribution_partition
                or self.partition_modulus
                or self.entity_partition
            ):
                raise NotAdmitted("OWNERSHIP", "Invalid native PK bucket partition")
        if self.contribution_partition and (
            self.universal_key_unit is not None
            or self.entity_partition
            or self.partition_modulus
        ):
            raise NotAdmitted(
                "OWNERSHIP", "Contribution ownership does not assert key affinity"
            )
        if self.universal_key_unit is not None and (
            self.keys != (self.universal_key_unit,)
            or self.entity_partition
            or self.partition_modulus
        ):
            raise NotAdmitted(
                "OWNERSHIP", "Universal key ownership uses one unsplit key unit"
            )
        if any(not isinstance(t, (F, int)) or isinstance(t, bool) for t in self.cuts):
            raise NotAdmitted("LAYOUT", "Time cuts must be exact rationals")
        if any(not isinstance(n, str) or not n for n in self.inputs) or len(
            set(self.inputs)
        ) != len(self.inputs):
            raise NotAdmitted("LAYOUT", "Co-located inputs need distinct names")
        if any(not isinstance(k, str) for k in self.keys) or len(set(self.keys)) != len(
            self.keys
        ):
            raise NotAdmitted("LAYOUT", "Need unique declared key units")
        if len(self.entity_map) != len(self.entity_partition) or not set(
            self.entity_map.values()
        ) <= set(self.keys):
            raise NotAdmitted(
                "LAYOUT", "Entity partition does not match declared units"
            )
        if len(self.cuts) < 2 or any(a >= b for a, b in zip(self.cuts, self.cuts[1:])):
            raise NotAdmitted("LAYOUT", "Need increasing time cuts")
        seen = set()
        names = set()
        for tile in self.tiles:
            if (
                tile.name in names
                or (not tile.cells and self.keys)
                or seen & tile.cells
            ):
                raise NotAdmitted(
                    "OWNERSHIP", "Duplicate name/contribution or empty tile"
                )
            names.add(tile.name)
            seen.update(tile.cells)
        if seen != self.universe:
            raise NotAdmitted(
                "OWNERSHIP", "Tiles must cover exactly the declared key/time domain"
            )
        if not self.keys and len(self.tiles) != 1:
            raise NotAdmitted("LAYOUT", "Empty input has one identity producer")


def layout(keys, cuts, mode="TK", shards=2):
    cuts = tuple(cuts)
    if (
        not isinstance(shards, int)
        or isinstance(shards, bool)
        or shards < 1
        or any(not isinstance(t, (F, int)) or isinstance(t, bool) for t in cuts)
    ):
        raise NotAdmitted(
            "LAYOUT", "Positive shard count and exact rational cuts required"
        )
    keys, cuts = tuple(keys), tuple(F(t) for t in cuts)
    if not keys:
        result = Layout((), cuts, (Tile("empty", frozenset()),))
        result.validate()
        return result
    if mode not in ("T", "K", "TK"):
        raise NotAdmitted("LAYOUT", f"No ownership certificate for {mode}")
    key_parts = (
        [keys]
        if mode == "T"
        else [keys[s::shards] for s in range(min(shards, len(keys)))]
    )
    time_parts = (
        [tuple(range(len(cuts) - 1))]
        if mode == "K"
        else [(t,) for t in range(len(cuts) - 1)]
    )
    tiles = tuple(
        Tile(f"t{i}k{j}", frozenset(product(ks, ts)))
        for i, ts in enumerate(time_parts)
        for j, ks in enumerate(key_parts)
    )
    result = Layout(keys, cuts, tiles)
    result.validate()
    return result


@dataclass(frozen=True)
class Tree:
    name: str
    cells: frozenset
    children: tuple[Tree, ...] = ()
    sources: tuple[str, ...] = ()


def trees(spec, read_bundle_sizes=()):
    leaves = tuple(Tree(t.name, t.cells, sources=(t.name,)) for t in spec.tiles)
    yield Tree("direct", spec.universe, leaves)
    for axis, coordinate in (("time_first", 1), ("key_first", 0)):
        groups = {}
        for leaf in leaves:
            key = tuple(sorted({c[coordinate] for c in leaf.cells}))
            groups.setdefault(key, []).append(leaf)
        branches = tuple(
            Tree(f"{axis}/{i}", frozenset().union(*(t.cells for t in ts)), tuple(ts))
            for i, ts in enumerate(groups.values())
        )
        yield Tree(axis, spec.universe, branches)
        bundled = tuple(
            Tree(
                f"read_{axis}/{i}",
                frozenset().union(*(t.cells for t in ts)),
                sources=tuple(t.name for t in ts),
            )
            for i, ts in enumerate(groups.values())
        )
        yield Tree("read_" + axis, spec.universe, bundled)
    yield Tree("read_all", spec.universe, sources=tuple(t.name for t in spec.tiles))
    for size in read_bundle_sizes:
        if size >= len(leaves):
            continue  # read_all already covers the single-bundle case.
        branches = tuple(Tree(f'read_bundle_{size}/{i // size}',
            frozenset().union(*(leaf.cells for leaf in leaves[i:i + size])),
            sources=tuple(leaf.name for leaf in leaves[i:i + size]))
            for i in range(0, len(leaves), size))
        yield Tree(f'read_bundle_{size}', spec.universe, branches)


def projection(cells, consumed):
    return frozenset(
        (None if "K" in consumed else k, None if "T" in consumed else t)
        for k, t in cells
    )


def disjoint_outputs(children, consumed):
    seen = set()
    for child in children:
        domain = projection(child.cells, consumed)
        if seen & domain:
            return False
        seen.update(domain)
    return True


def missing_axes(cells, axes, spec):
    # A partial tile usually cannot cover the product. Reject an impossible
    # cardinality before constructing it, keeping the full membership test
    # when the size matches.
    missing = set()
    if "K" in axes:
        times = {t for _, t in cells}
        if len(spec.keys) * len(times) != len(cells) or frozenset(product(spec.keys, times)) != cells:
            missing.add("K")
    if "T" in axes:
        keys = {k for k, _ in cells}
        windows = range(len(spec.cuts) - 1)
        if len(keys) * len(windows) != len(cells) or frozenset(product(keys, windows)) != cells:
            missing.add("T")
    return frozenset(missing)


def summary_axes(summary, needs):
    return frozenset().union(*needs[summary.at : summary.end])


DEFERRABLE_PAST = frozenset(("map", "select", "extend", "project", "aligned_join"))


def gate_deferrable(query, i):
    """A gate at i may be applied after every later operator.

    The gate keeps whole identities, so it commutes with pointwise steps that
    retain its key field, with co-located joins (left payload retained), and
    with aggregates grouped by the same non-global field. A by-all aggregate
    emits a NULL/zero row even for empty input, so filtering its output cannot
    replace filtering its input. Any other later operator would observe rows
    the gate removes.
    """
    gate = query.ops[i]
    for op in query.ops[i + 1 :]:
        if op.kind in DEFERRABLE_PAST:
            if op.kind == "project" and gate.by != "all" and gate.by not in op.columns:
                return False
            if op.kind == "aligned_join" and gate.by != "all" and op.columns[3] != gate.by:
                return False
            continue
        if op.kind in ("at", "fold", "reduce") and op.by == gate.by:
            if op.by == "all":
                return False
            continue
        return False
    return True


def deferred_axes(interface, needs):
    return frozenset().union(*(needs[j] for j in interface.deferred)) if interface.deferred else frozenset()


def settled_axes(query, interface, cells, needs, spec):
    """Axes of identity gates a published witness set decided for `cells`.

    An interface past a gate that is neither deferred nor complete in `cells`
    was reached by membership in the gate's completed witness set (WITNESS),
    so the gated rows stay local to their cells, as a selection's do."""
    before = interface.summary.at if interface.summary else interface.prefix
    axes = frozenset()
    for j in range(before):
        if (
            query.ops[j].kind == "gate"
            and j not in interface.deferred
            and missing_axes(cells, needs[j], spec)
        ):
            axes |= needs[j]
    return axes


def merge_consumed(query, interface, schemas, needs, children_cells, spec):
    """Axes a union of the children's outputs at `interface` must keep disjoint."""
    before = interface.summary.at if interface.summary else interface.prefix
    settled = [settled_axes(query, interface, cells, needs, spec) for cells in children_cells]
    settled = frozenset.intersection(*settled) if settled else frozenset()
    return schemas[before].consumed - deferred_axes(interface, needs) - settled


def contextual_infer(query, spec):
    schemas, needs = infer(query, co_located_joins=certified_joins(query, spec.co_partition),
                           key_partitioned=spec.co_partition is None)
    # A derived identity can gather several physical source keys. Until K
    # has completed, its single-valued projection has no key-affinity proof.
    needs = tuple(n | {'K'} if op.kind == 'transition' and schemas[i].identity != 'key'
                  and 'K' not in schemas[i].consumed else n for i,(op,n) in enumerate(zip(query.ops,needs)))
    if spec.contribution_partition:
        needs = tuple(
            n | {"K"}
            if op.kind in ("at", "fold", "reduce", "rank", "gate", "aligned_join", "transition")
            else n
            for op, n in zip(query.ops, needs)
        )
    return schemas, needs


def join_obstacle(plan, op, spec, query, required):
    """Why a co-located join cannot run at this plan node, or None.

    Both operands must be complete inside the node's cells. The layout must
    declare every raw input the join reads (directly or through derived
    inputs) under the same ownership; a node then holds the join input for
    exactly its cells, whether it reads one tile or the union of its
    children's tiles. Merged nodes read the union themselves, so the join
    stays exact at the price of fan-out for the operands it re-reads.
    """
    if not op.columns or not raw_inputs_of(query, op.columns[0]) <= set(spec.inputs):
        return "The layout does not co-locate this join input"
    # Infer keeps the logical K requirement by default. The physical contract
    # discharges it only for matching, unchanged fields on both raw inputs.
    if plan.interface.prefix in certified_joins(query, spec.co_partition):
        required = required - {'K'}
    # A bin may carry partial state across time, but it must first have the
    # key scope required to find every match. Reuse the algebra's requirement
    # for both COMPLETE and LIFT; FINALIZE checks the remaining time axis.
    if missing_axes(plan.cells, required - {"T"}, spec):
        return "Join matching requires complete key ownership"
    return None


def representative_children(options, earliest=False):
    """Compose early/deferred representatives without a source-count product.

    The retained objective is additive scheduling score, keyed by the union of
    actual encoding choices. This is the same representative search criterion
    as retain(), not a claim of globally optimal physical cost. With
    `earliest`, only the prefix that computes earliest stays of those with the
    same choices.
    """
    if isinstance(options, (list, tuple)) and all(
        isinstance(group, (list, tuple)) and len(group) == 1 for group in options
    ):
        yield tuple(group[0] for group in options)
        return
    # Keep the precomputed sort key with each retained prefix.
    states = {frozenset(): [(0, (), ())]}
    for choices in options:
        following = {}
        for signature, prefixes in states.items():
            for score, prints, prefix in prefixes:
                for child in choices:
                    key = signature | child.state_choices
                    group = following.setdefault(key, [])
                    held = (score + child.schedule_score, prints + (child.fingerprint,), prefix + (child,))
                    if earliest:
                        if not group or held[:2] > group[0][:2]:
                            group[:] = [held]
                        continue
                    group.append(held)
                    group.sort(key=lambda held: held[:2])
                    if len(group) > 2:
                        group[:] = [group[0], group[-1]]
        states = following
    for representatives in states.values():
        for _, _, prefix in representatives:
            yield prefix


@keeps_repr
@dataclass(frozen=True)
class Interface:
    prefix: int
    summary: Summary | None = None
    # Period existence gates whose key filter is still pending: the relation
    # is a superset of the gated relation and the message carries the
    # witness keys found so far. Omitted from the repr when empty so that
    # plans without deferral keep their recorded identity.
    deferred: tuple[int, ...] = ()

    def __repr__(self):
        base = f"Interface(prefix={self.prefix!r}, summary={self.summary!r}"
        return base + (f", deferred={self.deferred!r})" if self.deferred else ")")


@keeps_repr
@dataclass(frozen=True)
class Action:
    rule: str
    at: int = 0
    summary: Summary | None = None


def own_choices(actions):
    """The states that `actions` lift into, as (position, text) pairs."""
    return frozenset((a.summary.at, repr(a.summary)) for a in actions if a.rule == "LIFT")


@dataclass(frozen=True)
class Plan:
    node: str
    cells: frozenset
    interface: Interface
    children: tuple[Plan, ...] = ()
    actions: tuple[Action, ...] = ()
    schedule_score: int = 0
    sources: tuple[str, ...] = ()

    @cached_property
    def compression(self):
        own = {
            a.summary.representation
            for a in self.actions
            if a.summary and a.summary.representation != "full"
        }
        return frozenset(own).union(*(c.compression for c in self.children))

    @cached_property
    def state_coarseness(self):
        """How much continuation the boundary states have absorbed.

        A summary through a later position is a function of one through an
        earlier position followed by the continuation, and a derived state is
        a function of the registered full state. More absorbed operators and
        more derived states therefore carry no more information across the
        boundary."""
        lifts = [a.summary for a in self.actions if a.rule == "LIFT"]
        own = (
            sum(s.end - s.at for s in lifts),
            sum(s.representation != "full" for s in lifts),
        )
        for c in self.children:
            own = tuple(x + y for x, y in zip(own, c.state_coarseness))
        return own

    @cached_property
    def state_choices(self):
        return own_choices(self.actions).union(*(c.state_choices for c in self.children))

    def wire(self):
        return {
            "node": self.node,
            "source_objects": list(self.sources),
            "coverage": sorted(self.cells),
            "prefix": self.interface.prefix,
            "summary": repr(self.interface.summary) if self.interface.summary else None,
            "actions": [
                {
                    "rule": a.rule,
                    "at": a.at,
                    "summary": repr(a.summary) if a.summary else None,
                }
                for a in self.actions
            ],
            "children": [c.wire() for c in self.children],
        }

    @cached_property
    def fingerprint(self):
        local = (
            self.node,
            self.sources,
            tuple(sorted(self.cells)),
            self.interface,
            self.actions,
            tuple(c.fingerprint for c in self.children),
        )
        return sha256(repr(local).encode()).hexdigest()[:12]


@dataclass
class Compilation:
    query: Query
    layout: Layout
    plans: list[Plan]
    diagnostics: list[dict]
    analysis: Analysis
    # Gate positions whose completed witness set a separate plan may publish
    # (WITNESS), and the sets supplied at run time (side_witness).
    witness_rounds: bool = False
    witness_sets: dict = field(default_factory=dict)
    read_bundle_sizes: tuple[int, ...] = ()
    earliest: bool = False          # the search kept only the plan that computes earliest

    def explain(self):
        from .kernels import query_id

        schemas, needs = contextual_infer(self.query, self.layout)
        # Backward field demand is semantic, not a claim of physical column IO
        # pushdown. Keeping an output value through Select differs from Map.
        demands = self.analysis.live
        operators = []
        for i, op in enumerate(self.query.ops):
            choices = self.analysis.summaries[i]
            operators.append(
                {
                    "position": i,
                    "operator": repr(op),
                    "input_kind": schemas[i].kind,
                    "output_kind": schemas[i + 1].kind,
                    "completion_axes": sorted(needs[i]),
                    "required_input_fields": sorted(demands[i]),
                    "required_output_fields": sorted(demands[i + 1]),
                    "sufficient_states": [
                        {
                            "representation": s.representation,
                            "fields": s.fields(self.query),
                            "covers_through_prefix": s.end,
                            "completion_axes": sorted(summary_axes(s, needs)),
                        }
                        for s in choices
                    ],
                }
            )
        return {
            "query_id": query_id(self.query),
            "operators": operators,
            "plans": [{"id": p.fingerprint, **p.wire()} for p in self.plans],
            "rejected_local_transforms": self.diagnostics,
            "observation_analysis": self.analysis.decisions,
            **({"boundary_preconditions": self.analysis.boundary_demands}
               if self.analysis.boundary_demands else {}),
            "search_scope": "direct/time/key reducer hierarchies plus time/key/all source read bundles; early/late representatives per encoding; no global cost optimum claim",
        }


def preferred_plan(plans, *, estimates=None, memory_limit_bytes=5120*1024**2):
    """Structural compatibility policy of the common selector.

    Bare plans carry no resource prediction. Execution entrypoints pass costed
    candidates; callers with estimates can use this same policy with a limit.
    """
    from .selection import preferred
    return preferred(plans, estimates=estimates, memory_limit_bytes=memory_limit_bytes)


def compile_query(
    query, spec, *, observation_aware=True, observer_mode="finite", witness_rounds=True, read_bundle_sizes=(),
    ignore_completion=False, tree_names=None, earliest=False,
):
    """`witness_rounds` admits plans that consume a gate's completed witness
    set from a separate plan (one more round; see side_witness). It adds
    candidates only where a gate can neither complete nor defer; turning it off
    keeps every plan to one round.

    `tree_names` limits the search to the named trees of the layout (`trees`),
    for a caller that reads the plans of those trees only; the plans of a tree
    do not depend on which other trees are searched.

    `earliest` keeps one plan of those with the same interface and state
    choices at a node, the one that computes earliest, where the search
    otherwise keeps the latest beside it. The client searches this way:
    the selections of all measured conditions are the same."""
    if any(type(n) is not int or n < 2 for n in read_bundle_sizes):
        raise NotAdmitted('SOURCE_BUNDLE', 'Read bundle sizes must be integers at least two')
    sizes = tuple(sorted(set(read_bundle_sizes)))
    forest = trees(spec, sizes)
    if tree_names is not None:
        forest = tuple(t for t in forest if t.name in tree_names)
        if {t.name for t in forest} != set(tree_names):
            raise NotAdmitted('TREE', 'The layout has no tree of a requested name')
    result = _compile_trees(
        query,
        spec,
        analyze(query, enabled=observation_aware, observer_mode=observer_mode,
                ignore_completion=ignore_completion),
        forest,
        Interface(len(query.ops)),
        witness_rounds=witness_rounds,
        earliest=earliest,
    )
    result.read_bundle_sizes = sizes
    return result


def recompile_layout(compilation, spec):
    """Keep the caller's analysis and witness policy when refining ownership."""
    if spec == compilation.layout:
        return compilation
    result = _compile_trees(
        compilation.query, spec, compilation.analysis, trees(spec, compilation.read_bundle_sizes),
        Interface(len(compilation.query.ops)), witness_rounds=compilation.witness_rounds, earliest=compilation.earliest,
    )
    result.read_bundle_sizes = compilation.read_bundle_sizes
    return result


def _same_schedule(a, b):
    """Whether two plans of one node with one interface are the same plan (their fingerprints are equal).

    The node, its cells, its sources and the interface are shared, so the actions and the children decide. The
    children of a node come from the children's own tables: a different child is a different plan."""
    return (a.actions == b.actions and len(a.children) == len(b.children)
            and all(x is y or x.fingerprint == y.fingerprint for x, y in zip(a.children, b.children)))


def _in_schedule_order(plans):
    """The plans by schedule score, equal scores by fingerprint. A fingerprint is a digest over the plan's whole
    tree, made only where a score is shared."""
    plans.sort(key=lambda p: p.schedule_score)
    if all(a.schedule_score != b.schedule_score for a, b in zip(plans, plans[1:])):
        return plans
    plans.sort(key=lambda p: (p.schedule_score, p.fingerprint))
    return plans


def _compile_trees(query, spec, analysis, forest, target, *, witness_rounds=False, earliest=False):
    tables, diagnostics = _search_trees(query, spec, analysis, forest, witness_rounds=witness_rounds, earliest=earliest)
    candidates = [plan for table in tables for plan in table.get(target, [])]
    if not candidates:
        raise NotAdmitted(
            "NO_ADMITTED_PLAN", "No proof derivation in the enumerated hierarchies"
        )
    return Compilation(
        query, spec, candidates, diagnostics, analysis, witness_rounds, earliest=earliest
    )


def _search_trees(query, spec, analysis, forest, *, witness_rounds=False, earliest=False):
    """({interface: retained plans of the root} for every tree of the forest, the diagnostics of the search)."""
    spec.validate()
    schemas, needs = contextual_infer(query, spec)
    if analysis.ignore_completion:
        needs = tuple(frozenset() for _ in needs)
    diagnostics = {}

    def retain(table, plan):
        # Bound the search explicitly using structural early/deferred schedules.
        # This is representative candidate generation, not cost-based pruning.
        # Preserve each logical aggregate's encoding independently. A suffix
        # projection must not evict a useful projection at an earlier boundary.
        groups = table.setdefault(plan.interface, {})
        ps = groups.setdefault(plan.state_choices, [])
        if any(_same_schedule(p, plan) for p in ps):
            return
        ps.append(plan)
        if len(ps) > 1:
            _in_schedule_order(ps)
            del ps[0 if earliest else 1:-1]     # the last computes earliest; the first, the latest schedule, stays beside it

    def retained(table):
        """{interface: its plans, group by group in the order the groups appeared}"""
        return {interface: [p for ps in groups.values() for p in ps] for interface, groups in table.items()}

    def after(plan, interface, action, depth):
        return Plan(plan.node, plan.cells, interface, plan.children, plan.actions + (action,),
                    plan.schedule_score + depth, plan.sources)

    def advance(first, depth, notes):
        """`first` and every plan that further steps at its node make of it, each before those made of it."""
        found, pending = [], [first]
        while pending:
            plan = pending.pop()
            found.append(plan)
            following = successors(plan, depth, notes)
            if following:
                pending.extend(reversed(following) if len(following) > 1 else following)
        return found

    def successors(plan, depth, notes):
        state = plan.interface
        for j in state.deferred:
            if not missing_axes(plan.cells, needs[j], spec):
                return [after(plan, replace(state, deferred=tuple(d for d in state.deferred if d != j)), Action("APPLY", j), depth)]
        if state.summary:
            summary = state.summary
            missing = missing_axes(plan.cells, summary_axes(summary, needs), spec)
            if missing:
                key = (plan.node, summary.at, summary.representation)
                notes[key] = {
                    "node": plan.node,
                    "position": summary.at,
                    "attempt": "finalize " + summary.representation,
                    "missing_axes": sorted(missing),
                    "reason": "Required ownership scope is not certified here; retain sufficient state. This check does not inspect values or prove impossibility",
                    "classification": "unproved transform under this contract; not query impossibility",
                }
                return
            return [after(plan, Interface(summary.end, deferred=state.deferred), Action("FINALIZE", summary.at, summary), depth)]
        i = state.prefix
        if i == len(query.ops):
            return
        op = query.ops[i]
        if op.kind in ("map", "select", "extend", "project"):
            return [after(plan, Interface(i + 1, deferred=state.deferred), Action("POINTWISE", i), depth)]
        elif op.kind == "transition":
            from .transitions import boundary_obstacle
            obstacle = boundary_obstacle(query, spec, plan, i)
            if missing_axes(plan.cells, needs[i], spec) or obstacle:
                notes[(plan.node, i, op.kind)] = {
                    "node": plan.node, "position": i, "attempt": "transition left limit",
                    "reason": obstacle or "Key contribution scope is incomplete",
                    "classification": "boundary precondition unavailable at this node"}
                return
            return [after(plan, Interface(i + 1, deferred=state.deferred), Action("TRANSITION", i), depth)]
        elif op.kind == "aligned_join" and not op.aggregate:
            missing = missing_axes(plan.cells, needs[i], spec)
            obstacle = join_obstacle(plan, op, spec, query, needs[i])
            if missing or obstacle:
                notes[(plan.node, i, op.kind)] = {
                    "node": plan.node,
                    "position": i,
                    "attempt": "co-locate join inputs",
                    "missing_axes": sorted(missing),
                    "reason": obstacle
                    or "Both join operands must be complete in the same ownership cell",
                    "classification": "unproved transform under this contract; not query impossibility",
                }
                return
            return [after(plan, Interface(i + 1, deferred=state.deferred), Action("COMPLETE", i), depth)]
        elif op.kind in ("lookup", "gate"):
            missing = missing_axes(plan.cells, needs[i], spec)
            if missing and op.kind == "gate" and gate_deferrable(query, i):
                return [after(plan, Interface(i + 1, deferred=state.deferred + (i,)), Action("DEFER", i), depth)]
            if missing and op.kind == "gate" and witness_rounds and op.by != "all":
                # A later operator observes the rows the gate removes, so the
                # decision cannot wait; a separate plan completes it over the
                # whole scope first, and membership in it is row-local here.
                return [after(plan, Interface(i + 1, deferred=state.deferred), Action("WITNESS", i), depth)]
            if missing:
                notes[(plan.node, i, op.kind)] = {
                    "node": plan.node,
                    "position": i,
                    "attempt": "complete reference lookup"
                    if op.kind == "lookup"
                    else "complete period existence gate",
                    "missing_axes": sorted(missing),
                    "reason": "Reference presence is unknown until its key scope completes"
                    if op.kind == "lookup"
                    else "Gate witnesses must cover the full requested period and contribution scope",
                    "classification": "unproved transform under this contract; not query impossibility",
                }
                return
            return [after(plan, Interface(i + 1, deferred=state.deferred), Action("COMPLETE", i), depth)]
        else:
            if op.kind == "aligned_join":
                obstacle = join_obstacle(plan, op, spec, query, needs[i])
                if obstacle:
                    notes[(plan.node, i, op.kind)] = {
                        "node": plan.node,
                        "position": i,
                        "attempt": "co-locate join inputs",
                        "missing_axes": [],
                        "reason": obstacle,
                        "classification": "unproved transform under this contract; not query impossibility",
                    }
                    return
            return [after(plan, Interface(summary.end, summary, deferred=state.deferred), Action("LIFT", i, summary), depth)
                    for summary in analysis.summaries[i]]

    # For this query and layout, advance reads the initial interface and
    # which axes are complete. Transitions also inspect the left boundary,
    # so they keep the per-node derivation. A cache entry contains actions
    # and relative scores, never a different owner's children or sources.
    reusable = not any(op.kind == "transition" for op in query.ops)
    extensions = {}
    leaves = {}

    def steps(seed, depth):
        if not reusable or depth == 0:
            yield from advance(seed, depth, diagnostics)
            return
        scope = (depth, seed.interface, seed.actions, missing_axes(seed.cells, ("K", "T"), spec))
        if scope not in extensions:
            notes = {}
            plans = advance(seed, depth, notes)
            extensions[scope] = (tuple((p.interface, p.actions, p.schedule_score - seed.schedule_score, own_choices(p.actions))
                                       for p in plans[1:]), notes)
            diagnostics.update(notes)
            yield from plans
            return
        tail, notes = extensions[scope]
        for (_, i, kind), info in notes.items():
            diagnostics[(seed.node, i, kind)] = {**info, "node": seed.node, "missing_axes": info["missing_axes"].copy()}
        yield seed
        below = frozenset().union(*(c.state_choices for c in seed.children))
        for interface, actions, score, own in tail:
            plan = Plan(seed.node, seed.cells, interface, seed.children, actions,
                        seed.schedule_score + score, seed.sources)
            plan.__dict__['state_choices'] = own | below if below else own      # (the property, from the shared actions)
            yield plan

    def visit(tree, depth):
        result = {}
        if not tree.children:
            # Time-first and key-first trees can share an identical leaf.
            # Ranking uses the node's own fingerprint and scheduling depth.
            # Only the original tiles under intermediate merges recur.
            # Retaining every bundled reader until the forest is exhausted
            # would also extend the lifetime of all its rejected schedules.
            key = (tree, depth) if depth > 1 and len(tree.sources) == 1 else None
            if key is not None and key in leaves:
                return leaves[key]
            seed = Plan(tree.name, tree.cells, Interface(0), actions=(Action("READ"),), sources=tree.sources)
            for plan in steps(seed, depth):
                retain(result, plan)
            result = retained(result)
            if key is not None:
                leaves[key] = result
            return result
        children = [visit(c, depth + 1) for c in tree.children]
        interfaces = set(children[0]).intersection(*(set(c) for c in children[1:]))
        for interface in sorted(interfaces, key=repr):
            consumed = merge_consumed(
                query, interface, schemas, needs, [c.cells for c in tree.children], spec
            )
            if not analysis.ignore_completion and not disjoint_outputs(tree.children, consumed):
                continue
            # Both schedules are representative; mixed schedules are allowed
            # when they expose the same typed interface.
            for choices in representative_children([c[interface] for c in children], earliest):
                base = Plan(
                    tree.name,
                    tree.cells,
                    interface,
                    tuple(choices),
                    (Action("MERGE"),),
                    sum(c.schedule_score for c in choices),
                )
                for plan in steps(base, depth):
                    retain(result, plan)
        return retained(result)

    tables = [visit(tree, 0) for tree in forest]
    return tables, list(diagnostics.values())


def refine_source_bundle(compilation, node, searched=None):
    """Derive the same interface over individual sources inside one function.

    `searched` is a dictionary a caller keeps while it refines the nodes of one compilation: a search finds the plans
    of every interface of a bundle, so the nodes that read the same bundle for different interfaces share one."""
    if node.children or not node.sources or len(set(node.sources)) != len(node.sources):
        raise NotAdmitted(
            "SOURCE_COVERAGE", "A source bundle needs distinct source tiles"
        )
    tiles = {t.name: t for t in compilation.layout.tiles}
    seen = set()
    children = []
    for source in node.sources:
        if source not in tiles or seen & tiles[source].cells:
            raise NotAdmitted("SOURCE_COVERAGE", "Source tiles overlap or are unknown")
        tile = tiles[source]
        seen.update(tile.cells)
        children.append(Tree(tile.name, tile.cells, sources=(tile.name,)))
    if seen != node.cells:
        raise NotAdmitted("SOURCE_COVERAGE", "Source tiles do not cover their bundle")
    # Only the witness sets this node already consumes are supplied.
    witness = any(a.rule == "WITNESS" for a in node.actions)
    key = (node.node, node.sources, witness)
    table = None if searched is None else searched.get(key)
    if table is None:
        (table,), _ = _search_trees(compilation.query, compilation.layout, compilation.analysis,
                                    (Tree(node.node, node.cells, tuple(children)),), witness_rounds=witness,
                                    earliest=compilation.earliest)
        if searched is not None:
            searched[key] = table
    plans = table.get(node.interface, [])
    if not plans:
        raise NotAdmitted("NO_ADMITTED_PLAN", "No proof derivation in the enumerated hierarchies")
    choices = [p for p in plans if p.state_choices <= node.state_choices]
    if not choices:
        raise NotAdmitted(
            "BUNDLE_REFINEMENT", "No internal derivation preserves the selected states"
        )
    return max(choices, key=lambda p: (p.schedule_score, p.fingerprint))
