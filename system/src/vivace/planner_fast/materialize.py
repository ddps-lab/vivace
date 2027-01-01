"""Engine objects of a selected plan, built directly from its shape (no enumeration).

`build_plan` applies a shape to the ownership tree of one layout and returns the same
`planner.Plan` the derivation would produce for it (same node names, cells,
interfaces, actions, hence the same fingerprint).  `candidate` wraps it as the
candidate object the recipe writer takes.
"""
from .engine import engine


def build_plan(spec, shape, *, read_bundle_sizes=()):
    planner = engine().planner
    tree = next(t for t in planner.trees(spec, tuple(read_bundle_sizes)) if t.name == shape.kind)
    top = len(shape.levels) - 1

    def build(node, depth):
        height = top - depth
        sig = shape.levels[height]
        if not node.children:
            if height != 0:
                raise ValueError('The shape and the ownership tree disagree on the tree depth')
            return planner.Plan(node.name, node.cells, sig.interface, (), sig.actions,
                                depth * (len(sig.actions) - 1), node.sources)
        children = tuple(build(child, depth + 1) for child in node.children)
        score = sum(c.schedule_score for c in children) + depth * (len(sig.actions) - 1)
        return planner.Plan(node.name, node.cells, sig.interface, children, sig.actions, score)
    return build(tree, 0)


def shallow_root(spec, shape, *, cache, read_bundle_sizes=()):
    """The root of `build_plan(spec, shape)` with its children as nodes without children or steps.

    Equal to `replace(root, children=tuple(replace(c, children=(), actions=()) for c in root.children))`
    of the built plan: every node keeps its schedule score, which counts the steps of the whole
    tree below it, so the scores are added over the ownership tree without making the plan nodes.
    The ownership tree of a layout and tree kind is kept in `cache`.
    """
    planner = engine().planner
    key = ('ownership_tree', shape.kind, tuple(read_bundle_sizes))
    if key not in cache:
        cache[key] = next(t for t in planner.trees(spec, tuple(read_bundle_sizes)) if t.name == shape.kind)
    tree = cache[key]
    top = len(shape.levels) - 1
    steps = [len(shape.levels[top - depth].actions) - 1 for depth in range(top + 1)]

    def score(node, depth):
        if not node.children:
            if depth != top:
                raise ValueError('The shape and the ownership tree disagree on the tree depth')
            return depth * steps[depth]
        return sum(score(child, depth + 1) for child in node.children) + depth * steps[depth]
    children = []
    for child in tree.children:
        sig = shape.levels[top - 1]
        children.append(planner.Plan(child.name, child.cells, sig.interface, (), (), score(child, 1),
                                     child.sources if not child.children else ()))
    sig = shape.levels[top]
    if not tree.children:
        return planner.Plan(tree.name, tree.cells, sig.interface, (), sig.actions, 0, tree.sources)
    return planner.Plan(tree.name, tree.cells, sig.interface, tuple(children), sig.actions,
                        sum(c.schedule_score for c in children))


def stamp_fingerprints(root):
    """Give every node of a built plan its fingerprint, writing each distinct interface and step list once.

    `planner.Plan.fingerprint` hashes the text of (node, sources, sorted cells, interface, actions,
    child fingerprints) and writes the interface and the steps again for every node; a plan
    built from one shape has a few distinct ones over thousands of nodes.  The first leaf is
    hashed both ways: if the engine's own value differs from this formula, nothing is stamped
    and the engine computes every fingerprint as before.
    """
    from dataclasses import replace
    from hashlib import sha256
    texts = {}

    def text(value):
        key = id(value)
        if key not in texts:
            texts[key] = (value, repr(value))
        return texts[key][1]

    def own(node, children):
        local = '(%r, %r, %r, %s, %s, %r)' % (node.node, node.sources, tuple(sorted(node.cells)),
                                             text(node.interface), text(node.actions), children)
        return sha256(local.encode()).hexdigest()[:12]

    leaf = root
    while leaf.children:
        leaf = leaf.children[0]
    if replace(leaf).fingerprint != own(leaf, ()):
        return root

    def visit(node):
        value = own(node, tuple(visit(child) for child in node.children))
        node.__dict__['fingerprint'] = value
        return value
    visit(root)
    return root


def compilation(query, spec, plan, *, observer_mode='finite', read_bundle_sizes=(), analysis=None):
    e = engine()
    if analysis is None:
        from importlib import import_module
        analysis = import_module('vivace.observation_exec.analysis').analyze(query, observer_mode=observer_mode)
    return e.planner.Compilation(query, spec, [plan], [], analysis, witness_rounds=True,
                                 read_bundle_sizes=tuple(read_bundle_sizes))


def candidate(name, comp, sources, plan, tiers, *, model=None, execution=None, declared_width_contracts=None):
    """The selected candidate as the engine's NativeCandidate (plan, binding, tiers, options)."""
    e = engine()
    estimate = dict(node_memory_mb=dict(tiers), plan_id=plan.fingerprint)
    if declared_width_contracts:
        estimate['declared_width_contracts'] = dict(declared_width_contracts)
    return e.native_planning.NativeCandidate(name, comp, sources, plan, estimate, model=model,
                                             execution=dict(execution or {}))
