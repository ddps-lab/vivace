"""Normalize deterministic row filters at the boundary of an inner history join."""

from dataclasses import replace

from sqlglot import exp

from vivace.observation_exec.algebra import Expr, Input, Op, expr, field

from .binding import Column, fail, only
from .expressions import Scalar, unwrap


def _conjuncts(node):
    """Only AND distributes here. An OR, including its whole subtree, stays intact."""
    node = unwrap(node)
    if isinstance(node, exp.And):
        yield from _conjuncts(node.this)
        yield from _conjuncts(node.expression)
    else:
        yield node


def _fields(left, right, on):
    """Find the identity equality and keep additional ON predicates."""
    lhs = None
    filters = []
    left_tables = {c.table for c in left.columns}
    right_tables = {c.table for c in right.columns}
    for test in _conjuncts(on):
        if isinstance(test, exp.EQ):
            a, b = test.this, test.expression
            if isinstance(a, exp.Column) and isinstance(b, exp.Column):
                if a.table.casefold() in right_tables:
                    a, b = b, a
                if (a.table.casefold() in left_tables and b.table.casefold() in right_tables
                        and right.direct(b) == "key"):
                    if lhs is not None:
                        fail("Use one equality to the right history identity in ON")
                    lhs = left.direct(a)
                    continue
        filters.append(test)
    if lhs is None:
        fail("Join on the right history's identity using qualified names, e.g. ON a.code = b.id")
    return lhs, filters


def _rewrite(expression, mapping):
    """Bind a right-side predicate to the post-join column names, including hidden ones."""
    if expression.op == "field":
        return mapping[expression.args[0]]
    if expression.op == "lit":
        return expression
    return Expr(expression.op, tuple(_rewrite(a, mapping) for a in expression.args))


def inner_join(left, right, join, parameters):
    if join.side or join.kind not in ("", "INNER") or not join.args.get("on"):
        fail("Use an inner history JOIN with ON a.code = b.id")
    only(join, "this", "on", "kind")
    if (not left.timeline or not right.timeline or left.inputs or right.inputs
            or left.source == right.source):
        fail("Use an inner join between two distinct histories")
    if any(op.kind != "select" for op in right.ops):
        fail("The right history can contain projections and row filters. Group or rank after the join")
    lhs, residual = _fields(left, right, join.args["on"])

    # A right CTE may expose just the key even though it filtered on a measured value.
    # Import under the registered names to keep an alias from changing the worker IR.
    required = {f for c in right.columns for f in c.expr.fields()}
    required.update(f for op in right.ops for f in op.expression.fields())
    mapping = {"key": field(lhs)}
    assignments = []
    used = {"value", "key", "group", "rank", *left.history.attributes}
    for sql_name, src in right.history.bindings:
        if src == "key" or src not in required:
            continue
        target = sql_name
        if target in used:
            target = f"{right.source}_{src}"
        while target in used:
            target += "_"
        used.add(target)
        mapping[src] = field(target)
        assignments.append((target, field(src)))

    columns = tuple(Column(c.name, _rewrite(c.expr, mapping), c.table) for c in right.columns)
    op = Op("aligned_join", columns=(right.source, lhs, "key", left.identity),
            assignments=tuple(assignments))
    inp = Input(right.source, input_types=tuple(right.history.attributes.items()))
    # A pure row filter commutes with interval intersection, even for NULLs:
    # an inner join keeps a row only when every predicate evaluates to TRUE.
    # Never move a filter across an aggregate, gate, change event or ranking.
    prefix = left.ops
    if all(o.kind == "select" for o in prefix):
        left = replace(left, ops=())
    else:
        prefix = ()
    joined = left.append(op, inputs=(inp,), columns=left.columns + columns)
    bind = Scalar(joined, parameters)
    predicates = [o.expression for o in prefix]
    predicates.extend(_rewrite(o.expression, mapping) for o in right.ops)
    predicates.extend(bind(test) for test in residual)
    return replace(joined, ops=joined.ops + tuple(Op("select", expression=p) for p in predicates))


def _terms(e):
    if e.op == "and":
        yield from _terms(e.args[0])
        yield from _terms(e.args[1])
    else:
        yield e


def normalize_filters(rel):
    """Use one deterministic predicate for adjacent filters after an inner join."""
    if not rel.inputs or not rel.ops or rel.ops[0].kind != "aligned_join":
        return rel
    imported = {n for n, _ in rel.ops[0].assignments}
    tests = []
    end = 1
    while end < len(rel.ops) and rel.ops[end].kind == "select":
        tests.extend(_terms(rel.ops[end].expression))
        end += 1
    if len(tests) < 2:
        return rel
    # Use a stable term order so equivalent CTEs and ON/WHERE clauses yield the
    # same candidate identities. Keep source-only tests together before join tests.
    tests.sort(key=lambda e: (bool(e.fields() & imported), e.op != "eq", repr(e)))
    predicate = tests.pop()
    for test in reversed(tests):
        predicate = expr("and", test, predicate)
    return replace(rel, ops=(rel.ops[0], Op("select", expression=predicate), *rel.ops[end:]))
