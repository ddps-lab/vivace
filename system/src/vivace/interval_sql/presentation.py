"""Top-level SQL result columns and ordering. Preserve the temporal worker contract."""

from dataclasses import replace

from sqlglot import exp

from .binding import fail, name, only
from .expressions import unalias


def endpoints(tree, source):
    """Validity belongs to a result interval, after clipping and coalescing."""
    kept, visible = [], []
    for i, item in enumerate(tree.expressions):
        column = unalias(item)
        if isinstance(column, exp.Column) and column.name.casefold() in ("valid_from", "valid_to"):
            only(column, "table", "this")
            if column.table and (source.inputs or column.table.casefold() not in {c.table for c in source.columns}):
                fail("Use unqualified valid_from and valid_to for the result of a join")
            visible.append((i, item.alias or column.name, column.name.casefold()))
        else:
            kept.append(item)
    if not visible:
        return tree, ()
    if any(isinstance(unalias(x), exp.Star) or unalias(x).is_star for x in kept):
        fail("SELECT * already includes valid_from and valid_to for an interval result")
    query = tree.copy()
    query.set("expressions", [x.copy() for x in kept])
    return query, tuple(visible)


def output_columns(rel):
    cols = [(col.name, col.expr) for col in rel.columns]
    if rel.timeline:
        for i, label, field in rel.endpoints or ((0, "valid_from", "valid_from"), (1, "valid_to", "valid_to")):
            cols.insert(i, (label, field))
    return cols


def bind_order(tree, visible):
    """Keep a final sort key through the worker projection, then hide it after sorting."""
    query = tree.copy()
    order = query.args["order"]
    query.set("order", None)
    names = {e.alias_or_name.casefold() for e in query.expressions}
    names.update(label.casefold() for _, label, _ in visible)
    if not visible:
        names.update(("valid_from", "valid_to"))
    star = any(e.is_star for e in query.expressions)
    hidden = []
    for index, item in enumerate(order.expressions):
        col = item.this
        if isinstance(col, exp.Column) and not col.table and (star or name(col.this) in names):
            continue
        if query.args.get("distinct") or isinstance(col, exp.Literal):
            fail("Use a named output column or alias for ORDER BY")
        label = f"sql_order_{index}"
        while label in names:
            label += "_"
        query.append("expressions", exp.alias_(col.copy(), label))
        item.set("this", exp.column(label))
        names.add(label)
        hidden.append(label)
    return query, order, tuple(hidden)


def presentation(rel, visible, order):
    if visible and not rel.timeline:
        fail("valid_from and valid_to describe interval results. Use change_time for a change event")
    rel = replace(rel, endpoints=visible)
    cols = output_columns(rel)
    labels = {label.casefold(): label for label, _ in cols}
    if len(labels) != len(cols):
        fail("Use distinct aliases for result columns")
    if not order:
        return rel
    only(order, "expressions")
    sort = []
    for item in order.expressions:
        only(item, "this", "desc", "nulls_first")
        col = item.this
        if not isinstance(col, exp.Column) or col.table or name(col.this) not in labels:
            fail("For final ORDER BY, select the sort key and use its output name or alias")
        sort.append((labels[name(col.this)], bool(item.args.get("desc")), bool(item.args.get("nulls_first"))))
    return replace(rel, ordering=tuple(sort))


def apply_order(rows, order, hidden):
    """Stable client-side sorting of an already materialized final answer."""
    for label, descending, nulls_first in reversed(order):
        def key(row):
            value = row[label]
            return ((value is not None) if nulls_first != descending else (value is None), value)
        rows.sort(key=key, reverse=descending)
    if hidden:
        for row in rows:
            for label in hidden:
                del row[label]
    return rows
