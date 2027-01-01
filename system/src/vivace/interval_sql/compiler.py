"""Translate interval SELECTs into the same logical queries used by the planner."""

from dataclasses import dataclass, replace

from sqlglot import exp

from vivace.observation_exec.algebra import Op, Transition, check_expr, expr, field, infer

from .aggregates import filtered_aggregates, group_time, is_aggregate, project_select
from .binding import Column, Relation, fail, name, only
from .joins import inner_join, normalize_filters
from .expressions import Scalar, function, parse, positive_int, unwrap
from .presentation import bind_order, endpoints, presentation


def _changes(rel, columns):
    if not rel.timeline or not columns:
        fail("Use CHANGES(history, column, ...) on an interval relation")
    fields = tuple(rel.direct(c) for c in columns)
    time = rel.history.change_time
    op = Transition(fields=fields, time=time)
    visible = [c for c in rel.columns if c.expr in {field(rel.identity), *(field(f) for f in fields)}]
    visible.append(Column("change_time", field(time)))
    return rel.append(op, timeline=False, columns=tuple(visible), identity="key")


def _project(rel, *, rank_input=False):
    """Expose output expressions to state reduction and keep temporal identity."""
    schema = infer(rel.logical())[0][-1]
    computed = {c.expr: None for c in rel.columns if c.expr.op not in {"field", "group_item"}}
    if computed:
        for expression in computed:
            check_expr(expression, schema.fields, schema.value_type, schema.types)
        # Keep the final comparison in the operator chain. For example, seeing
        # n >= 2 instead of just n lets the planner cap count states at 3.
        if not rank_input and len(computed) == 1 and all(c.expr != field() for c in rel.columns):
            expression = next(iter(computed))
            typ = check_expr(expression, schema.fields, schema.value_type, schema.types)
            if typ in {"number", "bool"}:
                rel = rel.append(Op("map", expression=expression))
                computed[expression] = "value"
        if None in computed.values():
            names = (f"sql_result_{i}" for i in range(len(schema.fields) + len(computed))
                     if f"sql_result_{i}" not in schema.fields)
            computed = {e: next(names) for e in computed}
            rel = rel.append(Op("extend", assignments=tuple((n, e) for e, n in computed.items())))
        rel = replace(rel, columns=tuple(
            replace(c, expr=field(computed[c.expr])) if c.expr in computed else c for c in rel.columns))
        schema = infer(rel.logical())[0][-1]
    keep = list(dict.fromkeys(f for c in rel.columns for f in sorted(c.expr.fields())))
    if rank_input and "value" not in keep:
        keep.append("value")
    if rel.identity != "all" and rel.identity not in keep:
        keep.insert(0, rel.identity)
    if set(keep) != schema.fields:
        return rel.append(Op("project", columns=tuple(keep)))
    return rel


def _top(rel, inputs, order, k):
    only(order, "expressions")
    if not 1 <= len(order.expressions) <= 2:
        fail("Order a top-k by its numeric value, optionally breaking ties by ascending key")
    first, *tie = order.expressions
    for col in order.expressions:
        only(col, "this", "desc", "nulls_first")
        if col.args.get("nulls_first"):
            fail("Ranking ignores missing scores")
    def sort_field(node):
        # SQL can rank by a column absent from SELECT. Never recover a
        # pre-aggregate field once GROUP BY has changed the available rows.
        if rel.ops == inputs.ops and isinstance(node, exp.Column):
            if node.table or not any(c.name.casefold() == node.name.casefold() for c in rel.columns):
                return inputs.direct(node)
        return rel.direct(node)

    if sort_field(first.this) != "value" or rel.identity == "all":
        fail("Rank one numeric value per key")
    if tie and (sort_field(tie[0].this) != rel.identity or tie[0].args.get("desc")):
        fail("The tie breaker must be the ascending identity")
    if rel.timeline:
        rel = _project(rel, rank_input=True)
    return rel.append(Op("rank", k=k, descending=bool(first.args.get("desc"))))


def _rank(rel, inputs, tree, parameters):
    qualify = tree.args.get("qualify")
    order, limit = tree.args.get("order"), tree.args.get("limit")
    if qualify:
        predicate = unwrap(qualify.this)
        if order or limit or not rel.timeline or not isinstance(predicate, (exp.LTE, exp.EQ)):
            fail("Use QUALIFY ROW_NUMBER() OVER (PARTITION BY VALID_TIME ORDER BY ...) <= k")
        k = positive_int(predicate.expression, parameters)
        if isinstance(predicate, exp.EQ) and k != 1:
            fail("ROW_NUMBER equality is supported for the first row")
        window = predicate.this
        if not isinstance(window, exp.Window) or not isinstance(window.this, exp.RowNumber):
            fail("Use ROW_NUMBER for per-instant ranking")
        only(window, "this", "partition_by", "order", "over")
        parts = window.args.get("partition_by") or []
        if len(parts) != 1 or not group_time(parts[0]) or not window.args.get("order"):
            fail("Rank by PARTITION BY VALID_TIME ORDER BY score")
        return _top(rel, inputs, window.args["order"], k)
    if order or limit:
        if rel.timeline:
            fail("For a timeline use QUALIFY ROW_NUMBER() OVER (PARTITION BY VALID_TIME ORDER BY ...) <= k")
        if not order or not isinstance(limit, exp.Limit):
            fail("Use ORDER BY with LIMIT for a period top-k")
        only(limit, "expression")
        return _top(rel, inputs, order, positive_int(limit.expression, parameters))
    return rel


def _ranking_metric(tree):
    """Bind a period metric used only in ORDER BY without exposing it as a result."""
    order = tree.args.get("order")
    if not tree.args.get("limit") or not order or not order.expressions:
        return tree, False
    metric = order.expressions[0].this
    if not is_aggregate(metric):
        return tree, False
    query = tree.copy()
    labels = {e.alias_or_name.casefold() for e in query.expressions}
    alias = "ranking_metric"
    while alias in labels:
        alias += "_"
    query.append("expressions", exp.alias_(metric.copy(), alias))
    query.args["order"].expressions[0].set("this", exp.column(alias))
    return query, True


@dataclass(frozen=True)
class ScalarInputs:
    """A checked SELECT template with one slot per independent scalar query."""

    inputs: tuple[Relation, ...]
    slots: tuple[str, ...]
    tree: exp.Select
    parameters: dict
    tables: dict
    source: str

    def bind(self, values):
        args = dict(self.parameters)
        args.update(zip(self.slots, values, strict=True))
        return Compiler(self.tables, args).finish(self.tree)


class Compiler:
    def __init__(self, tables, parameters):
        self.tables = tables
        self.parameters = parameters

    def _from(self, node, env):
        if isinstance(node, exp.Subquery):
            only(node, "this", "alias")
            rel = self.select(node.this, env)
            alias = ""
        elif isinstance(node, exp.Table):
            only(node, "this", "alias")
            change = function(node.this) == "changes"
            if change:
                if len(node.this.expressions) < 2:
                    fail("Use CHANGES(history, column, ...)")
                src, *columns = node.this.expressions
                if not isinstance(src, exp.Column) or src.table:
                    fail("CHANGES needs a registered table or CTE name")
                alias = name(src.this)
            else:
                alias = name(node.this)
            if alias in env:
                rel = env[alias]
            elif alias in self.tables:
                rel = Relation.table(alias, self.tables[alias])
            else:
                fail(f"Unknown history {alias}. Registered: {', '.join(self.tables)}")
            if change:
                rel = _changes(rel, columns)
        else:
            fail("Select from a registered history, CTE or subquery")
        if node.args.get("alias"):
            only(node.args["alias"], "this")
            alias = name(node.args["alias"].this)
        return rel.alias(alias)

    def _where(self, rel, clause, env):
        # A same-source membership subquery is a period existence test. It
        # retains *all* intervals of a qualifying identity before other filters.
        if not clause:
            return rel
        terms = list(clause.this.flatten()) if isinstance(clause.this, exp.And) else [clause.this]
        filters = []
        for term in terms:
            item = unwrap(term)
            if isinstance(item, exp.In) and item.args.get("query"):
                only(item, "this", "query")
                sub = item.args["query"]
                only(sub, "this")
                other = self.select(sub.this, env)
                key = rel.direct(item.this)
                if (not rel.timeline or key not in {"key", "group"} or other.source != rel.source
                        or other.inputs or rel.inputs or len(other.columns) != 1
                        or other.columns[0].expr != field(key)
                        or len(other.ops) != len(rel.ops) + 1 or other.ops[:-1] != rel.ops
                        or other.ops[-1].kind != "select"):
                    fail("Membership subqueries must select the same key from the same history with a filter")
                rel = rel.append(Op("gate", by=key, expression=other.ops[-1].expression))
            else:
                filters.append(term)
        if filters:
            bind = Scalar(rel, self.parameters)
            # Preserve explicit grouping; fold flat conjunctions consistently.
            if len(filters) == len(terms):
                pred = bind(clause.this)
            else:
                pred = bind(filters[0])
                for item in filters[1:]:
                    pred = expr("and", pred, bind(item))
            rel = rel.append(Op("select", expression=pred))
        return rel

    def _ctes(self, tree, env):
        env = dict(env)
        if ctes := tree.args.get("with_"):
            only(ctes, "expressions")
            seen = set()
            for cte in ctes.expressions:
                only(cte, "this", "alias")
                only(cte.args["alias"], "this")
                key = name(cte.args["alias"].this)
                if key in seen:
                    fail(f"Duplicate CTE {key}")
                seen.add(key)
                env[key] = self.select(cte.this, env)
        return env

    def select(self, tree, env, *, final=False):
        if not isinstance(tree, exp.Select):
            fail("Only SELECT queries are supported")
        only(tree, "expressions", "distinct", "from_", "joins", "where", "group", "having",
             "with_", "order", "limit", "qualify")
        tree = filtered_aggregates(tree)
        env = self._ctes(tree, env)
        source = tree.args.get("from_")
        if source is None:
            fail("SELECT needs FROM a registered history")
        rel = self._from(source.this, env)
        for join in tree.args.get("joins") or []:
            right = self._from(join.this, env)
            if {c.table for c in rel.columns} & {c.table for c in right.columns}:
                fail("Give each relation in a join its own alias")
            rel = inner_join(rel, right, join, self.parameters)
        rel = normalize_filters(self._where(rel, tree.args.get("where"), env))
        inputs = rel
        order, visible, hidden = None, (), ()
        if final:
            tree, visible = endpoints(tree, inputs)
            if tree.args.get("order") and not tree.args.get("limit"):
                tree, order, hidden = bind_order(tree, visible)
        tree, hidden_metric = _ranking_metric(tree)
        rel = project_select(inputs, tree, self.parameters)
        rel = _rank(rel, inputs, tree, self.parameters)
        if hidden_metric:
            rel = replace(rel, columns=rel.columns[:-1])
        if final:
            return replace(presentation(rel, visible, order), hidden_order=hidden)
        return rel

    def finish(self, tree, env=None):
        rel = self.select(tree, env or {}, final=True)
        if not rel.ops or rel.ops[-1].kind != "rank" or any(c.expr.op != "field" for c in rel.columns):
            rel = _project(rel)
        return rel

    @classmethod
    def compile(cls, sql, tables, parameters=None):
        tree, bound, window = parse(sql, parameters)
        compiler = cls(tables, bound)
        where = tree.args.get("where")
        # Keep same-source membership tests as period gates. Only an
        # uncorrelated scalar SELECT in the outer predicate creates a job.
        scalars = [] if not where else [
            node for node in where.walk(prune=lambda n: isinstance(n, exp.Subquery))
            if isinstance(node, exp.Subquery) and not isinstance(node.parent, exp.In)
        ]
        if not scalars:
            return compiler.finish(tree), window
        env = compiler._ctes(tree, {})
        slots, inputs = [], []
        for node in scalars:
            only(node, "this")
            # No outer aliases are in scope here. CTEs remain visible.
            sub = compiler.finish(node.this, env)
            if sub.timeline or sub.identity != "all" or len(sub.columns) != 1:
                fail("Use one ungrouped period or scalar aggregate for a scalar subquery")
            if sub not in inputs:
                slot = f"vivace_bound_{len(slots)}"
                while slot in bound:
                    slot += "_"
                slots.append(slot)
                inputs.append(sub)
            node.replace(exp.Placeholder(this=slots[inputs.index(sub)]))
        # Validate outer names/types before running an input. The typed NULL
        # is used for validation only and never reaches the physical planner.
        outer = cls(tables, {**bound, **dict.fromkeys(slots)}).finish(tree)
        return ScalarInputs(tuple(inputs), tuple(slots), tree, dict(bound), dict(tables), outer.source), window
