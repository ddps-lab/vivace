"""Lower a SELECT's grouping and aggregate expressions to time-aware operators."""

from dataclasses import replace

from sqlglot import exp

from vivace.observation_exec.algebra import Op, expr, field, lit
from vivace.observation_exec.sql_frontend import ROW_AGGS, TEMPORAL_AGGS

from .binding import Column, fail, only
from .expressions import Scalar, function, membership, unalias, unwrap


INSTANT = {k.lower(): v for k, v in TEMPORAL_AGGS.items() if k != "PERIODUNION"}
PERIOD = {"duration": "count", "twavg": "mean", "integral": "sum",
          "periodmax": "max", "periodmin": "min"}
STATS = {"count": "weight", "mean": "value", "min": "min_value", "max": "max_value"}


def is_aggregate(n):
    return type(n) in ROW_AGGS or function(n) in PERIOD or function(n) in INSTANT


def group_time(node):
    return (isinstance(node, exp.Column) and not node.table and node.name.casefold() == "valid_time"
            and not node.this.args.get("quoted"))


def aggregate_nodes(trees):
    return list(dict.fromkeys(n for root in trees for n in root.walk() if is_aggregate(n)))


def filtered_aggregates(tree):
    """Pull a common aggregate FILTER down only if it cannot eliminate a group."""
    roots = list(tree.expressions)
    if tree.args.get("having"):
        roots.append(tree.args["having"].this)
    filters = [f for root in roots for f in root.find_all(exp.Filter)]
    if not filters:
        return tree
    calls = [n for root in roots for n in root.walk() if is_aggregate(n)]
    if (any(not is_aggregate(f.this) or not isinstance(f.expression, exp.Where) for f in filters)
            or any(not isinstance(a.parent, exp.Filter) for a in calls)
            or any(f.expression != filters[0].expression for f in filters)):
        fail("Use the same FILTER on each aggregate in a SELECT, or separate the aggregates")
    if any(function(n) == "at_key" for root in roots for n in root.walk()):
        fail("Apply the reference comparison inside the aggregate before filtering its result")
    grouped = tree.args.get("group")
    if grouped and any(not group_time(c) for c in grouped.expressions):
        # Removing all the rows of a group would lose its zero count.
        fail("With a grouping key, use a WHERE clause if empty groups may be omitted")
    query = tree.copy()
    targets = list(query.expressions)
    if query.args.get("having"):
        targets.append(query.args["having"].this)
    for root in targets:
        for item in list(root.find_all(exp.Filter)):
            item.replace(item.this.copy())
    return query.where(filters[0].expression.this.copy(), copy=False)


def _known_input(rel, operand):
    """When WHERE has removed missing operands, COUNT(*) and COUNT(x) coincide."""
    def proves(e):
        if e.op == "and":
            return any(proves(a) for a in e.args)
        return e.op == "known" and e.args[0] == operand

    for op in reversed(rel.ops):
        if op.kind != "select":
            break
        if proves(op.expression):
            return True
    return False


def _call(node):
    if type(node) in ROW_AGGS:
        only(node, "this", "big_int")
        fn, arg = ROW_AGGS[type(node)], node.this
    else:
        if len(node.expressions) != 1:
            fail(f"{node.name} takes one column or expression")
        fn = (INSTANT | PERIOD)[function(node)]
        arg = node.expressions[0]
    if isinstance(arg, exp.Star):
        only(arg)
        if fn != "count":
            fail("Only COUNT, tCount and DURATION accept *")
        return "count_all", None
    if isinstance(arg, exp.Distinct):
        fail("Use a grouped subquery to count distinct identities")
    return fn, arg


def _lookup(rel, nodes, parameters):
    lookups = set(x for root in nodes for x in root.walk() if function(x) == "at_key")
    if not lookups:
        return rel, None
    if len(lookups) != 1 or not rel.timeline:
        fail("Use one reference key per interval aggregate")
    ref = lookups.pop()
    if len(ref.expressions) != 2 or rel.direct(ref.expressions[0]) != "value":
        fail("Use AT_KEY(value_column, key) for a registered timeline value")
    target = Scalar(rel, parameters)(ref.expressions[1])
    if target.op != "lit" or not isinstance(target.args[0], str):
        fail("AT_KEY needs a constant string key")
    predicate = membership(field("key"), [target])
    return rel.append(Op("lookup", expression=predicate, columns=("reference_value",))), ref


def _aggregate(rel, calls, by, instant, parameters, observed, dimensions=()):
    if (len(calls) == 1 and isinstance(calls[0], exp.Count)
            and isinstance(calls[0].this, exp.Distinct)):
        distinct = calls[0].this
        only(calls[0], "this", "big_int")
        only(distinct, "expressions")
        if (not rel.timeline or by != "all" or instant or len(distinct.expressions) != 1
                or rel.direct(distinct.expressions[0]) != "key"):
            fail("COUNT(DISTINCT ...) requires the history identity over the whole period")
        # A keyed duration row exists once for every surviving identity.
        # COUNT ignores a missing input value but always produces a non-null duration.
        rel = rel.append(Op("fold", "count", "key"), timeline=False, identity="key")
        return rel.append(Op("reduce", "count"), identity="all"), {calls[0]: field()}
    if any(function(n) in INSTANT for n in calls):
        instant = True
    if instant and any(function(n) in PERIOD for n in calls):
        fail("Use a subquery between snapshot and period aggregates")
    if not rel.timeline and (instant or any(function(n) in PERIOD for n in calls)):
        fail("A temporal aggregate needs a history as input")
    kind = ("at" if instant else "fold") if rel.timeline else "reduce"
    rel, lookup = _lookup(rel, calls, parameters)
    bind = Scalar(rel, parameters, lookup=lookup)
    args = {}
    for node in calls:
        fn, arg = _call(node)
        if kind == "fold" and type(node) in (exp.Count, exp.Sum, exp.Avg):
            fail("For simultaneous rows use GROUP BY VALID_TIME. For a period use DURATION, INTEGRAL or TWAVG")
        args[node] = (fn, bind(arg) if arg is not None else None)
    operands = {a for _, a in args.values()}
    if len(operands) == 2 and None in operands:
        operand = next(a for a in operands if a is not None)
        if not _known_input(rel, operand):
            fail("COUNT(*) or DURATION(*) includes rows with NULL values. "
                 "Use the measured column in both functions to aggregate only observed values")
        args = {n: ("count", operand) if f == "count_all" else (f, a)
                for n, (f, a) in args.items()}
        operands.remove(None)
    if len(operands) != 1:
        fail("Aggregate the same expression in each output column, or query the measurements separately")
    functions = {fn for fn, _ in args.values()}
    operand = operands.pop()
    if operand is not None and operand != field():
        if "value" in dimensions:
            fail("Keep a grouping measurement unchanged or group by a separate column")
        rel = rel.append(Op("map", expression=operand))
    if len(functions) == 1:
        aggregate = next(iter(functions))
        outputs = {n: field() for n in calls}
    elif functions <= STATS.keys() | {"sum"}:
        aggregate = "stats"
        # The shared exact moments retain the sum and non-null mass. Their
        # decoded average is NULL at zero mass, so SQL SUM also stays NULL.
        outputs = {n: expr("mul", field(), field("weight")) if fn == "sum" else field(STATS[fn])
                   for n, (fn, _) in args.items()}
    else:
        fail("Combine SUM, COUNT, AVG, MIN and MAX over one expression or use separate queries")
    if dimensions:
        # All workers encode the same ordered tuple before constructing a
        # partial aggregate. The physical group key travels across the wire.
        types = dict(rel.history.attributes, key="string", group="string", value="number")
        if rel.inputs or rel.identity != "key" or any(n not in types for n in dimensions):
            fail("Composite grouping requires columns from one keyed history")
        packed = expr("group_key", *(field(c) for c in dimensions))
        rel = rel.append(Op("extend", assignments=(("group", packed),)))
        outputs.update({c: expr("group_item", field("group"), lit(i), lit(types[c]))
                        for i, c in enumerate(dimensions)})
    elif by != "all":
        outputs[by] = field(by)
    op = Op(kind, aggregate, by, domain="observed" if observed else "existing")
    return rel.append(op, timeline=kind == "at", identity=by), outputs


def _is_presence_test(having, calls, by):
    # HAVING DURATION(x) > 0 is the observed-domain mode of a grouped fold.
    if by == "all" or not isinstance(having, exp.GT) or function(having.this) != "duration":
        return False
    return (isinstance(having.expression, exp.Literal) and not having.expression.is_string
            and having.expression.this == "0" and having.this in calls)


def _projection(elements, scope, aggregated):
    result = []
    for node in elements:
        body = unalias(node)
        if isinstance(body, exp.Star) or isinstance(body, exp.Column) and body.is_star:
            if aggregated or node is not body:
                fail("Expand * before grouping")
            only(body.this if isinstance(body, exp.Column) else body)
            if isinstance(body, exp.Column):
                only(body, "this", "table")
            table = body.table.casefold() if isinstance(body, exp.Column) else ""
            cols = [c for c in scope.rel.columns if not table or c.table == table]
            if not cols:
                fail(f"Unknown qualifier in {body.sql()}")
            result.extend(cols)
        else:
            label = node.alias or (body.name if isinstance(body, exp.Column) else body.sql(dialect="duckdb"))
            result.append(Column(label, scope(body)))
    labels = [c.name.casefold() for c in result]
    if len(set(labels)) != len(labels) or set(labels) & {"valid_from", "valid_to", "valid_time"}:
        fail("Provide distinct output names. Valid-time columns are implicit")
    return tuple(result)


def project_select(rel, tree, parameters):
    """Group, project and filter aggregated rows. Return a view over the resulting fields."""
    having = tree.args.get("having")
    having = unwrap(having.this) if having else None
    group = tree.args.get("group")
    by, instant, keys = "all", False, []
    if group:
        only(group, "expressions")
        for col in group.expressions:
            if group_time(col):
                if instant:
                    fail("Repeated VALID_TIME")
                instant = True
            else:
                key = rel.direct(col)
                if key not in keys:
                    keys.append(key)
        if len(keys) == 1 and keys[0] not in {"key", "group"}:
            fail("Register the grouping column as the history key or group")
        if keys:
            by = keys[0] if len(keys) == 1 else "group"

    calls = aggregate_nodes([*tree.expressions, *([having] if having else [])])
    inputs = rel
    outputs = None
    if calls:
        # MAX(tSum(x)) is syntactic sugar for a snapshot SELECT followed by a period SELECT.
        if len(calls) == 2 and function(calls[1]) in INSTANT and _call(calls[0])[1] == calls[1]:
            if group or having or len(tree.expressions) != 1 or unalias(tree.expressions[0]) != calls[0]:
                fail("Use a subquery for grouped or filtered nested aggregates")
            outer = _call(calls[0])[0]
            if not (outer in {"min", "max"} or function(calls[0]) in PERIOD):
                fail("Use an explicit period aggregate for a temporal result")
            rel, _ = _aggregate(rel, [calls[1]], "all", True, parameters, False)
            rel = rel.append(Op("fold", outer), timeline=False)
            outputs = {calls[0]: field()}
        else:
            observed = _is_presence_test(having, calls, by)
            rel, outputs = _aggregate(rel, calls, by, instant, parameters, observed,
                                      tuple(keys) if len(keys) > 1 else ())
            if observed:
                having = None
    elif group or tree.args.get("distinct"):
        if instant or rel.timeline or len(tree.expressions) != 1:
            fail("Distinct event keys require one key column. For snapshots specify an aggregate")
        key = rel.direct(unalias(tree.expressions[0]))
        if key not in {"key", "group"} or group and by != key:
            fail("Group or select distinct event keys")
        rel = rel.append(Op("reduce", "count_all", key), identity=key)
        outputs = {key: field(key)}
    if tree.args.get("distinct") and calls:
        fail("Use a subquery for DISTINCT over an aggregate")
    if tree.args.get("distinct"):
        only(tree.args["distinct"])
    columns = _projection(tree.expressions, Scalar(inputs, parameters, outputs), outputs is not None)
    if having:
        if not calls:
            fail("HAVING needs an aggregate")
        pred = Scalar(inputs, parameters, outputs, {c.name.casefold(): c.expr for c in columns})(having)
        rel = rel.append(Op("select", expression=pred))

    # Materialize a single computed metric before a dependent filter/rank.
    # For ordinary projections keep aliases symbolic until a consumer needs them.
    computed = [c for c in columns if c.expr.op not in {"field", "group_item"}]
    if calls and len(computed) == 1 and all(c is computed[0] or "value" not in c.expr.fields() for c in columns):
        rel = rel.append(Op("map", expression=computed[0].expr))
        columns = tuple(replace(c, expr=field()) if c is computed[0] else c for c in columns)
    return replace(rel, columns=columns)
