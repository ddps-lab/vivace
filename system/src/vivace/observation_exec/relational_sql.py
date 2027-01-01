"""Compile the ordinary SQL surface to Polars SQL expressions.

This module only visits query syntax/schema. All row processing remains in
Polars. The aggregate adapter preserves SQL empty-sum semantics and widens
integer SUM inputs to Int128 before native accumulation.
"""
import polars as pl
import sqlglot
from sqlglot import exp
from sqlglot.dialects.duckdb import DuckDB
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.qualify import qualify
from sqlglot.tokens import TokenType

from .algebra import NotAdmitted


class _PolarsSQL(DuckDB):
    # Polars' default is last for ASC, first for DESC. Emit explicit NULLS
    # clauses whenever DuckDB/SQL input semantics differ from that default.
    NULL_ORDERING = "nulls_are_large"


def _type(dtype):
    if dtype.is_integer():
        return "HUGEINT" if dtype == pl.Int128 else "BIGINT"
    if dtype.is_float():
        return "DOUBLE"
    if isinstance(dtype, pl.Decimal):
        return f"DECIMAL({dtype.precision or 38},{dtype.scale})"
    if dtype == pl.Boolean:
        return "BOOLEAN"
    if dtype == pl.Date:
        return "DATE"
    if isinstance(dtype, pl.Datetime):
        return "TIMESTAMP"
    if dtype == pl.Null:
        return "NULL"
    if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
        return "VARCHAR"
    return "UNKNOWN"


def _bind(sql, parameters):
    # Token offsets retain textual parameter order even across WITH clauses.
    # Question marks in quoted strings/comments are not placeholders.
    tokens = sqlglot.Dialect.get_or_raise("duckdb").tokenize(sql)
    slots = [t for t in tokens if t.token_type == TokenType.PLACEHOLDER]
    if len(slots) != len(parameters) or any(t.text != "?" for t in slots):
        raise NotAdmitted("ROW_PARAMETERS", "Supply one value for each positional ?")
    for token, value in reversed(list(zip(slots, parameters))):
        literal = exp.convert(value).sql(dialect="duckdb")
        sql = sql[:token.start] + literal + sql[token.end + 1:]
    return sql


def _sum(node):
    window = node if isinstance(node, exp.Window) else None
    aggregate = window.this if window else node
    if not isinstance(aggregate, exp.Sum):
        return node
    argument = aggregate.this
    total = aggregate.copy()
    dtype = argument.type
    if dtype is None or dtype.this == exp.DType.UNKNOWN:
        raise NotAdmitted("ROW_SUM_TYPE", "SUM needs a statically known numeric input type")
    integers = {exp.DType.TINYINT, exp.DType.SMALLINT, exp.DType.INT,
                exp.DType.BIGINT, exp.DType.INT128, exp.DType.UTINYINT,
                exp.DType.USMALLINT, exp.DType.UINT, exp.DType.UBIGINT}
    if dtype.this in integers:
        if isinstance(argument, exp.Distinct):
            widened = argument.copy()
            widened.set("expressions", [exp.cast(e.copy(), "HUGEINT", dialect="duckdb")
                                        for e in argument.expressions])
        else:
            widened = exp.cast(argument.copy(), "HUGEINT", dialect="duckdb")
        total.set("this", widened)
    if isinstance(argument, exp.Distinct):
        # Polars exposes the same native unique+sum operation via its array
        # SQL functions. This also works inside grouped aggregation.
        total = exp.Anonymous(this="ARRAY_SUM", expressions=[exp.ArrayAgg(this=total.this)])
    count = exp.Count(this=argument.copy())
    if window:
        count_window = window.copy()
        count_window.set("this", count)
        total_window = window.copy()
        total_window.set("this", total)
        count, total = count_window, total_window
    return exp.Case(ifs=[exp.If(this=exp.GT(this=count, expression=exp.Literal.number(0)),
                               true=total)], default=exp.Null())


def _window(node):
    if not isinstance(node, exp.Window):
        return node
    order = node.args.get("order")
    ranking = isinstance(node.this, (exp.Rank, exp.DenseRank))
    if node.args.get("spec") or (order and not ranking):
        raise NotAdmitted("ROW_WINDOW", "Use partition aggregates or RANK/DENSE_RANK without a frame")
    if not ranking and not isinstance(node.this, (exp.Sum, exp.Count, exp.Avg, exp.Min, exp.Max)):
        raise NotAdmitted("ROW_WINDOW", "This window function has no verified Polars SQL lowering")
    partition = node.args.get("partition_by") or [exp.Literal.number(1)]
    if not ranking:
        node.set("partition_by", partition)
        return node
    if order is None or len(order.expressions) != 1:
        raise NotAdmitted("ROW_WINDOW", "RANK/DENSE_RANK currently use one ordering expression")
    ordered = order.expressions[0]
    value = ordered.this

    def count(argument):
        return exp.Window(this=exp.Count(this=argument), partition_by=[p.copy() for p in partition])

    known = count(value.copy())
    total = count(exp.Star())
    one = exp.Literal.number(1)
    dense = isinstance(node.this, exp.DenseRank)
    if ordered.args.get("nulls_first"):
        if dense:
            shift = exp.Case(ifs=[exp.If(this=exp.GT(this=total, expression=known), true=one.copy())],
                             default=exp.Literal.number(0))
        else:
            shift = exp.Sub(this=total, expression=known)
        null_rank = one
        nonnull_rank = exp.Add(this=node.copy(), expression=shift)
    else:
        before_null = count(exp.Distinct(expressions=[value.copy()])) if dense else known
        null_rank = exp.Add(this=before_null, expression=one)
        nonnull_rank = node.copy()
    return exp.Case(ifs=[exp.If(this=exp.Is(this=value.copy(), expression=exp.Null()), true=null_rank)],
                    default=nonnull_rank)


def compile_sql(query, schemas):
    """Return validated SQL for Polars; never inspect or iterate over data rows."""
    statements = sqlglot.parse(_bind(query.sql, query.parameters), read="duckdb")
    if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation)):
        raise NotAdmitted("ROW_READ_ONLY", "Execute one SELECT query, including CTEs")
    tree = statements[0]
    if any(tree.find_all(exp.DDL, exp.DML, exp.Into, exp.Lock)):
        raise NotAdmitted("ROW_READ_ONLY", "Only analytical SELECT expressions are admitted")
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.db or table.catalog:
            raise NotAdmitted("ROW_SOURCE", "Bind files through the explicit table catalog")
    # Polars frames need unique output names. Explicit aliases are recommended;
    # unaliased derived expressions retain their original SQL as their name.
    for select in tree.find_all(exp.Select):
        select.set("expressions", [e if isinstance(e, (exp.Alias, exp.Column, exp.Star))
                                   else exp.alias_(e, e.sql(dialect="duckdb"), quoted=True)
                                   for e in select.expressions])
    schema = {name: {column: _type(dtype) for column, dtype in fields.items()}
              for name, fields in schemas.items()}
    tree = qualify(tree, schema=schema, dialect="duckdb")
    annotate_types(tree, schema=schema, dialect="duckdb")
    # A window must be adapted as a whole, preserving its partition/order.
    # transform() skips descendants of a replacement, so generated SUM nodes
    # are not rewritten again.
    tree = tree.transform(_window).transform(_sum)
    return tree.sql(dialect=_PolarsSQL)
