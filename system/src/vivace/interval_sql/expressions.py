"""Bind SQL expressions without interpolating user values into SQL text."""

from datetime import date
from fractions import Fraction

from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from vivace.observation_exec.algebra import expr, field, lit
from vivace.observation_exec.sql_frontend import BINARIES, TemporalSQL

from .binding import fail, instant, name, number, only, window_bounds


class IntervalSQL(TemporalSQL):
    """One valid-time scope for the entire query, including its WITH clause."""

    class Parser(TemporalSQL.parser_class):
        def _parse_statement(self):
            if not self._match_text_seq("VALID_TIME"):
                return super()._parse_statement()
            if self._index != 1 or not self._match(TokenType.FROM):
                self.raise_error("Use VALID_TIME FROM start TO end before the outer SELECT or WITH")
            start = self._parse_bitwise()
            if start is None or not self._match_text_seq("TO"):
                self.raise_error("Expected VALID_TIME FROM start TO end")
            end = self._parse_bitwise()
            if end is None or self._curr.token_type not in (TokenType.SELECT, TokenType.WITH):
                self.raise_error("Expected a SELECT or WITH after VALID_TIME FROM start TO end")
            tree = super()._parse_statement()
            if not isinstance(tree, exp.Select):
                self.raise_error("VALID_TIME applies to a single SELECT")
            # Bind placeholders in the period and the SELECT in one namespace.
            tree.set("vivace_window", exp.Tuple(expressions=[start, end]))
            return tree


def _endpoint(node, parameters):
    node = unwrap(node)
    if isinstance(node, exp.Placeholder):
        value = parameters[node.name]
        if value is None or isinstance(value, bool):
            fail("VALID_TIME endpoints require non-NULL dates, timestamps or numbers")
        return value
    if isinstance(node, exp.Literal):
        return node.this if node.is_string else number_from_text(node.this)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
        return -number_from_text(node.this.this)
    if type(node) is exp.Cast and isinstance(node.this, exp.Literal) and node.this.is_string:
        only(node, "this", "to")
        if node.to.this.name == "DATE":
            try:
                return date.fromisoformat(node.this.this)
            except ValueError:
                fail(f"Invalid DATE literal {node.this.this!r}")
        if node.to.this.name in {"TIMESTAMP", "TIMESTAMPNTZ", "TIMESTAMPTZ"} and not node.to.expressions:
            return node.this.this
    fail("Use a date, timestamp, numeric literal or bound parameter as a VALID_TIME endpoint")


def parse(sql, parameters):
    if not isinstance(sql, str) or not sql.strip():
        fail("Provide one SELECT statement")
    dialect = IntervalSQL()
    if parameters is None:
        parameters = {}
    try:
        if isinstance(parameters, (tuple, list)):
            # Assign positions before parsing: AST traversal order differs from
            # source order for CTEs. The lexer skips quoted strings and comments.
            tokens = dialect.tokenize(sql)
            if any(t.token_type == TokenType.PARAMETER for t in tokens):
                fail("Use either $name parameters with a mapping or ? with a sequence")
            marks = [t for t in tokens if t.token_type == TokenType.PLACEHOLDER and t.text == "?"]
            if len(marks) != len(parameters):
                fail(f"Expected {len(marks)} positional parameters")
            for i, token in reversed(list(enumerate(marks))):
                sql = sql[:token.start] + f"$arg{i}" + sql[token.end + 1:]
            parameters = {f"arg{i}": p for i, p in enumerate(parameters)}
        if not isinstance(parameters, dict):
            fail("Pass a mapping for $name or a sequence for ?")
        statements = [s for s in dialect.parse(sql) if s is not None and not isinstance(s, exp.Semicolon)]
    except SqlglotError as exc:
        fail(str(exc))
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        fail("Expected one read-only SELECT, optionally with non-recursive CTEs")
    tree = statements[0]
    required = {node.name for node in tree.find_all(exp.Placeholder)}
    if required != set(parameters):
        fail(f"Parameter mismatch. Expected {sorted(required)}, received {sorted(parameters)}")
    period = tree.args.pop("vivace_window", None)
    window = None
    if period is not None:
        window = window_bounds(tuple(_endpoint(n, parameters) for n in period.expressions))
    return tree, parameters, window


def unalias(node):
    return node.this if isinstance(node, exp.Alias) else node


def unwrap(node):
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def function(node):
    return node.name.casefold() if isinstance(node, exp.Anonymous) else ""


def literal(value):
    if isinstance(value, (str, bool)) or value is None:
        return lit(value)
    return lit(instant(value) if isinstance(value, date) else number(value))


def membership(left, options):
    if not options:
        fail("IN requires at least one value")
    result = lit(False)
    for candidate in options:
        result = expr("or", result, expr("eq", left, candidate))
    return result


class Scalar:
    """Resolve names in the current SELECT scope, with post-aggregate bindings."""

    def __init__(self, relation, parameters, aggregates=None, aliases=None, lookup=None):
        self.rel = relation
        self.parameters = parameters
        self.aggregates = aggregates
        self.aliases = aliases or {}
        self.lookup = lookup

    def __call__(self, node):
        node = unwrap(node)
        if isinstance(node, exp.Subquery):
            fail("Use an uncorrelated scalar aggregate in the outer WHERE clause")
        if self.aggregates is not None and node in self.aggregates:
            return self.aggregates[node]
        if isinstance(node, exp.Column):
            if not node.table and name(node.this) in self.aliases:
                return self.aliases[name(node.this)]
            value = self.rel.resolve(node)
            if self.aggregates is not None:
                if value.op != "field" or value.args[0] not in self.aggregates:
                    fail(f"Column {node.sql()} needs a group key or aggregate")
                return self.aggregates[value.args[0]]
            return value
        if isinstance(node, exp.Placeholder):
            return literal(self.parameters[node.name])
        if isinstance(node, exp.Literal):
            return lit(node.this if node.is_string else number_from_text(node.this))
        if isinstance(node, exp.Boolean):
            return lit(node.this)
        if isinstance(node, exp.Null):
            return lit(None)
        if isinstance(node, exp.Cast):
            only(node, "this", "to")
            if (node.to.this.name in {"TIMESTAMP", "TIMESTAMPNTZ", "TIMESTAMPTZ", "DATE"}
                    and isinstance(node.this, exp.Literal) and node.this.is_string):
                return lit(instant(node.this.this))
            fail("Only DATE and TIMESTAMP literals are supported")
        if isinstance(node, exp.Neg):
            value = self(node.this)
            if value.op == "lit" and isinstance(value.args[0], Fraction):
                return lit(-value.args[0])
            return expr("sub", lit(0), value)
        if isinstance(node, exp.Not):
            inner = unwrap(node.this)
            if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
                return expr("known", self(inner.this))
            return expr("not", self(inner))
        if isinstance(node, exp.Is) and isinstance(node.expression, exp.Null):
            return expr("not", expr("known", self(node.this)))
        if type(node) in BINARIES:
            op = BINARIES[type(node)]
            left, right = self(node.this), self(node.expression)
            if op in {"eq", "ne", "lt", "gt", "le", "ge"} and left.op == "lit" and right.op == "field":
                op = {"lt": "gt", "gt": "lt", "ge": "le", "le": "ge"}.get(op, op)
                left, right = right, left
            return expr(op, left, right)
        if isinstance(node, exp.Between):
            only(node, "this", "low", "high")
            col = self(node.this)
            return expr("and", expr("ge", col, self(node.args["low"])),
                        expr("le", col, self(node.args["high"])))
        if isinstance(node, exp.In):
            only(node, "this", "expressions")
            options = []
            for item in node.expressions:
                if isinstance(item, exp.Placeholder) and isinstance(self.parameters[item.name], (list, tuple)):
                    options.extend(map(literal, self.parameters[item.name]))
                else:
                    options.append(self(item))
            return membership(self(node.this), options)
        if function(node) == "previous" and len(node.expressions) == 1:
            src = self.rel.direct(node.expressions[0])
            if self.aggregates is None and any(op.kind == "transition" and src in op.fields for op in self.rel.ops):
                return field("prev_" + src)
            fail("PREVIOUS requires a column tracked by CHANGES")
        if function(node) == "at_key" and self.lookup is not None and node == self.lookup:
            return field("reference_value")
        fail(f"Unsupported expression {node.sql()}")


def number_from_text(value):
    try:
        return Fraction(value)
    except ValueError:
        fail("Invalid numeric literal")


def positive_int(node, parameters):
    if isinstance(node, exp.Placeholder):
        value = number(parameters[node.name])
    elif isinstance(node, exp.Literal) and not node.is_string:
        value = number_from_text(node.this)
    else:
        fail("Specify a positive integer limit")
    if value.denominator != 1 or value < 1:
        fail("Specify a positive integer limit")
    return int(value)
