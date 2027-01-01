"""Exact native selection before constructing fields the continuation no longer uses.

Compare ordered numeric literals on the source's exact value grid. The
finite binary64 -> shortest decimal map is monotone, so a rational cut
between two representable values uses an open or closed comparison at the
nearest value. Native domain admission still runs before filtering.
"""

from fractions import Fraction
import json
import math
import operator
import polars as pl

from .fast import Unavailable
from .native_identity import native_key


def membership(name, values, source):
    """One hash membership test for identity `name` in `values`.

    Keys are canonical native keys; a multi-column key compares its columns
    as one struct, so no JSON is formed per row. Raises Unavailable when an
    identity has no exact native column form."""
    if not values:
        return pl.lit(False)
    if name == "group":
        if not all(isinstance(v, str) for v in values):
            raise Unavailable("Native group membership")
        return pl.col(source["group_column"]).cast(pl.String).is_in(sorted(values))
    if name != "key" or not all(isinstance(v, str) for v in values):
        raise Unavailable("Native membership of this identity")
    columns = source["pk_columns"]
    # Completed gates may publish hundreds of thousands of keys. Decode and
    # verify the canonical representation as Arrow strings/structs, avoiding
    # one Python dict plus a JSON round trip for every identity in every leaf.
    keys = pl.Series('_witness_keys', list(values), dtype=pl.String)
    try:
        decoded = keys.str.json_decode(pl.Struct({column: pl.String for column in columns}))
        canonical = decoded.struct.json_encode().equals(keys) and all(
            decoded.struct.field(column).null_count() == 0 for column in columns
        )
    except pl.exceptions.PolarsError:
        canonical = False
    if not canonical:
        raise Unavailable("Native key membership needs canonical keys")
    if len(columns) == 1:
        (column,) = columns
        return pl.col(column).cast(pl.String).is_in(decoded.struct.field(column).implode())
    return pl.struct([pl.col(c).cast(pl.String) for c in columns]).is_in(decoded.implode())


_REVERSE = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le", "eq": "eq", "ne": "ne"}
_COMPARE = {op: getattr(operator, op) for op in _REVERSE}


def simple_filter(e):
    """Syntactic guard shared by window eligibility and its memory model."""
    if e.op in ("and", "or", "not"):
        return all(simple_filter(item) for item in e.args)
    if e.op == "lit":
        return isinstance(e.args[0], bool) or e.args[0] is None
    if e.op == "known":
        return e.args[0].op == "field"
    if e.op not in _REVERSE:
        return False
    left, right = e.args
    if left.op == "lit":
        left, right = right, left
    return (left.op == "field" and right.op == "lit"
            and (e.op in ("eq", "ne") or not isinstance(right.args[0], str)))


def _for_nonnull(column, value):
    # A constant comparison on the non-NULL domain must stay unknown on
    # NULLs, in particular when a NOT consumes the result.
    return pl.when(column.is_null()).then(pl.lit(None, dtype=pl.Boolean)).otherwise(pl.lit(value))


def _numeric_cut(column, dtype, op, literal):
    value = Fraction(literal)
    if dtype in (pl.Float32, pl.Float64):
        # Each finite double has one canonical decimal (the oracle's
        # Fraction(str(x))). The decimal and x are ordered consistently.
        # If the literal rounds to x but differs from its canonical
        # decimal, no other double's canonical decimal can lie between
        # them: it would also round to x. This includes halfway ties.
        column = column.cast(pl.Float64)
        try:
            point = float(value)
        except OverflowError:
            return _for_nonnull(column, _COMPARE[op](0, value))
        if not math.isfinite(point):
            raise Unavailable("Float cut outside the finite domain")
        represented = Fraction(str(point))
        bound = pl.lit(point, dtype=pl.Float64)
    else:
        if dtype.is_decimal():
            if not isinstance(dtype.scale, int) or not 0 <= dtype.scale <= 38:
                raise Unavailable("Unknown decimal scale")
            value *= 10 ** dtype.scale
            column = column.to_physical()
        elif not (dtype.is_integer() or dtype == pl.Boolean):
            raise Unavailable("Native field type")
        # Floor, including for negative literals. The next larger integer
        # is strictly above any fractional remainder.
        unsigned = dtype == pl.UInt128
        lo, hi = (0, 2**128 - 1) if unsigned else (-2**127, 2**127 - 1)
        if value < lo or value > hi:
            return _for_nonnull(column, _COMPARE[op](0, value))
        represented = value.numerator // value.denominator
        width = pl.UInt128 if unsigned else pl.Int128
        column = column.cast(width)
        bound = pl.lit(represented, dtype=width)
    if represented != value:
        if op in ("eq", "ne"):
            return _for_nonnull(column, op == "ne")
        below = represented < value
        if op in ("lt", "le"):
            op = "le" if below else "lt"
        else:
            op = "gt" if below else "ge"
    return _COMPARE[op](column, bound)


def predicate(e, frame, source):
    if e.op == "or" and e.equality_membership is not None:
        name, values = e.equality_membership
        if name == "key" and len(values) >= 8:
            try:
                return membership(name, values, source)
            except Unavailable:
                pass
    if e.op == "lit" and (isinstance(e.args[0], bool) or e.args[0] is None):
        return pl.lit(e.args[0], dtype=pl.Boolean)
    if e.op in ("and", "or"):
        a, b = (predicate(x, frame, source) for x in e.args)
        return a & b if e.op == "and" else a | b
    if e.op == "not":
        return ~predicate(e.args[0], frame, source)
    if e.op == "known" and e.args[0].op == "field":
        name = e.args[0].args[0]
        if name == "key":
            return pl.lit(True)
        return pl.col(_physical(source, name)).is_not_null()
    if e.op not in _REVERSE:
        raise Unavailable("Native selection needs an ordered scalar cut")
    left, right = e.args
    op = e.op
    if left.op == "lit" and right.op == "field":
        left, right = right, left
        op = _REVERSE[op]
    if left.op != "field" or right.op != "lit":
        raise Unavailable("Retain nonliteral/native arithmetic on the exact backend")
    name = left.args[0]
    value = right.args[0]
    if value is None:
        return pl.lit(None, dtype=pl.Boolean)
    if name == "key":
        if not isinstance(value, str) or e.op not in ("eq", "ne"):
            raise Unavailable("Native key comparison")
        try:
            key = json.loads(value)
            canonical = (
                isinstance(key, dict)
                and set(key) == set(source["pk_columns"])
                and native_key(key, source["pk_columns"]) == value
            )
        except (ValueError, TypeError):
            canonical = False
        if canonical:
            comparison = pl.all_horizontal(
                [pl.col(c).cast(pl.String) == str(key[c]) for c in source["pk_columns"]]
            )
        else:
            comparison = (
                pl.struct(
                    [pl.col(c).cast(pl.String) for c in source["pk_columns"]]
                ).struct.json_encode()
                == value
            )
        return comparison if e.op == "eq" else ~comparison
    physical = _physical(source, name)
    column = pl.col(physical)
    dtype = frame.schema[physical]
    if name == "group":
        column = column.cast(pl.String)
        dtype = pl.String
    if dtype == pl.String:
        if not isinstance(value, str) or e.op not in ("eq", "ne"):
            raise Unavailable("Native string comparison")
        return _COMPARE[op](column, pl.lit(value))
    if dtype == pl.Null:
        return column.cast(pl.Boolean)
    return _numeric_cut(column, dtype, op, value)


def _physical(source, name):
    if name in ("value", "group"):
        return source[name + "_column"]
    return source.get("extra_columns", {}).get(name, name)


def witness_mask(compilation, action, source):
    from .side_witness import published

    op = compilation.query.ops[action.at]
    return membership(op.by, published(compilation, action.at), source)


def select_prefix(compilation, node, frame, source):
    """Return a proved ready prefix and its remaining action offset."""
    prefix = 0
    offset = 0
    for action in node.actions:
        if action.rule == "READ":
            offset += 1
            continue
        if action.rule == "WITNESS" and action.at == prefix:
            try:
                mask = witness_mask(compilation, action, source)
            except Unavailable:
                break
            frame = frame.filter(mask)
            prefix += 1
            offset += 1
            continue
        if action.rule != "POINTWISE" or action.at != prefix:
            break
        op = compilation.query.ops[prefix]
        if op.kind == "select":
            try:
                mask = predicate(op.expression, frame, source)
            except Unavailable:
                break
            frame = frame.filter(mask)
        elif op.kind != "project":
            break
        prefix += 1
        offset += 1
    return frame, prefix, offset


def counts_presence_only(query, node):
    """Does a local duration count consume the value before any other use?"""
    if node.children or len(node.sources) != 1 or query.inputs:
        return False
    prefix = 0
    for action in node.actions:
        if action.rule == 'READ':
            continue
        if action.at != prefix:
            return False
        op = query.ops[prefix]
        if action.rule == 'LIFT':
            return op.kind == 'fold' and op.aggregate == 'count' and op.by != 'value'
        if not ((action.rule == 'COMPLETE' and op.kind == 'gate') or
                (action.rule == 'POINTWISE' and op.kind == 'select')):
            return False
        if op.by == 'value' or 'value' in op.expression.fields():
            return False
        prefix += 1
    return False


def completed_gate_filter(compilation, node, frame, source, prefix, offset):
    """Lower a completed existence gate and a row predicate on the resident input.

    The witness predicate sees the entire admitted input, including rows
    discarded by the later predicate. Only the latter's survivors need a
    membership check. Call once after all objects of the source have been
    read, never on a row group or on a batch in isolation.
    """
    if not frame.height or node.children or len(node.sources) != 1 or offset + 2 >= len(node.actions):
        return None
    gate, select = node.actions[offset:offset + 2]
    if (gate.rule != 'COMPLETE' or gate.at != prefix or select.rule != 'POINTWISE'
            or select.at != prefix + 1):
        return None
    query = compilation.query
    op, condition = query.ops[prefix:prefix + 2]
    if op.kind != 'gate' or condition.kind != 'select' or op.by not in ('key', 'group', 'all'):
        return None
    from .coalesce import split_invariant_chain
    from .planner import contextual_infer, missing_axes

    # A subsequent rank or row-sensitive result can observe coalescing at the
    # gate. Leave these to the general implementation.
    if not split_invariant_chain(query, prefix + 1, node.actions[offset + 1:]):
        return None
    needs = contextual_infer(query, compilation.layout)[1][prefix]
    if missing_axes(node.cells, needs, compilation.layout):
        return None
    keys = (list(source['pk_columns']) if op.by == 'key' else
            [source['group_column']] if op.by == 'group' else [])
    # Native equality must coincide with the logical string identity.
    if any(frame[k].null_count() or (frame[k].dtype != pl.String and not frame[k].dtype.is_integer())
           for k in keys):
        return None
    try:
        witness = predicate(op.expression, frame, source).fill_null(False)
        keep = predicate(condition.expression, frame, source).fill_null(False)
    except Unavailable:
        return None
    if not keys:
        return frame.filter(keep) if frame.select(witness.any()).item() else frame.clear()
    matches = frame.lazy().filter(witness).select(keys).collect()
    return frame.filter(keep).join(matches, on=keys, how='semi', maintain_order='left')


def select_prefix_lazy(compilation, node, lazy, source):
    """`select_prefix` over a LazyFrame: the same row-local cuts, left for the
    scan to push down (statistics pruning, projection) before materializing."""
    from types import SimpleNamespace

    proxy = SimpleNamespace(schema=lazy.collect_schema())
    prefix = 0
    offset = 0
    for action in node.actions:
        if action.rule == "READ":
            offset += 1
            continue
        if action.rule == "WITNESS" and action.at == prefix:
            try:
                mask = witness_mask(compilation, action, source)
            except Unavailable:
                break
            lazy = lazy.filter(mask)
            prefix += 1
            offset += 1
            continue
        if action.rule != "POINTWISE" or action.at != prefix:
            break
        op = compilation.query.ops[prefix]
        if op.kind == "select":
            try:
                mask = predicate(op.expression, proxy, source)
            except Unavailable:
                break
            lazy = lazy.filter(mask)
        elif op.kind != "project":
            break
        prefix += 1
        offset += 1
    return lazy, prefix, offset
