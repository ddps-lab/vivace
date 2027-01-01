"""Constructive finite observers of a rational mean; no history sampling.

Appendix A of the technical supplement gives the conditions for reducing a weighted mean.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from collections import deque

from .algebra import Expr, expr, field, lit
from .symbolic import Projection, UnsupportedSymbolic

MEAN = "__observer_mean__"
COMPARISONS = {"lt", "le", "gt", "ge", "eq", "ne"}


class RootNeeded(Exception):
    def __init__(self, root):
        self.root = root
        super().__init__(str(root))


@dataclass(frozen=True)
class Affine:
    a: F
    b: F


def numeric(value):
    if isinstance(value, Affine):
        return value
    if isinstance(value, (F, int, bool)):
        return Affine(F(0), F(value))
    raise UnsupportedSymbolic("Finite observer requires rational scalar arithmetic")


def arithmetic(op, left, right):
    a, b = numeric(left), numeric(right)
    if op == "add":
        return Affine(a.a + b.a, a.b + b.b)
    if op == "sub":
        return Affine(a.a - b.a, a.b - b.b)
    if op == "mul" and not (a.a and b.a):
        return Affine(a.a * b.b + a.b * b.a, a.b * b.b)
    if op == "div" and not b.a:
        return None if not b.b else Affine(a.a / b.b, a.b / b.b)
    raise UnsupportedSymbolic("Nonaffine mean scalar requires symbolic fallback")


@lru_cache(maxsize=8192)
def abstract_affine(e):
    if e == field(MEAN):
        return Affine(F(1), F(0))
    if e.op == "lit":
        return numeric(e.args[0])
    if e.op in {"add", "sub", "mul", "div"}:
        return arithmetic(e.op, *(abstract_affine(a) for a in e.args))
    raise UnsupportedSymbolic("Not an unconditional affine scalar")


@lru_cache(maxsize=8192)
def mean_expression(e):
    if e == expr("div", field("s"), field("n")):
        return field(MEAN)
    if e == expr("known", expr("div", field("n"), field("n"))):
        return expr("known", field(MEAN))
    return Expr(
        e.op,
        tuple(mean_expression(a) if isinstance(a, Expr) else a for a in e.args),
    )


def roots(expressions):
    seen, result = set(), set()

    def visit(e):
        if e in seen:
            return
        seen.add(e)
        if e.op in COMPARISONS:
            try:
                d = arithmetic("sub", *(abstract_affine(a) for a in e.args))
                if d.a:
                    result.add(-d.b / d.a)
            except UnsupportedSymbolic:
                pass  # Cell evaluation must still prove this comparison constant.
        for a in e.args:
            if isinstance(a, Expr):
                visit(a)

    for e in expressions:
        visit(e)
    return tuple(sorted(result))


def cell_evaluator(lo=None, hi=None, point=None, undefined=False):
    """Every varying comparison is checked for an interior root before evaluation."""
    sample = (
        point
        if point is not None
        else F(0)
        if lo is None and hi is None
        else hi - 1
        if lo is None
        else lo + 1
        if hi is None
        else (lo + hi) / 2
    )

    @lru_cache(maxsize=None)
    def evaluate(e):
        if e.op == "field":
            if e.args[0] == MEAN:
                return None if undefined else Affine(F(point is None), point or F(0))
            if e.args[0] in {"s", "n", "q", "rows", "lo", "hi"}:
                raise UnsupportedSymbolic("Another aggregate coordinate remains live")
            return e  # Fixed grouping metadata can be returned unchanged.
        if e.op == "lit":
            return e.args[0]
        args = tuple(evaluate(a) for a in e.args)
        if e.op == "known":
            if isinstance(args[0], Expr):
                raise UnsupportedSymbolic("Metadata-dependent definedness")
            return args[0] is not None
        if e.op in {"and", "or", "not"}:
            if any(a is not None and not isinstance(a, bool) for a in args):
                raise UnsupportedSymbolic("Metadata-dependent Boolean observation")
            return Expr(e.op, tuple(lit(a) for a in args)).eval({})
        if any(a is None for a in args):
            return None
        if e.op in {"add", "sub", "mul", "div"}:
            return arithmetic(e.op, *args)
        if e.op in COMPARISONS:
            if any(isinstance(a, Expr) for a in args):
                raise UnsupportedSymbolic("Metadata-dependent comparison")
            d = arithmetic("sub", *args)
            if d.a and point is None:
                root = -d.b / d.a
                if (lo is None or root > lo) and (hi is None or root < hi):
                    raise RootNeeded(root)
            value = d.a * sample + d.b
            return expr(e.op, lit(value), lit(0)).eval({})
        raise UnsupportedSymbolic("Unsupported finite observer scalar: " + e.op)

    return evaluate


def observe(outputs, predicates, evaluate):
    for predicate in predicates:
        value = evaluate(predicate)
        if isinstance(value, Expr):
            raise UnsupportedSymbolic("Metadata-dependent selection")
        if value is not True:
            return None  # DROP observes no payload, even if it varies on this cell.
    values = []
    for name, e in outputs:
        value = evaluate(e)
        if isinstance(value, Affine):
            if value.a:
                raise UnsupportedSymbolic("A retained exact numeric output varies")
            value = value.b
        values.append((name, value))
    return tuple(values)


@dataclass(frozen=True)
class FiniteMeanProgram:
    cuts: tuple
    cells: tuple
    undefined: tuple | None
    projection: Projection
    domain_policy: str
    source_aggregate: str = "mean"
    encoding: str = "observer"

    def evaluate(self, state, metadata):
        if self.projection.presence and not state[-1]:
            return None
        if self.projection.supports and not state[len(self.projection.basis)]:
            result = self.undefined
        elif len(self.cuts) >= 2 or self.encoding == "moments":
            s, n = state[:2]
            result = self.undefined if not n else self.cell_moments(s, n)
        elif self.cuts:
            z = state[0]
            result = self.cells[0 if z < 0 else 1 if z == 0 else 2]
        else:
            result = self.cells[0]
        return (
            None
            if result is None
            else {
                name: value.eval(metadata) if isinstance(value, Expr) else value
                for name, value in result
            }
        )

    def cell(self, value):
        for i, cut in enumerate(self.cuts):
            if value <= cut:
                return self.cells[2 * i + (value == cut)]
        return self.cells[-1]

    def cell_moments(self, s, n):
        for i, cut in enumerate(self.cuts):
            z = s - cut * n
            if z <= 0:
                return self.cells[2 * i + (z == 0)]
        return self.cells[-1]


def derive_mean_observer(
    outputs, predicates, *, presence, domain_policy, source_aggregate="mean"
):
    outputs = tuple((name, mean_expression(e)) for name, e in outputs)
    predicates = tuple(mean_expression(e) for e in predicates)
    cuts = roots(tuple(e for _, e in outputs) + predicates)
    pending = deque()
    for i in range(len(cuts) + 1):
        lo, hi = cuts[i - 1] if i else None, cuts[i] if i < len(cuts) else None
        pending.append((lo, hi, None))
        if hi is not None:
            pending.append((None, None, hi))
    cells, refined_cuts = [], []
    while pending:
        lo, hi, point = pending.popleft()
        try:
            value = observe(outputs, predicates, cell_evaluator(lo, hi, point))
        except RootNeeded as needed:
            root = needed.root
            assert (
                point is None
                and (lo is None or lo < root)
                and (hi is None or root < hi)
            )
            pending.extendleft(
                reversed(((lo, root, None), (None, None, root), (root, hi, None)))
            )
            continue
        cells.append(value)
        if point is not None:
            refined_cuts.append(point)
    cuts = tuple(refined_cuts)
    undefined = observe(outputs, predicates, cell_evaluator(undefined=True))
    effective, compact = [], [cells[0]]
    for i, cut in enumerate(cuts):
        if cells[2 * i] != cells[2 * i + 1] or cells[2 * i + 1] != cells[2 * i + 2]:
            effective.append(cut)
            compact.extend(cells[2 * i + 1 : 2 * i + 3])
    effective = tuple(effective)
    if len(effective) >= 2:
        basis, support = ((F(1), F(0)), (F(0), F(1))), ()
    elif effective:
        basis = ((F(1), -effective[0]),)
        support = ("n",) if undefined != compact[1] else ()
    else:
        basis, support = (), ("n",) if undefined != compact[0] else ()
    projection = Projection(("s", "n"), basis, (), support, presence=presence)
    return FiniteMeanProgram(
        effective,
        tuple(compact),
        undefined,
        projection,
        domain_policy,
        source_aggregate,
    )
