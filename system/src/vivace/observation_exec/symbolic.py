"""Exact continuation normalization and additive state projection.

The algebra derives linear projections from normalized observations. It never
uses a query name or a catalog of whole query patterns.
"""

from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache, cached_property

from .algebra import Expr, field, lit, expr

MOMENTS = ("s", "q", "n", "rows", "lo", "hi")


class UnsupportedSymbolic(ValueError):
    pass


def poly(terms):
    merged = {}
    for powers, coefficient in terms:
        key = tuple(sorted(powers))
        merged[key] = merged.get(key, F(0)) + F(coefficient)
    return tuple(sorted((k, v) for k, v in merged.items() if v))


def constant(v):
    return poly([((), F(v))])


@lru_cache(maxsize=1024)
def variable(v):
    return poly([((v,), F(1))])


def add(a, b):
    return poly(a + b)


def scale(a, c):
    return poly([(k, v * c) for k, v in a])


def multiply(a, b):
    return poly([(x + y, c * d) for x, c in a for y, d in b])


def variables(p):
    return {v for powers, c in p for v in powers}


def is_linear(p):
    return all(len(k) <= 1 for k, c in p)


def polynomial_expr(p):
    result = lit(0)
    for powers, c in p:
        term = lit(c)
        for v in powers:
            term = expr("mul", term, field(v))
        result = expr("add", result, term)
    return result


def positive_denominator(p):
    return len(p) == 1 and p[0][1] > 0 and set(p[0][0]) <= {"n", "rows"}


def unique(items):
    return tuple(dict.fromkeys(items))


@dataclass(frozen=True)
class Rational:
    numerator: tuple
    denominator: tuple = (((), F(1)),)
    guards: tuple[Expr, ...] = ()

    def normalized(self):
        n, d = self.numerator, self.denominator
        if not d:
            raise UnsupportedSymbolic("Identically zero denominator")
        # Constant scale and common monomial cancellation preserve guards.
        factors = set.intersection(*(set(k) for k, c in d)) if d else set()
        if n:
            factors &= set.intersection(*(set(k) for k, c in n))
        else:
            factors = set()
        for factor in sorted(factors):
            n = poly(
                [
                    (tuple(x for j, x in enumerate(k) if j != k.index(factor)), c)
                    for k, c in n
                ]
            )
            d = poly(
                [
                    (tuple(x for j, x in enumerate(k) if j != k.index(factor)), c)
                    for k, c in d
                ]
            )
        if len(d) == 1:
            c = d[0][1]
            n, d = scale(n, 1 / c), scale(d, 1 / c)
        return Rational(n, d, unique(self.guards))


def rational(e):
    if e.op == "lit":
        if not isinstance(e.args[0], (F, int, bool)):
            raise UnsupportedSymbolic("Nonnumeric literal")
        return Rational(constant(e.args[0]))
    if e.op == "field":
        if e.args[0] not in MOMENTS:
            raise UnsupportedSymbolic("Nonnumeric or opaque field")
        return Rational(variable(e.args[0]))
    if e.op == "guard":
        result = rational(e.args[1])
        return Rational(
            result.numerator, result.denominator, unique(result.guards + (e.args[0],))
        )
    if e.op not in ("add", "sub", "mul", "div"):
        raise UnsupportedSymbolic(
            "Numeric expression includes a Boolean/nonalgebraic operation"
        )
    a, b = map(rational, e.args)
    guards = unique(a.guards + b.guards)
    if e.op in ("add", "sub"):
        n = add(
            multiply(a.numerator, b.denominator),
            scale(multiply(b.numerator, a.denominator), 1 if e.op == "add" else -1),
        )
        return Rational(n, multiply(a.denominator, b.denominator), guards).normalized()
    if e.op == "mul":
        return Rational(
            multiply(a.numerator, b.numerator),
            multiply(a.denominator, b.denominator),
            guards,
        ).normalized()
    guard = expr("ne", polynomial_expr(b.numerator), lit(0))
    if b.numerator == variable("n"):
        guard = expr("positive", field("n"))
    if b.numerator == variable("rows"):
        guard = expr("positive", field("rows"))
    return Rational(
        multiply(a.numerator, b.denominator),
        multiply(a.denominator, b.numerator),
        unique(guards + (guard,)),
    ).normalized()


def guarded(value, guards):
    for guard in reversed(unique(guards)):
        value = Expr("guard", (guard, value))
    return value


def substitute(e, environment):
    @lru_cache(maxsize=None)
    def visit(node):
        if node.op == "field":
            return environment.get(node.args[0], node)
        return Expr(
            node.op, tuple(visit(a) if isinstance(a, Expr) else a for a in node.args)
        )

    return visit(e)


def normalize(e):
    if e.op in ("le", "lt", "ge", "gt", "eq", "ne"):
        try:
            a, b = map(rational, e.args)
        except UnsupportedSymbolic:
            # Comparisons of grouping metadata remain ordinary expressions.
            if not (e.fields() & set(MOMENTS)):
                return e
            raise
        if not positive_denominator(a.denominator) or not positive_denominator(
            b.denominator
        ):
            raise UnsupportedSymbolic(
                "Denominator sign is not certified by the aggregate domain"
            )
        p = add(
            multiply(a.numerator, b.denominator),
            scale(multiply(b.numerator, a.denominator), -1),
        )
        if p:
            p = scale(p, 1 / abs(p[0][1]))
        return guarded(Expr(e.op, (Expr("poly", (p,)), lit(0))), a.guards + b.guards)
    if e.op in ("and", "or", "not"):
        return Expr(e.op, tuple(normalize(a) for a in e.args))
    if e.op == "known":
        try:
            r = rational(e.args[0])
            return Expr("all_guards", r.guards)
        except UnsupportedSymbolic:
            return Expr("known", (normalize(e.args[0]),))
    if e.op in ("field", "lit") and not (e.fields() & set(MOMENTS)):
        return e
    r = rational(e).normalized()
    return guarded(Expr("ratio", (r.numerator, r.denominator)), r.guards)


def state_requirements(e, polynomials, atoms, supports):
    if e.op == "poly":
        polynomials.append(e.args[0])
        return
    if e.op == "ratio":
        polynomials.extend(e.args)
        return
    if e.op == "positive" and e.args[0].op == "field":
        supports.add(e.args[0].args[0])
        return
    if e.op == "field" and e.args[0] in MOMENTS:
        polynomials.append(variable(e.args[0]))
        return
    for a in e.args:
        if isinstance(a, Expr):
            state_requirements(a, polynomials, atoms, supports)


def vector(p, names):
    return [sum(c for k, c in p if k == (v,)) for v in names]


def echelon(polynomials):
    # Coefficients of all partial derivatives span the essential additive
    # directions. Nonadditive extrema are retained as separate atoms.
    names = tuple(v for v in MOMENTS if v not in ("lo", "hi"))
    rows = []
    atoms = set()
    for p in polynomials:
        atoms |= variables(p) & {"lo", "hi"}
        derivative_rows = {}
        for powers, c in p:
            for i, v in enumerate(names):
                if v not in powers:
                    continue
                reduced = list(powers)
                reduced.remove(v)
                row = derivative_rows.setdefault(tuple(reduced), [F(0)] * len(names))
                row[i] += c * powers.count(v)
        rows.extend(derivative_rows.values())
    rows = sorted(set(tuple(r) for r in rows))
    rows = [list(r) for r in rows]
    pivot_row = 0
    for col in range(len(names)):
        found = next((i for i in range(pivot_row, len(rows)) if rows[i][col]), None)
        if found is None:
            continue
        rows[pivot_row], rows[found] = rows[found], rows[pivot_row]
        scale_by = rows[pivot_row][col]
        rows[pivot_row] = [x / scale_by for x in rows[pivot_row]]
        for i in range(len(rows)):
            if i == pivot_row:
                continue
            f = rows[i][col]
            rows[i] = [x - f * y for x, y in zip(rows[i], rows[pivot_row])]
        pivot_row += 1
    return names, tuple(tuple(r) for r in rows[:pivot_row]), tuple(sorted(atoms))


@lru_cache(maxsize=4096)
def coordinates(p, names, basis):
    v = vector(p, names)
    coeff = []
    for row in basis:
        pivot = next(i for i, x in enumerate(row) if x)
        factor = v[pivot]
        coeff.append(factor)
        v = [x - factor * y for x, y in zip(v, row)]
    if any(v):
        raise UnsupportedSymbolic("Projection cannot reconstruct required form")
    return tuple(coeff)


def eval_poly(p, environment):
    out = F(0)
    for powers, c in p:
        value = c
        for v in powers:
            if environment[v] is None:
                return None
            value *= environment[v]
        out += value
    return out


@dataclass(frozen=True)
class Projection:
    names: tuple
    basis: tuple
    atoms: tuple
    supports: tuple
    cap: F | None = None
    presence: bool = True
    atom_cuts: tuple = ()

    @cached_property
    def required_moments(self):
        return (
            frozenset(v for row in self.basis for v, c in zip(self.names, row) if c)
            | frozenset(self.atoms) | frozenset(self.supports)
            | (frozenset(("p",)) if self.presence else frozenset())
        )

    @cached_property
    def merge_laws(self):
        return (
            ("add",) * len(self.basis)
            + tuple("min" if atom == "lo" else "max" for atom in self.atoms)
            + ("or",) * (len(self.supports) + int(self.presence))
        )

    def encode_atom(self, name, value):
        cuts = dict(self.atom_cuts).get(name)
        if value is None or not cuts:
            return value
        for i, cut in enumerate(cuts):
            if value == cut:
                return cut
            if value < cut:
                return cut - 1 if i == 0 else (cuts[i - 1] + cut) / 2
        return cuts[-1] + 1

    @cached_property
    def fields(self):
        return (
            tuple(f"b{i}" for i in range(len(self.basis)))
            + self.atoms
            + tuple("seen_" + v for v in self.supports)
            + (("present",) if self.presence else ())
        )

    def encode(self, state):
        numbers = tuple(
            sum((c * state[v] for v, c in zip(self.names, row) if c), F(0))
            for row in self.basis
        )
        if self.cap is not None:
            numbers = (min(numbers[0], self.cap),)
        return (
            numbers
            + tuple(self.encode_atom(v, state[v]) for v in self.atoms)
            + tuple(state[v] > 0 for v in self.supports)
            + ((bool(state["p"]),) if self.presence else ())
        )

    def merge(self, states):
        states = list(states)
        out = []
        for i, law in enumerate(self.merge_laws):
            if law == "add":
                value = sum((s[i] for s in states), F(0))
                out.append(min(value, self.cap) if self.cap is not None else value)
            elif law in ("min", "max"):
                values = [s[i] for s in states if s[i] is not None]
                out.append((min(values) if law == "min" else max(values)) if values else None)
            else:
                out.append(any(s[i] for s in states))
        return tuple(out)

    @cached_property
    def _linear_recipes(self):
        # Projection and polynomial expressions are immutable query objects.
        # Only coefficient recipes are cached; no input or aggregation state.
        return {}

    def polynomial(self, p, state):
        recipes = self._linear_recipes
        if p not in recipes:
            recipe = None
            if is_linear(p):
                constant_part = sum(c for k, c in p if not k)
                additive = poly([(k, c) for k, c in p if k and k[0] not in self.atoms])
                terms = tuple((i,c) for i,c in enumerate(coordinates(additive,self.names,self.basis)) if c)
                atoms = tuple((len(self.basis)+self.atoms.index(k[0]),c)
                              for k,c in p if k and k[0] in self.atoms)
                recipe = constant_part, terms, atoms
            recipes[p] = recipe
        recipe = recipes[p]
        if recipe is not None:
            value, terms, atoms = recipe
            if not value and len(terms)==1 and terms[0][1]==1 and not atoms:
                return state[terms[0][0]]
            for index,c in terms:
                value += state[index] if c==1 else -state[index] if c==-1 else c*state[index]
            for index,c in atoms:
                x=state[index]
                if x is None:
                    return None
                value += x if c==1 else -x if c==-1 else c*x
            return value
        environment = {v: F(0) for v in self.names}
        for i in reversed(range(len(self.basis))):
            row = self.basis[i]
            pivot = next(j for j, c in enumerate(row) if c)
            environment[self.names[pivot]] = (
                state[i]
                - sum(
                    c * environment[v]
                    for j, (v, c) in enumerate(zip(self.names, row))
                    if j != pivot
                )
            ) / row[pivot]
        environment.update(
            {v: state[len(self.basis) + i] for i, v in enumerate(self.atoms)}
        )
        return eval_poly(p, environment)

    def evaluate(self, e, state, metadata):
        if e.op == "poly":
            return self.polynomial(e.args[0], state)
        if e.op == "ratio":
            n, d = (self.polynomial(p, state) for p in e.args)
            return n / d if n is not None and d else None
        if e.op == "positive":
            name = e.args[0].args[0]
            if name in self.supports:
                return state[
                    len(self.basis) + len(self.atoms) + self.supports.index(name)
                ]
            if name == "n" and self.atoms:
                return state[len(self.basis)] is not None
            return self.polynomial(variable(name), state) > 0
        if e.op == "all_guards":
            return all(self.evaluate(a, state, metadata) is True for a in e.args)
        if e.op == "guard":
            return (
                self.evaluate(e.args[1], state, metadata)
                if self.evaluate(e.args[0], state, metadata) is True
                else None
            )
        if e.op == "field":
            return (
                self.polynomial(variable(e.args[0]), state)
                if e.args[0] in MOMENTS
                else metadata[e.args[0]]
            )
        if e.op == "lit":
            return e.args[0]
        vals = tuple(Expr("lit", (self.evaluate(a, state, metadata),)) for a in e.args)
        return Expr(e.op, vals).eval({})


def threshold_cuts(expressions, atom):
    """Every use must be an affine comparison on this ordered atom alone."""
    cuts = []

    def visit(e):
        if e.op == "positive" and e.args[0] == field(atom):
            cuts.append(F(0))
            return True
        if e.op in ("le", "lt", "ge", "gt", "eq", "ne") and e.args[0].op == "poly":
            p = e.args[0].args[0]
            if atom not in variables(p):
                return True
            if not is_linear(p) or not variables(p) <= {atom}:
                return False
            coefficient = sum(c for powers, c in p if powers == (atom,))
            constant = sum(c for powers, c in p if not powers)
            if not coefficient:
                return False
            cuts.append(-constant / coefficient)
            return True
        if e.op == "poly":
            return atom not in variables(e.args[0])
        if e.op == "ratio":
            return all(atom not in variables(p) for p in e.args)
        if e.op == "field":
            return e.args[0] != atom
        return all(visit(a) for a in e.args if isinstance(a, Expr))

    return tuple(sorted(set(cuts))) if all(visit(e) for e in expressions) else ()


def derive(expressions):
    normalized = tuple(normalize(e) for e in expressions)
    polynomials = []
    atoms = set()
    supports = set()
    for e in normalized:
        state_requirements(e, polynomials, atoms, supports)
    names, basis, atoms = echelon(polynomials)
    remaining = []
    for name in sorted(supports):
        if name == "n" and atoms:
            continue
        try:
            coordinates(variable(name), names, basis)
        except UnsupportedSymbolic:
            remaining.append(name)
    cuts = tuple((atom, threshold_cuts(normalized, atom)) for atom in atoms)
    return normalized, Projection(
        names,
        basis,
        atoms,
        tuple(remaining),
        atom_cuts=tuple((a, c) for a, c in cuts if c),
    )
