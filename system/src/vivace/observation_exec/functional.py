"""Construct integral/support information from a temporal continuation.

See Appendix A of the technical supplement for the composition rule.
The state is a product of an additive integral, union/any support, and group
presence. It does not contain the producer's numeric timeline.
"""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from collections import defaultdict
from math import lcm
import json

from .algebra import Record, field
from .symbolic import rational, substitute, is_linear, UnsupportedSymbolic


def union(windows):
    result = []
    for a, b in sorted(windows):
        if a >= b:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return tuple(result)


def pack(windows):
    return json.dumps(
        [[str(a), str(b)] for a, b in union(windows)], separators=(",", ":")
    )


def unpack(value):
    return tuple((F(a), F(b)) for a, b in json.loads(value))


def support_union_table(table):
    """Union each group's intervals using only endpoint order, without counts.

    For equal starts, only the largest end affects membership. In start order,
    a new connected component begins exactly beyond the preceding maximum end.
    This preserves nested, overlapping and touching intervals at exact integer
    timestamps. It is valid only for support, not a count-bearing output.
    """
    import polars as pl

    ordered = (
        table.select("_g", "_a", "_b")
        .group_by("_g", "_a")
        .agg(pl.col("_b").max())
        .sort("_g", "_a")
    )
    connected = ordered.with_columns(
        pl.col("_b").cum_max().over("_g").alias("_max_end")
    ).with_columns(pl.col("_max_end").shift(1).over("_g").alias("_previous_end"))
    connected = connected.with_columns(
        (pl.col("_previous_end").is_null() | (pl.col("_a") > pl.col("_previous_end")))
        .cast(pl.Int64)
        .cum_sum()
        .over("_g")
        .alias("_component")
    )
    return connected.group_by("_g", "_component").agg(
        pl.col("_a").min(), pl.col("_b").max()
    ).select("_g", "_a", "_b")


@dataclass(frozen=True)
class FunctionalProgram:
    coefficients: tuple[F, F, F]  # S, non-NULL count N, row count R
    constant: F
    defined: str  # known / rows / world
    presence: str  # producer relation's group domain
    support: str  # windows / any
    outer: str  # sum / mean
    outer_domain: str
    by: str

    @property
    def fields(self):
        return (
            "integral",
            "defined_windows" if self.support == "windows" else "defined_any",
            "present_any",
        )

    def combine(self, states):
        states = list(states)
        return (
            sum((s[0] for s in states), F(0)),
            pack(w for s in states for w in unpack(s[1]))
            if self.support == "windows"
            else any(s[1] for s in states),
            any(s[2] for s in states),
        )

    def value(self, state):
        defined = bool(unpack(state[1])) if self.support == "windows" else state[1]
        if not defined:
            return None
        if self.support == "any":
            return self.constant if self.outer == "mean" else state[0]
        duration = sum((b - a for a, b in unpack(state[1])), F(0))
        numerator = state[0] + self.constant * duration
        return numerator / duration if self.outer == "mean" else numerator

    def lift_records(self, records, time_domain):
        groups = defaultdict(list)
        for r in records:
            groups["*" if self.by == "all" else r.data[self.by]].append(r)
        if self.by == "all":
            groups.setdefault("*", [])
        result = []
        cs, cn, cr = self.coefficients
        for key, rs in groups.items():
            integral = sum(
                (
                    (
                        cs * F(r.data["value"]) + cn + cr
                        if r.data.get("value") is not None
                        else cr
                    )
                    * (r.end - r.start)
                    for r in rs
                ),
                F(0),
            )
            known = [(r.start, r.end) for r in rs if r.data.get("value") is not None]
            raw = [(r.start, r.end) for r in rs]
            windows = {"known": known, "rows": raw, "world": time_domain}[self.defined]
            present = {"known": bool(known), "rows": bool(raw), "world": True}[
                self.presence
            ]
            state = (
                integral,
                pack(windows) if self.support == "windows" else bool(windows),
                present,
            )
            result.append(
                Record(
                    None,
                    None,
                    {
                        **({self.by: key} if self.by != "all" else {}),
                        "__state__": state,
                    },
                )
            )
        return result

    def lift_table(self, table, value_scale, time_scale, time_domain):
        """Use weighted sums and support union at the inferred granularity."""
        import polars as pl
        from .fast import Unavailable

        cs, cn, cr = self.coefficients
        scale = lcm(cs.denominator * value_scale, cn.denominator, cr.denominator)
        coefficients = (
            cs.numerator * (scale // (cs.denominator * value_scale)),
            cn.numerator * (scale // cn.denominator),
            cr.numerator * (scale // cr.denominator),
        )
        weight = pl.col("_b").cast(pl.Int128) - pl.col("_a").cast(pl.Int128)
        maximum = (
            (table["_v"].abs().max() or 0) * abs(coefficients[0])
            + abs(coefficients[1])
            + abs(coefficients[2])
        )
        if (
            scale >= 2**126
            or max(map(abs, coefficients)) >= 2**126
            or maximum * table.height * (table.select(weight.max()).item() or 0)
            >= 2**126
        ):
            raise Unavailable("Functional integral exceeds Int128")
        known = pl.col("_v").is_not_null()
        density = (
            pl.col("_v").fill_null(0) * coefficients[0]
            + known.cast(pl.Int128) * coefficients[1]
            + pl.lit(coefficients[2], dtype=pl.Int128)
        )
        aggregates = table.group_by("_g").agg(
            (density * weight).sum().alias("_integral"), known.any().alias("_known")
        )
        supports = {}
        if self.support == "windows" and self.defined != "world":
            basis = table.filter(known) if self.defined == "known" else table
            for g, a, b in support_union_table(basis).iter_rows():
                supports.setdefault(g, []).append((F(a, time_scale), F(b, time_scale)))
        result = []
        for g, total, any_known in aggregates.iter_rows():
            has_defined = any_known if self.defined == "known" else True
            windows = time_domain if self.defined == "world" else supports.get(g, ())
            state = (
                F(total, scale * time_scale),
                pack(windows) if self.support == "windows" else has_defined,
                any_known if self.presence == "known" else True,
            )
            result.append(
                Record(
                    None,
                    None,
                    {**({self.by: g} if self.by != "all" else {}), "__state__": state},
                )
            )
        return result


def derive_functional(query, at, schemas, decoder):
    producer = query.ops[at]
    if producer.kind != "at":
        return None
    env = {n: field(n) for n in schemas[at + 1].fields}
    env.update(decoder(producer.aggregate))
    end = at + 1
    while end < len(query.ops) and query.ops[end].kind in ("map", "extend", "project"):
        op = query.ops[end]
        if op.kind == "map":
            env["value"] = substitute(op.expression, env)
        elif op.kind == "extend":
            env.update({n: substitute(e, env) for n, e in op.assignments})
        else:
            env = {n: env[n] for n in op.columns}
        end += 1
    if end >= len(query.ops) or query.ops[end].kind != "fold":
        return None
    outer = query.ops[end]
    if outer.aggregate not in ("sum", "mean") or outer.by != producer.by:
        raise UnsupportedSymbolic(
            "Functional rule needs a sum/mean fold with unchanged grouping"
        )
    value = rational(env["value"]).normalized()
    if not value.numerator:
        value = replace(value, denominator=(((), F(1)),))
    if (
        len(value.denominator) != 1
        or value.denominator[0][0]
        or not is_linear(value.numerator)
    ):
        raise UnsupportedSymbolic(
            "Temporal integral cannot commute through a remaining ratio/product"
        )
    co = dict(value.numerator)
    if any(set(powers) - {"s", "n", "rows"} for powers in co):
        raise UnsupportedSymbolic(
            "Temporal integral needs additive producer coordinates"
        )
    presence = (
        "world"
        if producer.by == "all"
        else (
            "known"
            if producer.domain == "observed" and producer.aggregate != "count_all"
            else "rows"
        )
    )
    needed = set()
    for guard in value.guards:
        if not guard.fields():
            if guard.eval({}) is not True:
                raise UnsupportedSymbolic("Undefined constant expression")
        elif (
            guard.op == "positive"
            and guard.args[0].op == "field"
            and guard.args[0].args[0] in ("n", "rows")
        ):
            needed.add(guard.args[0].args[0])
        else:
            raise UnsupportedSymbolic("Functional guard has no registered support law")
    defined = "known" if "n" in needed else ("rows" if "rows" in needed else presence)
    if presence == "known":
        defined = "known"
    coefficients = tuple(co.get((n,), F(0)) for n in ("s", "n", "rows"))
    if defined == "known" and coefficients[2]:
        raise UnsupportedSymbolic(
            "Row count masked by known-value coverage needs a timeline"
        )
    constant = co.get((), F(0))
    support = (
        "any"
        if (outer.aggregate == "sum" and not constant)
        or (outer.aggregate == "mean" and not any(coefficients))
        else "windows"
    )
    return end + 1, FunctionalProgram(
        coefficients,
        constant,
        defined,
        presence,
        support,
        outer.aggregate,
        outer.domain,
        outer.by,
    )
