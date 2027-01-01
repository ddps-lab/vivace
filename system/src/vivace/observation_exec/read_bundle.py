"""Read several certified source objects within one execution task."""

from math import lcm
import polars as pl
from .fast import bindings, Unavailable


def combine(compilation, tables, headers, *, prefix=0):
    active = [(t, h) for t, h in zip(tables, headers) if t.height]
    if not active:
        return None
    tables, headers = zip(*active)
    first = headers[0]["records"]
    if all(
        h["records"]["fields"] == first["fields"] and t.schema == tables[0].schema
        for t, h in active
    ):
        table = pl.concat(tables)
        return table, {"records": {**first, "rows": table.height}}
    from .algebra import infer

    types = {
        **infer(compilation.query)[0][prefix].types,
        "$from": "number",
        "$to": "number",
    }
    fields = sorted(
        set(compilation.analysis.live[prefix])
        | ({"$from", "$to"} if first["temporal"] else set())
    )
    # Exact per-row fractions stay numerator/denominator strings; scaled numbers
    # joining them become fractions over their scale.
    fractions = {
        name
        for name in fields
        if any(h["records"]["fields"].get(name, {}).get("kind") == "fraction" for _, h in active)
    }
    try:
        envs = [
            bindings(
                t,
                {**h["records"], "fields": {n: d for n, d in h["records"]["fields"].items() if n not in fractions}},
                types,
            )
            for t, h in active
        ]
    except Unavailable:
        return None
    expressions = [[] for _ in active]
    description = {}
    for i, name in enumerate(fields):
        physical = f"src{i}"
        if name in fractions:
            numerator, denominator = f"{physical}_n", f"{physical}_d"
            description[name] = {"kind": "fraction", "numerator": numerator, "denominator": denominator}
            for j, (_, h) in enumerate(active):
                d = h["records"]["fields"].get(name, {"kind": "null"})
                if d["kind"] == "fraction":
                    expressions[j].extend([pl.col(d["numerator"]).cast(pl.String).alias(numerator),
                                           pl.col(d["denominator"]).cast(pl.String).alias(denominator)])
                elif d["kind"] == "scaled":
                    known = pl.col(d["column"]).is_not_null()
                    expressions[j].extend([pl.col(d["column"]).cast(pl.String).alias(numerator),
                                           pl.when(known).then(pl.lit(d["scale"])).otherwise(None).alias(denominator)])
                elif d["kind"] == "null":
                    expressions[j].extend([pl.lit(None, dtype=pl.String).alias(numerator),
                                           pl.lit(None, dtype=pl.String).alias(denominator)])
                else:
                    return None
            continue
        columns = [env[name] for env in envs]
        if types[name] == "number":
            scale = lcm(*(c.scale for c in columns))
            if scale >= 2**120 or any(
                c.bound * (scale // c.scale) >= 2**126 for c in columns
            ):
                return None
            description[name] = {
                "kind": "scaled",
                "column": physical,
                "scale": str(scale),
            }
            for j, c in enumerate(columns):
                expressions[j].append(
                    (c.numerator() * (scale // c.scale)).alias(physical)
                )
        else:
            description[name] = {"kind": types[name], "column": physical}
            for j, c in enumerate(columns):
                expressions[j].append(
                    c.expression.cast(
                        pl.Boolean if types[name] == "bool" else pl.String
                    ).alias(physical)
                )
    table = pl.concat([t.select(es) for t, es in zip(tables, expressions)])
    return table, {
        "records": {
            "rows": table.height,
            "temporal": first["temporal"],
            "fields": description,
            "state_width": 0,
            "has_state": False,
        }
    }
