"""Check the recorded DuckDB and Athena statements on small histories.

SQLGlot converts the Trino dialect. Zip parallel arrays in SELECT lists and
use a DuckDB aggregate macro to construct maps. The original SQL is untouched.
"""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
import csv
from datetime import timezone
from fractions import Fraction as F
from pathlib import Path

from support.offline import BASE, install

install()

import duckdb
import sqlglot
from reproduction.common import read, require, unique
from evaluation.scope import workload
from sqlglot import exp
from sqlglot.errors import ErrorLevel
from support.workload import COHORTS, histories, statement
from support.workload_inputs import spot_inputs, tpc_inputs

from vivace.interval_sql import SQLSession


def translate(text):
    tree = sqlglot.parse_one(text, read="trino")
    # Input timestamps in these TPC-BiH statements are integer microseconds.
    # Avoid a floating-point round trip and a timezone-dependent bucket.
    for instant in list(tree.find_all(exp.UnixToTime)):
        division = instant.this
        require(
            isinstance(division, exp.Div) and str(division.expression) == "1000000", "Expected microseconds"
        )
        instant.replace(exp.Anonymous(this="make_timestamp", expressions=[division.this.copy()]))
    for u in list(tree.find_all(exp.Unnest)):
        if len(u.expressions) > 1:
            alias = u.args["alias"]
            zipped = [
                exp.Alias(this=exp.Unnest(expressions=[item.copy()]), alias=col.copy())
                for item, col in zip(u.expressions, alias.columns, strict=True)
            ]
            select = u.find_ancestor(exp.Select)
            joins = select.args["joins"]
            require(len(joins) == 1 and joins[0].this is u, "Expected one lateral expansion")
            require(
                all(isinstance(a, exp.Array) and len(a.expressions) == 2 for a in u.expressions),
                "The archived start/end arrays must all contain two entries",
            )
            aliases = {v.output_name: v for v in zipped}
            require(
                set(aliases) <= {x.output_name for x in select.expressions}, "Expected all change columns"
            )
            # DuckDB unnests side-by-side arrays in the target list. Avoid
            # building a correlated join for every distinct interval.
            select.set("expressions", [aliases.get(x.output_name, x) for x in select.expressions])
            select.set("joins", [])
    return tree.sql(dialect="duckdb", identify=True, unsupported_level=ErrorLevel.RAISE)


def connect(samples=None):
    con = duckdb.connect(config={"threads": 1})
    con.execute("SET TimeZone='UTC'")
    con.execute("CREATE MACRO map_agg(k,v) AS map(list(k),list(v))")
    tpc = tpc_inputs(con, samples)
    inputs = {"tpc": SQLSession(histories(), rows=tpc)}
    for provider in COHORTS:
        inputs[provider] = SQLSession(histories(provider), rows=spot_inputs(con, provider))
    return con, inputs


def seconds(stamp):
    return int(stamp.replace(tzinfo=timezone.utc).timestamp())


def adapt(q, result):
    """Project SQL outputs to the attributes in the published query."""
    if q == "R1":
        return sorted(str(r[0]) for r in result)
    if q == "R2":
        duration, count = result[0]
        return [F(int(duration), 1_000_000 * count)] if count else [None]
    if q in ("R3a", "R5"):
        return [int(result[0][0])]
    if q in ("R3b", "R6"):
        return [F(int(result[0][0]), 100)] if result[0][0] is not None else [None]
    if q == "R4":
        return [(k, int(delta)) for k, delta in result]
    if q == "R7":
        return sorted((f"{p}|{s}", price, a, b, old, oa, ob) for p, s, price, a, b, oa, ob, old in result)
    if q in ("S1", "S2", "S3", "S4"):
        return [(seconds(a), seconds(b), tuple(key)) for *key, a, b in result]
    if q == "S5":
        return sorted(
            (region, avg_price, lo, hi, duration) for region, avg_price, duration, lo, hi, _ in result
        )
    if q == "S6":
        return [(seconds(a), seconds(b), region, count) for region, a, b, count in result]
    if q == "S7":
        return [(seconds(a), seconds(b), n) for a, b, n in result]
    if q == "S8":
        return [(seconds(a), seconds(b), tuple(key), F(str(price))) for a, b, *key, price in result]
    if q == "S9":
        return [
            (seconds(a), seconds(b), tuple(key), F(str(price)), int(rank))
            for a, b, rank, price, *key in result
        ]
    raise ValueError(q)


def project(q, result, provider):
    import json

    fields = list(json.loads(COHORTS[provider][0]))

    def machine(r):
        key = json.loads(r["instance_id"])
        return tuple(key[f] for f in fields)

    if q == "R4":
        return [(r["part_supplier"], r["spread"]) for r in result]
    if q == "R7":
        names = "part_supplier supplycost original_app_start original_app_end old_cost old_start old_end".split()
        return sorted(tuple(r[n] for n in names) for r in result)
    if q.startswith("R"):
        return sorted(next(iter(r.values())) for r in result)
    if q == "S5":
        return sorted(
            (r["Region"], r["average_price"], r["minimum_price"], r["maximum_price"], r["seconds"])
            for r in result
        )

    if q == "S9":
        # The convenience SQL projects key and price. Restore the ranks from
        # each simultaneous set so a mere permutation also fails the check.
        cuts = sorted({r[k] for r in result for k in ("valid_from", "valid_to")})
        out = []
        for a, b in zip(cuts, cuts[1:]):
            active = sorted(
                (r["SpotPrice"], machine(r)) for r in result if r["valid_from"] <= a < r["valid_to"]
            )
            require(len(active) <= 3, "top-k cardinality")
            out.extend((a, b, key, price, i) for i, (price, key) in enumerate(active, 1))
        return out

    def data(r):
        if q == "S6":
            return r["Region"], r["n"]
        if q == "S7":
            return (r["cheaper"],)
        if q == "S8":
            return machine(r), r["SpotPrice"]
        return (machine(r),)

    return [(r["valid_from"], r["valid_to"], *data(r)) for r in result]


def events(rows):
    """Equality of signed boundary multiplicities compares snapshot bags exactly."""
    from collections import Counter

    changes = Counter()
    for a, b, *payload in rows:
        require(a < b, "empty interval")
        changes[(a, *payload)] += 1
        changes[(b, *payload)] -= 1
    return {k: count for k, count in changes.items() if count}


def equivalent(q, actual, reference):
    if q.startswith("R"):
        return actual == reference
    if q == "S5":
        from math import isclose

        return len(actual) == len(reference) and all(
            a[0] == b[0]
            and a[-1] == b[-1]
            and all(isclose(x, y, rel_tol=1e-12) for x, y in zip(a[1:4], b[1:4]))
            for a, b in zip(actual, reference)
        )
    return events(actual) == events(reference)


def run(state=None):
    from collections import Counter

    from hashlib import sha256

    defs = workload()
    native_sql = {}
    for r in read("duckdb-sql"):
        if r["case"] in defs:
            blob = (BASE.parent / "queries" / r["file"]).read_bytes()
            require(sha256(blob).hexdigest() == r["sha256"], r["file"])
            native_sql[r["case"]] = blob.decode("utf-8")
    require(native_sql.keys() == defs.keys(), "SQL coverage")
    with (BASE / "query-bindings.csv").open(encoding="utf-8", newline="") as f:
        windows = unique(csv.DictReader(f), "case")
    forms = Counter()
    inputs = {}
    con, engines = connect(state)
    for key, c in defs.items():
        q = c["query"]
        b = windows[key]
        dataset = c["source"].lower() if c["dataset"] == "SpotLake" else "tpc"
        provider = dataset if dataset != "tpc" else "aws"
        window = b["start"], b["end"]
        token = q, provider, window
        if token not in inputs:
            rows = engines[dataset].sql(*statement(q, provider, window=window))
            inputs[token] = project(q, rows, provider)
        if dataset != "tpc":
            con.execute(
                "CREATE OR REPLACE TEMP VIEW source_intervals AS "
                f"SELECT * FROM vivace_d2_expansion_{dataset}_icp_20261024"
            )
        statement_text = native_sql[key]
        native = con.execute(statement_text).fetchall()
        if q == "R4" and c["dataset"] == "TPC-BiH":
            # The ten-year scaling query prints ps123_4. The other layouts print 123|4.
            native = [(k.removeprefix("ps").replace("_", "|"), spread) for k, spread in native]
        require(equivalent(q, inputs[token], adapt(q, native)), f"DuckDB {key} / {q} differs")
        for f in sorted((BASE.parent / "queries/athena").glob(key + "-*.sql")):
            baseline = con.execute(translate(f.read_text(encoding="utf-8"))).fetchall()
            reference = adapt(q, baseline)
            if not equivalent(q, inputs[token], reference):
                raise ValueError(
                    f"{f.name} / {q} disagree. First rows {inputs[token][:1]} vs {reference[:1]}"
                )
            forms[f.stem.split("-")[1]] += 1
    con.close()
    print(f"DuckDB   {len(native_sql)} direct scans agree with Vivace on the sample")
    require(forms == {"base": 58, "time": 23}, forms)
    print(
        f"SQL agreement  {forms['base']} Baseline SQL and {forms['time']} Time-partitioned SQL statements checked in DuckDB"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--state", type=Path, help="Optional small generated TPC-BiH state/ directory")
    run(cli.parse_args().state)
