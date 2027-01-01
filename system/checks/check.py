"""Check the SQL, exact kernels and interval examples in one process."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import csv
import json

from support.offline import BASE, PACKAGE, install

install()

from checks import examples
from checks import laws
import local_example
from cloud import smoke
from checks import template_tests
from vivace import observation_exec
from vivace.interval_sql import SQLSession
from vivace.interval_sql.binding import instant
from vivace.observation_exec.algebra import canonical
from vivace.observation_exec.kernels import execute, query_id
from vivace.observation_exec.oracle import evaluate
from vivace.observation_exec.planner import compile_query
from support.workload import COHORTS, histories, statement

from reproduction.common import read, require, unique
from evaluation.scope import workload


def records(name, sep=","):
    with (BASE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def check_queries():
    cases = workload()
    bindings = unique((r for r in records("query-bindings.csv") if r["case"] in cases), "case")
    require(bindings.keys() == cases.keys(), "SQL configuration coverage")
    params = unique(read("bindings"), "case")
    require(params.keys() == cases.keys(), "Bound query inventory")
    seen = set()
    for key, row in bindings.items():
        c = cases[key]
        require(row["query"] == c["query"], key)
        provider = "azure" if c["source"] == "Azure" else "aws"
        window = row["start"], row["end"]
        text, values = statement(row["query"], provider, window=window)
        require(
            json.loads(json.dumps(values)) == json.loads(params[key]["parameters"]), (key, "bound values")
        )
        require(
            (BASE.parent / "queries/vivace" / params[key]["sql"]).read_text() == text, (key, "statement")
        )
        prepared = SQLSession(histories(provider)).prepare(text, values)
        require(prepared.window == tuple(map(instant, window)), f"SQL window {key}")
        require(query_id(prepared.query) == row["query_id"], f"SQL operators {key}")
        seen.add(row["query"])
    require(len(seen) == 17, "SQL coverage")
    template_tests.test_tpc_history_queries()
    template_tests.test_tpc_changes()
    for cloud in COHORTS:
        template_tests.test_spot_history_queries(cloud)
    print(
        f"SQL      {len(seen)} queries on small histories, {len(bindings)} logical plans and windows checked"
    )


def check_plans():
    expected = unique(records("plan-counts.tsv", "\t"), "case", "layout")
    count = 0
    for c in examples.CASES:
        q, rows, inputs = c["query"], c["rows"], c.get("inputs")
        correct = canonical(evaluate(q, rows, *c["window"], inputs))
        for name, spec in c["layouts"].items():
            target = expected.pop((c["id"], name))
            compiled = compile_query(q, spec)
            require(len(compiled.plans) == int(target["plans"]) == int(target["equal_to_oracle"]), target)
            for plan in compiled.plans:
                result, _ = execute(compiled, plan, rows, inputs=inputs)
                require(canonical(result) == correct, (c["id"], name, plan.fingerprint))
                count += 1
    require(count == 579 and not expected, "layout verification")
    print(f"Plans    {count} exact executions matched a separate single-process evaluation")


def check_validity():
    """The immediate predecessor of a price increase keeps its own timestamps."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import duckdb
    from tpcbih.export_state_history import export_application

    with TemporaryDirectory(prefix="vivace-validity-") as folder, duckdb.connect() as con:
        directory = Path(folder)
        rows = con.sql("""SELECT 7 AS ps_partkey, 9 AS ps_suppkey, cents / 100.0 AS ps_supplycost,
            make_timestamp(a) AS validity_time_begin, make_timestamp(b) AS validity_time_end,
            TIMESTAMP '9999-12-31' AS sys_time_end
            FROM (VALUES (0,10,100),(10,20,100),(20,30,200)) AS p(a,b,cents)""")
        rows.to_parquet(str(directory / "partsupp.parquet"))
        name = "partsupp_supplycost_app_state"
        export_application(directory, threads=1, relation=name)
        result = con.read_parquet(str(directory / "state" / (name + ".parquet")))
        got = result.project("app_start,app_end,supplycost_cents").order("app_start").fetchall()
        require(got == [(0, 10, 100), (10, 20, 100), (20, 30, 200)], "R7 adjacent equal supply costs")
        supply = [
            template_tests.interval(
                a,
                b,
                part_supplier="7|9",
                value=cents,
                supplycost=cents,
                original_app_start=a,
                original_app_end=b,
            )
            for a, b, cents in got
        ]
        session = SQLSession(histories(), rows=dict(supply=supply))
        rows = session.sql(*statement("R7", window=(0, 30)))
        require(
            rows
            == [
                dict(
                    part_supplier="7|9",
                    supplycost=200,
                    original_app_start=20,
                    original_app_end=30,
                    old_cost=100,
                    old_start=10,
                    old_end=20,
                )
            ],
            "R7 preceding interval",
        )
        print("History  R7 returns the preceding and current intervals for a supply cost increase")


def check_memory_profile():
    """The packaged default must load without a profile path from the caller."""
    from vivace.planner_v5.memory_admission import load_memory_constants

    constants, _ = load_memory_constants()
    tiers = constants["process_floor"]["bytes_by_tier"]
    require(set(tiers) == {"512", "1024", "1769", "3008", "5120", "10240"}, "Memory profile tiers")


def main():
    require(str(observation_exec.__file__).startswith(str(PACKAGE)), "Expected bundled implementation")
    check_memory_profile()
    check_queries()
    check_validity()
    local_example.check()
    smoke.preview()
    check_plans()
    laws.check()


if __name__ == "__main__":
    main()
