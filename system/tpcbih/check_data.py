#!/usr/bin/env python3
"""Check a generated TPC-BiH history: version invariants and a state profile.

Invariants (DuckDB over the exported Parquet files):
1. ORDERS, LINEITEM, PART, SUPPLIER keep one application-time version per key,
   so their system-time versions must be non-empty, contiguous per key (next
   start = previous end) and at most one current (end = 9999-12-31).
2. CUSTOMER and PARTSUPP may hold several application-time versions per key;
   rows of one key that overlap in system time must have disjoint
   application periods.
3. Current rows agree with the generator's final state in manifest.json.
4. Value domains: stock stays positive, prices positive.

Profile for the range-timeslice questions (system time):
R2 orders that have an 'O' and an 'F' version, and their O->F time;
R3 peak number of 'O' order rows valid at one system time (sweep line);
R4 partsupp keys whose availqty changed; R5/R6 customers below the balance
thresholds; plus versions per key for every table.

Usage: check_data.py RUN_DIR  (writes RUN_DIR/check.json; refuses to overwrite)
"""
import argparse
import json
import pathlib
import sys
import time

import duckdb

INF = "TIMESTAMP '9999-12-31 00:00:00'"


def main(run, threads=8):
    run = pathlib.Path(run)
    out = run / "check.json"
    if out.exists():
        sys.exit(f"{out} exists")
    manifest = json.load(open(run / "manifest.json"))
    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}; SET memory_limit='12GB'")
    for t in ("customer", "orders", "lineitem", "part", "partsupp", "supplier", "nation", "region"):
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{run / (t + '.parquet')}')")
    one = lambda sql: con.execute(sql).fetchone()
    res = {"run": str(run), "invariants": {}, "profile": {}}
    t0 = time.time()

    single = {"orders": "o_orderkey", "lineitem": "l_orderkey, l_linenumber", "part": "p_partkey",
              "supplier": "s_suppkey"}
    for t, key in single.items():
        r = one(f"""WITH v AS (
                SELECT sys_time_start s, sys_time_end e,
                       lead(sys_time_start) OVER (PARTITION BY {key} ORDER BY sys_time_start) ns
                FROM {t})
            SELECT count(*), count(*) FILTER (WHERE s >= e),
                   count(*) FILTER (WHERE ns IS NOT NULL AND ns <> e),
                   count(*) FILTER (WHERE e = {INF}) FROM v""")
        keys = one(f"SELECT count(DISTINCT ({key})) FROM {t}")[0]
        multi_current = one(f"""SELECT count(*) FROM (SELECT {key} FROM {t} WHERE sys_time_end = {INF}
                                GROUP BY ALL HAVING count(*) > 1)""")[0]
        res["invariants"][t] = {"rows": r[0], "keys": keys, "empty_periods": r[1],
                                "non_contiguous_successors": r[2], "current_rows": r[3],
                                "keys_with_several_current_rows": multi_current}

    multi = {"customer": ("c_custkey", "visible_time_begin", "visible_time_end"),
             "partsupp": ("ps_partkey, ps_suppkey", "validity_time_begin", "validity_time_end")}
    for t, (key, ab, ae) in multi.items():
        keycols = [k.strip() for k in key.split(",")]
        on = " AND ".join(f"a.{k} = b.{k}" for k in keycols)
        # The reused CTE materializes its selected columns. Payload strings are
        # irrelevant to overlap and can exhaust the bounded validation process.
        projection = ", ".join([*keycols, "sys_time_start", "sys_time_end", ab, ae])
        r = one(f"""WITH x AS (SELECT row_number() OVER () rid, {projection} FROM {t})
            SELECT count(*) FROM x a JOIN x b ON {on} AND a.rid < b.rid
            WHERE a.sys_time_start < b.sys_time_end AND b.sys_time_start < a.sys_time_end
              AND a.{ab} < b.{ae} AND b.{ab} < a.{ae}""")
        rows, keys = one(f"SELECT count(*), count(DISTINCT ({key})) FROM {t}")
        empty = one(f"SELECT count(*) FILTER (WHERE sys_time_start >= sys_time_end) FROM {t}")[0]
        res["invariants"][t] = {"rows": rows, "keys": keys, "empty_periods": empty,
                                "overlapping_application_periods_at_one_system_time": r[0]}

    fs = manifest["final_state"]
    cur = dict(con.execute(f"""SELECT o_orderstatus, count(*) FROM orders WHERE sys_time_end = {INF}
                              GROUP BY 1""").fetchall())
    res["invariants"]["current_vs_manifest"] = {
        "orders_current_by_status": cur,
        "manifest_status_counts": fs["status_counts"],
        "match": all(cur.get(k, 0) == v for k, v in fs["status_counts"].items() if k != "deleted"),
        "customers_current": one(f"SELECT count(DISTINCT c_custkey) FROM customer WHERE sys_time_end = {INF}")[0],
        "manifest_customers": fs["customers"],
    }
    res["invariants"]["domains"] = {
        "partsupp_min_availqty": one("SELECT min(ps_availqty) FROM partsupp")[0],
        "lineitem_min_extendedprice": float(one("SELECT min(l_extendedprice) FROM lineitem")[0]),
        "orders_min_totalprice": float(one("SELECT min(o_totalprice) FROM orders")[0]),
    }

    # ---------------------------------------------------------------- profile
    for t, key in {**single, "customer": "c_custkey", "partsupp": "ps_partkey, ps_suppkey"}.items():
        r = one(f"""SELECT count(*), avg(n), quantile_cont(n, 0.99), max(n) FROM
                    (SELECT count(*) n FROM {t} GROUP BY {key})""")
        res["profile"][f"{t}_versions_per_key"] = {"keys": r[0], "mean": r[1], "p99": r[2], "max": r[3]}
    r = one("""WITH o AS (SELECT o_orderkey, min(sys_time_start) t FROM orders WHERE o_orderstatus = 'O' GROUP BY 1),
                    f AS (SELECT o_orderkey, min(sys_time_start) t FROM orders WHERE o_orderstatus = 'F' GROUP BY 1)
               SELECT count(*), avg(epoch(f.t) - epoch(o.t)) / 86400,
                      quantile_cont((epoch(f.t) - epoch(o.t)) / 86400, 0.5)
               FROM o JOIN f USING (o_orderkey)""")
    res["profile"]["R2_orders_with_O_and_F_versions"] = {"orders": r[0], "mean_days": r[1], "median_days": r[2]}
    r = one(f"""WITH ev AS (SELECT sys_time_start t, 1 d FROM orders WHERE o_orderstatus = 'O'
                            UNION ALL SELECT sys_time_end, -1 FROM orders WHERE o_orderstatus = 'O'),
                     a AS (SELECT t, sum(d) d FROM ev GROUP BY t),
                     c AS (SELECT t, sum(d) OVER (ORDER BY t) n FROM a)
               SELECT max(n), arg_max(t, n), count(*) FROM c WHERE t < {INF}""")
    res["profile"]["R3_open_order_rows"] = {"peak": r[0], "peak_time": str(r[1]), "change_times": r[2]}
    r = one("""SELECT count(*), count(*) FILTER (WHERE d > 1) FROM
               (SELECT count(DISTINCT ps_availqty) d FROM partsupp GROUP BY ps_partkey, ps_suppkey)""")
    res["profile"]["R4_partsupp"] = {"keys": r[0], "keys_with_availqty_change": r[1]}
    for th in (5000, 100):
        r = one(f"""SELECT count(DISTINCT c_custkey) FROM customer WHERE c_acctbal < {th}""")
        res["profile"][f"customers_ever_below_{th}"] = r[0]
    res["seconds"] = time.time() - t0
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    main(args.run, threads=args.threads)
