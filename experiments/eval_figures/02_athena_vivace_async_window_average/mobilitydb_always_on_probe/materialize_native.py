"""Pre-materialize per-key MobilityDB temporal columns for a SpotLake form.

INTENDED form was per-key STEP tfloat(SpotPrice)/tint(SPS) (store the temporal
VALUES, evaluate predicates at query time). That is blocked: storing the output of
the `merge` aggregate (tfloat/tint sequence-set) crashes MobilityDB 1.3 once two or
more keys are inserted in a session (pfree-invalid-pointer / backend crash); a
single isolated key stores fine, multi-key does not. The `spanUnion`->tstzspanset
aggregate (what the TPC-DS engine uses) stores fine multi-key.

So this materializes the STORABLE native form: per-key predicate tstzspansets
(cheap, stable, cheap_not_stable) plus q2 scalar partials. This pre-computes the
predicate evaluation + native coalescing at load time. CAVEAT: it bakes the query
predicates (SpotPrice<0.05, SPS>=3) into storage, so it is a materialized
predicate-result form, not the value-temporal form.

Built per (Region,AZ) with parallelism off to bound memory.

  uv run --with psycopg2-binary python materialize_native.py --form icp
  uv run --with psycopg2-binary python materialize_native.py --form scd2
"""
from __future__ import annotations

import argparse
import time

import psycopg2

FORMS = {"icp": ("aws_icp", "aws_icp_native"), "scd2": ("aws_scd2", "aws_scd2_native")}

ALIVE = """COALESCE("Ceased",false)=false
  AND "SPS" IS NOT NULL AND "SPS"<>-1 AND "IF" IS NOT NULL AND "IF"<>-1
  AND "SpotPrice" IS NOT NULL AND "SpotPrice"<>-1 AND "Savings" IS NOT NULL AND "Savings"<>-1"""

DDL = """
DROP TABLE IF EXISTS {nat};
CREATE TABLE {nat} (
  "InstanceType" text, "Region" text, "AZ" text,
  cheap tstzspanset, stable tstzspanset, cheap_not_stable tstzspanset,
  q2num double precision, q2den bigint, q2min double precision, q2max double precision, q2n int
);
"""

INS = """
INSERT INTO {nat}
SELECT "InstanceType","Region","AZ",
  spanUnion(span("From","To",true,false)) FILTER (WHERE "SpotPrice"<0.05),
  spanUnion(span("From","To",true,false)) FILTER (WHERE "SPS">=3),
  spanUnion(span("From","To",true,false)) FILTER (WHERE "SpotPrice"<0.05 AND NOT("SPS">=3)),
  sum("SpotPrice" * EXTRACT(EPOCH FROM ("To"-"From"))),
  sum(EXTRACT(EPOCH FROM ("To"-"From")))::bigint,
  min("SpotPrice"), max("SpotPrice"), count(*)
FROM {raw}
WHERE "Region" = %s AND "AZ" = %s AND {alive}
GROUP BY "InstanceType","Region","AZ"
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--form", choices=list(FORMS), default="icp")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=55432)
    ap.add_argument("--work-mem", default="1GB")
    args = ap.parse_args()
    raw, nat = FORMS[args.form]

    conn = psycopg2.connect(host=args.host, port=args.port, user="postgres",
                            dbname="postgres", password="postgres")
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute(f"SET work_mem = '{args.work_mem}';")
    cur.execute("SET statement_timeout = 0;")
    cur.execute("SET max_parallel_workers_per_gather = 0;")
    cur.execute(DDL.format(nat=nat))

    cur.execute(f'SELECT DISTINCT "Region","AZ" FROM {raw} ORDER BY "Region","AZ";')
    pairs = cur.fetchall()
    t0 = time.perf_counter()
    for i, (r, az) in enumerate(pairs, 1):
        tr = time.perf_counter()
        cur.execute(INS.format(nat=nat, raw=raw, alive=ALIVE), (r, az))
        print(f"[mat] {i}/{len(pairs)} {r}/{az}: {cur.rowcount} keys  {time.perf_counter()-tr:.1f}s", flush=True)
    cur.execute(f'CREATE INDEX {nat}_region ON {nat} ("Region"); ANALYZE {nat};')
    cur.execute(f"SELECT count(*), sum(q2n), pg_size_pretty(pg_total_relation_size('{nat}')) FROM {nat};")
    nkeys, nint, size = cur.fetchone()
    print(f"[mat] {nat}: {nkeys} keys, {nint} source intervals, {size}, total {time.perf_counter()-t0:.0f}s")
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
