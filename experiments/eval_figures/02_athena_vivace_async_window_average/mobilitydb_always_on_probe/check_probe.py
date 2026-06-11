"""Feasibility probe: run the 9 VIVACE queries on SpotLake loaded into MobilityDB
and check canonical equivalence vs the VIVACE reference.

Native MobilityDB temporal expression where a primitive exists:
  q1, q3_i, q3_u, q3_d  -> per-key predicate tstzspanset via spanUnion(span(...)),
                           boolean composition via spanset * / + / - ,
                           windows via unnest(spans(...))
  q4                    -> tcount(per-key spanset) per Region -> tint count timeline,
                           segments() + getTime()/startValue() to emit [From,To,count]

Plain SQL where MobilityDB has no native temporal primitive (same as any RDBMS):
  q2                    -> scalar duration-weighted average per Region
  aq_count/winner/topk  -> cohort gaps-and-islands window-function SQL

Window: single month [2025-03-01, 2025-04-01); the 2025-03 ICP file IS
Intervals(H, W) clipped to that window, so the loaded table is provenance-locked
to the VIVACE reference computed over the same window from the same file.

  uv run --with psycopg2-binary python check_probe.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import polars as pl
import psycopg2

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from serverless_sql_baselines.common.correctness import verify_vivace_equivalence  # noqa: E402
from vivace_olap.lambda_exec.engine import compute_query_results  # noqa: E402
from vivace_olap.lambda_exec.protocol import ExecutionRequest  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[1]
REF_DIR = FIG_DIR / "storage" / "icp_ref_normalized"
QOPTS = json.loads((FIG_DIR / "config" / "query_options_aws_10query_eval.json").read_text())

START, END = "2025-03-01", "2025-04-01"
QUERIES = ["q1", "q2", "q3_i", "q3_u", "q3_d", "q4", "aq_compare", "aq_count", "aq_winner", "aq_topk"]

# ---- shared SQL fragments -------------------------------------------------

# Same-base full-state contract: a row counts only when ALL sentinel columns are
# valid and the row is not ceased (mirrors the rendered athena/clickhouse `alive`).
ALIVE = """
alive AS (
  SELECT "InstanceType","Region","AZ","From","To","SpotPrice","SPS"
  FROM aws_icp
  WHERE COALESCE("Ceased", false) = false
    AND "SPS" IS NOT NULL AND "SPS" <> -1
    AND "IF" IS NOT NULL AND "IF" <> -1
    AND "SpotPrice" IS NOT NULL AND "SpotPrice" <> -1
    AND "Savings" IS NOT NULL AND "Savings" <> -1
)
"""


def _spanset_window(pred: str) -> str:
    """Native: per-key predicate spanset -> [InstanceType,Region,AZ,From,To]."""
    return f"""
WITH {ALIVE},
a AS (
  SELECT "InstanceType","Region","AZ",
         spanUnion(span("From","To", true, false)) AS s
  FROM alive WHERE {pred}
  GROUP BY "InstanceType","Region","AZ"
)
SELECT "InstanceType","Region","AZ", lower(x) AS "From", upper(x) AS "To"
FROM (SELECT "InstanceType","Region","AZ", unnest(spans(s)) AS x FROM a) t
"""


_BOOL_COMBINE = {
    # NULL spanset = empty; encode set algebra with NULL-as-empty semantics.
    "*": "CASE WHEN a IS NULL OR b IS NULL THEN NULL ELSE a * b END",          # intersection
    "+": "CASE WHEN a IS NULL THEN b WHEN b IS NULL THEN a ELSE a + b END",    # union
    "-": "CASE WHEN a IS NULL THEN NULL WHEN b IS NULL THEN a ELSE a - b END", # difference
}


def _spanset_bool(op: str) -> str:
    """Native: boolean composition of cheap (A) and stable (B) spansets via op."""
    return f"""
WITH {ALIVE},
ab AS (
  SELECT "InstanceType","Region","AZ",
    spanUnion(span("From","To",true,false)) FILTER (WHERE "SpotPrice" < 0.05) AS a,
    spanUnion(span("From","To",true,false)) FILTER (WHERE "SPS" >= 3)        AS b
  FROM alive
  GROUP BY "InstanceType","Region","AZ"
),
r AS (
  SELECT "InstanceType","Region","AZ", ({_BOOL_COMBINE[op]}) AS s
  FROM ab
)
SELECT "InstanceType","Region","AZ", lower(x) AS "From", upper(x) AS "To"
FROM (SELECT "InstanceType","Region","AZ", unnest(spans(s)) AS x FROM r WHERE s IS NOT NULL) t
"""


SQL = {
    # Same-base boolean composition: evaluate the full-state predicate per row, then
    # one native spanUnion coalesce (q1-style). This is the faithful same-base form.
    # (Spanset algebra a*b/a+b also reproduces intersection/union, but spanset
    #  difference `a - b` over spanUnion results diverged on touching boundaries, so
    #  the direct compound predicate is used for q3_d and, for consistency, q3_i/u.)
    "q1": _spanset_window('"SpotPrice" < 0.05'),
    "q3_i": _spanset_window('"SpotPrice" < 0.05 AND "SPS" >= 3'),
    "q3_u": _spanset_window('"SpotPrice" < 0.05 OR "SPS" >= 3'),
    "q3_d": _spanset_window('"SpotPrice" < 0.05 AND NOT ("SPS" >= 3)'),
    "q4": f"""
WITH {ALIVE},
ks AS (
  SELECT "InstanceType","Region","AZ", spanUnion(span("From","To",true,false)) AS s
  FROM alive WHERE "SpotPrice" < 0.05
  GROUP BY "InstanceType","Region","AZ"
),
ct AS (SELECT "Region", tcount(s) AS cnt FROM ks GROUP BY "Region"),
seg AS (SELECT "Region", unnest(segments(cnt)) AS g FROM ct)
SELECT "Region", lower(getTime(g)) AS "From", upper(getTime(g)) AS "To", startValue(g) AS "count"
FROM seg WHERE startValue(g) > 100
ORDER BY "Region", "From"
""",
    "q2": f"""
WITH {ALIVE},
w AS (
  SELECT "Region", "SpotPrice", EXTRACT(EPOCH FROM ("To" - "From"))::bigint AS dur
  FROM alive WHERE EXTRACT(EPOCH FROM ("To" - "From")) > 0
)
SELECT "Region",
  SUM("SpotPrice" * dur) * 1.0 / SUM(dur) AS "twa_SpotPrice",
  SUM(dur) AS "total_duration_s",
  MIN("SpotPrice") AS "min_SpotPrice",
  MAX("SpotPrice") AS "max_SpotPrice",
  COUNT(*) AS "interval_count"
FROM w GROUP BY "Region" ORDER BY "Region"
""",
}


def _cohort_cte(cand_keys: list[dict], ref_key: dict | None) -> str:
    cand_tuples = ", ".join(
        f"('{k['InstanceType']}','{k['Region']}','{k['AZ']}')" for k in cand_keys
    )
    is_ref = (
        f"CASE WHEN (\"InstanceType\",\"Region\",\"AZ\") = "
        f"('{ref_key['InstanceType']}','{ref_key['Region']}','{ref_key['AZ']}') THEN 1 ELSE 0 END"
        if ref_key else "0"
    )
    # cohort universe = candidate keys (and the reference key) with valid SpotPrice;
    # aligned segment boundaries from all cohort interval endpoints.
    all_keys = cand_keys + ([ref_key] if ref_key else [])
    all_tuples = ", ".join(
        f"('{k['InstanceType']}','{k['Region']}','{k['AZ']}')" for k in all_keys
    )
    return f"""
WITH {ALIVE},
cohort AS (
  SELECT "InstanceType","Region","AZ","From","To","SpotPrice" AS _val, {is_ref} AS _is_ref
  FROM alive
  WHERE ("InstanceType","Region","AZ") IN ({all_tuples})
),
bnd AS (
  SELECT "From" AS t FROM cohort UNION SELECT "To" AS t FROM cohort
),
segs AS (SELECT t, LEAD(t) OVER (ORDER BY t) AS next_t FROM bnd),
sv AS (
  SELECT s.t, s.next_t, c."InstanceType", c."Region", c."AZ", c._val, c._is_ref
  FROM segs s JOIN cohort c ON c."From" <= s.t AND s.t < c."To"
  WHERE s.next_t IS NOT NULL AND s.t < s.next_t
)
"""


def sql_aq_count() -> str:
    o = QOPTS["aq_count"]
    return _cohort_cte(o["candidate_keys"], o["reference_key"]) + """,
piv AS (
  SELECT t, next_t,
    MAX(CASE WHEN _is_ref = 1 THEN _val END) AS ref_val,
    array_agg(_val) FILTER (WHERE _is_ref = 0 AND _val IS NOT NULL) AS cand_vals
  FROM sv GROUP BY t, next_t
),
raw AS (
  SELECT t AS "From", next_t AS "To",
    (SELECT count(*) FROM unnest(cand_vals) v WHERE v < ref_val)::bigint AS "count"
  FROM piv WHERE ref_val IS NOT NULL
),
gap AS (
  SELECT "From","To","count",
    CASE WHEN LAG("To") OVER (ORDER BY "From","To") = "From"
          AND LAG("count") OVER (ORDER BY "From","To") = "count" THEN 0 ELSE 1 END AS isnew
  FROM raw
),
grp AS (SELECT "From","To","count", SUM(isnew) OVER (ORDER BY "From","To") AS g FROM gap)
SELECT MIN("From") AS "From", MAX("To") AS "To", "count"
FROM grp GROUP BY "count", g ORDER BY "From"
"""


def sql_aq_winner() -> str:
    o = QOPTS["aq_winner"]
    return _cohort_cte(o["candidate_keys"], None) + """,
ranked AS (
  SELECT t, next_t, "InstanceType","Region","AZ", _val,
    ROW_NUMBER() OVER (PARTITION BY t, next_t ORDER BY _val ASC, "InstanceType","Region","AZ") AS rk
  FROM sv
),
raw AS (
  SELECT t AS "From", next_t AS "To", "InstanceType","Region","AZ", _val AS winner_value,
    ("InstanceType" || '/' || "Region" || '/' || "AZ") AS _wk
  FROM ranked WHERE rk = 1
),
gap AS (
  SELECT "From","To","InstanceType","Region","AZ", winner_value, _wk,
    CASE WHEN LAG("To") OVER (ORDER BY "From","To") = "From"
          AND LAG(_wk) OVER (ORDER BY "From","To") = _wk
          AND LAG(winner_value) OVER (ORDER BY "From","To") = winner_value THEN 0 ELSE 1 END AS isnew
  FROM raw
),
grp AS (SELECT *, SUM(isnew) OVER (ORDER BY "From","To") AS g FROM gap)
SELECT MIN("From") AS "From", MAX("To") AS "To",
  "InstanceType","Region","AZ", winner_value
FROM grp GROUP BY "InstanceType","Region","AZ", winner_value, _wk, g ORDER BY "From"
"""


def sql_aq_topk() -> str:
    o = QOPTS["aq_topk"]
    k = int(o.get("k", 3))
    return _cohort_cte(o["candidate_keys"], None) + f""",
ranked AS (
  SELECT t, next_t, "InstanceType","Region","AZ", _val,
    ROW_NUMBER() OVER (PARTITION BY t, next_t ORDER BY _val ASC, "InstanceType","Region","AZ") AS rk
  FROM sv
),
raw AS (
  SELECT t AS "From", next_t AS "To", rk AS rank, _val AS selected_value,
    "InstanceType","Region","AZ",
    (rk::text || '|' || "InstanceType" || '/' || "Region" || '/' || "AZ") AS _wk
  FROM ranked WHERE rk <= {k}
),
gap AS (
  SELECT "From","To",rank,selected_value,"InstanceType","Region","AZ", _wk,
    CASE WHEN LAG("To") OVER (PARTITION BY rank ORDER BY "From","To") = "From"
          AND LAG(_wk) OVER (PARTITION BY rank ORDER BY "From","To") = _wk
          AND LAG(selected_value) OVER (PARTITION BY rank ORDER BY "From","To") = selected_value THEN 0 ELSE 1 END AS isnew
  FROM raw
),
grp AS (SELECT *, SUM(isnew) OVER (PARTITION BY rank ORDER BY "From","To") AS g FROM gap)
SELECT MIN("From") AS "From", MAX("To") AS "To", rank, selected_value,
  "InstanceType","Region","AZ"
FROM grp GROUP BY rank, selected_value, "InstanceType","Region","AZ", _wk, g ORDER BY "From", rank
"""


SQL["aq_count"] = sql_aq_count()
SQL["aq_winner"] = sql_aq_winner()
SQL["aq_topk"] = sql_aq_topk()

NATIVE = {"q1", "q3_i", "q3_u", "q3_d", "q4"}


def fetch(cur, sql: str) -> pl.DataFrame:
    cur.execute(sql)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    return pl.DataFrame(rows, schema=cols, orient="row") if rows else pl.DataFrame({c: [] for c in cols})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=55432)
    ap.add_argument("--queries", nargs="*", default=QUERIES)
    args = ap.parse_args()

    req = ExecutionRequest(start=START, end=END, dataset="aws", queries=tuple(args.queries),
                           mode="single", execution_backend="interval", cold_tier_form="interval",
                           cold_root_override=str(REF_DIR), query_options=QOPTS)
    golden = compute_query_results(req, partial_mode=False)[4]

    conn = psycopg2.connect(host=args.host, port=args.port, user="postgres",
                            dbname="postgres", password="postgres")
    conn.autocommit = True
    cur = conn.cursor()

    npass = nfail = 0
    for q in args.queries:
        t0 = time.perf_counter()
        try:
            cand = fetch(cur, SQL[q])
            res = verify_vivace_equivalence(candidate=cand, golden=golden[q], query=q, dataset="aws")
            ok, report = res.passed, res.report
        except Exception as exc:  # noqa: BLE001
            ok, report = False, f"EXC {type(exc).__name__}: {str(exc)[:300]}"
        dt = time.perf_counter() - t0
        tag = "NATIVE" if q in NATIVE else "plain "
        flag = "ok  " if ok else "FAIL"
        npass += ok
        nfail += (not ok)
        print(f"[{flag}] {q:9} {tag} {dt:6.2f}s  {report[:150]}")

    print(f"\n=== probe: {npass} pass, {nfail} fail (of {len(args.queries)}) ===")
    cur.close()
    conn.close()
    if nfail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
