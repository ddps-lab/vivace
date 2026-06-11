"""Parameterized MobilityDB SQL for the VIVACE SpotLake query set.

build_sql(query, tbl, start, end, qopts) returns SQL for table `tbl` (aws_icp or
aws_scd2) over window [start, end). Native temporal where a primitive exists
(q1, q3_i/u/d via spanUnion; q4 via tcount+segments); plain SQL where MobilityDB
has none (q2 scalar TWA; aq_* cohort window functions).

The `alive` CTE clips rows to the window and enforces the same-base full-state
contract (all sentinels valid, not ceased) — identical to the rendered
athena/clickhouse `alive`.
"""
from __future__ import annotations

NATIVE = {"q1", "q3_i", "q3_u", "q3_d", "q4"}


def _alive(tbl: str, start: str, end: str) -> str:
    return f"""
alive AS (
  SELECT "InstanceType","Region","AZ",
    GREATEST("From", timestamptz '{start}') AS "From",
    LEAST("To",   timestamptz '{end}')   AS "To",
    "SpotPrice","SPS"
  FROM {tbl}
  WHERE "From" < timestamptz '{end}' AND "To" > timestamptz '{start}'
    AND COALESCE("Ceased", false) = false
    AND "SPS" IS NOT NULL AND "SPS" <> -1
    AND "IF" IS NOT NULL AND "IF" <> -1
    AND "SpotPrice" IS NOT NULL AND "SpotPrice" <> -1
    AND "Savings" IS NOT NULL AND "Savings" <> -1
)"""


def _spanset_window(tbl, start, end, pred):
    return f"""
WITH {_alive(tbl,start,end)},
a AS (
  SELECT "InstanceType","Region","AZ", spanUnion(span("From","To",true,false)) AS s
  FROM alive WHERE {pred}
  GROUP BY "InstanceType","Region","AZ"
)
SELECT "InstanceType","Region","AZ", lower(x) AS "From", upper(x) AS "To"
FROM (SELECT "InstanceType","Region","AZ", unnest(spans(s)) AS x FROM a) t
"""


def _q4(tbl, start, end):
    return f"""
WITH {_alive(tbl,start,end)},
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
"""


def _q2(tbl, start, end):
    return f"""
WITH {_alive(tbl,start,end)},
w AS (
  SELECT "Region","SpotPrice", EXTRACT(EPOCH FROM ("To" - "From"))::bigint AS dur
  FROM alive WHERE EXTRACT(EPOCH FROM ("To" - "From")) > 0
)
SELECT "Region",
  SUM("SpotPrice" * dur) * 1.0 / SUM(dur) AS "twa_SpotPrice",
  SUM(dur) AS "total_duration_s",
  MIN("SpotPrice") AS "min_SpotPrice",
  MAX("SpotPrice") AS "max_SpotPrice",
  COUNT(*) AS "interval_count"
FROM w GROUP BY "Region" ORDER BY "Region"
"""


def _cohort(tbl, start, end, cand_keys, ref_key):
    def tup(k):
        return f"('{k['InstanceType']}','{k['Region']}','{k['AZ']}')"
    all_keys = cand_keys + ([ref_key] if ref_key else [])
    is_ref = (f"CASE WHEN (\"InstanceType\",\"Region\",\"AZ\") = {tup(ref_key)} THEN 1 ELSE 0 END"
              if ref_key else "0")
    return f"""
WITH {_alive(tbl,start,end)},
cohort AS (
  SELECT "InstanceType","Region","AZ","From","To","SpotPrice" AS _val, {is_ref} AS _is_ref
  FROM alive WHERE ("InstanceType","Region","AZ") IN ({", ".join(tup(k) for k in all_keys)})
),
bnd AS (SELECT "From" AS t FROM cohort UNION SELECT "To" AS t FROM cohort),
segs AS (SELECT t, LEAD(t) OVER (ORDER BY t) AS next_t FROM bnd),
sv AS (
  SELECT s.t, s.next_t, c."InstanceType", c."Region", c."AZ", c._val, c._is_ref
  FROM segs s JOIN cohort c ON c."From" <= s.t AND s.t < c."To"
  WHERE s.next_t IS NOT NULL AND s.t < s.next_t
)"""


def _aq_count(tbl, start, end, o):
    return _cohort(tbl, start, end, o["candidate_keys"], o["reference_key"]) + """,
piv AS (
  SELECT t, next_t, MAX(CASE WHEN _is_ref=1 THEN _val END) AS ref_val,
    array_agg(_val) FILTER (WHERE _is_ref=0 AND _val IS NOT NULL) AS cv
  FROM sv GROUP BY t, next_t
),
raw AS (
  SELECT t AS "From", next_t AS "To",
    (SELECT count(*) FROM unnest(cv) v WHERE v < ref_val)::bigint AS "count"
  FROM piv WHERE ref_val IS NOT NULL
),
gap AS (SELECT "From","To","count",
  CASE WHEN LAG("To") OVER (ORDER BY "From","To")="From" AND LAG("count") OVER (ORDER BY "From","To")="count"
       THEN 0 ELSE 1 END AS isnew FROM raw),
grp AS (SELECT "From","To","count", SUM(isnew) OVER (ORDER BY "From","To") AS g FROM gap)
SELECT MIN("From") AS "From", MAX("To") AS "To", "count" FROM grp GROUP BY "count", g ORDER BY "From"
"""


def _aq_compare(tbl, start, end, o):
    op = {"lt": "<", "gt": ">", "le": "<=", "ge": ">=", "eq": "="}[o.get("comparator", "lt")]
    return _cohort(tbl, start, end, [o["right_key"]], o["left_key"]) + f""",
piv AS (
  SELECT t, next_t,
    MAX(CASE WHEN _is_ref=1 THEN _val END) AS left_val,
    MAX(CASE WHEN _is_ref=0 THEN _val END) AS right_val
  FROM sv GROUP BY t, next_t
),
raw AS (
  SELECT t AS "From", next_t AS "To"
  FROM piv
  WHERE left_val IS NOT NULL AND right_val IS NOT NULL AND left_val {op} right_val
),
gap AS (SELECT "From","To",
  CASE WHEN LAG("To") OVER (ORDER BY "From","To")="From" THEN 0 ELSE 1 END AS isnew FROM raw),
grp AS (SELECT "From","To", SUM(isnew) OVER (ORDER BY "From","To") AS g FROM gap)
SELECT MIN("From") AS "From", MAX("To") AS "To" FROM grp GROUP BY g ORDER BY "From"
"""


def _aq_winner(tbl, start, end, o):
    return _cohort(tbl, start, end, o["candidate_keys"], None) + """,
ranked AS (SELECT t, next_t, "InstanceType","Region","AZ", _val,
  ROW_NUMBER() OVER (PARTITION BY t,next_t ORDER BY _val ASC,"InstanceType","Region","AZ") AS rk FROM sv),
raw AS (SELECT t AS "From", next_t AS "To","InstanceType","Region","AZ", _val AS winner_value,
  ("InstanceType"||'/'||"Region"||'/'||"AZ") AS _wk FROM ranked WHERE rk=1),
gap AS (SELECT "From","To","InstanceType","Region","AZ",winner_value,_wk,
  CASE WHEN LAG("To") OVER (ORDER BY "From","To")="From" AND LAG(_wk) OVER (ORDER BY "From","To")=_wk
        AND LAG(winner_value) OVER (ORDER BY "From","To")=winner_value THEN 0 ELSE 1 END AS isnew FROM raw),
grp AS (SELECT *, SUM(isnew) OVER (ORDER BY "From","To") AS g FROM gap)
SELECT MIN("From") AS "From", MAX("To") AS "To","InstanceType","Region","AZ",winner_value
FROM grp GROUP BY "InstanceType","Region","AZ",winner_value,_wk,g ORDER BY "From"
"""


def _aq_topk(tbl, start, end, o):
    k = int(o.get("k", 3))
    return _cohort(tbl, start, end, o["candidate_keys"], None) + f""",
ranked AS (SELECT t, next_t, "InstanceType","Region","AZ", _val,
  ROW_NUMBER() OVER (PARTITION BY t,next_t ORDER BY _val ASC,"InstanceType","Region","AZ") AS rk FROM sv),
raw AS (SELECT t AS "From", next_t AS "To", rk AS rank, _val AS selected_value,"InstanceType","Region","AZ",
  (rk::text||'|'||"InstanceType"||'/'||"Region"||'/'||"AZ") AS _wk FROM ranked WHERE rk<={k}),
gap AS (SELECT "From","To",rank,selected_value,"InstanceType","Region","AZ",_wk,
  CASE WHEN LAG("To") OVER (PARTITION BY rank ORDER BY "From","To")="From" AND LAG(_wk) OVER (PARTITION BY rank ORDER BY "From","To")=_wk
        AND LAG(selected_value) OVER (PARTITION BY rank ORDER BY "From","To")=selected_value THEN 0 ELSE 1 END AS isnew FROM raw),
grp AS (SELECT *, SUM(isnew) OVER (PARTITION BY rank ORDER BY "From","To") AS g FROM gap)
SELECT MIN("From") AS "From", MAX("To") AS "To", rank, selected_value,"InstanceType","Region","AZ"
FROM grp GROUP BY rank, selected_value,"InstanceType","Region","AZ",_wk,g ORDER BY "From", rank
"""


# =====================================================================
# PREDICATE-SPANSET NATIVE variants over a per-key table built by
# materialize_native.py. The value-temporal form (store tfloat/tint, evaluate
# predicates at query time) is blocked by a MobilityDB 1.3 storage crash, so the
# STORABLE native form stores per-key predicate tstzspansets (cheap, stable,
# cheap_not_stable) + q2 scalar partials. q1/q3/q4 read the stored MobilityDB
# span types; aligned cohort has no native primitive -> plain SQL on raw rows.
# CAVEAT: this bakes the query predicates into storage (materialized predicate
# results), so it is more favorable than a value-temporal store.
# =====================================================================

def _nat_unnest(nat: str, span_expr: str) -> str:
    """unnest a per-key tstzspanset expression -> [InstanceType,Region,AZ,From,To]."""
    return f"""
WITH r AS (SELECT "InstanceType","Region","AZ", ({span_expr}) AS s FROM {nat}),
rr AS (SELECT "InstanceType","Region","AZ", s FROM r WHERE s IS NOT NULL)
SELECT "InstanceType","Region","AZ", lower(x) AS "From", upper(x) AS "To"
FROM rr, LATERAL unnest(spans(s)) AS x
"""


def _nat_q4(nat: str) -> str:
    return f"""
WITH ct AS (SELECT "Region", tcount(cheap) AS cnt FROM {nat} WHERE cheap IS NOT NULL GROUP BY "Region"),
seg AS (SELECT "Region", unnest(segments(cnt)) AS g FROM ct)
SELECT "Region", lower(getTime(g)) AS "From", upper(getTime(g)) AS "To", startValue(g) AS "count"
FROM seg WHERE startValue(g) > 100
ORDER BY "Region","From"
"""


def _nat_q2(nat: str) -> str:
    return f"""
SELECT "Region",
  SUM(q2num) / SUM(q2den) AS "twa_SpotPrice",
  SUM(q2den) AS "total_duration_s",
  MIN(q2min) AS "min_SpotPrice",
  MAX(q2max) AS "max_SpotPrice",
  SUM(q2n) AS "interval_count"
FROM {nat} GROUP BY "Region" ORDER BY "Region"
"""


def _window_span(start: str, end: str) -> str:
    return f"span(timestamptz '{start}', timestamptz '{end}', true, false)"


# =====================================================================
# VALUE-TEMPORAL NATIVE variants over a per-key table built by
# materialize_value_native.py. This is the fair MobilityDB always-on form:
# stored STEP tfloat/tint values, with price/SPS predicates evaluated at query
# time. q2 uses windowed twAvg/duration over price; the output-contract
# interval_count is source-row provenance, so it is counted from the raw table.
# =====================================================================

def _value_price(start: str, end: str) -> str:
    return f"attime(price, {_window_span(start, end)})"


def _value_sps(start: str, end: str) -> str:
    return f"attime(sps, {_window_span(start, end)})"


def _value_unnest(val: str, span_expr: str) -> str:
    return f"""
WITH r AS (SELECT "InstanceType","Region","AZ", ({span_expr}) AS s FROM {val}),
rr AS (SELECT "InstanceType","Region","AZ", s FROM r WHERE s IS NOT NULL)
SELECT "InstanceType","Region","AZ", lower(x) AS "From", upper(x) AS "To"
FROM rr, LATERAL unnest(spans(s)) AS x
"""


def _value_q4(val: str, start: str, end: str) -> str:
    cheap = f"whentrue({_value_price(start, end)} #< 0.05)"
    return f"""
WITH ct AS (SELECT "Region", tcount({cheap}) AS cnt FROM {val} GROUP BY "Region"),
seg AS (SELECT "Region", unnest(segments(cnt)) AS g FROM ct)
SELECT "Region", lower(getTime(g)) AS "From", upper(getTime(g)) AS "To", startValue(g) AS "count"
FROM seg WHERE startValue(g) > 100
ORDER BY "Region","From"
"""


def _value_q2_value_only(val: str, start: str, end: str) -> str:
    price = _value_price(start, end)
    return f"""
WITH
vp AS (
  SELECT "Region", {price} AS p
  FROM {val}
),
parts AS (
  SELECT "Region",
    twAvg(p) AS avg_price,
    EXTRACT(EPOCH FROM duration(p))::bigint AS dur,
    minValue(p) AS min_price,
    maxValue(p) AS max_price
  FROM vp
  WHERE p IS NOT NULL AND EXTRACT(EPOCH FROM duration(p)) > 0
),
agg AS (
  SELECT "Region",
    SUM(avg_price * dur) / SUM(dur) AS "twa_SpotPrice",
    SUM(dur) AS "total_duration_s",
    MIN(min_price) AS "min_SpotPrice",
    MAX(max_price) AS "max_SpotPrice"
  FROM parts
  GROUP BY "Region"
)
SELECT "Region",
  "twa_SpotPrice",
  "total_duration_s",
  "min_SpotPrice",
  "max_SpotPrice"
FROM agg
ORDER BY "Region"
"""


def _value_q2_count_only(raw: str, start: str, end: str) -> str:
    return f"""
WITH
{_alive(raw,start,end)},
cnt AS (
  SELECT "Region", COUNT(*) AS "interval_count"
  FROM alive
  WHERE EXTRACT(EPOCH FROM ("To" - "From")) > 0
  GROUP BY "Region"
)
SELECT "Region", "interval_count"
FROM cnt
ORDER BY "Region"
"""


def _value_q2(raw_val: str, raw: str, start: str, end: str, *, mode: str = "contract") -> str:
    if mode == "value_only":
        return _value_q2_value_only(raw_val, start, end)
    if mode == "count_only":
        return _value_q2_count_only(raw, start, end)
    if mode != "contract":
        raise ValueError(f"unknown value-native q2 mode: {mode}")
    price = _value_price(start, end)
    return f"""
WITH
vp AS (
  SELECT "Region", {price} AS p
  FROM {raw_val}
),
parts AS (
  SELECT "Region",
    twAvg(p) AS avg_price,
    EXTRACT(EPOCH FROM duration(p))::bigint AS dur,
    minValue(p) AS min_price,
    maxValue(p) AS max_price
  FROM vp
  WHERE p IS NOT NULL AND EXTRACT(EPOCH FROM duration(p)) > 0
),
agg AS (
  SELECT "Region",
    SUM(avg_price * dur) / SUM(dur) AS "twa_SpotPrice",
    SUM(dur) AS "total_duration_s",
    MIN(min_price) AS "min_SpotPrice",
    MAX(max_price) AS "max_SpotPrice"
  FROM parts
  GROUP BY "Region"
),
{_alive(raw,start,end)},
cnt AS (
  SELECT "Region", COUNT(*) AS "interval_count"
  FROM alive
  WHERE EXTRACT(EPOCH FROM ("To" - "From")) > 0
  GROUP BY "Region"
)
SELECT agg."Region",
  agg."twa_SpotPrice",
  agg."total_duration_s",
  agg."min_SpotPrice",
  agg."max_SpotPrice",
  cnt."interval_count"
FROM agg JOIN cnt USING ("Region")
ORDER BY agg."Region"
"""


def build_value_native_sql(
    query: str,
    val: str,
    raw: str,
    start: str,
    end: str,
    qopts: dict,
    *,
    q2_mode: str = "contract",
) -> str:
    """q1-q4 on stored tfloat/tint values; aligned on raw table."""
    cheap = f"({_value_price(start, end)} #< 0.05)"
    stable = f"({_value_sps(start, end)} #>= 3)"
    if query == "q1":
        return _value_unnest(val, f"whentrue({cheap})")
    if query == "q3_i":
        return _value_unnest(val, f"whentrue({cheap} & {stable})")
    if query == "q3_u":
        return _value_unnest(val, f"whentrue({cheap} | {stable})")
    if query == "q3_d":
        return _value_unnest(val, f"whentrue({cheap} & ~({stable}))")
    if query == "q4":
        return _value_q4(val, start, end)
    if query == "q2":
        return _value_q2(val, raw, start, end, mode=q2_mode)
    if query == "aq_compare":
        return _aq_compare(raw, start, end, qopts["aq_compare"])
    if query == "aq_count":
        return _aq_count(raw, start, end, qopts["aq_count"])
    if query == "aq_winner":
        return _aq_winner(raw, start, end, qopts["aq_winner"])
    if query == "aq_topk":
        return _aq_topk(raw, start, end, qopts["aq_topk"])
    raise ValueError(query)


def build_native_sql(query: str, nat: str, raw: str, start: str, end: str, qopts: dict) -> str:
    """q1-q4 on the pre-materialized native table `nat`; aligned on raw table."""
    if query == "q1":
        return _nat_unnest(nat, "cheap")
    if query == "q3_i":
        return _nat_unnest(nat, "CASE WHEN cheap IS NULL OR stable IS NULL THEN NULL ELSE cheap * stable END")
    if query == "q3_u":
        return _nat_unnest(nat, "CASE WHEN cheap IS NULL THEN stable WHEN stable IS NULL THEN cheap ELSE cheap + stable END")
    if query == "q3_d":
        return _nat_unnest(nat, "cheap_not_stable")
    if query == "q4":
        return _nat_q4(nat)
    if query == "q2":
        return _nat_q2(nat)
    # aligned cohort: no native temporal-ranking primitive -> plain SQL on raw rows
    if query == "aq_compare":
        return _aq_compare(raw, start, end, qopts["aq_compare"])
    if query == "aq_count":
        return _aq_count(raw, start, end, qopts["aq_count"])
    if query == "aq_winner":
        return _aq_winner(raw, start, end, qopts["aq_winner"])
    if query == "aq_topk":
        return _aq_topk(raw, start, end, qopts["aq_topk"])
    raise ValueError(query)


def build_sql(query: str, tbl: str, start: str, end: str, qopts: dict) -> str:
    if query == "q1":
        return _spanset_window(tbl, start, end, '"SpotPrice" < 0.05')
    if query == "q3_i":
        return _spanset_window(tbl, start, end, '"SpotPrice" < 0.05 AND "SPS" >= 3')
    if query == "q3_u":
        return _spanset_window(tbl, start, end, '"SpotPrice" < 0.05 OR "SPS" >= 3')
    if query == "q3_d":
        return _spanset_window(tbl, start, end, '"SpotPrice" < 0.05 AND NOT ("SPS" >= 3)')
    if query == "q4":
        return _q4(tbl, start, end)
    if query == "q2":
        return _q2(tbl, start, end)
    if query == "aq_compare":
        return _aq_compare(tbl, start, end, qopts["aq_compare"])
    if query == "aq_count":
        return _aq_count(tbl, start, end, qopts["aq_count"])
    if query == "aq_winner":
        return _aq_winner(tbl, start, end, qopts["aq_winner"])
    if query == "aq_topk":
        return _aq_topk(tbl, start, end, qopts["aq_topk"])
    raise ValueError(query)
