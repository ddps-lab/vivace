"""MobilityDB-TPCDS Q1-Q6 expressed as plain interval SQL.

Same semantics as the VIVACE fused logical plans, written for engines without
temporal types (DuckDB for local validation, Athena/Trino, BigQuery). The
interval source table has one ``[valid_from, valid_to)`` row per item attribute
period (natural SCD2 as intervals). Adjacent same-key intervals are coalesced
with a gaps-and-islands sweep, matching the VIVACE canonical-coalesce contract.

Canonical row counts (SF100, validated against the VIVACE async-DAG runtime):
    Q1=2152  Q2=101997  Q3=88  Q4=6512  Q5=99  Q6=10
"""

from __future__ import annotations

BRAND_B = 5004001
PRICE_THRESHOLD = 80
Q6_MIN_ITEMS = 3  # category active-item count strictly greater than (Q6_MIN_ITEMS-1)


def _coalesce(part: str, src: str, *, select_extra: str = "", group_extra: str = "") -> str:
    """Gaps-and-islands coalesce of [valid_from, valid_to) per ``part`` from CTE ``src``."""
    return f"""
gap_{src} AS (
  SELECT {part}, valid_from, valid_to,
    CASE WHEN LAG(valid_to) OVER (PARTITION BY {part} ORDER BY valid_from, valid_to) = valid_from
         THEN 0 ELSE 1 END AS is_new
  FROM {src}
),
grp_{src} AS (
  SELECT {part}, valid_from, valid_to,
    SUM(is_new) OVER (PARTITION BY {part} ORDER BY valid_from, valid_to) AS g
  FROM gap_{src}
),
coalesced_{src} AS (
  SELECT {part}{select_extra}, MIN(valid_from) AS valid_from, MAX(valid_to) AS valid_to
  FROM grp_{src}
  GROUP BY {part}{group_extra}, g
)"""


def _predicate_window(table: str, predicate: str) -> str:
    """Coalesced per-item interval window for rows satisfying ``predicate``."""
    return f"""
WITH filtered AS (
  SELECT i_item_id, valid_from, valid_to FROM {table} WHERE {predicate}
),{_coalesce("i_item_id", "filtered")}
SELECT i_item_id, valid_from, valid_to FROM coalesced_filtered
ORDER BY i_item_id, valid_from"""


def q1(table: str) -> str:
    return _predicate_window(table, f"i_brand_id = {BRAND_B}")


def q2(table: str) -> str:
    return _predicate_window(table, "TRUE")


def q3(table: str) -> str:
    return _predicate_window(table, f"i_brand_id = {BRAND_B} AND i_current_price > {PRICE_THRESHOLD}")


def q4(table: str) -> str:
    return _predicate_window(table, f"i_brand_id = {BRAND_B} OR i_current_price > {PRICE_THRESHOLD}")


def q5(table: str) -> str:
    """Q3-D (brand B AND NOT price>threshold) restricted to items that have any price>threshold record."""
    return f"""
WITH gate_keys AS (
  SELECT DISTINCT i_item_id FROM {table} WHERE i_current_price > {PRICE_THRESHOLD}
),
filtered AS (
  SELECT t.i_item_id, t.valid_from, t.valid_to
  FROM {table} t
  JOIN gate_keys g ON t.i_item_id = g.i_item_id
  WHERE t.i_brand_id = {BRAND_B} AND NOT (t.i_current_price > {PRICE_THRESHOLD})
),{_coalesce("i_item_id", "filtered")}
SELECT i_item_id, valid_from, valid_to FROM coalesced_filtered
ORDER BY i_item_id, valid_from"""


def q6(table: str) -> str:
    """Categories whose active distinct-item count exceeds Q6_MIN_ITEMS-1 over time."""
    return f"""
WITH icw_src AS (
  SELECT i_item_id, i_category_id, valid_from, valid_to FROM {table}
),{_coalesce("i_item_id, i_category_id", "icw_src")},
events AS (
  SELECT i_category_id, valid_from AS t, 1 AS d FROM coalesced_icw_src
  UNION ALL
  SELECT i_category_id, valid_to AS t, -1 AS d FROM coalesced_icw_src
),
summed AS (
  SELECT i_category_id, t, SUM(d) AS d FROM events GROUP BY i_category_id, t
),
swept AS (
  SELECT i_category_id, t,
    SUM(d) OVER (PARTITION BY i_category_id ORDER BY t) AS cnt
  FROM summed
),
seg AS (
  SELECT i_category_id, t AS valid_from,
    LEAD(t) OVER (PARTITION BY i_category_id ORDER BY t) AS valid_to, cnt
  FROM swept
),
thresholded AS (
  SELECT i_category_id, valid_from, valid_to
  FROM seg
  WHERE valid_to IS NOT NULL AND valid_from < valid_to AND cnt > {Q6_MIN_ITEMS - 1}
),{_coalesce("i_category_id", "thresholded")}
SELECT i_category_id, valid_from, valid_to FROM coalesced_thresholded
ORDER BY i_category_id, valid_from"""


QUERIES = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6}
EXPECTED_ROWS = {"q1": 2152, "q2": 101997, "q3": 88, "q4": 6512, "q5": 99, "q6": 10}
