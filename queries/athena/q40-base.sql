WITH previous AS (
  SELECT
    partkey,
    suppkey,
    supplycost_cents,
    app_start,
    app_end,
    LAG(app_start) OVER (PARTITION BY partkey, suppkey ORDER BY app_end) AS previous_app_start,
    LAG(app_end) OVER (PARTITION BY partkey, suppkey ORDER BY app_end) AS previous_app_end,
    LAG(supplycost_cents) OVER (PARTITION BY partkey, suppkey ORDER BY app_end) AS previous_supplycost_cents
  FROM "vivace_tpcbih_h16_m160_partsupp_supplycost_app_state_mp16"
)
SELECT
  partkey,
  suppkey,
  supplycost_cents,
  app_start,
  app_end,
  previous_app_start,
  previous_app_end,
  previous_supplycost_cents
FROM previous
WHERE
  supplycost_cents * 40 > previous_supplycost_cents * 43;
