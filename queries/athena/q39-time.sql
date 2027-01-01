WITH orders AS (
  SELECT
    custkey,
    status,
    totalprice_cents AS price,
    GREATEST(sys_start, 946684800000000) AS lo,
    LEAST(sys_end, 1262304000000000) AS hi
  FROM vivace_tpcbih_h16_m160_orders_state_mp16
  WHERE
    sys_start < 1262304000000000 AND sys_end > 946684800000000
), customers AS (
  SELECT
    custkey,
    acctbal_cents AS balance,
    GREATEST(sys_start, 946684800000000) AS lo,
    LEAST(sys_end, 1262304000000000) AS hi
  FROM vivace_tpcbih_h16_m160_customer_balance_state_mp16
  WHERE
    sys_start < 1262304000000000 AND sys_end > 946684800000000
), intervals AS (
  SELECT
    o.price,
    GREATEST(o.lo, c.lo) AS lo,
    LEAST(o.hi, c.hi) AS hi
  FROM orders AS o
  JOIN customers AS c
    ON o.custkey = c.custkey AND o.lo < c.hi AND c.lo < o.hi
  WHERE
    o.status = 'O' AND c.balance < 10000
), events AS (
  SELECT
    t,
    delta
  FROM intervals
  CROSS JOIN UNNEST(ARRAY[lo, hi], ARRAY[CAST(price AS DECIMAL(38, 0)), -CAST(price AS DECIMAL(38, 0))]) AS event(t, delta)
), changes AS (
  SELECT
    t,
    SUM(delta) AS delta
  FROM events
  GROUP BY
    t
), bucketed AS (
  SELECT
    t,
    delta,
    DATE_TRUNC('month', FROM_UNIXTIME(LEAST(t, 1262303999999999) / 1000000)) AS bk
  FROM changes
), local_levels AS (
  SELECT
    bk,
    t,
    SUM(delta) OVER (PARTITION BY bk ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS value
  FROM bucketed
), bucket_summary AS (
  SELECT
    bk,
    MAX(CASE WHEN t < 1262304000000000 THEN value END) AS m,
    MAX_BY(value, t) AS s
  FROM local_levels
  GROUP BY
    bk
), offsets AS (
  SELECT
    bk,
    m,
    COALESCE(SUM(s) OVER (ORDER BY bk ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS off
  FROM bucket_summary
)
SELECT
  MAX(m + off) AS answer
FROM offsets
WHERE
  NOT m IS NULL;
