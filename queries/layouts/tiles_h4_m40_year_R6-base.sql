WITH orders AS (
  SELECT
    custkey,
    status,
    totalprice_cents AS price,
    GREATEST(sys_start, 1104537600000000) AS lo,
    LEAST(sys_end, 1136073600000000) AS hi
  FROM (SELECT * FROM vivace_sc1229_h4_m40_orders_state WHERE tile_year = 2005) source_orders_state
  WHERE
    sys_start < 1136073600000000 AND sys_end > 1104537600000000
), customers AS (
  SELECT
    custkey,
    acctbal_cents AS balance,
    GREATEST(sys_start, 1104537600000000) AS lo,
    LEAST(sys_end, 1136073600000000) AS hi
  FROM (SELECT * FROM vivace_sc1229_h4_m40_customer_balance_state WHERE tile_year = 2005) source_customer_balance_state
  WHERE
    sys_start < 1136073600000000 AND sys_end > 1104537600000000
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
), levels AS (
  SELECT
    t,
    SUM(delta) OVER (ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS value
  FROM changes
)
SELECT
  MAX(value) AS answer
FROM levels
WHERE
  t < 1136073600000000;
