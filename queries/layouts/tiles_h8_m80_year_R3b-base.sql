WITH orders AS (
  SELECT
    status,
    totalprice_cents AS price,
    GREATEST(sys_start, 1104537600000000) AS lo,
    LEAST(sys_end, 1136073600000000) AS hi
  FROM (SELECT * FROM vivace_sc1229_h8_m80_orders_state WHERE tile_year = 2005) source_orders_state
  WHERE
    sys_start < 1136073600000000 AND sys_end > 1104537600000000
), intervals AS (
  SELECT
    lo,
    hi,
    price
  FROM orders
  WHERE
    status = 'O'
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
