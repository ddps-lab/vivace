WITH orders AS (
  SELECT
    orderkey,
    status,
    GREATEST(sys_start, 1104537600000000) AS lo,
    LEAST(sys_end, 1136073600000000) AS hi
  FROM (SELECT * FROM vivace_sc1229_h8_m80_orders_state WHERE tile_year = 2005) source_orders_state
  WHERE
    sys_start < 1136073600000000 AND sys_end > 1104537600000000
), per_order AS (
  SELECT
    orderkey,
    SUM(
      CASE
        WHEN status = 'O'
        THEN CAST(hi - lo AS DECIMAL(38, 0))
        ELSE CAST(0 AS DECIMAL(38, 0))
      END
    ) AS open_us,
    MAX(CASE WHEN status = 'O' THEN 1 ELSE 0 END) AS has_o,
    MAX(CASE WHEN status = 'F' THEN 1 ELSE 0 END) AS has_f
  FROM orders
  GROUP BY
    orderkey
)
SELECT
  SUM(open_us) AS duration_us,
  COUNT(*) AS order_count
FROM per_order
WHERE
  has_o = 1 AND has_f = 1;
