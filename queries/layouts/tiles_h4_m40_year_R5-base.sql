WITH orders AS (
  SELECT orderkey, custkey, status, totalprice_cents AS price,
         GREATEST(sys_start, 1104537600000000) AS lo, LEAST(sys_end, 1136073600000000) AS hi
  FROM (SELECT * FROM vivace_sc1229_h4_m40_orders_state WHERE tile_year = 2005) source_orders_state WHERE sys_start < 1136073600000000 AND sys_end > 1104537600000000), customers AS (
  SELECT custkey, acctbal_cents AS balance,
         GREATEST(sys_start, 1104537600000000) AS lo, LEAST(sys_end, 1136073600000000) AS hi
  FROM (SELECT * FROM vivace_sc1229_h4_m40_customer_balance_state WHERE tile_year = 2005) source_customer_balance_state WHERE sys_start < 1136073600000000 AND sys_end > 1104537600000000)
SELECT COUNT(DISTINCT o.orderkey) AS answer FROM orders o JOIN customers c ON o.custkey = c.custkey AND o.lo < c.hi AND c.lo < o.hi
WHERE o.status = 'O' AND o.price > 1000 AND c.balance < 500000;
