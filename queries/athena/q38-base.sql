WITH orders AS (
  SELECT orderkey, custkey, status, totalprice_cents AS price,
         GREATEST(sys_start, 946684800000000) AS lo, LEAST(sys_end, 1262304000000000) AS hi
  FROM vivace_tpcbih_h16_m160_orders_state_mp16 WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000), customers AS (
  SELECT custkey, acctbal_cents AS balance,
         GREATEST(sys_start, 946684800000000) AS lo, LEAST(sys_end, 1262304000000000) AS hi
  FROM vivace_tpcbih_h16_m160_customer_balance_state_mp16 WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000)
SELECT COUNT(DISTINCT o.orderkey) AS answer FROM orders o JOIN customers c ON o.custkey = c.custkey AND o.lo < c.hi AND c.lo < o.hi
WHERE o.status = 'O' AND o.price > 1000 AND c.balance < 500000;
