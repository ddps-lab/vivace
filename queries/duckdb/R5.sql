SELECT count(DISTINCT o.orderkey) FROM (SELECT orderkey, custkey, status, totalprice_cents AS p,
                    greatest(sys_start, 946684800000000) AS s, least(sys_end, 1262304000000000) AS e
             FROM orders_state WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000) o JOIN (SELECT custkey, acctbal_cents AS b, greatest(sys_start, 946684800000000) AS s, least(sys_end, 1262304000000000) AS e
             FROM customer_balance_state WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000) c
                  ON c.custkey = o.custkey AND o.s < c.e AND c.s < o.e
                  WHERE o.status = 'O' AND o.p > 1000 AND c.b < 500000