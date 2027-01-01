WITH r AS (SELECT o.p, greatest(o.s, c.s) AS s, least(o.e, c.e) AS e
                            FROM (SELECT orderkey, custkey, status, totalprice_cents AS p,
                    greatest(sys_start, 946684800000000) AS s, least(sys_end, 1262304000000000) AS e
             FROM orders_state WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000) o JOIN (SELECT custkey, acctbal_cents AS b, greatest(sys_start, 946684800000000) AS s, least(sys_end, 1262304000000000) AS e
             FROM customer_balance_state WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000) c ON c.custkey = o.custkey AND o.s < c.e AND c.s < o.e
                            WHERE o.status = 'O' AND c.b < 10000), ev AS (SELECT s AS t, p AS d FROM r UNION ALL SELECT e, -p FROM r),
                   a AS (SELECT t, sum(d) AS d FROM ev GROUP BY t),
                   c AS (SELECT t, sum(d) OVER (ORDER BY t) AS n FROM a)
                   SELECT max(n) FROM c WHERE t < 1262304000000000