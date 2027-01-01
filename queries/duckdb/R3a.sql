WITH r AS (SELECT s, e FROM (SELECT orderkey, custkey, status, totalprice_cents AS p,
                    greatest(sys_start, 946684800000000) AS s, least(sys_end, 1262304000000000) AS e
             FROM orders_state WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000)), ev AS (SELECT s AS t, 1 AS d FROM r UNION ALL SELECT e, -1 FROM r),
                   a AS (SELECT t, sum(d) AS d FROM ev GROUP BY t),
                   c AS (SELECT t, sum(d) OVER (ORDER BY t) AS n FROM a)
                   SELECT max(n) FROM c WHERE t < 1262304000000000