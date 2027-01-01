WITH x AS (SELECT * FROM (SELECT orderkey, custkey, status, totalprice_cents AS p,
                    greatest(sys_start, 946684800000000) AS s, least(sys_end, 1262304000000000) AS e
             FROM orders_state WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000) WHERE status = 'O'
                             AND orderkey IN (SELECT orderkey FROM (SELECT orderkey, custkey, status, totalprice_cents AS p,
                    greatest(sys_start, 946684800000000) AS s, least(sys_end, 1262304000000000) AS e
             FROM orders_state WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000) WHERE status = 'F'))
                  SELECT sum(e - s), count(DISTINCT orderkey) FROM x