SELECT 'ps' || partkey || '_' || suppkey AS k, max(availqty) - min(availqty) AS d
                  FROM partsupp_availqty_state WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000
                  GROUP BY partkey, suppkey HAVING max(availqty) > min(availqty)
                  ORDER BY d, k LIMIT 10