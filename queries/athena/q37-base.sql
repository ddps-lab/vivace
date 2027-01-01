SELECT CAST(partkey AS VARCHAR) || '|' || CAST(suppkey AS VARCHAR) AS k,
       MAX(availqty) - MIN(availqty) AS delta
FROM vivace_tpcbih_h16_m160_partsupp_availqty_state_mp16
WHERE sys_start < 1262304000000000 AND sys_end > 946684800000000
GROUP BY partkey, suppkey HAVING MAX(availqty) > MIN(availqty)
ORDER BY delta, k LIMIT 10;
