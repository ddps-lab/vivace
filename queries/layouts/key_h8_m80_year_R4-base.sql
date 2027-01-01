SELECT CAST(partkey AS VARCHAR) || '|' || CAST(suppkey AS VARCHAR) AS k,
       MAX(availqty) - MIN(availqty) AS delta
FROM vivace_tpcbih_h8_m80_partsupp_availqty_state_mp16
WHERE sys_start < 1136073600000000 AND sys_end > 1104537600000000
GROUP BY partkey, suppkey HAVING MAX(availqty) > MIN(availqty)
ORDER BY delta, k LIMIT 10;
