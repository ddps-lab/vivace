SELECT CAST(partkey AS VARCHAR) || '|' || CAST(suppkey AS VARCHAR) AS k,
       MAX(availqty) - MIN(availqty) AS delta
FROM (SELECT * FROM vivace_sc1229_h8_m80_partsupp_availqty_state WHERE tile_year = 2005) source_partsupp_availqty_state
WHERE sys_start < 1136073600000000 AND sys_end > 1104537600000000
GROUP BY partkey, suppkey HAVING MAX(availqty) > MIN(availqty)
ORDER BY delta, k LIMIT 10;
