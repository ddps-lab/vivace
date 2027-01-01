WITH previous AS (
 SELECT partkey,suppkey,supplycost_cents,app_start,app_end,
 lag(app_start) OVER (PARTITION BY partkey,suppkey ORDER BY app_end) AS previous_app_start,
 lag(app_end) OVER (PARTITION BY partkey,suppkey ORDER BY app_end) AS previous_app_end,
 lag(supplycost_cents) OVER (PARTITION BY partkey,suppkey ORDER BY app_end) AS previous_supplycost_cents
 FROM vivace_ap1229_h4_m40_partsupp_supplycost_app_state WHERE "from"=app_start)
SELECT * FROM previous WHERE supplycost_cents*40>previous_supplycost_cents*43 AND app_start>=946684800000000 AND app_start<1262304000000000;
