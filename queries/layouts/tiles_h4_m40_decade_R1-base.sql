WITH ordered AS (
 SELECT custkey,nationkey,app_start,
 lag(nationkey) OVER (PARTITION BY custkey ORDER BY app_start,app_end) AS prev_nation,
 lag(app_end) OVER (PARTITION BY custkey ORDER BY app_start,app_end) AS prev_end,
 max(CASE WHEN app_end=253402214400000000 AND nationkey=24 THEN 1 ELSE 0 END)
 OVER (PARTITION BY custkey) AS current_us
 FROM vivace_ap1229_h4_m40_customer_nation_app_state WHERE "from"=app_start)
SELECT DISTINCT custkey FROM ordered
WHERE prev_end=app_start AND prev_nation<>24 AND nationkey=24
 AND app_start>=946684800000000 AND app_start<1262304000000000 AND current_us=1;
