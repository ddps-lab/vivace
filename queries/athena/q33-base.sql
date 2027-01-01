WITH ordered AS (
    SELECT custkey, nationkey, app_start, app_end,
           lag(nationkey) OVER (PARTITION BY custkey ORDER BY app_start, app_end) AS prev_nation,
           lag(app_end) OVER (PARTITION BY custkey ORDER BY app_start, app_end) AS prev_end,
           max(CASE WHEN app_end = 253402214400000000 AND nationkey = 24
                    THEN 1 ELSE 0 END) OVER (PARTITION BY custkey) AS current_us
    FROM "vivace_tpcbih_h16_m160_customer_nation_app_state_mp16"
)
SELECT DISTINCT custkey
FROM ordered
WHERE prev_end = app_start
  AND prev_nation <> 24 AND nationkey = 24
  AND app_start >= 1072915200000000 AND app_start < 1136073600000000
  AND current_us = 1;
