WITH ordered AS (
        SELECT custkey, nationkey, lower(period) AS app_start,
            lag(nationkey) OVER w AS prev_nation, lag(upper(period)) OVER w AS prev_end,
            max(CASE WHEN upper(period)=timestamptz '9999-12-31 00:00:00+00' AND nationkey=24
                     THEN 1 ELSE 0 END) OVER (PARTITION BY custkey) AS current_us
        FROM r1_sample WINDOW w AS (PARTITION BY custkey ORDER BY lower(period),upper(period))
        )
        SELECT DISTINCT custkey FROM ordered
        WHERE prev_end=app_start AND prev_nation<>24 AND nationkey=24
          AND app_start>=timestamptz '2004-01-01 00:00:00+00'
          AND app_start<timestamptz '2006-01-01 00:00:00+00'
          AND current_us=1 ORDER BY custkey;
