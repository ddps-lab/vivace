WITH alive AS (
  SELECT
    InstanceType,
    Region,
    AZ,
    GREATEST("From", CAST('2024-01-01 00:00:00' AS TIMESTAMP)) AS "From",
    LEAST("To", CAST('2026-10-01 00:00:00' AS TIMESTAMP)) AS "To",
    SpotPrice,
    SPS,
    "IF",
    Savings
  FROM source_intervals
  WHERE
    InstanceType IN ('a1.2xlarge')
    AND Region IN ('ap-northeast-1', 'ap-south-1')
    AND AZ IN ('apne1-az2', 'apne1-az4', 'aps1-az2', 'aps1-az3')
    AND "From" < CAST('2026-10-01 00:00:00' AS TIMESTAMP)
    AND "To" > CAST('2024-01-01 00:00:00' AS TIMESTAMP)
    AND COALESCE(Ceased, FALSE) = FALSE
    AND NOT SPS IS NULL
    AND SPS <> -1
    AND NOT "IF" IS NULL
    AND "IF" <> -1
    AND NOT SpotPrice IS NULL
    AND SpotPrice <> -1
    AND NOT Savings IS NULL
    AND Savings <> -1
), cohort_alive AS (
  SELECT
    InstanceType,
    Region,
    AZ,
    "From",
    "To",
    SpotPrice AS _val,
    CASE WHEN FALSE THEN 1 ELSE 0 END AS _is_ref,
    CASE WHEN FALSE THEN 1 ELSE 0 END AS _is_left,
    CASE WHEN FALSE THEN 1 ELSE 0 END AS _is_right
  FROM alive
  WHERE
    (InstanceType, Region, AZ) IN (
      ('a1.2xlarge', 'ap-northeast-1', 'apne1-az2'),
      ('a1.2xlarge', 'ap-south-1', 'aps1-az2'),
      ('a1.2xlarge', 'ap-northeast-1', 'apne1-az4'),
      ('a1.2xlarge', 'ap-south-1', 'aps1-az3')
    )
    AND NOT SpotPrice IS NULL
), interval_events AS (
 SELECT InstanceType, Region, AZ, "From" AS t, 1 AS delta, _val AS start_val FROM cohort_alive
 UNION ALL SELECT InstanceType, Region, AZ, "To", -1, NULL FROM cohort_alive
), event_summary AS (
 SELECT InstanceType, Region, AZ, t, SUM(delta) AS delta, MAX(start_val) AS start_val
 FROM interval_events GROUP BY InstanceType, Region, AZ, t
), entity_set AS (
 SELECT DISTINCT InstanceType, Region, AZ, _is_ref, _is_left, _is_right FROM cohort_alive
), boundary_events AS (
 SELECT InstanceType, Region, AZ, _is_ref,_is_left,_is_right,t,COALESCE(delta,0) AS delta,start_val
 FROM (SELECT DISTINCT t FROM event_summary) AS times CROSS JOIN entity_set
 LEFT JOIN event_summary USING (InstanceType, Region, AZ,t)
), boundary_state AS (
  SELECT
    InstanceType,
    Region,
    AZ,
    _is_ref,
    _is_left,
    _is_right,
    t,
    start_val,
    LEAD(t) OVER (PARTITION BY InstanceType, Region, AZ ORDER BY t) AS next_t,
    SUM(delta) OVER (
      PARTITION BY InstanceType, Region, AZ
      ORDER BY t
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS active_count,
    SUM(CASE WHEN NOT start_val IS NULL THEN 1 ELSE 0 END) OVER (
      PARTITION BY InstanceType, Region, AZ
      ORDER BY t
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS value_group
  FROM boundary_events
), filled_state AS (
  SELECT
    InstanceType,
    Region,
    AZ,
    _is_ref,
    _is_left,
    _is_right,
    t,
    next_t,
    active_count,
    MAX(start_val) OVER (PARTITION BY InstanceType, Region, AZ, value_group) AS _val
  FROM boundary_state
), cohort_seg_values AS (
  SELECT
    t,
    next_t,
    InstanceType,
    Region,
    AZ,
    _val,
    _is_ref,
    _is_left,
    _is_right
  FROM filled_state
  WHERE
    active_count > 0 AND NOT _val IS NULL AND NOT next_t IS NULL AND t < next_t
), ranked AS (
  SELECT
    t,
    next_t,
    InstanceType,
    Region,
    AZ,
    _val,
    ROW_NUMBER() OVER (PARTITION BY t, next_t ORDER BY _val ASC, InstanceType, Region, AZ) AS rk
  FROM cohort_seg_values
), raw AS (
  SELECT
    t AS "From",
    next_t AS "To",
    InstanceType,
    Region,
    AZ,
    _val AS winner_value,
    (
      CAST(InstanceType AS VARCHAR) || '/' || CAST(Region AS VARCHAR) || '/' || CAST(AZ AS VARCHAR)
    ) AS _wk
  FROM ranked
  WHERE
    rk = 1
), gap_flagged AS (
  SELECT
    "From",
    "To",
    InstanceType,
    Region,
    AZ,
    winner_value,
    _wk,
    CASE
      WHEN LAG("To") OVER (ORDER BY "From", "To") = "From"
      AND LAG(_wk) OVER (ORDER BY "From", "To") = _wk
      AND LAG(winner_value) OVER (ORDER BY "From", "To") = winner_value
      THEN 0
      ELSE 1
    END AS is_new_group
  FROM raw
), grouped AS (
  SELECT
    "From",
    "To",
    InstanceType,
    Region,
    AZ,
    winner_value,
    _wk,
    SUM(is_new_group) OVER (ORDER BY "From", "To") AS grp
  FROM gap_flagged
)
SELECT
  MIN("From") AS "From",
  MAX("To") AS "To",
  MIN(InstanceType) AS InstanceType,
  MIN(Region) AS Region,
  MIN(AZ) AS AZ,
  winner_value
FROM grouped
GROUP BY
  _wk,
  winner_value,
  grp