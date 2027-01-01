WITH alive AS (
  SELECT
    InstanceTier,
    InstanceType,
    Region,
    AZ,
    GREATEST("From", CAST('2025-03-01 00:00:00' AS TIMESTAMP)) AS "From",
    LEAST("To", CAST('2026-03-01 00:00:00' AS TIMESTAMP)) AS "To",
    SpotPrice,
    "IF",
    Savings
  FROM source_intervals
  WHERE
    InstanceTier IN ('Standard')
    AND InstanceType IN ('L32s_v3', 'L64s_v3')
    AND Region IN ('US South Central')
    AND AZ IN ('1', '2', '3')
    AND "From" < CAST('2026-03-01 00:00:00' AS TIMESTAMP)
    AND "To" > CAST('2025-03-01 00:00:00' AS TIMESTAMP)
    AND NOT "IF" IS NULL
    AND "IF" <> -1
    AND NOT SpotPrice IS NULL
    AND SpotPrice <> -1
    AND NOT Savings IS NULL
    AND Savings <> -1
), cohort_alive AS (
  SELECT
    InstanceTier,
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
    (InstanceTier, InstanceType, Region, AZ) IN (
      ('Standard', 'L32s_v3', 'US South Central', '1'),
      ('Standard', 'L32s_v3', 'US South Central', '2'),
      ('Standard', 'L32s_v3', 'US South Central', '3'),
      ('Standard', 'L64s_v3', 'US South Central', '3')
    )
    AND NOT SpotPrice IS NULL
), interval_events AS (
 SELECT InstanceTier, InstanceType, Region, AZ, "From" AS t, 1 AS delta, _val AS start_val FROM cohort_alive
 UNION ALL SELECT InstanceTier, InstanceType, Region, AZ, "To", -1, NULL FROM cohort_alive
), event_summary AS (
 SELECT InstanceTier, InstanceType, Region, AZ, t, SUM(delta) AS delta, MAX(start_val) AS start_val
 FROM interval_events GROUP BY InstanceTier, InstanceType, Region, AZ, t
), entity_set AS (
 SELECT DISTINCT InstanceTier, InstanceType, Region, AZ, _is_ref, _is_left, _is_right FROM cohort_alive
), boundary_events AS (
 SELECT InstanceTier, InstanceType, Region, AZ, _is_ref,_is_left,_is_right,t,COALESCE(delta,0) AS delta,start_val
 FROM (SELECT DISTINCT t FROM event_summary) AS times CROSS JOIN entity_set
 LEFT JOIN event_summary USING (InstanceTier, InstanceType, Region, AZ,t)
), boundary_state AS (
  SELECT
    InstanceTier,
    InstanceType,
    Region,
    AZ,
    _is_ref,
    _is_left,
    _is_right,
    t,
    start_val,
    LEAD(t) OVER (PARTITION BY InstanceTier, InstanceType, Region, AZ ORDER BY t) AS next_t,
    SUM(delta) OVER (
      PARTITION BY InstanceTier, InstanceType, Region, AZ
      ORDER BY t
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS active_count,
    SUM(CASE WHEN NOT start_val IS NULL THEN 1 ELSE 0 END) OVER (
      PARTITION BY InstanceTier, InstanceType, Region, AZ
      ORDER BY t
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS value_group
  FROM boundary_events
), filled_state AS (
  SELECT
    InstanceTier,
    InstanceType,
    Region,
    AZ,
    _is_ref,
    _is_left,
    _is_right,
    t,
    next_t,
    active_count,
    MAX(start_val) OVER (PARTITION BY InstanceTier, InstanceType, Region, AZ, value_group) AS _val
  FROM boundary_state
), cohort_seg_values AS (
  SELECT
    t,
    next_t,
    InstanceTier,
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
    InstanceTier,
    InstanceType,
    Region,
    AZ,
    _val,
    ROW_NUMBER() OVER (PARTITION BY t, next_t ORDER BY _val ASC, InstanceTier, InstanceType, Region, AZ) AS rk
  FROM cohort_seg_values
), raw AS (
  SELECT
    t AS "From",
    next_t AS "To",
    InstanceTier,
    InstanceType,
    Region,
    AZ,
    _val AS winner_value,
    (
      CAST(InstanceTier AS VARCHAR) || '/' || CAST(InstanceType AS VARCHAR) || '/' || CAST(Region AS VARCHAR) || '/' || CAST(AZ AS VARCHAR)
    ) AS _wk
  FROM ranked
  WHERE
    rk = 1
), gap_flagged AS (
  SELECT
    "From",
    "To",
    InstanceTier,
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
    InstanceTier,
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
  MIN(InstanceTier) AS InstanceTier,
  MIN(InstanceType) AS InstanceType,
  MIN(Region) AS Region,
  MIN(AZ) AS AZ,
  winner_value
FROM grouped
GROUP BY
  _wk,
  winner_value,
  grp