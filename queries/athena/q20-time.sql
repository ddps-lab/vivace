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
  FROM vivace_d2_expansion_azure_icp_20261024
  WHERE
    atom_id IN (
      '2025-03',
      '2025-04',
      '2025-05',
      '2025-06',
      '2025-07',
      '2025-08',
      '2025-09',
      '2025-10',
      '2025-11',
      '2025-12',
      '2026-01',
      '2026-02'
    )
    AND InstanceTier IN ('Standard')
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
  SELECT
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    t,
    delta,
    start_val
  FROM cohort_alive
  CROSS JOIN UNNEST(ARRAY["From", "To"], ARRAY[1, -1], ARRAY[_val, CAST(NULL AS DOUBLE)]) AS event(t, delta, start_val)
), event_summary AS (
  SELECT
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    t,
    SUM(delta) AS delta,
    MAX(start_val) AS start_val
  FROM interval_events
  GROUP BY
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    t
), events_by_time AS (
  SELECT
    t,
    MAP_AGG(
      ROW("InstanceTier", "InstanceType", "Region", "AZ"),
      CAST(ROW(delta, start_val) AS ROW(delta BIGINT, start_val DOUBLE))
    ) AS events
  FROM event_summary
  GROUP BY
    t
), boundary_events AS (
  SELECT
    e."InstanceTier",
    e."InstanceType",
    e."Region",
    e."AZ",
    e._is_ref,
    e._is_left,
    e._is_right,
    t,
    COALESCE(
      ELEMENT_AT(events, ROW(e."InstanceTier", e."InstanceType", e."Region", e."AZ")).delta,
      0
    ) AS delta,
    ELEMENT_AT(events, ROW(e."InstanceTier", e."InstanceType", e."Region", e."AZ")).start_val AS start_val
  FROM events_by_time
  CROSS JOIN (VALUES
    ('Standard', 'L32s_v3', 'US South Central', '1', 0, 0, 0),
    ('Standard', 'L32s_v3', 'US South Central', '2', 0, 0, 0),
    ('Standard', 'L32s_v3', 'US South Central', '3', 0, 0, 0),
    ('Standard', 'L64s_v3', 'US South Central', '3', 0, 0, 0)) AS e("InstanceTier", "InstanceType", "Region", "AZ", _is_ref, _is_left, _is_right)
), bucketed AS (
  SELECT
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    _is_ref,
    _is_left,
    _is_right,
    t,
    delta,
    start_val,
    DATE_TRUNC('month', LEAST(t, CAST('2026-02-28 23:59:59.999' AS TIMESTAMP))) AS bk
  FROM boundary_events
), boundary_state AS (
  SELECT
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    _is_ref,
    _is_left,
    _is_right,
    bk,
    t,
    start_val,
    LEAD(t) OVER (PARTITION BY "InstanceTier", "InstanceType", "Region", "AZ", bk ORDER BY t) AS local_next,
    SUM(delta) OVER (
      PARTITION BY "InstanceTier", "InstanceType", "Region", "AZ", bk
      ORDER BY t
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS local_count,
    SUM(CASE WHEN NOT start_val IS NULL THEN 1 ELSE 0 END) OVER (
      PARTITION BY "InstanceTier", "InstanceType", "Region", "AZ", bk
      ORDER BY t
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS value_group
  FROM bucketed
), local_filled AS (
  SELECT
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    _is_ref,
    _is_left,
    _is_right,
    bk,
    t,
    local_next,
    local_count,
    MAX(start_val) OVER (PARTITION BY "InstanceTier", "InstanceType", "Region", "AZ", bk, value_group) AS local_value
  FROM boundary_state
), bucket_summary AS (
  SELECT
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    _is_ref,
    _is_left,
    _is_right,
    bk,
    MIN(t) AS first_t,
    MAX_BY(local_count, t) AS s,
    MAX_BY(local_value, t) AS final_value,
    ARRAY_AGG(
      CAST(ROW(t, local_next, local_count, local_value) AS ROW(t TIMESTAMP, local_next TIMESTAMP, local_count BIGINT, local_value DOUBLE))
    ) AS points
  FROM local_filled
  GROUP BY
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    _is_ref,
    _is_left,
    _is_right,
    bk
), offsets AS (
  SELECT
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    _is_ref,
    _is_left,
    _is_right,
    bk,
    points,
    COALESCE(
      SUM(s) OVER (
        PARTITION BY "InstanceTier", "InstanceType", "Region", "AZ"
        ORDER BY bk
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
      ),
      0
    ) AS off,
    LAST_VALUE(final_value) IGNORE NULLS OVER (
      PARTITION BY "InstanceTier", "InstanceType", "Region", "AZ"
      ORDER BY bk
      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS previous_value,
    LEAD(first_t) OVER (PARTITION BY "InstanceTier", "InstanceType", "Region", "AZ" ORDER BY bk) AS next_first
  FROM bucket_summary
), filled_state AS (
  SELECT
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
    _is_ref,
    _is_left,
    _is_right,
    point.t AS t,
    COALESCE(point.local_next, next_first) AS next_t,
    point.local_count + off AS active_count,
    COALESCE(point.local_value, previous_value) AS _val
  FROM offsets
  CROSS JOIN UNNEST(points) AS p(point)
), cohort_seg_values AS (
  SELECT
    t,
    next_t,
    "InstanceTier",
    "InstanceType",
    "Region",
    "AZ",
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
  ARBITRARY(InstanceTier) AS InstanceTier,
  ARBITRARY(InstanceType) AS InstanceType,
  ARBITRARY(Region) AS Region,
  ARBITRARY(AZ) AS AZ,
  winner_value
FROM grouped
GROUP BY
  _wk,
  winner_value,
  grp;
