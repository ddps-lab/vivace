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
  FROM vivace_d2_expansion_aws_icp_20261024
  WHERE
    atom_id IN (
      '2024-01',
      '2024-02',
      '2024-03',
      '2024-04',
      '2024-05',
      '2024-06',
      '2024-07',
      '2024-08',
      '2024-09',
      '2024-10',
      '2024-11',
      '2024-12',
      '2025-01',
      '2025-02',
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
      '2026-02',
      '2026-03',
      '2026-04',
      '2026-05',
      '2026-06',
      '2026-07',
      '2026-08',
      '2026-09'
    )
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
), filtered AS (
  SELECT
    Region AS Region,
    "From",
    "To"
  FROM alive
  WHERE
    SpotPrice < 0.05
), events_q4 AS (
  SELECT
    "Region",
    t,
    delta
  FROM filtered
  CROSS JOIN UNNEST(ARRAY["From", "To"], ARRAY[1, -1]) AS event(t, delta)
), summed AS (
  SELECT
    "Region",
    t,
    SUM(delta) AS delta
  FROM events_q4
  GROUP BY
    "Region",
    t
), bucketed AS (
  SELECT
    "Region",
    t,
    delta,
    DATE_TRUNC('month', LEAST(t, CAST('2026-09-30 23:59:59.999' AS TIMESTAMP))) AS bk
  FROM summed
), local_sweep AS (
  SELECT
    "Region",
    bk,
    t,
    SUM(delta) OVER (
      PARTITION BY "Region", bk
      ORDER BY t
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS local_count,
    LEAD(t) OVER (PARTITION BY "Region", bk ORDER BY t) AS local_next
  FROM bucketed
), bucket_summary AS (
  SELECT
    "Region",
    bk,
    MIN(t) AS first_t,
    MAX_BY(local_count, t) AS s,
    ARRAY_AGG(
      CAST(ROW(t, local_next, local_count) AS ROW(t TIMESTAMP, local_next TIMESTAMP, local_count BIGINT))
    ) AS points
  FROM local_sweep
  GROUP BY
    "Region",
    bk
), offsets AS (
  SELECT
    "Region",
    bk,
    points,
    COALESCE(
      SUM(s) OVER (PARTITION BY "Region" ORDER BY bk ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
      0
    ) AS off,
    LEAD(first_t) OVER (PARTITION BY "Region" ORDER BY bk) AS next_first
  FROM bucket_summary
), segments AS (
  SELECT
    "Region",
    point.t AS "From",
    COALESCE(point.local_next, next_first) AS "To",
    point.local_count + off AS cnt
  FROM offsets
  CROSS JOIN UNNEST(points) AS p(point)
), thresholded AS (
  SELECT
    Region,
    "From",
    "To",
    cnt
  FROM segments
  WHERE
    NOT "To" IS NULL AND "From" < "To" AND cnt > 100
), gap_flagged AS (
  SELECT
    Region,
    "From",
    "To",
    cnt,
    CASE
      WHEN LAG("To") OVER (PARTITION BY Region ORDER BY "From", "To") = "From"
      AND LAG(cnt) OVER (PARTITION BY Region ORDER BY "From", "To") = cnt
      THEN 0
      ELSE 1
    END AS is_new_group
  FROM thresholded
), grouped AS (
  SELECT
    Region,
    "From",
    "To",
    cnt,
    SUM(is_new_group) OVER (PARTITION BY Region ORDER BY "From", "To") AS grp
  FROM gap_flagged
)
SELECT
  Region,
  MIN("From") AS "From",
  MAX("To") AS "To",
  cnt AS "count"
FROM grouped
GROUP BY
  Region,
  cnt,
  grp;
