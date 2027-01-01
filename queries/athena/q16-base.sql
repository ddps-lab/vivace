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
), swept AS (
  SELECT
    Region,
    t,
    SUM(delta) OVER (PARTITION BY Region ORDER BY t) AS cnt
  FROM summed
), segments AS (
  SELECT
    Region,
    t AS "From",
    LEAD(t) OVER (PARTITION BY Region ORDER BY t) AS "To",
    cnt
  FROM swept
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
