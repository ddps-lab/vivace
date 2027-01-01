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
    "From" < CAST('2026-10-01 00:00:00' AS TIMESTAMP)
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
 SELECT Region, "From" AS t, 1 AS delta FROM filtered
 UNION ALL SELECT Region, "To", -1 FROM filtered
), summed AS (
  SELECT
    Region,
    t,
    SUM(delta) AS delta
  FROM events_q4
  GROUP BY
    Region,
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
  grp