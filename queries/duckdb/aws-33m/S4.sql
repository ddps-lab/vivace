WITH
  alive AS (
    SELECT InstanceType, Region, AZ,
      GREATEST("From", TIMESTAMP '2024-01-01 00:00:00') AS "From",
      LEAST("To", TIMESTAMP '2026-10-01 00:00:00') AS "To",
      SpotPrice, SPS, "IF", Savings
    FROM source_intervals
    WHERE "From" < TIMESTAMP '2026-10-01 00:00:00'
      AND "To" > TIMESTAMP '2024-01-01 00:00:00'
      AND COALESCE(Ceased, FALSE) = FALSE
      AND SPS IS NOT NULL AND SPS <> -1
      AND "IF" IS NOT NULL AND "IF" <> -1
      AND SpotPrice IS NOT NULL AND SpotPrice <> -1
      AND Savings IS NOT NULL AND Savings <> -1
  ),
filtered AS (
  SELECT InstanceType, Region, AZ, "From", "To"
  FROM alive
  WHERE (SpotPrice < 0.05) AND NOT (SPS >= 3)
),
gap_flagged AS (
  SELECT InstanceType, Region, AZ, "From", "To",
    CASE
      WHEN LAG("To") OVER (PARTITION BY InstanceType, Region, AZ ORDER BY "From", "To") = "From"
      THEN 0 ELSE 1
    END AS is_new_group
  FROM filtered
),
grouped AS (
  SELECT InstanceType, Region, AZ, "From", "To",
    SUM(is_new_group) OVER (PARTITION BY InstanceType, Region, AZ ORDER BY "From", "To") AS grp
  FROM gap_flagged
)
SELECT
  InstanceType, Region, AZ,
  MIN("From") AS "From",
  MAX("To") AS "To"
FROM grouped
GROUP BY InstanceType, Region, AZ, grp