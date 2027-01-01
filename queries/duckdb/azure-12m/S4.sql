WITH
  alive AS (
    SELECT InstanceTier, InstanceType, Region, AZ,
      GREATEST("From", TIMESTAMP '2025-03-01 00:00:00') AS "From",
      LEAST("To", TIMESTAMP '2026-03-01 00:00:00') AS "To",
      SpotPrice, Savings, "IF"
    FROM source_intervals
    WHERE "From" < TIMESTAMP '2026-03-01 00:00:00'
      AND "To" > TIMESTAMP '2025-03-01 00:00:00'
      AND "IF" IS NOT NULL AND "IF" <> -1
      AND SpotPrice IS NOT NULL AND SpotPrice <> -1
      AND Savings IS NOT NULL AND Savings <> -1
  ),
filtered AS (
  SELECT InstanceTier, InstanceType, Region, AZ, "From", "To"
  FROM alive
  WHERE (SpotPrice < 0.05) AND NOT (Savings >= 50)
),
gap_flagged AS (
  SELECT InstanceTier, InstanceType, Region, AZ, "From", "To",
    CASE
      WHEN LAG("To") OVER (PARTITION BY InstanceTier, InstanceType, Region, AZ ORDER BY "From", "To") = "From"
      THEN 0 ELSE 1
    END AS is_new_group
  FROM filtered
),
grouped AS (
  SELECT InstanceTier, InstanceType, Region, AZ, "From", "To",
    SUM(is_new_group) OVER (PARTITION BY InstanceTier, InstanceType, Region, AZ ORDER BY "From", "To") AS grp
  FROM gap_flagged
)
SELECT
  InstanceTier, InstanceType, Region, AZ,
  MIN("From") AS "From",
  MAX("To") AS "To"
FROM grouped
GROUP BY InstanceTier, InstanceType, Region, AZ, grp