WITH
  alive AS (
    SELECT InstanceTier, InstanceType, Region, AZ,
      GREATEST("From", TIMESTAMP '2025-03-01 00:00:00') AS "From",
      LEAST("To", TIMESTAMP '2026-03-01 00:00:00') AS "To",
      SpotPrice, "IF", Savings
    FROM vivace_d2_expansion_azure_icp_20261024
    WHERE atom_id IN ('2025-03', '2025-04', '2025-05', '2025-06', '2025-07', '2025-08', '2025-09', '2025-10', '2025-11', '2025-12', '2026-01', '2026-02')
      AND "From" < TIMESTAMP '2026-03-01 00:00:00'
      AND "To" > TIMESTAMP '2025-03-01 00:00:00'
      AND "IF" IS NOT NULL AND "IF" <> -1
      AND SpotPrice IS NOT NULL AND SpotPrice <> -1
      AND Savings IS NOT NULL AND Savings <> -1
  ),
weighted AS (
  SELECT Region, SpotPrice, date_diff('second', "From", "To") AS duration_s
  FROM alive
  WHERE SpotPrice IS NOT NULL
    AND date_diff('second', "From", "To") > 0
)
SELECT
  Region,
  SUM(SpotPrice * duration_s) * 1.0 / SUM(duration_s) AS twa_SpotPrice,
  SUM(duration_s) AS total_duration_s,
  MIN(SpotPrice) AS min_SpotPrice,
  MAX(SpotPrice) AS max_SpotPrice,
  COUNT(*) AS interval_count
FROM weighted
GROUP BY Region;
