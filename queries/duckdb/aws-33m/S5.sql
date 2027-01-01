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
GROUP BY Region