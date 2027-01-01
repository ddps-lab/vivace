WITH
  alive AS (
    SELECT InstanceType, Region, AZ,
      GREATEST("From", TIMESTAMP '2024-01-01 00:00:00') AS "From",
      LEAST("To", TIMESTAMP '2026-10-01 00:00:00') AS "To",
      SpotPrice, SPS, "IF", Savings
    FROM vivace_d2_expansion_aws_icp_20261024
    WHERE atom_id IN ('2024-01', '2024-02', '2024-03', '2024-04', '2024-05', '2024-06', '2024-07', '2024-08', '2024-09', '2024-10', '2024-11', '2024-12', '2025-01', '2025-02', '2025-03', '2025-04', '2025-05', '2025-06', '2025-07', '2025-08', '2025-09', '2025-10', '2025-11', '2025-12', '2026-01', '2026-02', '2026-03', '2026-04', '2026-05', '2026-06', '2026-07', '2026-08', '2026-09')
      AND "From" < TIMESTAMP '2026-10-01 00:00:00'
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
GROUP BY InstanceType, Region, AZ, grp;
