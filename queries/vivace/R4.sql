VALID_TIME FROM $window_start TO $window_end
WITH variation AS (
    SELECT part_supplier, MAX(stock) - MIN(stock) AS spread
    FROM inventory GROUP BY part_supplier
)
SELECT part_supplier, spread
FROM variation WHERE spread > 0
ORDER BY spread, part_supplier LIMIT 10;
