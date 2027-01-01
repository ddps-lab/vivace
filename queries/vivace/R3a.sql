VALID_TIME FROM $window_start TO $window_end
WITH counts AS (
    SELECT COUNT(*) AS n FROM orders GROUP BY VALID_TIME
)
SELECT MAX(n) AS peak_orders FROM counts;
