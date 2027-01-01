VALID_TIME FROM $window_start TO $window_end
WITH open_orders AS (
    SELECT * FROM orders WHERE status = 'O'
), totals AS (
    SELECT SUM(price) AS total FROM open_orders GROUP BY VALID_TIME
)
SELECT MAX(total) AS peak_amount FROM totals;
