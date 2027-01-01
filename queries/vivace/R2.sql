VALID_TIME FROM $window_start TO $window_end
WITH open_times AS (
    SELECT order_id, DURATION(price) AS open_seconds
    FROM orders
    WHERE order_id IN (SELECT order_id FROM orders WHERE status = 'F')
      AND status = 'O'
    GROUP BY order_id
)
SELECT AVG(open_seconds) AS mean_open_seconds FROM open_times;
