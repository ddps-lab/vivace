VALID_TIME FROM $window_start TO $window_end
WITH totals AS (
    SELECT SUM(o.price) AS total
    FROM orders o JOIN cust c ON o.custkey = c.customer_id
    WHERE o.status = 'O' AND c.bal < 100
    GROUP BY VALID_TIME
)
SELECT MAX(total) AS peak_amount FROM totals;
