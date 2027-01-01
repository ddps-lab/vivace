VALID_TIME FROM $window_start TO $window_end
SELECT COUNT(DISTINCT o.order_id) AS n
FROM orders o JOIN cust c ON o.custkey = c.customer_id
WHERE o.status = 'O' AND (o.price > 10 AND c.bal < 5000);
