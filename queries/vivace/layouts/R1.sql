VALID_TIME FROM $window_start TO $window_end
WITH eligible AS (
    SELECT * FROM residence
    WHERE customer_id IN (
        SELECT customer_id FROM residence
        WHERE nationkey = $country AND original_app_end = $current_end
    )
)
SELECT DISTINCT customer_id
FROM CHANGES(eligible, nationkey)
WHERE (PREVIOUS(nationkey) <> $country AND nationkey = $country)
  AND (change_time >= DATE '2000-01-01' AND change_time < DATE '2010-01-01');
