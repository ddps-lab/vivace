VALID_TIME FROM $window_start TO $window_end
SELECT instance_id FROM spot
WHERE SpotPrice < $price AND NOT Savings >= $threshold;
