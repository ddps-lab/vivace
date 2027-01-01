VALID_TIME FROM $window_start TO $window_end
SELECT SUM(instance_id IN ($candidates) AND SpotPrice < AT_KEY(SpotPrice, $reference)) AS cheaper
FROM spot WHERE instance_id IN ($cohort)
GROUP BY VALID_TIME
HAVING cheaper IS NOT NULL;
