VALID_TIME FROM $window_start TO $window_end
SELECT instance_id, SpotPrice FROM spot WHERE instance_id IN ($cohort)
QUALIFY ROW_NUMBER() OVER (PARTITION BY VALID_TIME ORDER BY SpotPrice, instance_id) <= 1;
