VALID_TIME FROM $window_start TO $window_end
SELECT part_supplier, supplycost, original_app_start, original_app_end,
       PREVIOUS(supplycost) AS old_cost,
       PREVIOUS(original_app_start) AS old_start,
       PREVIOUS(original_app_end) AS old_end
FROM CHANGES(supply, supplycost, original_app_start, original_app_end)
WHERE supplycost > PREVIOUS(supplycost) * 1.075
  AND (original_app_start >= 946684800000000 AND original_app_start < 1262304000000000);
