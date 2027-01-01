VALID_TIME FROM $window_start TO $window_end
SELECT Region, COUNT(*) AS n
FROM spot WHERE SpotPrice < $price
GROUP BY Region, VALID_TIME
HAVING n > $threshold;
