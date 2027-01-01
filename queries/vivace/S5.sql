VALID_TIME FROM $window_start TO $window_end
SELECT Region, TWAVG(SpotPrice) AS average_price, MIN(SpotPrice) AS minimum_price,
       MAX(SpotPrice) AS maximum_price, DURATION(SpotPrice) AS seconds
FROM spot GROUP BY Region
HAVING DURATION(SpotPrice) > 0;
