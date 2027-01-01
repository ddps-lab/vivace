-- Run in DuckDB from the repository root. All three queries use the same view.
SET TimeZone = 'UTC';
CREATE OR REPLACE TEMP VIEW intervals AS
SELECT greatest(valid_from, TIMESTAMPTZ '2001-02-01 00:00:00+00') AS lo,
       least(valid_to, TIMESTAMPTZ '2001-04-01 00:00:00+00') AS hi, price
FROM read_parquet('examples/data/orders_file*.parquet')
WHERE status = 'O' AND valid_from < TIMESTAMPTZ '2001-04-01 00:00:00+00'
                   AND valid_to > TIMESTAMPTZ '2001-02-01 00:00:00+00';

-- Naïve SQL
WITH times AS (
    SELECT lo AS t FROM intervals UNION SELECT hi FROM intervals
), totals AS (
    SELECT t, SUM(price) AS total
    FROM times JOIN intervals ON lo <= t AND t < hi GROUP BY t
)
SELECT MAX(total) AS peak_amount FROM totals;

-- Baseline SQL
WITH events AS (
    SELECT lo AS t, price AS delta FROM intervals
    UNION ALL SELECT hi, -price FROM intervals
), changes AS (
    SELECT t, SUM(delta) AS delta FROM events GROUP BY t
), levels AS (
    SELECT t, SUM(delta) OVER (ORDER BY t) AS total FROM changes
)
SELECT MAX(total) AS peak_amount FROM levels WHERE t < DATE '2001-04-01';

-- Time-partitioned SQL
WITH events AS (
    SELECT lo AS t, price AS delta FROM intervals
    UNION ALL SELECT hi, -price FROM intervals
), changes AS (
    SELECT DATE_TRUNC('month', t) AS m, t, SUM(delta) AS delta
    FROM events WHERE t < DATE '2001-04-01' GROUP BY t
), levels AS (
    SELECT m, t, SUM(delta) OVER (PARTITION BY m ORDER BY t) AS total FROM changes
), monthly AS (
    SELECT m, MAX(total) AS peak, MAX_BY(total, t) AS net FROM levels GROUP BY m
), corrected AS (
    SELECT peak + COALESCE(SUM(net) OVER (
        ORDER BY m ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ), 0) AS peak FROM monthly
)
SELECT MAX(peak) AS peak_amount FROM corrected;
