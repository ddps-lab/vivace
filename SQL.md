# Temporal SQL in Vivace

Vivace uses SQLGlot to parse a subset of temporal SQL. The prototype compiles these queries into the interval operators defined in §3.2 of the paper.
Run `./run.sh demo` from the repository root to evaluate the examples on the [four Parquet files](examples/data/).

## Comparing SQL formulations for Query Q

Query Q (R3b) computes the maximum total value of orders open simultaneously during February and March 2001.
On February 1, orders `k1` and `k3` contribute USD 10 and USD 30, respectively. All four formulations return **USD 40**.

| Query | Computation | Athena h8, Fig. 2b |
|---|---|---:|
| Naïve SQL | Join each endpoint to active orders, up to O(N²) matches | — |
| [Baseline SQL](queries/athena/q43-base.sql) | Sort 2N changes and run an O(N log N) sweep | 74.3 s |
| [Time-partitioned SQL](queries/athena/q43-time.sql) | Run monthly sweeps in parallel and write the boundary correction in SQL | 7.6 s |
| [Vivace SQL](queries/vivace/R3b.sql) | Declare the two aggregates in seven lines. Vivace plans the exchange and sizes workers. | — |

These medians come from TPC-BiH at scale h8. Athena Best uses the faster statement for each configuration.
The [DuckDB script](examples/r3b.sql) contains the first three formulations and their shared input view.

### Order history in DuckDB

```sql
SELECT order_id, price, valid_from AT TIME ZONE 'UTC' AS opened_utc
FROM read_parquet('examples/data/orders_file*.parquet') ORDER BY order_id;
```

The following view clips each order to the query window. Both orders opened in January contribute from February 1.

```sql
SET TimeZone = 'UTC';
CREATE OR REPLACE TEMP VIEW intervals AS
SELECT greatest(valid_from, TIMESTAMPTZ '2001-02-01 00:00:00+00') AS lo,
       least(valid_to, TIMESTAMPTZ '2001-04-01 00:00:00+00') AS hi, price
FROM read_parquet('examples/data/orders_file*.parquet')
WHERE status = 'O' AND valid_from < TIMESTAMPTZ '2001-04-01 00:00:00+00'
                   AND valid_to > TIMESTAMPTZ '2001-02-01 00:00:00+00';
```

### 1. Naïve SQL

The total can change only at an endpoint. If orders keep opening and none closes, each successive endpoint joins to one more order.

```sql
WITH times AS (
    SELECT lo AS t FROM intervals UNION SELECT hi FROM intervals
), totals AS (
    SELECT t, SUM(price) AS total
    FROM times JOIN intervals ON lo <= t AND t < hi GROUP BY t
)
SELECT MAX(total) AS peak_amount FROM totals;
```

### 2. Baseline SQL

Emit a positive change at each start and a negative one at each end.
Combining simultaneous changes before the running sum avoids transient peaks.

```sql
WITH events AS (
    SELECT lo AS t, price AS delta FROM intervals
    UNION ALL SELECT hi, -price FROM intervals
), changes AS (
    SELECT t, SUM(delta) AS delta FROM events GROUP BY t
), levels AS (
    SELECT t, SUM(delta) OVER (ORDER BY t) AS total FROM changes
)
SELECT MAX(total) AS peak_amount FROM levels WHERE t < DATE '2001-04-01';
```

The Athena, DuckDB and MobilityDB comparisons all use this sweep-line algorithm.
[Athena](queries/athena/q43-base.sql) emits the pair with `UNNEST`, while [DuckDB](queries/duckdb/R3b.sql) uses `UNION ALL`.
[MobilityDB](queries/mobilitydb/R3b.sql) intersects `tstzspan` periods with the window before sweeping their endpoints.

### 3. Time-partitioned SQL

A single ordered window puts the sweep on one Athena task. Partitioning by month distributes the work.
Each monthly sweep starts at zero. The query adds the cumulative net change from prior months to recover the correct totals.

```sql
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
```

February ends at 20. March's local totals are −10 and 10, so its corrected peak is **20 + 10 = 30**.
`MAX_BY(total, t)` finds the closing total of each local sweep, which can differ from its peak.

### 4. Vivace SQL

`GROUP BY VALID_TIME` produces a history of simultaneous totals. The outer `MAX` needs only one peak from each time range.

```sql
VALID_TIME FROM $window_start TO $window_end
WITH open_orders AS (
    SELECT * FROM orders WHERE status = 'O'
), totals AS (
    SELECT SUM(price) AS total FROM open_orders GROUP BY VALID_TIME
)
SELECT MAX(total) AS peak_amount FROM totals;
```

In the [local DAG](examples/query_dag.py), each leaf reads one file and partitions its partial sums by month.
The monthly reducers send their maxima to the root. The two file maxima occur in different months, so their sum (USD 50) overestimates the peak (USD 40).

## Python API

Start `uv run --project system --frozen python` from the repository root. The `window` dictionary supplies the two parameters in `R3b.sql`.

```python
from pathlib import Path
import polars as pl
from vivace import History, SQLSession

rows = pl.read_parquet("examples/data/orders_file*.parquet")
orders = History(key="order_id", value="price", attributes={"status": "string", "custkey": "string"})
db = SQLSession({"orders": orders}, rows={"orders": rows})
sql = Path("queries/vivace/R3b.sql").read_text()
window = {"window_start": "2001-02-01", "window_end": "2001-04-01"}
print(db.sql(sql, window)[0]["peak_amount"])  # 40
```

Restricting the window to March with `db.sql(sql, {**window, "window_start": "2001-03-01"})` yields a peak of USD 30.

[R6](queries/vivace/R6.sql) joins orders with customer balances over the original two-month window.
An order contributes only while its customer's balance is below USD 100. Register the balance history in the same session.

```python
db.register("cust", pl.read_parquet("examples/data/customers.parquet"), key="customer_id", value="bal")
print(db.sql(Path("queries/vivace/R6.sql").read_text(), window)[0]["peak_amount"])  # 30
```

The [SpotLake examples](queries/README.md#sample-parquet-histories) cover time-weighted means and per-instant price rankings.

## Supported expressions

| Form | Meaning |
|---|---|
| `VALID_TIME FROM start TO end` | Clip all inputs, including those in `WITH`, to one window. |
| `GROUP BY VALID_TIME` or `GROUP BY col, VALID_TIME` | Aggregate active rows at each instant, optionally per group. |
| `DURATION(x)`, `TWAVG(x)`, `INTEGRAL(x)` | Sum observed seconds, compute a time-weighted mean or integrate value × seconds. |
| `MIN(x)`, `MAX(x)` | Take an extremum over a period or among rows active at an instant. |
| `COUNT(DISTINCT key)` | Count each qualifying identity once over the whole window. |
| `INNER JOIN b ON a.ref = b.id` | Match the registered right key and intersect the two validity periods. |
| `CHANGES(h, col)`, `PREVIOUS(col)`, `change_time` | Read a transition, its preceding value and its timestamp. |
| `AT_KEY(col, ref)` | Read the registered value at one reference key at the same instant. |
| `QUALIFY ROW_NUMBER() OVER (PARTITION BY VALID_TIME ORDER BY score, id) <= k` | Keep the first k rows at each instant. |
| `ORDER BY score LIMIT k` | Rank results for the whole period. |
| `WHERE key IN (SELECT key FROM h WHERE ...)` | Keep keys with a qualifying interval in the same history. |

## Current prototype scope

Use half-open UTC intervals `[valid_from, valid_to)` with no overlaps for the same key.
Temporal joins require equality to a registered history key.
The [compiler](system/src/vivace/interval_sql/compiler.py) supports inner joins and the ranking forms above.
Outer joins and general SQL window functions are outside this subset.
