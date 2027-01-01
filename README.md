# Vivace: Query Planning for Serverless Interval Analytics

Woohyeok Park, Taeyoon Kim, Hyunjoon Kim, and Kyungyong Lee

Vivace is a serverless query engine for interval analytics over raw Parquet files in object storage.
It compiles temporal SQL into alternative plans that differ in operator placement and the partial states exchanged between workers.
Using file metadata and interval endpoint histograms, Vivace selects a plan and per-worker memory allocations that minimize estimated cost within a specified latency tolerance.

## Quick start

| Task | Command | Approximate time after installation |
|---|---|---|
| Compare SQL formulations and inspect the plan | `./run.sh demo` | About 5 seconds |
| Reproduce the paper tables | `./run.sh` | A few seconds |
| Run the engine and SQL examples | `./run.sh engine` | Tens of seconds |
| Inspect both plans for one query | `./run.sh plan h16/R3b` | A few seconds |
| Render the figure panels | `./run.sh figures` | Tens of seconds |
| Check the engine and all 58 configurations | `./run.sh all` | 1–2 minutes |

Run these commands locally from the repository root. Reproducing the tables requires only Python 3.10 or later.
The demo uses Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/), which installs the dependencies on first use.

## Query Q in temporal SQL

Query Q ([R3b.sql](queries/vivace/R3b.sql)) computes the maximum total value of orders open simultaneously.
The example covers February and March 2001.

```sql
VALID_TIME FROM $window_start TO $window_end
WITH open_orders AS (
    SELECT * FROM orders WHERE status = 'O'
), totals AS (
    SELECT SUM(price) AS total FROM open_orders GROUP BY VALID_TIME
)
SELECT MAX(total) AS peak_amount FROM totals;
```

| Formulation | Computation | Athena h8, Fig. 2b |
|---|---|---:|
| Naïve SQL | Join each change time to all active orders, up to O(N²) matches | — |
| Baseline SQL | Sort signed price changes and sweep once, O(N log N) | 74.3 s |
| Time-partitioned SQL | Split the sweep by month and correct each month's starting balance | 7.6 s |
| Vivace SQL | Sum by `VALID_TIME`, then take the maximum. Vivace chooses partitions, exchanges and worker memory. | — |

The [Temporal SQL guide](SQL.md) gives all four formulations for the same Parquet files.
The local demo runs the first three in DuckDB. The table reports median Athena times on TPC-BiH at scale h8.

## Python API

From the repository root, start a Python session with `uv run --project system --frozen python`.
`History` defines the order schema. `SQLSession` binds the Parquet rows to the table name `orders`.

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

The peak is USD 40 over the full window. Setting `window["window_start"] = "2001-03-01"` restricts the query to March and yields USD 30.
The [CSV example](system/query_example.py) accepts the same six columns.

## Execution planning

The [local demo](examples/walkthrough.py) runs Query Q, a temporal join, a time-weighted average
and a price ranking on the [sample histories](examples/data/).

**Compact state exchange (§2.2.1).** In the [two-file example](examples/query_dag.py), each leaf reads one file
and partitions its partial sums by month. The reducers send only the February and March maxima to the root.
At scale h16, both plans use 32 leaves. Vivace L uses 16 reducers and Vivace C uses 8.

**Plan-aware memory estimation (§2.2.2).** For Azure/S6, the demo estimates peak worker memory for the same
plan and memory allocation, first with Parquet footers alone and then with endpoint histograms.
The histograms bound the number of changes in each time range without scanning the data or running trial queries.

The [Terraform guide](system/cloud/README.md) covers AWS deployment, execution and cleanup.

## From the paper to the implementation

| Paper | Component | Source |
|---|---|---|
| §3.2 | Query Model | [Temporal SQL compiler](system/src/vivace/interval_sql/compiler.py) and [interval algebra](system/src/vivace/observation_exec/algebra.py) |
| §4 | Plan Generator | [Merge tree search](system/src/vivace/observation_exec/planner.py) and [time exchange](system/src/vivace/observation_exec/time_exchange.py) |
| §§5.1–5.2 | Metadata-Based Selector | [Planning entry point](system/src/vivace/planner_fast/entry.py) and [memory admission and pricing](system/src/vivace/planner_fast/candidates.py) |
| §5.3 | Executor | [Client submission](system/cloud/session.py) and [worker execution](system/src/vivace/observation_exec/async_backend.py) |

The [technical supplement](supplement/vivace.pdf) gives the operator definitions and proof of Theorem 4.1. The [implementation guide](supplement/README.md) connects the proof to the code.

## Reproduce the results

Run `./run.sh` and open `results/paper/headlines.csv`. For Vivace L, the median speedup over Athena Best is **5.89× on TPC-BiH** and **6.62× on SpotLake**. Total cost falls by 24% and 54%, respectively. L and C minimize cost within latency tolerances of 15% and 100%.

The [reproduction guide](REPRODUCING.md) maps the figures and tables to their CSV files. The [query guide](queries/README.md) explains how to run all 17 queries, generate TPC-BiH histories and request SpotLake data.

## Citation and license

Please cite the paper by the authors and title above. For the proofs, cite *Vivace: Operator Semantics, State Laws, and Plan Selection* (2026), by the same authors.

Vivace is available under the [MIT license](LICENSE). The modified boto3 adapter includes its [notice](system/cloud/aws/boto3/NOTICE.md) and [license](system/cloud/aws/boto3/LICENSE.md). Dependencies and datasets retain their own terms.
