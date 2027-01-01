# Queries and data

Table 4 identifies each configuration by its query, input history and time window.
For example, `h16/R3b` measures the peak value of open orders at the largest TPC-BiH scale.
`Azure/S6` identifies periods when more than 100 keys in a region meet the price threshold.

## Sample Parquet histories

The [sample files](../examples/data/) contain four orders, customer balances and two months of prices for three synthetic instances.
The [Temporal SQL guide](../SQL.md#python-api) shows how to register the orders and balances in Python.
On these histories, R5 counts one qualifying order. The balance filter in R6 reduces the peak from USD 40 to USD 30.

The following example uses the same Python session. With `threshold=1`, S6 returns periods when at least two
instances in a region cost less than USD 0.05 per hour.

```python
from datetime import datetime, timezone

prices = pl.read_parquet("examples/data/spot_prices.parquet")
db.register("spot", prices, key="instance_id", group="Region", value="SpotPrice",
            attributes={"SPS": "number"})

def spot(name, **params):
    return db.sql(Path(f"queries/vivace/{name}.sql").read_text(), {**window, **params})

def day(seconds):
    return datetime.fromtimestamp(int(seconds), timezone.utc).date()

for row in spot("S6", price=0.05, threshold=1):
    print(row["Region"], row["n"], day(row["valid_from"]), day(row["valid_to"]))
```

The east region meets this condition from February 20 until March 10, 2001.
The same history supports `spot("S1", price=0.05)`, `spot("S2", price=0.05, threshold=3)` and `spot("S5")`.
The call `spot("S8", cohort=["i-a", "i-b", "i-c"])` returns the cheapest instance at each instant.

## Planning with the SpotLake catalog

The paper uses `threshold=100` for Azure/S6. These commands use recorded measurements and registered metadata
to reproduce the results and inspect the plan without downloading the full history.

```sh
./run.sh
./run.sh plan Azure/S6
./run.sh engine
```

In `results/paper/figures/fig9.csv`, find the row with `source=Azure` and `query=S6`.
The plan command shows the workers for both Vivace settings. The engine command runs
the price queries on small synthetic histories.

### SpotLake queries

A key consists of instance type, region and availability zone, plus instance tier on Azure. All windows are half-open and use UTC. The AWS history covers January 2024 through September 2026. The Azure history covers March 2025 through February 2026.

| SQL | Result |
|---|---|
| [S1](vivace/S1.sql) | Intervals when a key's hourly spot price is below USD 0.05 |
| [S2](vivace/S2.sql) · [Azure](vivace/S2_azure.sql) | Intersection of S1 with the availability or discount intervals |
| [S3](vivace/S3.sql) · [Azure](vivace/S3_azure.sql) | Union of those two sets of intervals |
| [S4](vivace/S4.sql) · [Azure](vivace/S4_azure.sql) | S1 intervals after subtracting the availability or discount intervals |
| [S5](vivace/S5.sql) | Duration-weighted mean, minimum and maximum prices, and total duration by region |
| [S6](vivace/S6.sql) | Intervals and counts for regions where more than 100 keys satisfy S1 |
| [S7](vivace/S7.sql) | Number of the three candidate keys priced below a reference key at each instant |
| [S8](vivace/S8.sql) | Cheapest of four candidate keys at each instant |
| [S9](vivace/S9.sql) | Three cheapest of four candidate keys at each instant |

S2–S4 use an availability score of at least 3 on AWS and an on-demand discount of at least 50% on Azure. The [query parameters](../records/inputs/bindings.csv) give the selected keys for S7–S9. Use the [configuration index](../records/cases.csv) to match any query and history to its record ID.

## TPC-BiH queries

Run any template on `h1`, `h2`, `h4`, `h8` or `h16`. R2–R6 cover the ten years beginning January 1, 2000. R1 and R7 use the full application history.

| SQL | Result |
|---|---|
| [R1](vivace/R1.sql) | Customers who moved to the US from abroad in 2004–2005 and still reside there |
| [R2](vivace/R2.sql) | Mean open duration of orders fulfilled in the window |
| [R3a](vivace/R3a.sql) | Peak number of orders valid at any instant |
| [R3b](vivace/R3b.sql) | Peak total value of open orders |
| [R4](vivace/R4.sql) | Ten part–supplier pairs with the smallest nonzero range of inventory levels |
| [R5](vivace/R5.sql) | Distinct orders over USD 10 that are open while the customer's balance is below USD 5,000 |
| [R6](vivace/R6.sql) | Peak total value of open orders held by customers with balances below USD 100 |
| [R7](vivace/R7.sql) | Supply cost increases of more than 7.5% over the preceding interval |

R5 counts each order once even when it qualifies in several intervals. R6 counts simultaneous orders separately, including those of equal value. R7 returns both intervals and preserves consecutive versions with equal prices.

### Customizing Query Q

```sh
uv run --project system --frozen python -B system/query_example.py
uv run --project system --frozen python -B system/query_example.py --start 2001-03-01
uv run --project system --frozen python -B system/query_example.py --sql queries/vivace/R3a.sql
```

The four [example orders](../system/orders.csv) have a peak open value of USD 40. Starting in March gives USD 30. The third command counts orders and returns a peak of two. For a different order history, pass `--orders` with the same CSV columns, UTC timestamps and decimal prices.

The [Python example](../README.md#python-api) shows how to declare the history with `History` and run the SQL through `SQLSession`. The [local DAG](../examples/query_dag.py) reads the same orders from the two bundled Parquet files.

## Full-size inputs

### Generate TPC-BiH at h1

Start with a new output directory. The h1 run used about 21 GiB of peak memory and 2 GiB of output space. Allow additional temporary space. The first command installs DuckDB's signed TPC-H extension.

```sh
uv run --project system --frozen python -c 'import duckdb; duckdb.install_extension("tpch")'
uv run --project system --frozen python -B system/tpcbih/demo.py --scale 1 --out ../inputs/h1_m10
./run.sh execute ../inputs h1/R3b
./run.sh data ../inputs --only h1
```

The selected h1/R3b plan returns one row. The DuckDB check covers all five histories and eight queries. For a small generator example, run `system/tpcbih/demo.py` without arguments in the same environment.

| Scale | Update scenarios | Directory under `../inputs` | Interval rows |
|---|---:|---|---:|
| h1 | 10 million | `h1_m10/state/` | 22,607,970 |
| h2 | 20 million | `h2_m20/state/` | 45,223,530 |
| h4 | 40 million | `h4_m40/state/` | 90,437,514 |
| h8 | 80 million | `h8_m80/state/` | 180,879,219 |
| h16 | 160 million | `h16_m160/state/` | 361,742,054 |

The [generator](../system/tpcbih/demo.py) implements the [TPC-BiH workload](https://doi.org/10.1007/978-3-319-04936-6_2) using the initialization and updates in Appendix A of the [technical report](https://doi.org/10.3929/ethz-a-009994978). It uses DuckDB's TPC-H generator and seed 20131010. These are research measurements of Vivace.

### Obtain the SpotLake files

Follow the [SpotLake dataset access instructions](https://github.com/ddps-lab/spotlake#how-to-access-full-dataset) and submit the [request form](https://forms.gle/zUAqmJ4B9fuaUhE89). Include the provider, months and file digests from the [input inventory](../records/inventory.csv).

The inventory's `name` column gives the path relative to your input directory.

| Provider | Months | Relative path | Interval rows |
|---|---:|---|---:|
| AWS | 33 | `aws/YYYY-MM_INTERVAL.parquet` | 283,057,954 |
| Azure | 12 | `azure/YYYY-MM_INTERVAL.parquet` | 865,715,517 |

For the Azure/S6 example, put the twelve monthly files in `../inputs/azure/`. The first command executes the Vivace plan locally. The second checks the reference answers for all nine Azure queries using DuckDB.

```sh
./run.sh execute ../inputs Azure/S6 --goal L
./run.sh data ../inputs --only azure
```

Use `--goal C` for the cost-first plan and `--only aws33` to check the AWS files. Large results need additional memory. For example, Azure/S3 returns over 15 million rows.

### Execution and answer verification

`execute` verifies the file identities and runs the selected plan through the local task queue. It compares the row count and answer digest with the [reference results](../records/answers/answers.csv). Use `--save ../run.json` to keep the plan ID, task count and result digest.

`data` [checks the reference answers using DuckDB](../REPRODUCING.md#checking-query-results). With all 70 input files in place, `./run.sh data ../inputs` covers both workloads. For TPC-BiH, `data` accepts equivalent regenerated histories with a different physical encoding. The selected Vivace plans require the registered row groups.

### Other engines and file layouts

For h16/R3b, compare the [Athena baseline](athena/q36-base.sql) with its [time-partitioned variant](athena/q36-time.sql). Athena uses 58 baseline statements and 23 time-partitioned variants. The [deployment guide](../system/cloud/README.md) explains how to measure Athena, DuckDB and MobilityDB.

Table 6 compares key-range files and yearly copies with the same physical columns. The [R1](vivace/layouts/R1.sql) and [R7](vivace/layouts/R7.sql) templates restrict transitions to 2000–2009. For an order spanning two years, the yearly layout clips its validity to each year. Application-time histories retain the original timestamps for predecessor comparisons. After generating h4, run the following commands.

```sh
uv run --project system --frozen python -B system/tpcbih/yearly.py ../inputs --out ../yearly --scale 4
uv run --project system --frozen python -B system/checks/layout_check.py ../inputs ../yearly --scale 4 --queries R1 R7
```

Omit `--queries R1 R7` to check all 40 layout statements at that scale. Repeat with `--scale 8` for h8.

## Query directories

- [vivace/](vivace/) contains the temporal SQL templates for all 17 queries.
- [athena/](athena/) pairs each baseline with its time-partitioned variant where available.
- [duckdb/](duckdb/) contains the TPC-BiH and SpotLake queries for scanning Parquet directly.
- [mobilitydb/](mobilitydb/) contains the eight TPC-BiH queries over PostgreSQL tables with temporal spans.
- [layouts/](layouts/) contains the Athena queries comparing key-range files with yearly copies at h4 and h8.
