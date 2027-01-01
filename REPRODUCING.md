# Reproducing the Vivace experiments

Run all commands from the repository root. The recorded measurements support local reproduction of the tables and figures. New AWS measurements require a cloud account.

## Reproducing tables and figures

```sh
./run.sh
```

Python 3.10 or later is sufficient. The command writes `headlines.csv` and two directories under `results/paper/`. Each row in the overview summarizes one workload and one Vivace setting.

| Paper | Result | CSV under `tables/` |
|---|---|---|
| Table 3 | Input sizes and interval lengths | `table3.csv` |
| Table 4 | Queries, histories and windows | `table4.csv` |
| Table 5 | Vivace and oracle latency and cost | `table5.csv` |
| Table 6 | Key-range and yearly file layouts | `table6.csv` |

| Paper | Result | CSV under `figures/` |
|---|---|---|
| Figure 2 | Monthly cost and Athena latency | `fig2-cost.csv`, `fig2-latency.csv` |
| Figure 6 | Distributions across 40 TPC-BiH configurations | `fig6.csv` |
| Figure 7 | Eight queries at h16 | `fig7.csv` |
| Figure 8 | Total latency at each scale | `fig8.csv` |
| Figure 9 | SpotLake queries on AWS and Azure histories | `fig9.csv` |
| Figure 10 | Removing one technique and fixing worker memory | `fig10a.csv`, `fig10b.csv` |
| Figure 11 | Memory estimates and latency tolerances | `fig11a.csv`, `fig11b.csv` |
| Figure 12 | First requests, break-even rates and concurrent queries for Vivace L and C | `fig12ab.csv`, `fig12c.csv`, `fig12d.csv` |

Tables 1–2 and Figures 1, 3–5 describe the system, operators and running example. The [technical supplement](supplement/README.md) connects the definitions to the implementation.

### Render the figures

```sh
./run.sh figures
```

This command adds the 21 panels and legends as PDFs in `figures/`. It uses Python 3.12 and uv to install the [plotting packages](evaluation/plots/requirements.txt). Figures 2 and 12 require Linux Libertine O (`fonts-linuxlibertine` on Ubuntu). The other figures use the STIX fonts supplied with Matplotlib.

## Tracing a single configuration

```sh
./run.sh --details
```

This adds a `details/` directory with the individual decisions and intermediate results. For **h16/R3b**, Figure 7 gives **2.207 s** for Vivace L. The same runs contribute **1.796 s** to the total in Table 5. The difference is when timing starts.

1. Find `source=h16`, `query=R3b` and `goal=L` in `details/selection.csv`. The row gives `case=q36` and `selected=edc10e222e47a5`.
2. Filter the [execution records](records/measurements/selection-trials.csv) by `case=q36` and `config=edc10e222e47a5`. The three warm runs have a median execution time of 1.758 s.
3. Find `choice=q36L` in the [preparation records](records/measurements/preparation.csv). The median of five runs is 0.449 s. Adding the two medians gives the `L_total_s` value in `figures/fig7.csv`.
4. For Table 5, add `graph_s` and `execution_s` within each warm run and take the median. This gives `selected_s` in `details/selection.csv`.

The [selection rule](evaluation/selection.py) minimizes cost within a latency tolerance of the fastest candidate. Vivace uses estimates. The oracle uses measurements from the same pool of 596 candidates. Both apply 15% for L and 100% for C.

- §6.1 — The 3.14¢ catalog registration cost is the median of `cents` in `details/registration.csv`.
- §6.3.2 — `details/pruning.csv` shows how keeping the earliest operator placement reduced the plan count by 80.3% and median preparation time by 35.2%.
- §6.4.2 — `details/q-error.csv` compares predicted and measured latencies for all 596 candidates. Within each configuration, divide each prediction by the fastest prediction and each measurement by the fastest measurement. The median q-error is **1.12×** for these ratios and **1.42×** for the latencies themselves.
- §6.4.2 — `details/sensitivity.csv` compares candidate pools at h16. `details/transfer.csv` gives the gaps to Oracle L in latency (8.1%) and Oracle C in cost (2.8%).
- §6.4.3 — In `details/windows.csv`, the median `yearly_saving_pct` for `window=year` is 27.6%. `details/axis.csv` gives the speedups over single-axis plans for h4/R3a (2.05×) and Azure/S6 (3.24×).
- `details/checks.csv` lists each numerical check by paper location, with the computed value, expected value and rounding precision.

## Original experiment setup

We ran the experiments in AWS `us-west-2`. The Vivace client ran on an EC2 `m7i.xlarge` instance. Six arm64 Lambda functions provided memory sizes from 512 to 10,240 MiB. Workers read inputs from S3 Standard, exchanged intermediate results through S3 Express One Zone and coordinated stages with DynamoDB.

The always-on baselines ran on an EC2 `m6i.2xlarge` with 8 vCPUs, 32 GiB of memory and preloaded EBS storage. We used DuckDB 1.4.1 and MobilityDB 1.3.0 on PostgreSQL 16.14.

## Measurement conventions

A configuration fixes the query, input history and time window. An execution candidate pairs a plan with a memory allocation for each worker. A single plan can have several allocations.

For Figures 6–9 and Table 6, round the preparation and execution medians to milliseconds before adding them. Figure 11b uses the Table 5 clock. Figure 10 measures execution after graph construction. A warm run requires a prior invocation in every worker process. For Figure 10b, `trial` numbers the first three correct warm runs for each plan in the order they ran.

Figure 12(a–b) uses the first run of each configuration and setting after at least 11 hours of inactivity. For Figure 12(c), divide the server's hourly rate (USD 0.384) by the mean cost per query for Athena Best, warm Vivace L or warm Vivace C.

Figure 12(d) plots per-query execution time for 1, 2, 4 and 8 concurrent h4/R3b queries on a log scale. Take the median within each of three batches, then the median of those three values. In `figures/fig12d.csv`, `Vivace_L_s` and `Vivace_C_s` exclude planning. The corresponding `_total_s` columns include it. At eight queries, these totals are 2.02 s and 2.64 s.

**Speedup** is the median of the per-configuration ratios of baseline latency to Vivace latency. Athena Best uses the latency and charge of the SQL variant with the lower median latency. **Cost savings** equal one minus total Vivace charges divided by total baseline charges.

The [Vivace cost calculation](evaluation/billing.py) multiplies each metered quantity by the study rate below and sums the charges per query. Lambda time includes prewarming. S3 data volumes use decimal GB.

| Service | Billable quantities | Study rates (USD) |
|---|---|---:|
| Lambda (arm64) | GiB-second / million invocations | 0.0000133334 / 0.20 |
| S3 Standard | Million input GETs | 0.40 |
| S3 Express One Zone | Million PUTs / million GETs or HeadBucket requests | 1.13 / 0.03 |
| S3 Express One Zone | GB written / GB read | 0.0032 / 0.0006 |
| DynamoDB | Million read units / million write units | 0.125 / 0.625 |

For Athena, round the scan volume up to whole MiB, apply a 10 MiB minimum and charge USD 5 per TiB.

## Checking query results

Vivace L and C matched the [reference answers](records/answers/answers.csv) in all 58 configurations. For each of the [116 recorded local executions](records/answers/local-dag.csv), `./run.sh` compares the row count and digest of the normalized result with the reference.

With the [full inputs](queries/README.md#full-size-inputs), `./run.sh data ../inputs` checks the same answers using DuckDB. For SpotLake S1–S4, DuckDB filters the rows and Polars merges adjacent intervals for each key. For S5, DuckDB sums the seconds at each price by region. The [SpotLake checker](system/checks/spot_check.py) uses those integer durations to compute the weighted mean as an exact fraction.

## Run the engine and planner

Use Linux, Python 3.12, uv, a filesystem that supports sparse files and about 4 GiB of available memory. The first command installs the local package. Once installed, the engine commands work with `UV_OFFLINE=1`.

```sh
uv sync --project system --frozen
./run.sh engine
./run.sh plan h16/R3b
./run.sh all
```

`./run.sh engine` runs Query Q on four orders and checks 579 small plans. On small histories, it compares Vivace and DuckDB results for all 58 configurations and checks 81 Athena statements translated to DuckDB SQL.

The plan command prints the candidates for both goals. For h16/R3b, both use 32 leaves and one root. Vivace L uses 16 reducers and Vivace C uses eight.

The `all` command checks the engine and SQL examples, rebuilds the 116 selected graphs across 58 configurations and compares 4,059 worker memory assignments with the records. It checks prices for all 596 measured candidates and 580 decisions across the latency tolerances. The offline submission preview covers h16/R3b, h16/R6 and Azure/S6 under both settings.

### Reproduce an individual experiment

| Experiment | Command | What to look for |
|---|---|---|
| Figure 10 | `./run.sh removals` | Replanning changes worker counts. The fixed-memory experiment isolates the cost of each stage. |
| Operator placement | `./run.sh placements h16/R6` | Compare the number of plans generated by the two searches. |
| Figure 11a | `./run.sh memory Azure/S6` | Hold the plan and memory allocation fixed and compare estimates with and without interval distribution histograms. |
| Workload transfer | `./run.sh calibration` | Fit on 24 TPC-BiH or nine Azure configurations, then rank measured candidates from the other workload. |

Omit the query after `placements` or `memory` to check the entire workload. To save fitted coefficients and candidate rankings, run `./run.sh calibration ../local-fit` with a new directory.

For a detailed check of one query, run `./run.sh plan h16/R3b --deep`. To run the regression tests, construct the full set of measured candidate graphs and repeat the additional experiments, use `./run.sh all --deep`. Allow tens of minutes and a C++17 compiler for the streaming test.

## Run on full histories

The [queries and data guide](queries/README.md) explains how to generate TPC-BiH input, request SpotLake data and check answers locally. For a new latency or cost measurement, follow the [AWS guide](system/cloud/README.md).
