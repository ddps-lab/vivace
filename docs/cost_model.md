# Cost accounting

All costs in the paper are computed from runtime billable units and official
on-demand prices. AWS Cost Explorer / CUR are not used.

## Vivace serverless (async DAG runtime)

Cost per query sums:

- **Lambda compute**: billed GB-seconds per function invocation (coordinator,
  workers, reducers) at the official rate, plus per-request charges.
- **S3 requests**: GET/PUT counts for cold-input reads and exchange objects.
- **DynamoDB**: read/write request units for the barrier/commit registry.
- **SQS**: request count floor estimates for worker dispatch.

The runtime reports these in the matrix output
(`total_execution_service_usd_estimate`; a CloudWatch-derived value
`total_execution_service_usd_cloudwatch` supersedes it when present).
Excluded and reported separately: CloudWatch log storage, intermediate object
storage at rest, and post-run artifact reads (measurement-only downloads).

**Latency** is client-perceived end-to-end time: the submit round trip plus
the blocking long-poll status call (`client_e2e_wall_s`), captured before any
measurement-only artifact reads. This matches the wall measured for the SQL
baselines, which also includes submission.

## Athena

Scanned bytes × 5 USD/TiB with the documented 10 MiB per-query minimum.

## BigQuery

Logical scanned bytes at the official on-demand rate (measured through a GCS
external table; see `results/recorded/bigquery/`). At 12 months this is
91.67 (ICP) / 92.42 (SCD2) mUSD per query — 30–95× the other systems — so the
window-scaling figure excludes BigQuery and the paper reports it in text.

## Always-on baselines (ClickHouse, MobilityDB)

Provisioned-infrastructure cost is a fixed monthly figure
(`results/recorded/always_on/clickhouse_cost_model.json`):

```
monthly_usd = hours_per_month * ec2_hourly_usd + ebs_monthly_usd
            = 730 * 0.2646 + 8.0  ≈ 201.16 USD   (r7i.xlarge, us-west-2, gp3 100 GiB)
cost_per_query = monthly_usd / queries_per_month
```

Cost per query scales as 1/n in the monthly query count, so the paper reports
the break-even query rate against Vivace ICP instead of a single point:
~250 queries/hour at the 12-month window and ~1,700 queries/hour at the
1-month window. Latency for both engines is measured on the same r7i.xlarge
instance. `figures/verify_figures.py` recomputes these numbers.

## Aggregation rule

For each system × query × window: one warm-up repeat is discarded, the
median over 5 measured repeats is taken per query, and reported aggregates
average (or sum, for the 3-dataset bars) the per-query medians across the
ten-query suite.
