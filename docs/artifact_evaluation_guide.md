# Artifact evaluation guide

This artifact reproduces the results of *Vivace: Exact Temporal OLAP over
Interval Histories via Independent Serverless Execution* (ICDE submission).
Three modes are provided, in increasing order of effort. Modes 1 and 2 need
no cloud credentials.

Requirements: Linux/macOS, [uv](https://docs.astral.sh/uv/) (Python 3.12+ is
resolved automatically), ~6 GB disk for mode 2 (the optional CAISO and
MobilityDB rebuilds need roughly 11 GB and 14 GB more), Terraform ≥ 1.0 and
an AWS account for mode 3.

```bash
uv sync --extra test
```

## Mode 1 — figure and table regeneration (minutes, no data download)

Rebuilds every paper figure from the recorded measurements shipped under
`results/recorded/` and verifies 55 inline evaluation numbers.

```bash
scripts/reproduce_figures.sh
```

Outputs land in `results/figures/`. `figures/VERIFICATION.md` records the
verification status against the manuscript figures. The figure-to-script
mapping:

| Paper figure | Script | Recorded input |
| --- | --- | --- |
| Motivation: break-even | `figures/render_break_even.py` | `results/recorded/motivation_break_even/` |
| Motivation: aq_winner exchange | `figures/render_aq_winner.py` | `results/recorded/aq_winner/` |
| RQ2 input preparation | `figures/render_input_form_q1.py` | `results/recorded/input_form_q1/` |
| RQ4 3-dataset bars + legend | `figures/render_final_3dataset_groups.py`, `figures/render_final_3dataset_panels.py` | `results/recorded/final_3dataset/` |
| RQ4 window scaling | `figures/render_window_average.py` | `results/recorded/window_average/` |

## Mode 2 — local correctness (tens of minutes + data download)

1. Download the data package archives from the Zenodo record
   (https://doi.org/10.5281/zenodo.20639800; SpotLake and Wikipedia, ~5 GB) and
   extract them into `data/local/`, then verify:

   ```bash
   (cd data/local && sha256sum -c ../manifests/checksums.sha256)
   ```

   CAISO and MobilityDB-TPCDS inputs are staged from their public sources
   instead of being redistributed (see `docs/dataset_sources.md`):

   ```bash
   scripts/rebuild_caiso_inputs.sh       # OASIS download + materialize (hours)
   scripts/fetch_mobilitydb_tpcds.sh     # 13.5 GB download, extracts scd_item.csv
   ```

2. Run:

   ```bash
   scripts/run_local_correctness.sh          # unit tests + SpotLake 1-month (+ CAISO when staged)
   scripts/run_local_correctness.sh --full   # adds SpotLake 12-month and Wikipedia (slow)
   scripts/run_mobilitydb_generality.sh      # RQ5: MQ1-MQ6 vs independent oracle (SF100)
   ```

   The SCD2-vs-ICP oracle (`vivace_olap.campaign.local_exactness`) applies the
   same canonical-equality criterion as the paper's RQ1 exactness validation.
   `tools/verify_icp_equivalence.py` additionally re-derives the ICP layout
   from the SCD2 source and checks it against the packaged layout.

## Mode 3 — cloud performance rerun (hours; AWS account required)

Reproduces the serverless measurements on the reproducer's AWS account.
Approximate costs: the Lambda/SQS/DynamoDB stack is free at rest; staged data
(the data package plus the rebuilt CAISO inputs) is ~6.4 GB of S3,
≈ $0.15/month; a full window-scaling sweep costs on the order of a few USD in
Lambda/S3 charges; the 3-dataset campaign adds Athena scan charges
(5 USD/TiB scanned, see `docs/cost_model.md`).

```bash
# 1. deploy the runtime (own Terraform state, all resources vivace-prefixed)
cd iac
cp terraform.tfvars.example terraform.tfvars   # set s3_bucket_name (+ profile)
terraform init && terraform apply

# 2. stage the cold datasets and point the configs at your bucket
cd ..
scripts/stage_s3_inputs.sh <bucket> [profile]
scripts/configure_bucket.sh <bucket>   # rewrites the listed configs in place;
                                       # git checkout -- <files> restores them

# 3. smoke test, then measure
scripts/run_cloud_matrix.sh smoke     # 1-month, q1, ~seconds
scripts/run_cloud_matrix.sh windows   # Vivace ICP window scaling (Fig. window-average)
scripts/run_cloud_matrix.sh campaign  # 3-dataset campaign: writes plan + runnable scripts
```

`campaign` mode is offline: it writes the command plan, the Athena DDL, and
two runnable shell scripts (`run_vivace_async_dag.sh`, `run_athena.sh`) under
`results/runs/campaign/` and prints their paths. The campaign reads all three
corpora, so rebuild the CAISO inputs (Mode 2, step 1) before staging. To
execute the campaign:

```bash
# one-time Athena setup, then apply the emitted DDL (creates the
# vivace_baseline database and the external tables over the staged prefixes)
aws athena create-work-group --name vivace_baseline
uv run python -m vivace_olap.campaign.apply_athena_ddl \
  --ddl-path <emitted athena_ddl.sql> --output results/runs/campaign/ddl_result.json \
  --output-location s3://<bucket>/athena-results/

# the emitted commands read the stack names from the environment
export VIVACE_FN=$(terraform -chdir=iac output -raw coordinator_function_name)
export VIVACE_BUCKET=$(terraform -chdir=iac output -raw data_bucket)
export VIVACE_TABLE=<dynamodb_table from terraform output -json async_dag_resources>
export ATHENA_OUTPUT_LOCATION=s3://<bucket>/athena-results/
bash <emitted run_vivace_async_dag.sh>
bash <emitted run_athena.sh>

# aggregate the run directory into the paper-facing tables
uv run python -m vivace_olap.campaign.aggregate_results --run-dir <run dir>
```

BigQuery measurements use
`src/serverless_sql_baselines/bigquery/runner.py` and need a GCP project.

Always-on baselines (ClickHouse / MobilityDB on EC2) have isolated Terraform
modules under `iac/ec2_clickhouse/` and `iac/ec2_mobilitydb/`, each with its
own README, state, and tfvars example.

### Measurement conventions

- Runtime label: every Vivace measurement in this artifact is the
  **async DAG runtime** (`dag_action=submit/status` through the coordinator
  Lambda, SQS/DynamoDB/S3 stage barriers).
- Repeats: 1 warm-up (discarded) + 5 measured repeats; per-query medians;
  ten-query averages (see `docs/cost_model.md`).
- Mapper memory: 5120 MB for the final campaign; the aq_winner motivation
  experiment uses 3072 MB. Coordinator: 3072 MB. The bundled Lambda layers
  are prebuilt for arm64 / python3.13.
- The RQ1 granularity sweep (chunk factors ×1/4 .. ×4) clipped layouts from
  the same SCD2 sources at scaled boundaries. The recorded equivalence table
  (`results/recorded/rq1_granularity/`) carries the per-factor raw and
  canonical counts; `tools/verify_icp_equivalence.py` implements the
  canonical-equality criterion.
- Mapper piece ceiling: `B_fit` = 64 MiB, calibrated once on SpotLake AWS at
  the 5 GB tier; the recorded byte-target sweep is
  `results/recorded/rq3_bfit_calibration/`.

## Out of scope

- The SpotLake collection service (the operational pipeline the dataset
  originates from).
- Research exploration tooling outside the paper's claims.
