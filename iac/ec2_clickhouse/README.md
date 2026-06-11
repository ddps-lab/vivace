# ClickHouse always-on OLAP baseline — EC2 module

Isolated Terraform root module that provisions a single **r7i.xlarge** (4 vCPU /
32 GiB) running ClickHouse, as the always-on OLAP baseline for the paper's
cost-latency comparison (Athena / BigQuery = per-query object-store SQL; VIVACE =
serverless fan-out; **ClickHouse = always-on provisioned cluster**).

This module has its **own state file** and is completely separate from `../`
(the serverless runtime). `terraform apply` /
`destroy` here never touch the serverless-runtime resources.

## What it creates

- `aws_instance` r7i.xlarge, Ubuntu 24.04 LTS x86_64, gp3 root (100 GiB).
- `aws_security_group` allowing SSH (22) + ClickHouse (8123/9000) from `operator_cidr` only; full egress.
- `aws_iam_role` + instance profile with read-only S3 access to the data bucket (for `stage_data.sh --mode s3`).
- Requires an existing EC2 key pair (`key_name` variable).

## Apply

```bash
cd iac/ec2_clickhouse
cp terraform.tfvars.example terraform.tfvars
# set operator_cidr to your IP:
echo "operator_cidr = \"$(curl -s https://checkip.amazonaws.com)/32\"" >> terraform.tfvars

terraform init
terraform plan      # review
terraform apply
terraform output -raw public_ip
```

## Drive the experiment over SSH

The install / stage / load / measure scripts live in
`experiments/eval_figures/02_athena_vivace_async_window_average/clickhouse_always_on/`.
After apply:

```bash
IP=$(terraform output -raw public_ip)
EXP=experiments/eval_figures/02_athena_vivace_async_window_average/clickhouse_always_on

# 1. install ClickHouse 24.8 (same version as the local validation)
ssh ubuntu@$IP 'bash -s' < $EXP/remote/install_clickhouse.sh

# 2. stage ICP from S3 with the instance profile, then the provenance-locked
#    natural SCD2 (built once locally from the same ICP and uploaded —
#    see prerequisite below)
ssh ubuntu@$IP 'bash -s' < $EXP/remote/stage_data.sh -- --mode s3 --out /staging
ssh ubuntu@$IP 'aws s3 cp --recursive \
  s3://your-data-bucket/experiments/eval_figures/02_athena_vivace_async_window_average/clickhouse_natural_scd2_source_202503_202603/ \
  /staging/scd2/'

# 3. create tables + load (per-month source_month partitions)
ssh ubuntu@$IP 'bash -s' < $EXP/remote/load_clickhouse.sh

# 4. ship the pre-rendered SQL + the stdlib matrix harness, then measure on-box
uv run python $EXP/gen_queries.py --out /tmp/clickhouse_queries.json
scp /tmp/clickhouse_queries.json $EXP/run_matrix_remote.py ubuntu@$IP:/tmp/
ssh ubuntu@$IP 'python3 /tmp/run_matrix_remote.py --queries-json /tmp/clickhouse_queries.json --out /tmp/clickhouse_matrix.csv'
scp ubuntu@$IP:/tmp/clickhouse_matrix.csv $EXP/measurements/clickhouse_5x/tables/
```

The matrix runs **on the instance** (localhost client) so latency is the warm
always-on service latency, not WAN round-trips.

ICP comes from the staged `s3://your-data-bucket/experiments/benchmark_campaign/final_sorted_20260607/spotlake_aws/icp/<m>_INTERVAL.parquet`
objects. The natural SCD2 source must be built once locally from that same
ICP and uploaded (this provenance-locks both forms to one corpus):

```bash
uv run python $EXP/build_natural_scd2.py \
  --icp-dir $EXP/staging_local/icp --out $EXP/staging_local/scd2
aws s3 cp --recursive --profile your-profile $EXP/staging_local/scd2/ \
  s3://your-data-bucket/experiments/eval_figures/02_athena_vivace_async_window_average/clickhouse_natural_scd2_source_202503_202603/
```

## Teardown (stop billing)

```bash
cd iac/ec2_clickhouse
terraform destroy
```

r7i.xlarge on-demand is ≈ $0.2646/hr in us-west-2 (≈ $193/mo); gp3 100 GiB ≈
$8/mo. Destroy as soon as measurement completes.
