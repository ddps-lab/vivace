# MobilityDB SpotLake Always-On Baseline — EC2 module

Isolated Terraform root module for one **r7i.xlarge** native MobilityDB instance
used to measure the SpotLake ten-query value-temporal always-on matrix on the same
instance class as the ClickHouse EC2 baseline.

It provisions:

- `aws_instance` r7i.xlarge, Ubuntu 24.04 LTS, gp3 root.
- `aws_security_group` allowing SSH from `operator_cidr`.
- `aws_iam_role` + instance profile with read-only access to
  `your-data-bucket` for parquet staging.

PostgreSQL/MobilityDB listens on localhost. The matrix runs on the instance and
uses localhost `COPY ((query)) TO '/dev/null'`, matching the local Docker validation and
ClickHouse warm-service timing shape.

## Apply Gate

This directory has separate Terraform state from `../` and `../ec2_clickhouse`.
Use `terraform plan` for review, then run `terraform apply` only after checking
cost and SSH access.

```bash
cd iac/ec2_mobilitydb

# cp terraform.tfvars.example terraform.tfvars and set operator_cidr to your IP:
#   curl -s https://checkip.amazonaws.com

terraform init
terraform plan
```

## Drive The Experiment

After apply:

```bash
cd iac/ec2_mobilitydb
IP=$(terraform output -raw public_ip)
KEY=~/.ssh/your-keypair
SSH="ssh -i $KEY"
EXP=experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe

# 1. Native install: PostgreSQL 16 + PostGIS + MobilityDB 1.3 from source.
$SSH ubuntu@$IP 'bash -s' < ../../$EXP/remote/install_mobilitydb_native.sh

# 2. Ship the minimal repo harness needed by run_matrix.py.
$SSH ubuntu@$IP 'mkdir -p ~/VIVACE'
cd ../..
rsync -aR -e "$SSH" --exclude=.git --exclude='**/__pycache__/' \
  --exclude='experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe/staging/' \
  --exclude='experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe/out/' \
  pyproject.toml uv.lock src \
  experiments/eval_figures/02_athena_vivace_async_window_average/config \
  experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe \
  ubuntu@$IP:~/VIVACE/
cd iac/ec2_mobilitydb

# 3. Stage ICP and natural SCD2 parquet from S3 using the instance profile.
$SSH ubuntu@$IP 'cd ~/VIVACE && bash experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe/remote/stage_spotlake_data.sh'

# 4. Load raw ICP/SCD2, build value-native tfloat/tint tables, and run 1/3/6/12 x 10 matrix.
$SSH ubuntu@$IP 'cd ~/VIVACE && bash experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe/remote/run_value_native_matrix.sh'

# 5. Pull matrix output back.
rsync -a -e "$SSH" ubuntu@$IP:~/VIVACE/$EXP/out/ ../../$EXP/out/ec2_native/
```

Expected EC2 output files:

- `mobdb_spotlake_matrix_value_native_icp_ec2_1m3m6m12m.csv`
- `mobdb_spotlake_matrix_value_native_scd2_ec2_1m3m6m12m.csv`
- `ec2_icp_value_native_range_*.log`
- `ec2_scd2_value_native_range_*.log`

The remote runner defaults to `JOBS=4`, `REPEATS=3`, `WARMUPS=1`, and
`TOTAL_KEYS=39355`. Override through environment variables if needed:

```bash
$SSH ubuntu@$IP 'cd ~/VIVACE && JOBS=4 REPEATS=5 bash experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe/remote/run_value_native_matrix.sh'
```

## Destroy

Destroy the instance immediately after pulling results:

```bash
cd iac/ec2_mobilitydb
terraform destroy
```

r7i.xlarge in us-west-2 is roughly the same hourly class as the ClickHouse
baseline. The 200 GiB gp3 root volume is deleted with the instance.
