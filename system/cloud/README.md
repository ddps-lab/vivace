# Run Vivace on AWS

The [Terraform configuration](terraform/) creates a dedicated deployment for one experiment. You can run the four-order example immediately after deployment. Only the benchmark needs full-size input files.

Run these commands from the repository root. Use Linux, Python 3.12 for the client, Python 3.13 for the worker build, uv, Terraform 1.5 or newer and an AWS profile that can provision the resources. **Provisioning resources and submitting work can incur AWS charges.** Use a test account and keep the state and deployment settings private.

## 1. Build the Lambda worker

```sh
uv sync --project system --frozen
./system/cloud/build.sh ../vivace-kit
```

The build uses Python 3.13 and pinned Linux ARM64 wheels to create `worker.zip` and `libraries.bin`. Choose a new output directory. GNU binutils for ARM64 or `llvm-strip` reduces the package size. You can set `ARM64_STRIP` to the tool's path.

## 2. Deploy with Terraform

The defaults use Oregon, the paper's region. For another region, choose a matching pair from the [AWS table of S3 Express One Zone regions and Availability Zone IDs](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-express-Endpoints.html). For example, Seoul supports `ap-northeast-2` with `apne2-az3`.

The shared S3 prefix defaults to `vivace/study`. To customize it, run `export TF_VAR_prefix=my-lab/demo` before applying.

For a disposable deployment, run `export TF_VAR_force_destroy=true` **before applying**. This lets Terraform permanently delete all objects in both deployment buckets during cleanup. The default is `false`.

```sh
umask 077
export TF_VAR_kit_dir="$(cd ../vivace-kit && pwd)"
export TF_VAR_region=us-west-2
export TF_VAR_zone_id=usw2-az1
terraform -chdir=system/cloud/terraform init
terraform -chdir=system/cloud/terraform apply
terraform -chdir=system/cloud/terraform output -raw deployment_json > ../deployment.json
```

Terraform uploads the libraries, publishes six arm64 Lambda functions and configures their permissions, logs and failure queue. Workers read inputs from S3 Standard, exchange results through the directory bucket and coordinate stages in DynamoDB. The JSON file identifies the buckets, key prefix, table, queue and published function versions. Regenerate it after each apply.

The client uses your AWS credentials. It needs read, write and delete access to the smoke inputs, read access to benchmark inputs, access to the directory bucket and job table, and permission to read the Lambda configuration and invoke the published versions. Cost collection also reads CloudWatch Logs. The [worker role](terraform/iam.tf) is scoped to this deployment.

## 3. Run Query Q

```sh
uv run --project system --frozen python system/cloud/smoke.py \
    --config ../deployment.json --submit --out ../smoke.jsonl
```

The command uploads two small Parquet files, runs the two leaves, two reducers and root, and checks **`peak_amount = 40`**. It removes its temporary input objects when it exits. The result and job records remain available for inspection. You can pass the saved receipt to `price.py` as in step 4. To preview the graph locally, omit `--submit` and `--out`.

## 4. Measure a benchmark query

For h1/R3b, first [generate h1](../../queries/README.md#generate-tpc-bih-at-h1). The following preview writes the required object names and upload settings.

```sh
uv run --project system --frozen python system/cloud/benchmark.py \
    --config ../deployment.json --cases h1/R3b --manifest ../objects.csv
```

Upload each `local_file` from `../inputs/` to its listed `key` in `source_bucket`. Use a single PUT for `part_mib=0` and multipart uploads with the listed part size otherwise. The driver checks size and ETag before submission.

```sh
uv run --project system --frozen python system/cloud/benchmark.py \
    --config ../deployment.json --cases h1/R3b --goal L \
    --submit --repeats 3 --out ../vivace-l.jsonl
uv run --project system --frozen python system/cloud/price.py ../vivace-l.jsonl \
    --config ../deployment.json --collect --out ../charges.csv
```

Use a new output file for each command. Repeat with `--goal C` for Vivace C. Wait for log delivery before collecting charges. The first call is a warmup. Use the first three correct runs with `min_prior_calls > 0`. The [reproduction guide](../../REPRODUCING.md#measurement-conventions) explains how to combine these with the five preparation times.

<details>
<summary>Compare Athena, DuckDB and MobilityDB</summary>

### Athena

Generate the DDL and manifests, then upload the contents of `athena-inputs/` to the printed destination. Execute each statement in `create.sql` in an empty database. Use an Athena engine 3 workgroup with a result location.

```sh
uv run --project system --frozen python system/cloud/athena.py \
    --config ../deployment.json --cases h1/R3b --setup ../athena-tables
```

After setup, run both SQL variants with separate output files.

```sh
uv run --project system --frozen python system/cloud/athena.py \
    --config ../deployment.json --cases h1/R3b --form time \
    --submit --database vivace_test --workgroup vivace_test --out ../athena-time.jsonl
```

Repeat with `--form base`. Trial 0 is a warmup. Athena Best uses both median `table_seconds` and median `usd` from the faster variant over trials 1–3.

### DuckDB

The local baseline uses eight threads and a 24 GB memory limit. To time the eight h1 queries on local storage, run

```sh
uv run --project system --frozen python system/cloud/duck.py \
    --local ../inputs --cases h1 --out ../duck-h1.jsonl
```

Build the DuckDB Lambda package separately.

```sh
uv run --project system --frozen python system/cloud/duck.py \
    --config ../deployment.json --build --out ../duck-single.zip
```

Deploy `../duck-single.zip` as an arm64 Python 3.12 function with handler `single.handler`, 10,240 MiB of memory and 10,240 MiB of ephemeral storage. Grant access to read the inputs and write under `single-results/` in the deployment prefix. Publish a version and run

```sh
uv run --project system --frozen python system/cloud/duck.py \
    --config ../deployment.json --invoke my-duck-function --version 1 \
    --cases h1/R3b --out ../duck-single.jsonl
```

### MobilityDB

Both local baselines ran on an EC2 `m6i.2xlarge` server with preloaded EBS storage. MobilityDB 1.3.0 used PostgreSQL 16.14, UTC, 1 GB of `work_mem`, 4 GB of `maintenance_work_mem`, 8 GB of shared buffers and four parallel workers per gather.

```sh
uv run --project system --frozen python system/checks/prepare_spans.py \
    --state ../inputs/h1_m10/state --timings --out ../native-timed
(cd ../native-timed && psql -X -v ON_ERROR_STOP=1 -d vivace_test -f check.sql > timings.log)
```

Use a dedicated database with PostGIS and MobilityDB installed. The script checks all eight answers against DuckDB and rolls back. Take the median of three runs after warmup.

</details>

## 5. Destroy the deployment

Wait for active jobs to finish. With the default settings, empty the two buckets first. If you want Terraform to empty them, run `export TF_VAR_force_destroy=true` and [apply that change before destroying](https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/s3_directory_bucket). Keep the original Terraform state and build directory.

If you open a new shell, return to the repository root and restore the AWS profile and `TF_VAR_*` values you used in step 2.

```sh
terraform -chdir=system/cloud/terraform destroy
```

Terraform removes the resources it created, including the worker log groups. Remove any Athena database, comparison function or server you provisioned separately.
