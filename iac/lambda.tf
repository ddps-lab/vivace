# Lambda layers (binary ZIPs bundled with the artifact, arm64 / python3.13).

resource "aws_lambda_layer_version" "common_layer" {
  filename         = "${path.module}/layer.zip"
  layer_name       = "${local.name_prefix}-common"
  source_code_hash = filebase64sha256("${path.module}/layer.zip")

  compatible_runtimes      = [var.lambda_runtime]
  compatible_architectures = [var.lambda_architecture]

  description = "Common lightweight dependencies for Vivace Lambda functions"
}

resource "aws_lambda_layer_version" "polars_layer" {
  filename         = "${path.module}/layer_polars.zip"
  layer_name       = "${local.name_prefix}-polars"
  source_code_hash = filebase64sha256("${path.module}/layer_polars.zip")

  compatible_runtimes      = [var.lambda_runtime]
  compatible_architectures = [var.lambda_architecture]

  description = "Polars library for Vivace Lambda functions"
}

resource "aws_lambda_layer_version" "duckdb_layer" {
  filename         = "${path.module}/layer_duckdb.zip"
  layer_name       = "${local.name_prefix}-duckdb"
  source_code_hash = filebase64sha256("${path.module}/layer_duckdb.zip")

  compatible_runtimes      = [var.lambda_runtime]
  compatible_architectures = [var.lambda_architecture]

  description = "DuckDB library for Vivace Lambda functions"
}

locals {
  lambda_layers = [
    aws_lambda_layer_version.common_layer.arn,
    aws_lambda_layer_version.polars_layer.arn,
    aws_lambda_layer_version.duckdb_layer.arn,
  ]

  runtime_env = {
    ENVIRONMENT                            = var.environment
    PROJECT_NAME                           = var.project_name
    S3_BUCKET_NAME                         = aws_s3_bucket.data_bucket.bucket
    S3_REGION                              = var.aws_region
    VIVACE_OLAP_DATA_MODE                  = "s3"
    VIVACE_OLAP_S3_BUCKET                  = aws_s3_bucket.data_bucket.bucket
    VIVACE_OLAP_ASYNC_DAG_BUCKET           = aws_s3_bucket.data_bucket.bucket
    VIVACE_OLAP_ASYNC_DAG_TABLE            = aws_dynamodb_table.olap_async_dag.name
    VIVACE_OLAP_ASYNC_DAG_TTL_DAYS         = tostring(var.async_dag_ttl_days)
    VIVACE_OLAP_ASYNC_DAG_WORKER_QUEUE_URL = aws_sqs_queue.olap_async_worker.url
    VIVACE_OLAP_ASYNC_DAG_WORKER_QUEUE_URLS = jsonencode({
      for mem, queue in aws_sqs_queue.olap_async_worker_by_memory :
      mem => queue.url
    })
    VIVACE_OLAP_ASYNC_DAG_POLICY_SHA = sha1(aws_iam_role_policy.olap_async_dag_policy.policy)
  }

  coordinator_env = merge(local.runtime_env, {
    VIVACE_OLAP_INVOKE_POLICY_SHA = sha1(aws_iam_role_policy.olap_lambda_exec_invoke_policy.policy)
    VIVACE_OLAP_WORKER_FUNCTIONS = jsonencode({
      for mem, fn in aws_lambda_function.olap_lambda_exec_worker :
      mem => fn.function_name
    })
    VIVACE_OLAP_MERGE_FUNCTIONS = jsonencode({
      for mem, fn in aws_lambda_function.olap_lambda_exec_merge :
      mem => fn.function_name
    })
  })
}

resource "aws_cloudwatch_log_group" "olap_lambda_exec_coordinator_logs" {
  name              = "/aws/lambda/${local.name_prefix}-olap-lambda-exec-coordinator"
  retention_in_days = 14
  tags              = local.common_tags
}

resource "aws_cloudwatch_log_group" "olap_lambda_exec_worker_logs" {
  for_each = local.worker_memory_tiers

  name              = "/aws/lambda/${local.name_prefix}-olap-lambda-exec-worker-${each.value}"
  retention_in_days = 14
  tags              = local.common_tags
}

resource "aws_cloudwatch_log_group" "olap_lambda_exec_merge_logs" {
  for_each = local.merge_memory_tiers

  name              = "/aws/lambda/${local.name_prefix}-olap-lambda-exec-merge-${each.value}"
  retention_in_days = 14
  tags              = local.common_tags
}

resource "aws_lambda_function" "olap_lambda_exec_coordinator" {
  filename      = data.archive_file.serverless_olap_coordinator.output_path
  function_name = "${local.name_prefix}-olap-lambda-exec-coordinator"
  role          = aws_iam_role.lambda_execution_role.arn
  handler       = "vivace_olap.lambda_exec.coordinator_handler.lambda_handler"
  runtime       = var.lambda_runtime
  architectures = [var.lambda_architecture]
  timeout       = 900
  memory_size   = var.coordinator_memory_mb

  source_code_hash = data.archive_file.serverless_olap_coordinator.output_base64sha256
  layers           = local.lambda_layers

  environment {
    variables = local.coordinator_env
  }

  depends_on = [
    aws_iam_role_policy_attachment.lambda_basic_execution,
    aws_iam_role_policy_attachment.lambda_s3_policy_attachment,
    aws_cloudwatch_log_group.olap_lambda_exec_coordinator_logs,
  ]

  tags = merge(local.common_tags, { Role = "coordinator" })
}

resource "aws_lambda_function" "olap_lambda_exec_worker" {
  for_each = local.worker_memory_tiers

  filename      = data.archive_file.serverless_olap_worker.output_path
  function_name = "${local.name_prefix}-olap-lambda-exec-worker-${each.value}"
  role          = aws_iam_role.lambda_execution_role.arn
  handler       = "vivace_olap.lambda_exec.worker_handler.lambda_handler"
  runtime       = var.lambda_runtime
  architectures = [var.lambda_architecture]
  timeout       = 900
  memory_size   = tonumber(each.value)

  # Default /tmp is 512 MB; give Polars streaming spill headroom so a large
  # piece fails into the memory-tier rescue path instead of ENOSPC.
  ephemeral_storage {
    size = 2048
  }

  source_code_hash = data.archive_file.serverless_olap_worker.output_base64sha256
  layers           = local.lambda_layers

  environment {
    variables = local.runtime_env
  }

  depends_on = [
    aws_iam_role_policy_attachment.lambda_basic_execution,
    aws_iam_role_policy_attachment.lambda_s3_policy_attachment,
    aws_iam_role_policy.olap_async_dag_policy,
    aws_cloudwatch_log_group.olap_lambda_exec_worker_logs,
  ]

  tags = merge(local.common_tags, { Role = "worker" })
}

resource "aws_lambda_function" "olap_lambda_exec_merge" {
  for_each = local.merge_memory_tiers

  filename      = data.archive_file.serverless_olap_merge.output_path
  function_name = "${local.name_prefix}-olap-lambda-exec-merge-${each.value}"
  role          = aws_iam_role.lambda_execution_role.arn
  handler       = "vivace_olap.lambda_exec.merge_handler.lambda_handler"
  runtime       = var.lambda_runtime
  architectures = [var.lambda_architecture]
  timeout       = 900
  memory_size   = tonumber(each.value)

  ephemeral_storage {
    size = 2048
  }

  source_code_hash = data.archive_file.serverless_olap_merge.output_base64sha256
  layers           = local.lambda_layers

  environment {
    variables = {
      ENVIRONMENT           = var.environment
      PROJECT_NAME          = var.project_name
      S3_BUCKET_NAME        = aws_s3_bucket.data_bucket.bucket
      S3_REGION             = var.aws_region
      VIVACE_OLAP_DATA_MODE = "s3"
      VIVACE_OLAP_S3_BUCKET = aws_s3_bucket.data_bucket.bucket
    }
  }

  depends_on = [
    aws_iam_role_policy_attachment.lambda_basic_execution,
    aws_iam_role_policy_attachment.lambda_s3_policy_attachment,
    aws_cloudwatch_log_group.olap_lambda_exec_merge_logs,
  ]

  tags = merge(local.common_tags, { Role = "merge" })
}
