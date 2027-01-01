# Keep deployments independent, including multiple copies in the same account.
resource "terraform_data" "instance" {
  lifecycle {
    precondition {
      condition     = fileexists(local.worker_zip) && fileexists(local.libraries)
      error_message = "Build the worker first and set kit_dir to the directory containing worker.zip and libraries.bin."
    }
  }
}

locals {
  kit_dir     = abspath(pathexpand(var.kit_dir))
  worker_zip  = "${local.kit_dir}/worker.zip"
  libraries   = "${local.kit_dir}/libraries.bin"
  name        = "vivace-${substr(replace(terraform_data.instance.id, "-", ""), 0, 12)}"
  prefix      = var.prefix
  tiers       = toset(["512", "1024", "1769", "3008", "5120", "10240"])
  functions   = { for size in local.tiers : size => "${local.name}-${size}" }
  queues      = { for size in local.tiers : size => aws_sqs_queue.failures.url }
  library_key = "${local.prefix}/packages/libraries.bin"
}

resource "aws_s3_bucket" "source" {
  bucket        = "${local.name}-inputs"
  force_destroy = var.force_destroy
}

resource "aws_s3_bucket_public_access_block" "source" {
  bucket                  = aws_s3_bucket.source.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_object" "libraries" {
  bucket      = aws_s3_bucket.source.id
  key         = local.library_key
  source      = local.libraries
  source_hash = try(filesha256(local.libraries), null)
}

resource "aws_s3_directory_bucket" "exchange" {
  bucket        = "${local.name}-exchange--${var.zone_id}--x-s3"
  force_destroy = var.force_destroy
  location {
    name = var.zone_id
  }
}

resource "aws_dynamodb_table" "jobs" {
  name         = "${local.name}-jobs"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "pk"
  range_key    = "sk"

  attribute {
    name = "pk"
    type = "S"
  }
  attribute {
    name = "sk"
    type = "S"
  }
  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
}

resource "aws_sqs_queue" "failures" {
  name                      = "${local.name}-failures"
  sqs_managed_sse_enabled   = true
  message_retention_seconds = 345600
}

resource "aws_cloudwatch_log_group" "worker" {
  for_each          = local.functions
  name              = "/aws/lambda/${each.value}"
  retention_in_days = 7
}

resource "aws_lambda_function" "worker" {
  for_each         = local.functions
  function_name    = each.value
  role             = aws_iam_role.worker.arn
  filename         = local.worker_zip
  source_code_hash = try(filebase64sha256(local.worker_zip), null)
  runtime          = "python3.13"
  architectures    = ["arm64"]
  handler          = "boot.handler"
  memory_size      = tonumber(each.key)
  timeout          = 75
  publish          = true

  ephemeral_storage {
    size = 4096
  }
  environment {
    variables = {
      OBSERVATION_BUCKET          = aws_s3_bucket.source.id
      OBSERVATION_EXCHANGE_BUCKET = aws_s3_directory_bucket.exchange.bucket
      OBSERVATION_PREFIX          = local.prefix
      OBSERVATION_TABLE           = aws_dynamodb_table.jobs.name
      OBSERVATION_FUNCTIONS       = jsonencode(local.functions)
      OBSERVATION_QUEUES          = jsonencode(local.queues)
      OBSERVATION_ARROW_ARCHIVE   = ""
      VIVACE_ASYNC_DAG_TTL_DAYS   = "14"
      POLARS_MAX_THREADS          = each.key == "10240" ? "6" : "3"
      RT_KEY                      = aws_s3_object.libraries.key
    }
  }

  depends_on = [aws_iam_role_policy.worker]
}

# The client and every subsequent stage invoke a published version.
resource "aws_lambda_function_event_invoke_config" "worker" {
  for_each               = aws_lambda_function.worker
  function_name          = each.value.function_name
  qualifier              = each.value.version
  maximum_retry_attempts = 0

  destination_config {
    on_failure {
      destination = aws_sqs_queue.failures.arn
    }
  }
}
