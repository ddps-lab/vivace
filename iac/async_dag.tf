# Durable barrier resources for the async DAG runtime: DynamoDB job/barrier
# state, per-memory-tier SQS worker queues, and queue->Lambda wiring.

resource "aws_dynamodb_table" "olap_async_dag" {
  name         = "${local.name_prefix}-olap-async-dag"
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

  point_in_time_recovery {
    enabled = false
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }

  tags = merge(local.common_tags, { Role = "barrier-store" })
}

resource "aws_sqs_queue" "olap_async_worker" {
  name = "${local.name_prefix}-olap-async-worker"
  # Worker Lambda timeout (900s) + buffer. A crashed worker's message becomes
  # visible again after this, so it bounds the failure-path retry delay.
  visibility_timeout_seconds = 960
  message_retention_seconds  = 86400
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.olap_async_worker_dlq.arn
    maxReceiveCount     = 3
  })

  tags = merge(local.common_tags, { Role = "worker-queue" })
}

resource "aws_sqs_queue" "olap_async_worker_dlq" {
  name                      = "${local.name_prefix}-olap-async-worker-dlq"
  message_retention_seconds = 1209600

  tags = merge(local.common_tags, { Role = "worker-dlq" })
}

resource "aws_sqs_queue" "olap_async_worker_by_memory" {
  for_each = local.worker_memory_tiers

  name                       = "${local.name_prefix}-olap-async-worker-${each.key}"
  visibility_timeout_seconds = 960
  message_retention_seconds  = 86400
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.olap_async_worker_dlq_by_memory[each.key].arn
    maxReceiveCount     = 3
  })

  tags = merge(local.common_tags, { Role = "worker-queue", MemoryMiB = each.key })
}

resource "aws_sqs_queue" "olap_async_worker_dlq_by_memory" {
  for_each = local.worker_memory_tiers

  name                      = "${local.name_prefix}-olap-async-worker-${each.key}-dlq"
  message_retention_seconds = 1209600

  tags = merge(local.common_tags, { Role = "worker-dlq", MemoryMiB = each.key })
}

resource "aws_iam_role_policy" "olap_async_dag_policy" {
  name = "${local.name_prefix}-olap-async-dag-policy"
  role = aws_iam_role.lambda_execution_role.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "dynamodb:PutItem",
          "dynamodb:BatchWriteItem",
          "dynamodb:GetItem",
          "dynamodb:UpdateItem",
          "dynamodb:Query",
          "dynamodb:TransactWriteItems"
        ]
        Resource = aws_dynamodb_table.olap_async_dag.arn
      },
      {
        Effect = "Allow"
        Action = [
          "sqs:SendMessage",
          "sqs:ReceiveMessage",
          "sqs:DeleteMessage",
          "sqs:GetQueueAttributes",
          "sqs:ChangeMessageVisibility"
        ]
        Resource = concat(
          [aws_sqs_queue.olap_async_worker.arn],
          [for queue in aws_sqs_queue.olap_async_worker_by_memory : queue.arn]
        )
      }
    ]
  })
}

resource "aws_lambda_event_source_mapping" "olap_async_worker_queue" {
  event_source_arn = aws_sqs_queue.olap_async_worker.arn
  function_name    = aws_lambda_function.olap_lambda_exec_worker[var.default_worker_memory_mb].arn
  batch_size       = 1
  enabled          = true

  scaling_config {
    maximum_concurrency = var.max_poller_concurrency
  }

  depends_on = [
    aws_iam_role_policy.olap_async_dag_policy,
  ]
}

resource "aws_lambda_event_source_mapping" "olap_async_worker_queue_by_memory" {
  for_each = local.worker_memory_tiers

  event_source_arn = aws_sqs_queue.olap_async_worker_by_memory[each.key].arn
  function_name    = aws_lambda_function.olap_lambda_exec_worker[each.key].arn
  batch_size       = 1
  enabled          = true

  scaling_config {
    maximum_concurrency = var.max_poller_concurrency
  }

  dynamic "provisioned_poller_config" {
    for_each = contains(keys(var.provisioned_poller_memory_tiers), each.key) ? [var.provisioned_poller_memory_tiers[each.key]] : []
    content {
      minimum_pollers = provisioned_poller_config.value.minimum_pollers
      maximum_pollers = provisioned_poller_config.value.maximum_pollers
    }
  }

  depends_on = [
    aws_iam_role_policy.olap_async_dag_policy,
  ]
}
