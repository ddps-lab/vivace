data "aws_caller_identity" "current" {}
data "aws_partition" "current" {}

resource "aws_iam_role" "worker" {
  name = "${local.name}-worker"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "worker" {
  name = "execute-vivace-query"
  role = aws_iam_role.worker.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "ReadSourceAndLibraries"
        Effect = "Allow"
        Action = "s3:GetObject"
        Resource = [
          "${aws_s3_bucket.source.arn}/${local.prefix}/inputs/*",
          "${aws_s3_bucket.source.arn}/${local.library_key}"
        ]
      },
      {
        Sid      = "ExchangeResults"
        Effect   = "Allow"
        Action   = "s3express:CreateSession"
        Resource = aws_s3_directory_bucket.exchange.arn
      },
      {
        Sid    = "CoordinateJobs"
        Effect = "Allow"
        Action = [
          "dynamodb:BatchGetItem", "dynamodb:BatchWriteItem", "dynamodb:GetItem",
          "dynamodb:PutItem", "dynamodb:Query", "dynamodb:UpdateItem"
        ]
        Resource = aws_dynamodb_table.jobs.arn
        Condition = {
          "ForAllValues:StringLike" = { "dynamodb:LeadingKeys" = ["JOB#obs-*"] }
        }
      },
      {
        Sid    = "InvokePublishedWorkers"
        Effect = "Allow"
        Action = "lambda:InvokeFunction"
        Resource = [
          for name in values(local.functions) :
          "arn:${data.aws_partition.current.partition}:lambda:${var.region}:${data.aws_caller_identity.current.account_id}:function:${name}:*"
        ]
      },
      {
        Sid      = "ReportFailedInvocations"
        Effect   = "Allow"
        Action   = "sqs:SendMessage"
        Resource = aws_sqs_queue.failures.arn
      },
      {
        Sid      = "WriteWorkerLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = [for group in aws_cloudwatch_log_group.worker : "${group.arn}:*"]
      }
    ]
  })
}
