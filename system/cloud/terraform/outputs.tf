output "deployment_json" {
  description = "Save with terraform output -raw deployment_json for the Vivace drivers."
  value = jsonencode({
    region          = var.region
    zone_id         = var.zone_id
    source_bucket   = aws_s3_bucket.source.id
    exchange_bucket = aws_s3_directory_bucket.exchange.bucket
    prefix          = local.prefix
    table           = aws_dynamodb_table.jobs.name
    queue_url       = aws_sqs_queue.failures.url
    functions       = local.functions
    versions        = { for size, fn in aws_lambda_function.worker : size => tostring(fn.version) }
  })
  depends_on = [aws_lambda_function_event_invoke_config.worker]
}
