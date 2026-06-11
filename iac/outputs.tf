output "data_bucket" {
  description = "Artifact data bucket"
  value       = aws_s3_bucket.data_bucket.bucket
}

output "coordinator_function_name" {
  description = "Coordinator Lambda (submit/status endpoint for the async DAG runtime)"
  value       = aws_lambda_function.olap_lambda_exec_coordinator.function_name
}

output "worker_function_names" {
  description = "Worker Lambda function names by memory tier"
  value       = { for mem, fn in aws_lambda_function.olap_lambda_exec_worker : mem => fn.function_name }
}

output "merge_function_names" {
  description = "Merge Lambda function names by memory tier"
  value       = { for mem, fn in aws_lambda_function.olap_lambda_exec_merge : mem => fn.function_name }
}

output "async_dag_resources" {
  description = "Async DAG barrier resources"
  value = {
    dynamodb_table   = aws_dynamodb_table.olap_async_dag.name
    default_queue    = aws_sqs_queue.olap_async_worker.url
    queues_by_memory = { for mem, queue in aws_sqs_queue.olap_async_worker_by_memory : mem => queue.url }
  }
}
