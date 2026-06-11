variable "aws_region" {
  description = "AWS region for all artifact resources"
  type        = string
  default     = "us-west-2"
}

variable "aws_profile" {
  description = "AWS CLI profile to use (null = default credential chain)"
  type        = string
  default     = null
}

variable "project_name" {
  description = "Resource name prefix"
  type        = string
  default     = "vivace"

  validation {
    condition     = can(regex("^[a-z0-9-]+$", var.project_name))
    error_message = "project_name must contain only lowercase letters, numbers, and hyphens."
  }
}

variable "environment" {
  description = "Environment segment in resource names"
  type        = string
  default     = "artifact"

  validation {
    condition     = can(regex("^[a-z0-9-]+$", var.environment))
    error_message = "environment must contain only lowercase letters, numbers, and hyphens."
  }
}

variable "s3_bucket_name" {
  description = "Globally unique S3 bucket for cold datasets and DAG exchange objects. The bucket is created by this module."
  type        = string

  validation {
    condition     = can(regex("^[a-z0-9.-]{3,63}$", var.s3_bucket_name))
    error_message = "s3_bucket_name must be a valid S3 bucket name."
  }
}

variable "lambda_runtime" {
  description = "Lambda runtime version (the bundled layers target this runtime)"
  type        = string
  default     = "python3.13"
}

variable "lambda_architecture" {
  description = "Lambda architecture (the bundled layers target arm64)"
  type        = string
  default     = "arm64"

  validation {
    condition     = contains(["x86_64", "arm64"], var.lambda_architecture)
    error_message = "lambda_architecture must be x86_64 or arm64."
  }
}

variable "coordinator_memory_mb" {
  description = "Coordinator Lambda memory (paper configuration: 3072)"
  type        = number
  default     = 3072
}

variable "worker_memory_tiers_mb" {
  description = "Worker/merge Lambda memory tiers to deploy. The paper's final campaign uses 5120; the motivation experiment uses 3072."
  type        = list(string)
  default     = ["1024", "1769", "3072", "5120", "5308", "10240"]
}

variable "default_worker_memory_mb" {
  description = "Memory tier wired to the default (tier-less) worker queue"
  type        = string
  default     = "5120"
}

variable "async_dag_ttl_days" {
  description = "DynamoDB TTL for async DAG job state"
  type        = number
  default     = 7

  validation {
    condition     = var.async_dag_ttl_days >= 1 && var.async_dag_ttl_days <= 30
    error_message = "async_dag_ttl_days must be between 1 and 30."
  }
}

variable "exchange_expiration_days" {
  description = "Lifecycle expiration for intermediate DAG exchange objects under serverless_olap/"
  type        = number
  default     = 7

  validation {
    condition     = var.exchange_expiration_days >= 1 && var.exchange_expiration_days <= 30
    error_message = "exchange_expiration_days must be between 1 and 30."
  }
}

variable "max_poller_concurrency" {
  description = "SQS event-source maximum_concurrency per worker queue (paper configuration: 300)"
  type        = number
  default     = 300

  validation {
    condition     = var.max_poller_concurrency >= 2 && var.max_poller_concurrency <= 1000
    error_message = "max_poller_concurrency must be between 2 and 1000."
  }
}

variable "provisioned_poller_memory_tiers" {
  description = "Optional provisioned SQS poller settings keyed by worker memory tier. Empty by default to avoid idle poller cost."
  type = map(object({
    minimum_pollers = number
    maximum_pollers = number
  }))
  default = {}
}

variable "additional_tags" {
  description = "Extra tags merged into all resources"
  type        = map(string)
  default     = {}
}
