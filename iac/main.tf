# Vivace artifact: self-contained Terraform root module for the serverless
# OLAP runtime (coordinator/worker/merge Lambdas + async DAG barrier
# resources). Independent of any other Terraform state.

terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.4"
    }
    external = {
      source  = "hashicorp/external"
      version = "~> 2.3"
    }
  }
}

provider "aws" {
  region  = var.aws_region
  profile = var.aws_profile
}

data "aws_caller_identity" "current" {}

locals {
  name_prefix = "${var.project_name}-${var.environment}"

  common_tags = merge(
    {
      Environment = var.environment
      Project     = var.project_name
      ManagedBy   = "terraform"
      Artifact    = "vivace-icde"
    },
    var.additional_tags
  )

  worker_memory_tiers = toset(var.worker_memory_tiers_mb)
  merge_memory_tiers  = toset(var.worker_memory_tiers_mb)
}
