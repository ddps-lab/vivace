# Isolated Terraform root module for the MobilityDB SpotLake always-on baseline.
#
# SEPARATE root module + state from ../ (the serverless runtime) and ../ec2_clickhouse.
# Provisions one r7i.xlarge running native MobilityDB (PG16 + PostGIS +
# MobilityDB 1.3 from source, no container) to measure the SpotLake ten-query
# value-temporal always-on matrix on an engine comparable to ClickHouse EC2.
# Run all terraform commands from this directory.

terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region  = var.aws_region
  profile = var.aws_profile
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical
  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }
  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

locals {
  common_tags = {
    Environment = "experiment"
    Project     = "vivace"
    ManagedBy   = "terraform"
    Owner       = "vivace-artifact"
    Purpose     = "mobilitydb-spotlake-always-on"
  }
}
