# Isolated Terraform root module for the ClickHouse always-on OLAP baseline.
#
# This is a SEPARATE root module from ../ (the serverless runtime). It keeps its own local state file so `terraform apply`/`destroy`
# here never touches the serverless runtime stack tracked by ../terraform.tfstate. Run all terraform commands from this
# directory.
#
#   cd iac/ec2_clickhouse
#   terraform init
#   terraform apply        # creates one r7i.xlarge + SG + instance profile
#   terraform destroy      # tears everything down to stop billing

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

data "aws_caller_identity" "current" {}

# Official Canonical Ubuntu 24.04 LTS (Noble) x86_64 — r7i.xlarge is x86_64.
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
    Purpose     = "clickhouse-always-on-olap-baseline"
  }
}
