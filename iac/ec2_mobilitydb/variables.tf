variable "aws_region" {
  type    = string
  default = "us-west-2"
}

variable "aws_profile" {
  type    = string
  default = null
}

variable "instance_type" {
  description = "r7i.xlarge = 4 vCPU / 32 GiB, matching the ClickHouse EC2 baseline and the local rehearsal cap."
  type        = string
  default     = "r7i.xlarge"
}

variable "root_volume_gb" {
  description = "gp3 root. SpotLake raw ICP+SCD2 PostgreSQL tables are ~42 GiB plus staging, build toolchain, indexes, WAL, and value-native tables."
  type        = number
  default     = 200
}

variable "key_name" {
  description = "Existing EC2 key pair name (private key held locally)."
  type        = string
}

variable "operator_cidr" {
  description = "CIDR allowed to SSH. Set to <your-ip>/32. Find it: curl -s https://checkip.amazonaws.com"
  type        = string
}

variable "subnet_id" {
  description = "Subnet; empty => first public subnet in the default VPC."
  type        = string
  default     = ""
}

variable "data_bucket" {
  description = "S3 bucket the instance may read for SpotLake ICP/SCD2 parquet staging."
  type        = string
}
