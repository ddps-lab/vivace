variable "aws_region" {
  type    = string
  default = "us-west-2"
}

variable "aws_profile" {
  type    = string
  default = null
}

variable "instance_type" {
  description = "r7i.xlarge = 4 vCPU / 32 GiB, matching ClickHouse's R-type 8 GiB/core sizing guidance."
  type        = string
  default     = "r7i.xlarge"
}

variable "root_volume_gb" {
  description = "gp3 root volume. Dataset is ~1.2 GiB (ICP+SCD2); 100 GiB leaves room for ClickHouse parts, merges, and OS."
  type        = number
  default     = 100
}

variable "key_name" {
  description = "Existing EC2 key pair name to attach (private key held locally)."
  type        = string
}

variable "operator_cidr" {
  description = "CIDR allowed to reach SSH (22) and the ClickHouse ports. Set to <your-public-ip>/32. Find it with: curl -s https://checkip.amazonaws.com"
  type        = string
}

variable "subnet_id" {
  description = "Subnet for the instance. Empty string => a public subnet in the default VPC is selected automatically."
  type        = string
  default     = ""
}

variable "data_bucket" {
  description = "S3 bucket the instance may read (stage_data.sh --mode s3 pulls ICP/SCD2 parquet from here)."
  type        = string
}
