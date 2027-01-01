variable "region" {
  description = "AWS region for the client and all resources."
  type        = string
  default     = "us-west-2"
  validation {
    condition     = can(regex("^[a-z]{2}(-[a-z]+)+-[1-9][0-9]*$", var.region))
    error_message = "Specify an AWS region such as us-west-2."
  }
}

variable "zone_id" {
  description = "Availability Zone ID supporting S3 Express One Zone in the selected region."
  type        = string
  default     = "usw2-az1"
  validation {
    condition     = can(regex("^[a-z]{3,8}[0-9]+-az[1-9][0-9]*$", var.zone_id))
    error_message = "Specify an Availability Zone ID such as usw2-az1, not a zone name."
  }
}

variable "kit_dir" {
  description = "Directory containing worker.zip and libraries.bin, relative to the Terraform directory or absolute."
  type        = string
  default     = "../../../../vivace-kit"
}

variable "force_destroy" {
  description = "Allow destroy to permanently remove all objects from both buckets created by this deployment."
  type        = bool
  default     = false
}

variable "prefix" {
  description = "Relative S3 key prefix shared by the client and workers."
  type        = string
  default     = "vivace/study"
  validation {
    condition = length(var.prefix) > 0 && length(var.prefix) < 1024 && alltrue([
      for part in split("/", var.prefix) :
      can(regex("^[A-Za-z0-9_.-]+$", part)) && !contains([".", ".."], part)
    ])
    error_message = "Use a relative prefix with letters, digits, dots, underscores and hyphens. Do not use empty segments, . or .. as path components."
  }
}
