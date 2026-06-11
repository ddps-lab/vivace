# Networking: attach to the account's default VPC. No custom VPC is created;
# the prod infra is not VPC-bound, and a default public subnet is sufficient for
# a single benchmark instance.
data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

locals {
  selected_subnet = var.subnet_id != "" ? var.subnet_id : tolist(data.aws_subnets.default.ids)[0]
}

resource "aws_security_group" "clickhouse" {
  name        = "vivace-clickhouse-exp-sg"
  description = "ClickHouse always-on baseline experiment (NOT prod). SSH + ClickHouse from operator only."
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "SSH from operator"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.operator_cidr]
  }
  ingress {
    description = "ClickHouse HTTP from operator (optional; matrix runs on-box via localhost)"
    from_port   = 8123
    to_port     = 8123
    protocol    = "tcp"
    cidr_blocks = [var.operator_cidr]
  }
  ingress {
    description = "ClickHouse native from operator (optional)"
    from_port   = 9000
    to_port     = 9000
    protocol    = "tcp"
    cidr_blocks = [var.operator_cidr]
  }
  egress {
    description = "All egress (apt, S3 staging, ClickHouse repo)"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  tags = merge(local.common_tags, { Name = "vivace-clickhouse-exp-sg" })
}

resource "aws_instance" "clickhouse" {
  ami                         = data.aws_ami.ubuntu.id
  instance_type               = var.instance_type
  key_name                    = var.key_name
  subnet_id                   = local.selected_subnet
  vpc_security_group_ids      = [aws_security_group.clickhouse.id]
  associate_public_ip_address = true
  iam_instance_profile        = aws_iam_instance_profile.clickhouse.name

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.root_volume_gb
    throughput            = 250
    iops                  = 3000
    delete_on_termination = true
  }

  # Minimal bootstrap; install/stage/load/measure are driven over SSH with the
  # remote/ scripts so the operator stays in control of each step.
  user_data = <<-EOF
    #!/usr/bin/env bash
    set -e
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -y
    apt-get install -y awscli python3
  EOF

  tags = merge(local.common_tags, { Name = "vivace-clickhouse-exp" })
}
