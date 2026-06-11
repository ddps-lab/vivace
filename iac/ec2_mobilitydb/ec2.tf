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

# SSH only. PostgreSQL/MobilityDB listens on localhost and the matrix runs on-box,
# so no database port is exposed.
resource "aws_security_group" "mobilitydb" {
  name        = "vivace-mobilitydb-exp-sg"
  description = "MobilityDB SpotLake always-on experiment. SSH from operator only."
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "SSH from operator"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.operator_cidr]
  }
  egress {
    description = "All egress (apt, S3 staging, PGDG, GitHub MobilityDB source)"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  tags = merge(local.common_tags, { Name = "vivace-mobilitydb-exp-sg" })
}

resource "aws_instance" "mobilitydb" {
  ami                         = data.aws_ami.ubuntu.id
  instance_type               = var.instance_type
  key_name                    = var.key_name
  subnet_id                   = local.selected_subnet
  vpc_security_group_ids      = [aws_security_group.mobilitydb.id]
  associate_public_ip_address = true
  iam_instance_profile        = aws_iam_instance_profile.mobilitydb.name

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.root_volume_gb
    throughput            = 250
    iops                  = 3000
    delete_on_termination = true
  }

  # Minimal bootstrap; MobilityDB is installed natively (PG16 + PostGIS +
  # MobilityDB 1.3 from source) and the experiment driven over SSH with
  # mobilitydb_engine/remote/install_mobilitydb_native.sh, the same pattern as
  # ../ec2_clickhouse. The latency cell must be measured on a natively-installed
  # engine, comparable to the other RQ3 engines, so there is no container layer.
  user_data = <<-EOF
    #!/usr/bin/env bash
    set -e
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -y
    apt-get install -y awscli python3 python3-venv
  EOF

  tags = merge(local.common_tags, { Name = "vivace-mobilitydb-exp" })
}
