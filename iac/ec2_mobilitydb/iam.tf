# Instance profile granting read-only access to the SpotLake data bucket so the
# native MobilityDB instance can stage ICP/SCD2 parquet without embedded
# credentials. This is scoped to the experiment bucket and is separate from prod
# Lambda roles.

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "mobilitydb" {
  name               = "vivace-mobilitydb-exp-role"
  assume_role_policy = data.aws_iam_policy_document.assume.json
  tags               = local.common_tags
}

data "aws_iam_policy_document" "s3_read" {
  statement {
    sid       = "ListDataBucket"
    actions   = ["s3:ListBucket"]
    resources = ["arn:aws:s3:::${var.data_bucket}"]
  }
  statement {
    sid       = "GetDataObjects"
    actions   = ["s3:GetObject"]
    resources = ["arn:aws:s3:::${var.data_bucket}/*"]
  }
}

resource "aws_iam_role_policy" "s3_read" {
  name   = "vivace-mobilitydb-exp-s3-read"
  role   = aws_iam_role.mobilitydb.id
  policy = data.aws_iam_policy_document.s3_read.json
}

resource "aws_iam_instance_profile" "mobilitydb" {
  name = "vivace-mobilitydb-exp-profile"
  role = aws_iam_role.mobilitydb.name
  tags = local.common_tags
}
