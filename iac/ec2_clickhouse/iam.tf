# Instance profile granting read-only access to the staging data bucket, so
# stage_data.sh --mode s3 can pull the ICP / natural-SCD2 parquet without
# embedded credentials. Scoped to GetObject/ListBucket on the data bucket only;
# this is a fresh role, NOT the prod Lambda execution role.

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "clickhouse" {
  name               = "vivace-clickhouse-exp-role"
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
  name   = "vivace-clickhouse-exp-s3-read"
  role   = aws_iam_role.clickhouse.id
  policy = data.aws_iam_policy_document.s3_read.json
}

resource "aws_iam_instance_profile" "clickhouse" {
  name = "vivace-clickhouse-exp-profile"
  role = aws_iam_role.clickhouse.name
  tags = local.common_tags
}
