# Data bucket: cold datasets (staged by scripts/stage_s3_inputs.sh) and
# intermediate DAG exchange objects.

resource "aws_s3_bucket" "data_bucket" {
  bucket = var.s3_bucket_name

  tags = merge(local.common_tags, {
    Purpose = "Vivace cold datasets and DAG exchange"
  })
}

resource "aws_s3_bucket_server_side_encryption_configuration" "data_bucket_encryption" {
  bucket = aws_s3_bucket.data_bucket.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_public_access_block" "data_bucket_pab" {
  bucket = aws_s3_bucket.data_bucket.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "data_bucket_lifecycle" {
  bucket = aws_s3_bucket.data_bucket.id

  rule {
    id     = "serverless_olap_exchange_expiration"
    status = "Enabled"

    filter {
      prefix = "serverless_olap/"
    }

    expiration {
      days = var.exchange_expiration_days
    }
  }
}
