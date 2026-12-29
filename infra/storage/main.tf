locals {
  storage_buckets = {
    dvc    = "${var.project_name}-dvc-${var.aws_account_id}"
    models = "${var.project_name}-models-${var.aws_account_id}"
  }
}

resource "aws_s3_bucket" "storage" {
  for_each = local.storage_buckets

  bucket        = each.value
  force_destroy = false

  tags = {
    Purpose = each.key
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "aws_s3_bucket_versioning" "storage" {
  for_each = aws_s3_bucket.storage

  bucket = each.value.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "storage" {
  for_each = aws_s3_bucket.storage

  bucket = each.value.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "storage" {
  for_each = aws_s3_bucket.storage

  bucket = each.value.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_ecr_repository" "api" {
  name                 = "credit-risk-api"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = false

  encryption_configuration {
    encryption_type = "AES256"
  }

  tags = {
    Purpose = "api-container-images"
  }

  lifecycle {
    prevent_destroy = true
  }
}
