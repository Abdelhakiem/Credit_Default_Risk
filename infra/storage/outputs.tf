output "dvc_bucket_name" {
  description = "S3 bucket for DVC remote storage"
  value       = aws_s3_bucket.storage["dvc"].id
}

output "dvc_remote_url" {
  description = "DVC remote storage URL"
  value       = "s3://${aws_s3_bucket.storage["dvc"].id}/cache"
}

output "models_bucket_name" {
  description = "S3 bucket for approved model releases"
  value       = aws_s3_bucket.storage["models"].id
}

output "models_bucket_arn" {
  description = "ARN used for model-storage IAM policies"
  value       = aws_s3_bucket.storage["models"].arn
}

output "models_release_url" {
  description = "Location of published model releases"
  value       = "s3://${aws_s3_bucket.storage["models"].id}/releases"
}

output "api_ecr_repository_arn" {
  description = "ARN of the private API container repository"
  value       = aws_ecr_repository.api.arn
}

output "api_ecr_repository_uri" {
  description = "URI of the private API container repository"
  value       = aws_ecr_repository.api.repository_url
}
