variable "aws_region" {
  description = "AWS region for the serving instance"
  type        = string
  default     = "eu-north-1"
}

variable "aws_account_id" {
  description = "AWS account containing ECR and model releases"
  type        = string
  default     = "396878495367"
}

variable "project_name" {
  description = "Project name used in resource names and tags"
  type        = string
  default     = "credit-risk"
}

variable "environment" {
  description = "Environment tag for serving resources"
  type        = string
  default     = "dev"
}

variable "instance_type" {
  description = "EC2 instance type for inference"
  type        = string
  default     = "t3.small"
}

variable "model_bucket_name" {
  description = "Bucket containing approved inference releases"
  type        = string
  default     = "credit-risk-models-396878495367"
}

variable "model_release_prefix" {
  description = "Only this release prefix is readable by the instance role"
  type        = string
  default     = "releases/credit-default-risk-catboost/*"
}

variable "ecr_repository_name" {
  description = "Private ECR repository the instance may pull from"
  type        = string
  default     = "credit-risk-api"
}
