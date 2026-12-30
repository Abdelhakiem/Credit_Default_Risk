variable "aws_region" {
  description = "AWS region for ECR and the serving instance"
  type        = string
  default     = "eu-north-1"
}

variable "aws_account_id" {
  description = "AWS account containing the ECR repository and serving instance"
  type        = string
  default     = "396878495367"
}

variable "github_owner" {
  description = "GitHub repository owner login"
  type        = string
  default     = "Abdelhakiem"
}

variable "github_owner_id" {
  description = "Immutable GitHub owner ID used in this repository's OIDC subject"
  type        = string
  default     = "73353343"
}

variable "github_repository" {
  description = "GitHub repository name"
  type        = string
  default     = "Credit_Default_Risk"
}

variable "github_repository_id" {
  description = "Immutable GitHub repository ID used in this repository's OIDC subject"
  type        = string
  default     = "1431263497"
}

variable "github_oidc_provider_arn" {
  description = "ARN of the existing GitHub OIDC provider. Leave null only when explicitly creating it."
  type        = string
  default     = null
  nullable    = true
}

variable "create_github_oidc_provider" {
  description = "Explicitly create the GitHub OIDC provider after confirming it does not already exist"
  type        = bool
  default     = false
}

variable "github_deploy_environment" {
  description = "Protected GitHub Environment used by manual production deployments"
  type        = string
  default     = "production"
}

variable "ecr_repository_name" {
  description = "Private ECR repository published by GitHub Actions"
  type        = string
  default     = "credit-risk-api"
}

variable "model_bucket_name" {
  description = "S3 bucket containing approved model releases"
  type        = string
  default     = "credit-risk-models-396878495367"
}

variable "serving_instance_id" {
  description = "Existing inference EC2 instance allowed to receive SSM deployments"
  type        = string

  validation {
    condition     = can(regex("^i-[0-9a-f]{8,17}$", var.serving_instance_id))
    error_message = "serving_instance_id must be the exact EC2 instance ID."
  }
}
