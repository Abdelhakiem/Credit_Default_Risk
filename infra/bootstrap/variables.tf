variable "aws_region" {
  description = "AWS region for the project infrastructure"
  type        = string
  default     = "eu-north-1"
}

variable "aws_account_id" {
  description = "Expected AWS account ID"
  type        = string
  default     = "396878495367"
}

variable "project_name" {
  description = "Project name used for resource naming"
  type        = string
  default     = "credit-risk"
}
