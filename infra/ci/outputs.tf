output "github_oidc_provider_arn" {
  description = "Existing or explicitly created GitHub OIDC provider ARN"
  value       = local.oidc_provider_arn
}

output "build_role_arn" {
  description = "Role assumed by main-branch CI to publish an immutable ECR image"
  value       = aws_iam_role.build.arn
}

output "deploy_role_arn" {
  description = "Role assumed by protected production dispatch to run SSM deployment"
  value       = aws_iam_role.deploy.arn
}

output "build_oidc_subject" {
  description = "Exact OIDC subject allowed to assume the build role"
  value       = local.build_subject
}

output "deploy_oidc_subject" {
  description = "Exact OIDC subject allowed to assume the deployment role"
  value       = local.deploy_subject
}
