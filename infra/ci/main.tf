locals {
  oidc_url = "token.actions.githubusercontent.com"
  repo_sub = "repo:${var.github_owner}@${var.github_owner_id}/${var.github_repository}@${var.github_repository_id}"

  build_subject  = "${local.repo_sub}:ref:refs/heads/main"
  deploy_subject = "${local.repo_sub}:environment:${var.github_deploy_environment}"

  expected_provider_arn = "arn:aws:iam::${var.aws_account_id}:oidc-provider/${local.oidc_url}"
  oidc_provider_arn = var.github_oidc_provider_arn != null ? var.github_oidc_provider_arn : try(
    aws_iam_openid_connect_provider.github[0].arn,
    local.expected_provider_arn
  )

  ecr_repository_arn     = "arn:aws:ecr:${var.aws_region}:${var.aws_account_id}:repository/${var.ecr_repository_name}"
  serving_instance_arn   = "arn:aws:ec2:${var.aws_region}:${var.aws_account_id}:instance/${var.serving_instance_id}"
  run_shell_document_arn = "arn:aws:ssm:${var.aws_region}::document/AWS-RunShellScript"
  model_manifest_arn     = "arn:aws:s3:::${var.model_bucket_name}/releases/credit-default-risk-catboost/v*/release_manifest.json"

  oidc_mode_is_valid = (var.github_oidc_provider_arn != null) != var.create_github_oidc_provider
  existing_provider_is_valid = var.github_oidc_provider_arn == null ? true : try(
    data.aws_iam_openid_connect_provider.github[0].arn == local.expected_provider_arn &&
    replace(data.aws_iam_openid_connect_provider.github[0].url, "https://", "") == local.oidc_url &&
    contains(data.aws_iam_openid_connect_provider.github[0].client_id_list, "sts.amazonaws.com"),
    false
  )
}

# Existing providers remain data sources and are never imported or modified.
# New provider creation requires create_github_oidc_provider=true.
data "aws_iam_openid_connect_provider" "github" {
  count = var.github_oidc_provider_arn == null ? 0 : 1
  arn   = var.github_oidc_provider_arn
}

resource "aws_iam_openid_connect_provider" "github" {
  count = var.create_github_oidc_provider && var.github_oidc_provider_arn == null ? 1 : 0

  url            = "https://${local.oidc_url}"
  client_id_list = ["sts.amazonaws.com"]

  tags = {
    Name = "github-actions-credit-risk"
  }

  lifecycle {
    prevent_destroy = true
  }
}

data "aws_iam_policy_document" "build_trust" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [local.oidc_provider_arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = [local.build_subject]
    }
  }
}

data "aws_iam_policy_document" "deploy_trust" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [local.oidc_provider_arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = [local.deploy_subject]
    }
  }
}

resource "aws_iam_role" "build" {
  name               = "credit-risk-github-build-role"
  assume_role_policy = data.aws_iam_policy_document.build_trust.json

  lifecycle {
    precondition {
      condition     = local.oidc_mode_is_valid && local.existing_provider_is_valid
      error_message = "Choose exactly one OIDC mode and verify any existing provider URL and sts.amazonaws.com audience."
    }
  }
}

data "aws_iam_policy_document" "build_permissions" {
  statement {
    sid       = "GetEcrAuthorizationToken"
    effect    = "Allow"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid    = "PublishAndInspectProjectImage"
    effect = "Allow"
    actions = [
      "ecr:BatchGetImage",
      "ecr:BatchCheckLayerAvailability",
      "ecr:CompleteLayerUpload",
      "ecr:DescribeImages",
      "ecr:InitiateLayerUpload",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    resources = [local.ecr_repository_arn]
  }
}

resource "aws_iam_role_policy" "build_permissions" {
  name   = "credit-risk-github-ecr-publish"
  role   = aws_iam_role.build.id
  policy = data.aws_iam_policy_document.build_permissions.json
}

resource "aws_iam_role" "deploy" {
  name               = "credit-risk-github-deploy-role"
  assume_role_policy = data.aws_iam_policy_document.deploy_trust.json

  lifecycle {
    precondition {
      condition     = local.oidc_mode_is_valid && local.existing_provider_is_valid
      error_message = "Choose exactly one OIDC mode and verify any existing provider URL and sts.amazonaws.com audience."
    }
  }
}

data "aws_iam_policy_document" "deploy_permissions" {
  statement {
    sid    = "SendCommandsToServingInstance"
    effect = "Allow"
    actions = [
      "ssm:SendCommand",
    ]
    resources = [
      local.run_shell_document_arn,
      local.serving_instance_arn,
    ]
  }

  statement {
    sid       = "ReadRunCommandStatus"
    effect    = "Allow"
    actions   = ["ssm:GetCommandInvocation"]
    resources = ["*"]
  }

  statement {
    sid       = "VerifyPublishedImage"
    effect    = "Allow"
    actions   = ["ecr:DescribeImages"]
    resources = [local.ecr_repository_arn]
  }

  statement {
    sid       = "ReadApprovedReleaseManifests"
    effect    = "Allow"
    actions   = ["s3:GetObject"]
    resources = [local.model_manifest_arn]
  }
}

resource "aws_iam_role_policy" "deploy_permissions" {
  name   = "credit-risk-github-ssm-deploy"
  role   = aws_iam_role.deploy.id
  policy = data.aws_iam_policy_document.deploy_permissions.json
}
