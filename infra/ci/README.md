# GitHub Actions roles

This module creates separate ECR build and SSM deployment roles. The repository
was created after GitHub's immutable OIDC subject rollout. Its exact subjects are
the immutable owner and repository IDs followed by the main branch or production
environment.

The existing OIDC provider was not inspected because the local AWS session was
expired. Before planning, run `aws login --profile credit-risk`, then inspect
the provider list and matching provider details:

```bash
aws iam list-open-id-connect-providers --profile credit-risk
aws iam get-open-id-connect-provider \
  --open-id-connect-provider-arn \
  arn:aws:iam::396878495367:oidc-provider/token.actions.githubusercontent.com \
  --profile credit-risk
```

If the provider exists with the expected URL and `sts.amazonaws.com` client ID,
set `github_oidc_provider_arn` to its ARN. Set
`create_github_oidc_provider=true` only after confirming that no
`token.actions.githubusercontent.com` provider already exists.

A local IAM policy review suggested extra `iam:PassRole`, broad S3, and KMS
actions that this deployment path does not use. The Terraform policies omit
those permissions and scope SSM commands to the serving instance. AWS IAM
Access Analyzer validation could not run because the AWS session had expired.
Policy was NOT validated — manual review required before attachment or
Terraform apply.

The production GitHub Environment must be configured in repository settings to
allow deployments from `main`. Add required reviewers if manual approval should
also be enforced. Protect `main` with pull requests and require the `test` job
from the **CI and ECR image** workflow. The workflow includes a main-branch
guard and uses the environment subject in its OIDC trust policy.

Configure these GitHub Actions repository variables after applying this module:

```text
AWS_REGION=eu-north-1
AWS_BUILD_ROLE_ARN=<terraform output build_role_arn>
AWS_DEPLOY_ROLE_ARN=<terraform output deploy_role_arn>
ECR_REPOSITORY=<terraform output from infra/storage api_ecr_repository_uri>
EC2_INSTANCE_ID=<terraform output from infra/serving instance_id>
```

The deployment replaces the container on one EC2 instance. A brief API
interruption can occur during deployment or rollback.
