
# AWS infrastructure and deployment runbook

> **Current state (1 January 2027):** This project’s AWS infrastructure has been torn down. The Terraform state bucket, DVC and model buckets, ECR repository, GitHub OIDC provider and roles, serving VPC, and EC2 instance are deleted. The previously published v6 model release and container images are also gone. The Terraform roots and commands below describe recreation; they do not manage currently existing resources. The bootstrap root’s active local state no longer tracks the deleted state bucket. Storage, serving and CI backends cannot initialize until bootstrap recreates it.

The intended serving design uses one EC2 instance in eu-north-1 with no inbound security-group rules. It has outbound HTTPS through a public subnet and Internet Gateway. SSM provides terminal access, remote deployment and port forwarding; it does not remove the instance’s need for network connectivity to AWS services.

## Infrastructure ownership

| Terraform root | Creates/manages when reprovisioned                                                                               | Intended lifetime                                           |
| -------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| bootstrap      | Encrypted, versioned, private Terraform state bucket                                                            | Persistent; local bootstrap state must be backed up securely |
| storage        | Private DVC and model-release S3 buckets, immutable-tag ECR repository                                          | Persistent                                                   |
| serving        | VPC, subnet, Internet Gateway, route, security group, role/profile and AL2023 x86-64 EC2 with encrypted gp3 EBS | On demand                                                    |
| ci             | GitHub OIDC trust and separate ECR build/SSM deployment IAM roles                                               | Persistent, depends on serving instance ID                   |

S3 backends use separate keys and native lockfiles for storage, serving and CI. The bootstrap state is intentionally local. Preserve its state and never commit state, saved plans or credentials.

## Prerequisites and full recreation

Use an authenticated AWS profile with temporary credentials. Verify the caller identity and region first.

```bash
export AWS_PROFILE=credit-risk
export AWS_REGION=eu-north-1
export AWS_DEFAULT_REGION="$AWS_REGION"
aws sts get-caller-identity
terraform version
```

Recreate only if the project is being brought back. The previous remote state was deleted, so the remote roots will initialize as new empty states after bootstrap is recreated; they cannot recover the destroyed resources from state. Review every plan and confirm account `396878495367` and region `eu-north-1` before applying. Apply in order: bootstrap, storage, serving, then CI. For another account/fork, first review all account-specific backend, IAM, S3, ECR, OIDC and deployment-script values.

```bash
terraform -chdir=infra/bootstrap init
terraform -chdir=infra/bootstrap validate
terraform -chdir=infra/bootstrap plan -out=bootstrap.tfplan
# After review only:
terraform -chdir=infra/bootstrap apply bootstrap.tfplan

terraform -chdir=infra/storage init
terraform -chdir=infra/storage plan -out=storage.tfplan
# After review only:
terraform -chdir=infra/storage apply storage.tfplan

terraform -chdir=infra/serving init
terraform -chdir=infra/serving plan -out=serving.tfplan
# After review only:
terraform -chdir=infra/serving apply serving.tfplan
```

CI needs the exact EC2 ID and either an existing OIDC provider ARN or an explicit decision to create the provider. Review `infra/ci/variables.tf` and the trust policy; do not create a duplicate provider. For an existing CI stack, preserve the previously selected OIDC configuration and inputs. A representative new CI plan (when the provider already exists) is:

```bash
export INSTANCE_ID="$(terraform -chdir=infra/serving output -raw instance_id)"
export OIDC_ARN="arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):oidc-provider/token.actions.githubusercontent.com"
terraform -chdir=infra/ci init
terraform -chdir=infra/ci plan \
  -var="serving_instance_id=$INSTANCE_ID" \
  -var="github_oidc_provider_arn=$OIDC_ARN" \
  -out=ci.tfplan
# Apply only after reviewing the entire plan:
terraform -chdir=infra/ci apply ci.tfplan
```

If the provider is absent, review and explicitly set `create_github_oidc_provider=true` instead. The repository uses exact GitHub OIDC subjects including immutable owner/repository IDs. Forks must match the actual issued subject.

## CI/CD configuration after recreation

After the roots are recreated, set GitHub Actions repository/environment variables from the new Terraform outputs, not permanent access keys. The old role ARNs and instance ID no longer exist:

| Variable            | Value                                       |
| ------------------- | ------------------------------------------- |
| AWS_REGION          | eu-north-1                                  |
| AWS_BUILD_ROLE_ARN  | infra/ci output build_role_arn              |
| AWS_DEPLOY_ROLE_ARN | infra/ci output deploy_role_arn             |
| ECR_REPOSITORY      | infra/storage output api_ecr_repository_uri |
| EC2_INSTANCE_ID     | infra/serving output instance_id            |

Configure the `production` GitHub Environment to allow main only and require human approval where available. Environment protection is not established solely by the YAML or Terraform trust subject. The build role publishes to the specific ECR repository. The deployment role preflights approved artifacts and sends SSM commands to the intended instance; the EC2 instance role pulls layers and reads model releases.

The CI workflow runs tests and lint on PRs/main; only a main push publishes an immutable `sha-<full-git-commit>` image. The manually dispatched deploy workflow accepts an exact digest and approved S3 release URI.

## Deploy a newly published approved release

This section applies only after recreation, image publication and model release publication. The historical v6 release URI and old ECR digests cannot be deployed because their storage was deleted.

```bash
export INSTANCE_ID="$(terraform -chdir=infra/serving output -raw instance_id)"
export ECR_REPOSITORY="$(terraform -chdir=infra/storage output -raw api_ecr_repository_uri)"
export MODELS_RELEASE_URL="$(terraform -chdir=infra/storage output -raw models_release_url)"

aws ecr describe-images --repository-name credit-risk-api \
  --query 'imageDetails[].{Tags:imageTags,Digest:imageDigest}' --output table
aws s3 ls "$MODELS_RELEASE_URL/" --recursive
```

Choose the exact successful CI image digest and approved release URI from the results. In GitHub Actions, run **Deploy or roll back inference** from main with `image` and `release_uri` inputs. Alternatively, use an authorized local profile:

```bash
# Replace the two values with previously verified exact references.
IMAGE_DIGEST='sha256:REPLACE_WITH_ACTUAL_DIGEST'
RELEASE_URI='s3://REPLACE_WITH_APPROVED_RELEASE_URI'
uv run --locked python scripts/deploy_ssm.py \
  --instance-id "$INSTANCE_ID" --image "$IMAGE_DIGEST" \
  --release-uri "$RELEASE_URI" --ecr-repository "$ECR_REPOSITORY" \
  --region "$AWS_REGION"
```

The helper preflights ECR and the release manifest, transfers deployment scripts through SSM, waits for the command result and exits nonzero on failure. EC2 downloads and verifies the approved bundle, pulls the exact image, preflights compatibility, switches the container, checks readiness and performs synthetic prediction. A successful deployment records its image/model pair. Model files are mounted read-only from EBS; the image is separate.

## Test and roll back after deployment

```bash
aws ssm start-session --target "$INSTANCE_ID"
# On EC2:
sudo docker ps
sudo docker stats --no-stream
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/metadata
sudo cat /opt/credit-risk/deployments/current.json
sudo cat /opt/credit-risk/deployments/previous.json  # if available
exit
```

For laptop testing, open an SSM port forwarding session (port 9000 must be free; local MinIO uses it):

```bash
aws ssm start-session --target "$INSTANCE_ID" \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8000"],"localPortNumber":["9000"]}'
```

Use another terminal to query http://127.0.0.1:9000/health and /metadata. Follow the [synthetic test](../docs/inference-example.md) with API_PORT=9000. No inbound SSH or public API port is necessary.

For manual rollback, dispatch the same deployment workflow with the previous known-good **image digest and model release URI**. The deployment runtime also attempts to restore the previous healthy pair automatically when a candidate fails after replacement. A failed candidate remains a failed deployment even if rollback succeeds. Rollback is not guaranteed on a first deployment or when prior artifacts are unavailable. Container replacement may cause downtime on this single EC2 instance.

## Pause and resume a recreated instance

For temporary shutdown stop the instance, not Terraform destroy:

```bash
aws ec2 stop-instances --instance-ids "$INSTANCE_ID"
aws ec2 wait instance-stopped --instance-ids "$INSTANCE_ID"
```

Resume:

```bash
aws ec2 start-instances --instance-ids "$INSTANCE_ID"
aws ec2 wait instance-status-ok --instance-ids "$INSTANCE_ID"
aws ssm describe-instance-information \
  --filters "Key=InstanceIds,Values=$INSTANCE_ID" \
  --query 'InstanceInformationList[].PingStatus' --output text
```

Wait for SSM Online before testing. Docker restart policy normally restores the existing container; verify health and redeploy the exact pair if necessary. The public IP may change; SSM uses the instance ID.

The project’s serving resources and storage were already removed. If a future deployment is ended again, review every Terraform destroy plan and empty versioned S3 buckets before deleting them. Retain or deliberately remove data and state according to the project’s data-retention decision; deleting the bootstrap state bucket makes remote Terraform state unrecoverable.

The teardown checks found no project EC2 instance, serving VPC, S3 buckets, ECR repository or deployment IAM roles. Check AWS billing and inventory for any other account resources. After recreation, stopping EC2 does not eliminate all costs: EBS, S3, ECR, requests/transfers and other retained resources can incur charges.
