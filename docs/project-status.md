# Project status and roadmap

This is an evidence snapshot dated 2027-01-01. It records the repository implementation and the AWS teardown completed for the ended project; it is not a live service-status page.

## Implemented and observed

| Area | Evidence | Current limit |
|---|---|---|
| Application checks | Ruff and pytest were run during this documentation audit; the results are recorded below. | The suite does not validate AWS services or restore DVC datasets. |
| Training and DVC | The local prepare, featurize and train stages were previously observed to run. DVC metadata and pipeline definitions remain in Git. | The earlier S3 `dvc push` did not finish. Its remote bucket is now deleted, so a clean-checkout pull and remote reproduction are not available. |
| Model lifecycle | CatBoost v6 was previously registered and published to the model-release bucket. | The bucket and release objects were deleted. Local `artifacts/catboost_final/` files remain in this checkout; the local MLflow PostgreSQL/MinIO volumes were removed, so previous run and registry history is gone. |
| AWS infrastructure | Terraform definitions remain for bootstrap, storage, serving and CI. Before teardown, SSM deployment and inference checks were observed to work. | The Terraform state bucket, DVC/model buckets, ECR repository and images, GitHub OIDC provider and roles, serving VPC and EC2 instance have been deleted. There is no live cloud API or remote Terraform state. |
| Monitoring | FastAPI Prometheus instrumentation and local Prometheus/Grafana configuration remain in the repository. | Monitoring containers and persistent volumes were removed. There is no EC2 target for the configured SSM tunnel and no current cloud scrape. |

## Verification from this audit

- Ruff: `./.venv/bin/ruff check src/credit_default_risk scripts tests` passed.
- Pytest: 67 tests passed; total coverage was 72.97%, above the configured 70% floor. Pytest emitted one Starlette deprecation warning about the `httpx` test-client integration.
- Terraform formatting: `terraform fmt -check -recursive infra` passed.
- Docker Compose: `docker compose -f compose.monitoring.yml --env-file .env.monitoring config --quiet` passed.
- All relative Markdown links resolve and all fenced code blocks are balanced. The Mermaid block was reviewed structurally; no Mermaid renderer was available for a rendered check.

No AWS resources were provisioned, deployed or promoted during this documentation audit.

## Pending before cloud workflows can run again

- Recreate the Terraform state bucket first, then storage, serving and CI infrastructure. The storage, serving and CI remote backends cannot initialize while the state bucket is absent.
- Reconfigure GitHub Actions variables from the newly created Terraform outputs and verify the production environment protection.
- Republish an application image and a reviewed model release before using the deployment workflow.
- Recreate the DVC remote, finish uploading its cache, and verify `dvc pull` plus pipeline reproduction in a clean checkout. Do not claim complete remote reproducibility before that succeeds.
- For local MLflow, restart Compose with fresh PostgreSQL and MinIO volumes; historical runs will not return automatically. For local dashboards, provide a live API at the configured Prometheus scrape target or change the scrape target to a local API.

## Future conceptual work

These are design topics only; they are not implemented by the current repository.

| Topic | Future direction |
|---|---|
| Continuous training | Define authorized data triggers, reliable DVC availability, secure tracking/artifact handoff, comparable validation, candidate review and explicit production approval. Training must not automatically promote a model. |
| Advanced drift monitoring | Study privacy-safe feature/score aggregates, a documented reference population, minimum sample sizes, delayed outcomes, calibration/fairness checks and an investigation process. Drift should prompt investigation, not automatic promotion. |
| Production expansion | Consider authentication, HTTPS, private network access, multi-AZ availability and scaling only if the project scope changes. |

This is an educational portfolio prototype, not a validated banking system. Do not use it to make real credit decisions.
