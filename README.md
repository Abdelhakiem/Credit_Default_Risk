# Credit Default Risk — End-to-end MLOps

A portfolio MLOps project that estimates application default probability with CatBoost. It includes a versioned local training pipeline, MLflow tracking and registry, a manually approved release workflow, an AWS inference deployment workflow, application CI/CD, and local application metrics.

The API consumes **60 engineered features**, not raw application/history tables. It returns a probability, not a lending decision. This is an educational prototype, not a validated banking production system.

> **Cloud status (1 January 2027):** The project’s AWS resources have been torn down. The S3 buckets (including Terraform state), ECR repository, GitHub OIDC provider and roles, and serving VPC/EC2 instance are deleted. The v6 release and its image are no longer available in AWS. The diagrams and cloud instructions below describe the implemented architecture and how it can be recreated; they do not describe a running deployment.

## Reference architecture

```mermaid
flowchart LR
  subgraph Local["Local development and training"]
    D[Raw CSV files] --> P[DVC prepare and featurize]
    P --> T[CatBoost training]
    T --> M[MLflow registry]
    M --- DB[(PostgreSQL)]
    M --- O[(MinIO artifacts)]
    M --> G[Quality gate and manual approval]
    PR[Git and application source]
    PM[Prometheus] --> GF[Grafana]
  end
  subgraph AWS["Former AWS deployment (currently torn down)"]
    S[(S3 approved model releases)]
    DV[(S3 DVC remote)]
    ST[(S3 Terraform state)]
    E[ECR immutable image]
    EC[EC2 / Docker Compose / FastAPI]
    CW[CloudWatch]
    S --> EC
    E --> EC
    EC -. AWS EC2 service metrics .-> CW
  end
  PR --> CI[GitHub Actions CI and deploy]
  CI -->|OIDC build| E
  CI -->|OIDC and SSM Run Command| EC
  G --> S
  D -. planned remote upload .-> DV
  EC -->|SSM tunnel: metrics| PM
```

The design kept MLflow and the Prometheus/Grafana stack on the developer machine. When deployed, EC2 served a pinned application image and a separate approved model bundle from S3; inference did not require the local MLflow server to be online.

## Implemented in the repository

| Area | Implementation and current state |
|---|---|
| ML pipeline | DVC prepare/featurize/train stages, deterministic splits and CatBoost validation/test evaluation are implemented. Raw files remain local; the DVC upload did not complete and its former bucket was deleted. |
| Model lifecycle | Local MLflow integration, lineage, validation quality gate and approved-release publisher are implemented. The previously published v6 S3 release was deleted. |
| Infrastructure and serving | Terraform roots, FastAPI, Docker and SSM deployment code remain. AWS infrastructure was removed; there is no live endpoint, ECR image or model release. |
| CI/CD | GitHub workflows remain. Unit CI can run, but ECR publishing and deployment need the AWS stacks and GitHub variables recreated. |
| Monitoring | Prometheus instrumentation and local Grafana provisioning remain. The monitoring containers and their data volumes were removed; there is no current cloud scrape target. |
| Future work | Continuous training and advanced drift monitoring are conceptual topics, not implemented features. |

## Quick start (local)

Prerequisites: Python 3.12, Git, uv, Docker Engine/Desktop with Compose, and a DVC CLI with S3 support (`uv tool install 'dvc[s3]'`). Training requires the five authorized raw CSVs in `data/raw/`; they are not stored in Git. The DVC remote upload is incomplete, so a fresh checkout cannot yet rely on S3 to restore those files. Cloud operations also need AWS CLI v2, the Session Manager plugin and Terraform.

```bash
git clone https://github.com/Abdelhakiem/Credit_Default_Risk.git
cd Credit_Default_Risk
uv sync --locked --extra dev
uv run --locked ruff check src/credit_default_risk scripts tests
uv run --locked pytest
```

The test configuration enforces a 70% coverage floor. No AWS resources are required for ordinary unit testing.

### Run a model locally

Place `model.cbm` and its matching `manifest.json` in `artifacts/catboost_final/`. `registration.json` is optional and supplies the displayed model version when present. The current API image **does not contain a model**.

```bash
MODEL_SOURCE=local uv run --locked uvicorn credit_default_risk.api.main:app \
  --host 127.0.0.1 --port 8000 --workers 1
```

Or train the model first using [the training and release guide](docs/model-lifecycle.md).

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/metadata
```

Interactive documentation: <http://127.0.0.1:8000/docs>. A `503` from health means a model is not loaded, even if the process is running.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Model readiness |
| GET | `/metadata` | Loaded model version, feature count, threshold |
| POST | `/predict` | Score one feature record |
| POST | `/predict/batch` | Score multiple records |
| GET | `/metrics` | Prometheus exposition |

See [synthetic inference example](docs/inference-example.md) for a complete request. The response includes `default_probability`, `model_version`, `review_flag` and `decision_threshold`. The latter two can both be null when the model has no approved threshold.

## Cloud deployment and monitoring

- Cloud steps require reprovisioning the deleted AWS infrastructure and republishing an approved model release and application image.
- [Infrastructure and deployment runbook](infra/README.MD): AWS authentication, Terraform dependency order, ECR/SSM, GitHub Actions, rollback, stop/start and costs.
- [Model lifecycle](docs/model-lifecycle.md): DVC, MLflow, validation gates and model releases.
- [Local monitoring](monitoring/README.md): secure SSM forwarding, Prometheus and Grafana.
- [Verification and future roadmap](docs/project-status.md): evidence, limitations and deferred work.

## Repository layout

```text
src/credit_default_risk/   Data, features, training, inference, release and metrics
tests/                    Unit and API tests
configs/                  Versioned model parameters and quality gate
data/raw/*.dvc             Raw dataset pointers (not raw data)
dvc.yaml / dvc.lock        Training pipeline and dependency fingerprints
infra/                    Terraform bootstrap, storage, serving and CI stacks
scripts/                  ECR publishing and transactional SSM deployment
.github/workflows/        CI, image publication and manual deployment
compose.yml               Local MLflow, PostgreSQL, MinIO and development API
compose.cloud.yml         AWS inference-only service
compose.monitoring.yml    Local metrics stack
monitoring/                Scrape configuration and Grafana dashboard
reports/                  Historical experiment/evaluation reports
```

## Security and limitations

The former deployment had no public inference endpoint. Cloud access used IAM-authorized SSM sessions, and the EC2 instance had no inbound security-group rules. Short-lived AWS credentials, restricted IAM roles, explicit release approval, artifact checksum verification and immutable ECR tags were part of the deployment design. These resources must be recreated before those controls are active again.

The AWS configuration is tailored to the project owner's account; forks must review account IDs, bucket names, backend keys, repository identity and permissions before provisioning. Do not commit cloud credentials, environment files, Terraform state, raw datasets or model artifacts.

The previous deployment used a single instance and could incur downtime during container replacement. Local monitoring pauses when the laptop or tunnel is offline. Credit-risk fairness, regulatory controls, threshold approval, external validation and production resilience require further work.
