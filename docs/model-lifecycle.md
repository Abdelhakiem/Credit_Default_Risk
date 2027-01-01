# Model lifecycle and reproducibility

> **Current state:** AWS teardown removed the DVC, model-release and Terraform-state buckets, ECR repository, GitHub OIDC roles, and serving instance. The historical v6 release URI is no longer available. The previous local Compose PostgreSQL/MinIO volumes were removed too, so restarting the stack creates an empty MLflow registry and artifact store. A local serving bundle remains under `artifacts/catboost_final/` in this checkout. Commands that use S3 or MLflow history are setup/recreation guidance until those services are provisioned and populated again.

## Local training infrastructure

The local Compose stack uses PostgreSQL for MLflow metadata and MinIO for MLflow artifacts. The MLflow host port is **5001**, although the code and sample environment default to 5000. Set it explicitly.

```bash
cp -n .env.example .env
# Edit .env: choose strong local credentials and MLFLOW_TRACKING_URI=http://localhost:5001
docker compose up -d mlflow
docker compose ps
export MLFLOW_TRACKING_URI=http://localhost:5001
uv sync --locked --extra dev
```

Open MLflow at <http://localhost:5001> and MinIO console at <http://localhost:9001>. The MinIO API uses host port 9000; it is distinct from AWS S3. Local Compose publishes ports without loopback restriction; use a trusted development network and do not expose these services to the internet. Since the previous Compose volumes were deleted, the restarted MLflow instance has no earlier runs or registered models.

## DVC pipeline

Install the DVC CLI separately from the application environment if needed; DVC is not a project dependency. For example:

```bash
uv tool install 'dvc[s3]'
```

The required raw files are `applications.csv`, `bureau.csv`, `credit_card_balance.csv`, `installments_payments.csv` and `previous_application.csv` in `data/raw/`. Obtain authorized source data independently. Archived and duplicate files are excluded.

```bash
dvc remote list
dvc status
dvc dag
dvc repro train
dvc metrics show
```

`prepare` writes interim train/test Parquet; `featurize` writes processed splits; `train` fits CatBoost, evaluates the validation and held-out test sets, and registers a model version. Repeating unchanged stages skips work. Training artifacts and MLflow registrations have side effects and are not reconstructed by DVC cache restoration alone. To deliberately rerun training, use `dvc repro -f train --single-item` only after confirming upstream outputs are current.

The local DVC commands above need the authorized raw files and local outputs/cache. They do not restore missing data from S3. The repository still has DVC remote configuration, but its S3 bucket was deleted during teardown. Before any push or pull, recreate the storage infrastructure and verify that the resulting remote is the intended bucket. The earlier bulk `dvc push` did not complete because of slow/failed transfers, so complete remote dataset availability was never established. After reprovisioning and signing in with the recreated project profile, upload and verify:

```bash
export AWS_PROFILE=credit-risk
export AWS_REGION=eu-north-1
dvc push -r storage -j 3
dvc status -c -r storage
```

Then test `dvc pull` in a separate clean checkout of the matching Git commit. Git alone restores code and DVC metadata, not the dataset. Remote reproducibility remains unverified until a clean checkout can pull all required data and reproduce the pipeline. Noncached model outputs need retraining or access to a newly populated MLflow/release store.

## Training and lineage

Versioned JSON training settings, `uv.lock`, source code and DVC hashes describe the training inputs. The run and model manifest record the Git commit, dirty-tree flag, data fingerprint, raw pointer hashes, processed data fingerprints and validation ID fingerprint. Use a clean committed checkout for meaningful reproducibility. The current release gate validates commit and data fingerprints but **does not reject a dirty training tree**; `git_dirty` is recorded for review.

The current training configuration splits 15% held-out test data, then 20% of the development data for validation. Validation is used for quality comparisons; the held-out test must not become a repeatedly tuned selection set.

## Model release quality gate

The registry name is `credit-default-risk-catboost` and the serving alias is `champion`. A registered candidate is not automatically approved or deployed.

| Gate setting | Requirement |
|---|---|
| Average precision | At least 2% relative improvement over comparable champion |
| ROC-AUC | No more than 0.01 absolute drop |
| Brier score | No more than 5% relative increase |
| Data evaluation | Matching data and validation ID fingerprints |
| Artifact integrity | Finished run, ready model, matching lineage and finite metrics, compatible artifact schema and successful synthetic inference |

The gate can require an explicit bootstrap baseline when the existing champion lacks comparable metrics/fingerprints. A bootstrap is not evidence of superiority. A candidate with mismatched data fingerprints is rejected, including when bootstrap is requested. Future automated training must compare candidates on a shared evaluation dataset.

```bash
export MODEL_VERSION='<registered-candidate-version>'
uv run --locked python -m credit_default_risk.release check --version "$MODEL_VERSION"
```

For a new approved candidate only, after reviewing the decision:

```bash
uv run --locked python -m credit_default_risk.release publish \
  --version "$MODEL_VERSION" --approve
```

`check` is read-only and returns exit code 2 for `FAIL` or `BOOTSTRAP_REQUIRED`; `check --bootstrap` still reports `BOOTSTRAP_REQUIRED`. If the current champion has no comparable baseline, review the candidate and baseline decision manually, then publish the candidate as a new baseline with `publish --bootstrap --approve`. Bootstrap still validates candidate status, originating run, lineage fingerprints, metrics and serving artifacts, but it does not claim that the candidate outperforms the existing champion. For a normal `PASS`, publish with `--approve` and omit `--bootstrap`. Do not republish an already completed release merely to run a demo.

The explicit bootstrap publication command is:

```bash
uv run --locked python -m credit_default_risk.release publish \
  --version "$MODEL_VERSION" --bootstrap --approve
```

The publisher retrieves serving files from the originating MLflow run, validates them, writes using conditional S3 creation, verifies SHA-256 checksums and updates the champion alias only after successful publication. The release is identified by `releases/<model>/v<version>-<run-id>/` and contains:

- model.cbm
- manifest.json
- evaluation.json
- registration.json
- release_manifest.json (approval, lineage and SHA-256 checksums)

S3 release immutability is enforced by the publisher's conditional writes; the bucket is not an Object Lock/WORM store. Cloud deployment consumes the explicit S3 release URI, not the mutable MLflow alias. Changing the alias does not automatically change EC2.

The publisher currently targets this project's specific AWS bucket and region. Its expected bucket no longer exists; publication will fail until storage is recreated. Forks must review those settings before publication.
