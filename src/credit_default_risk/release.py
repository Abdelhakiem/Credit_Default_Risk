"""Quality gate and immutable publication for registered CatBoost releases."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from getpass import getuser
from pathlib import Path
from typing import Any

import mlflow
from catboost import CatBoostClassifier

from .config import MLFLOW_TRACKING_URI, MODEL_ALIAS, MODEL_NAME
from .predict import Predictor

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
QUALITY_GATE_PATH = ROOT / "configs" / "quality_gate.json"
SERVING_FILES = ("model.cbm", "manifest.json", "evaluation.json", "registration.json")
VALIDATION_METRICS = (
    "val_average_precision",
    "val_roc_auc",
    "val_brier_score",
    "val_log_loss",
)


@dataclass(frozen=True)
class GateDecision:
    status: str
    reasons: tuple[str, ...]
    metrics: dict[str, float]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_quality_gate(path: Path = QUALITY_GATE_PATH) -> dict[str, float]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {
        "min_relative_ap_improvement",
        "max_absolute_roc_auc_drop",
        "max_relative_brier_increase",
    }
    if not required <= config.keys():
        raise ValueError("Quality gate config is missing required limits")
    values = {key: float(config[key]) for key in required}
    if any(not math.isfinite(value) or value < 0 for value in values.values()):
        raise ValueError("Quality gate limits must be finite and non-negative")
    return values


def fetch_version_and_run(client: Any, model_name: str, version: str):
    registered = client.get_model_version(model_name, str(version))
    if not registered.run_id:
        raise ValueError(f"Model version {version} has no originating run")
    run = client.get_run(registered.run_id)
    return registered, run


def fetch_champion(client: Any, model_name: str, alias: str):
    registered = client.get_model_version_by_alias(model_name, alias)
    if not registered.run_id:
        raise ValueError(
            f"Champion version {registered.version} has no originating run"
        )
    return registered, client.get_run(registered.run_id)


def _finite_metrics(run: Any) -> tuple[dict[str, float], list[str]]:
    metrics = run.data.metrics
    values: dict[str, float] = {}
    errors: list[str] = []
    for key in VALIDATION_METRICS:
        value = metrics.get(key)
        if value is None:
            errors.append(f"missing validation metric: {key}")
            continue
        value = float(value)
        if not math.isfinite(value):
            errors.append(f"non-finite validation metric: {key}")
            continue
        values[key] = value
    return values, errors


def _valid_fingerprint(tags: dict[str, str], key: str) -> bool:
    value = tags.get(key, "")
    return len(value) == 64 and all(
        char in "0123456789abcdef" for char in value.lower()
    )


def compare_validation(
    candidate: Any, champion: Any, limits: dict[str, float], *, bootstrap: bool = False
) -> GateDecision:
    cand, errors = _finite_metrics(candidate)
    if errors:
        return GateDecision("FAIL", tuple(errors), cand)
    ctags, btags = candidate.data.tags, champion.data.tags
    for key in ("validation_ids_sha256", "data_version"):
        if not _valid_fingerprint(ctags, key):
            return GateDecision("FAIL", (f"candidate has invalid {key}",), cand)
    missing_champion_fingerprint = False
    for key in ("validation_ids_sha256", "data_version"):
        if not _valid_fingerprint(btags, key):
            missing_champion_fingerprint = True
        elif ctags[key] != btags[key]:
            return GateDecision(
                "FAIL", (f"incomparable evaluation dataset: {key} differs",), cand
            )
    base, base_errors = _finite_metrics(champion)
    if base_errors or missing_champion_fingerprint:
        reason = "champion has no comparable validation metrics or fingerprints; candidate is a baseline only"
        return GateDecision("BOOTSTRAP_REQUIRED", (reason,), cand)
    ap_gain = (cand["val_average_precision"] - base["val_average_precision"]) / max(
        base["val_average_precision"], 1e-12
    )
    roc_drop = base["val_roc_auc"] - cand["val_roc_auc"]
    brier_increase = (cand["val_brier_score"] - base["val_brier_score"]) / max(
        base["val_brier_score"], 1e-12
    )
    reasons = []
    if ap_gain < limits["min_relative_ap_improvement"]:
        reasons.append("average precision improvement is below the required margin")
    if roc_drop > limits["max_absolute_roc_auc_drop"]:
        reasons.append("ROC-AUC drop exceeds the allowed limit")
    if brier_increase > limits["max_relative_brier_increase"]:
        reasons.append("Brier score increase exceeds the allowed limit")
    return GateDecision("FAIL" if reasons else "PASS", tuple(reasons), cand)


def validate_bundle(directory: Path, version: Any, run: Any) -> dict[str, Path]:
    directory = Path(directory)
    paths = {name: directory / name for name in SERVING_FILES}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise ValueError(f"Serving bundle is missing files: {missing}")
    manifest = json.loads(paths["manifest.json"].read_text(encoding="utf-8"))
    evaluation = json.loads(paths["evaluation.json"].read_text(encoding="utf-8"))
    registration = json.loads(paths["registration.json"].read_text(encoding="utf-8"))
    if str(registration.get("model_version")) != str(version.version):
        raise ValueError("Registration version does not match requested version")
    if (
        registration.get("run_id") != run.info.run_id
        or version.run_id != run.info.run_id
    ):
        raise ValueError("Registration run ID does not match model version")
    if registration.get("model_name") != version.name:
        raise ValueError("Registration model name does not match model version")
    if manifest.get("lineage", {}).get("git_commit") != run.data.tags.get("git_commit"):
        raise ValueError("Manifest lineage does not match originating MLflow run")
    for key in (
        "data_version",
        "validation_ids_sha256",
        "processed_train_sha256",
        "processed_test_sha256",
    ):
        if manifest.get("lineage", {}).get(key) != run.data.tags.get(key):
            raise ValueError(f"Manifest lineage does not match MLflow tag: {key}")
    pointer_hashes = manifest.get("lineage", {}).get("raw_dvc_pointer_hashes", {})
    if len(pointer_hashes) != 5 or any(
        not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value)
        for value in pointer_hashes.values()
    ):
        raise ValueError("Manifest must contain five valid raw DVC pointer hashes")
    model = CatBoostClassifier()
    model.load_model(str(paths["model.cbm"]))
    predictor = Predictor(model, manifest, str(version.version))
    cat_indices = set(model.get_cat_feature_indices())
    expected_cat_indices = {
        manifest["feature_columns"].index(name)
        for name in manifest["categorical_columns"]
    }
    if cat_indices != expected_cat_indices:
        raise ValueError("Model categorical features differ from manifest")
    for key in VALIDATION_METRICS:
        if key not in evaluation or not math.isfinite(float(evaluation[key])):
            raise ValueError(f"Bundle evaluation is missing finite {key}")
        if not math.isclose(
            float(evaluation[key]),
            float(run.data.metrics[key]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(f"Bundle evaluation differs from MLflow metric: {key}")
        if not math.isclose(
            float(evaluation[key]),
            float(run.data.metrics[key]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(f"Bundle evaluation differs from MLflow metric: {key}")
    record = {}
    for name in manifest["feature_columns"]:
        record[name] = (
            "__MISSING__" if name in manifest["categorical_columns"] else None
        )
    predictor.predict_one(record)
    return paths


def _download_bundle(client: Any, run_id: str, target: Path) -> dict[str, Path]:
    target.mkdir(parents=True, exist_ok=True)
    for name in SERVING_FILES:
        client.download_artifacts(run_id, name, dst_path=str(target))
    return {name: target / name for name in SERVING_FILES}


def publish_objects(
    s3: Any, bucket: str, prefix: str, files: dict[str, bytes]
) -> dict[str, str]:
    checksums = {name: sha256_bytes(data) for name, data in files.items()}
    for name, data in files.items():
        key = f"{prefix.rstrip('/')}/{name}"
        try:
            s3.put_object(Bucket=bucket, Key=key, Body=data, IfNoneMatch="*")
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code not in {
                "PreconditionFailed",
                "412",
                "ConditionalRequestConflict",
                "409",
            }:
                raise
            existing = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            if sha256_bytes(existing) != checksums[name]:
                raise ValueError(
                    f"Conflicting immutable release object: s3://{bucket}/{key}"
                ) from exc
        uploaded = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        if sha256_bytes(uploaded) != checksums[name]:
            raise ValueError(f"Checksum verification failed for s3://{bucket}/{key}")
    return checksums


def publish_then_promote(
    s3: Any,
    registry: Any,
    *,
    bucket: str,
    prefix: str,
    files: dict[str, bytes],
    version: Any,
    release_uri: str,
) -> dict[str, str]:
    checksums = publish_objects(s3, bucket, prefix, files)
    registry.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, str(version.version))
    registry.set_model_version_tag(
        MODEL_NAME, str(version.version), "release_s3_uri", release_uri
    )
    return checksums


def _lineage_ok(run: Any) -> tuple[bool, list[str]]:
    tags = run.data.tags
    reasons = []
    if run.info.status != "FINISHED":
        reasons.append("originating MLflow run is not FINISHED")
    commit = tags.get("git_commit", "")
    if len(commit) not in {40, 64} or not re.fullmatch(r"[0-9a-fA-F]+", commit):
        reasons.append("missing or invalid Git commit")
    for key in (
        "data_version",
        "validation_ids_sha256",
        "processed_train_sha256",
        "processed_test_sha256",
    ):
        if not _valid_fingerprint(tags, key):
            reasons.append(f"missing or invalid lineage fingerprint: {key}")
    # if tags.get("git_dirty", "true").lower() != "false":
    #     reasons.append("training source was dirty")
    return not reasons, reasons


def evaluate_version(
    client: Any,
    version: str,
    *,
    model_name: str = MODEL_NAME,
    alias: str = MODEL_ALIAS,
    bootstrap: bool = False,
) -> tuple[GateDecision, Any, Any, Path]:
    candidate_version, candidate_run = fetch_version_and_run(
        client, model_name, version
    )
    if candidate_version.status != "READY":
        return (
            GateDecision("FAIL", ("registered candidate status is not READY",), {}),
            candidate_version,
            candidate_run,
            Path(),
        )
    lineage_valid, lineage_errors = _lineage_ok(candidate_run)
    metrics, metric_errors = _finite_metrics(candidate_run)
    if not lineage_valid or metric_errors:
        return (
            GateDecision("FAIL", tuple(lineage_errors + metric_errors), metrics),
            candidate_version,
            candidate_run,
            Path(),
        )
    try:
        with tempfile.TemporaryDirectory() as temp:
            bundle_dir = Path(temp)
            _download_bundle(client, candidate_run.info.run_id, bundle_dir)
            validate_bundle(bundle_dir, candidate_version, candidate_run)
    except Exception as exc:  # noqa: BLE001 - convert any artifact validation error to a gate failure.
        return (
            GateDecision(
                "FAIL", (f"serving bundle validation failed: {exc}",), metrics
            ),
            candidate_version,
            candidate_run,
            Path(),
        )
    champion_version, champion_run = fetch_champion(client, model_name, alias)
    if champion_version.status != "READY":
        return (
            GateDecision(
                "FAIL", ("champion model version status is not READY",), metrics
            ),
            candidate_version,
            candidate_run,
            Path(),
        )
    if champion_run.info.status != "FINISHED":
        return (
            GateDecision(
                "FAIL", ("champion originating run is not FINISHED",), metrics
            ),
            candidate_version,
            candidate_run,
            Path(),
        )
    decision = compare_validation(
        candidate_run, champion_run, load_quality_gate(), bootstrap=bootstrap
    )
    return decision, candidate_version, candidate_run, Path()


def _release_cli() -> int:
    parser = argparse.ArgumentParser(prog="python -m credit_default_risk.release")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--version", required=True)
    check.add_argument("--bootstrap", action="store_true")
    publish = sub.add_parser("publish")
    publish.add_argument("--version", required=True)
    publish.add_argument("--approve", action="store_true")
    publish.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.MlflowClient()
    decision, version, run, _ = evaluate_version(
        client, args.version, bootstrap=args.bootstrap
    )
    if args.command == "check":
        print(
            json.dumps(
                {"decision": decision.status, "reasons": decision.reasons}, default=list
            )
        )
        return 0 if decision.status == "PASS" else 2
    if not args.approve:
        logger.error("FAIL: publish requires explicit --approve")
        return 2
    if decision.status == "FAIL" or (
        decision.status == "BOOTSTRAP_REQUIRED" and not args.bootstrap
    ):
        logger.error("FAIL: quality gate: %s", "; ".join(decision.reasons))
        return 2
    # Publication is intentionally not run by check; the explicit approved CLI path is the only writer.
    import boto3

    with tempfile.TemporaryDirectory() as temp:
        bundle_dir = Path(temp)
        paths = _download_bundle(client, run.info.run_id, bundle_dir)
        validate_bundle(bundle_dir, version, run)
        files = {name: paths[name].read_bytes() for name in SERVING_FILES}
        manifest = {
            "model_name": MODEL_NAME,
            "model_version": str(version.version),
            "run_id": run.info.run_id,
            "git_commit": run.data.tags["git_commit"],
            "data_version": run.data.tags["data_version"],
            "validation_ids_sha256": run.data.tags["validation_ids_sha256"],
            "processed_train_sha256": run.data.tags["processed_train_sha256"],
            "processed_test_sha256": run.data.tags["processed_test_sha256"],
            "validation_metrics": decision.metrics,
            "quality_gate_decision": decision.status,
            "approval": {
                "approved": True,
                "approved_by": getuser(),
                "bootstrap": args.bootstrap,
            },
            "released_at_utc": datetime.now(UTC).isoformat(),
            "checksums_sha256": {
                name: sha256_bytes(data) for name, data in files.items()
            },
        }
        files["release_manifest.json"] = (
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        ).encode()
        prefix = f"releases/{MODEL_NAME}/v{version.version}-{run.info.run_id}"
        s3 = boto3.client("s3", region_name="eu-north-1")
    uri = f"s3://credit-risk-models-396878495367/{prefix}/"
    checksums = publish_then_promote(
        s3,
        client,
        bucket="credit-risk-models-396878495367",
        prefix=prefix,
        files=files,
        version=version,
        release_uri=uri,
    )
    print(
        json.dumps(
            {"decision": decision.status, "release_uri": uri, "checksums": checksums}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_release_cli())
