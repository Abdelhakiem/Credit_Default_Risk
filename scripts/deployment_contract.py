"""Shared validation for exact ECR images and approved model releases."""

from __future__ import annotations

import re
from typing import Any

ACCOUNT_ID = "396878495367"
DEFAULT_REGION = "eu-north-1"
DEFAULT_ECR_REPOSITORY = "396878495367.dkr.ecr.eu-north-1.amazonaws.com/credit-risk-api"
MODEL_BUCKET = "credit-risk-models-396878495367"
MODEL_NAME = "credit-default-risk-catboost"
SERVING_FILES = frozenset(
    {"model.cbm", "manifest.json", "evaluation.json", "registration.json"}
)


def validate_ecr_repository(repository: str, region: str) -> tuple[str, str]:
    expected = (
        rf"^{ACCOUNT_ID}\.dkr\.ecr\.{re.escape(region)}\.amazonaws\.com/"
        r"credit-risk-api$"
    )
    if region != DEFAULT_REGION or not re.fullmatch(expected, repository):
        raise ValueError("ECR repository must be the configured credit-risk-api URI")
    return repository.split("/", maxsplit=1)[0], "credit-risk-api"


def normalize_image_reference(image: str, repository: str, region: str) -> str:
    validate_ecr_repository(repository, region)
    digest_pattern = r"sha256:[0-9a-f]{64}"
    if re.fullmatch(digest_pattern, image):
        return f"{repository}@{image}"
    if re.fullmatch(rf"{re.escape(repository)}@{digest_pattern}", image):
        return image
    raise ValueError(
        "Image must be a SHA256 digest or exact repository@sha256 reference"
    )


def image_digest(image_reference: str) -> str:
    return image_reference.rsplit("@", maxsplit=1)[1]


def validate_instance_id(instance_id: str) -> str:
    if not re.fullmatch(r"i-[0-9a-f]{8,17}", instance_id):
        raise ValueError("Instance ID must be an exact EC2 instance ID")
    return instance_id


def parse_release_uri(uri: str) -> dict[str, str]:
    match = re.fullmatch(
        rf"s3://{re.escape(MODEL_BUCKET)}/releases/{MODEL_NAME}/"
        r"v(?P<version>[0-9]+)-(?P<run_id>[0-9a-f]{32})/?",
        uri,
    )
    if match is None:
        raise ValueError("Release URI must identify one exact approved model release")
    return {
        "bucket": MODEL_BUCKET,
        "prefix": f"releases/{MODEL_NAME}/v{match['version']}-{match['run_id']}",
        "version": match["version"],
        "run_id": match["run_id"],
    }


def validate_release_uri(uri: str) -> str:
    parse_release_uri(uri)
    return uri


def validate_release_manifest(
    manifest: dict[str, Any], release: dict[str, str]
) -> dict[str, Any]:
    if manifest.get("model_name") != MODEL_NAME:
        raise ValueError("Release manifest has an unexpected model name")
    if str(manifest.get("model_version")) != release["version"]:
        raise ValueError("Release manifest version does not match the URI")
    if manifest.get("run_id") != release["run_id"]:
        raise ValueError("Release manifest run ID does not match the URI")
    approval = manifest.get("approval")
    if not isinstance(approval, dict) or approval.get("approved") is not True:
        raise ValueError("Model release is not explicitly approved")
    if manifest.get("quality_gate_decision") not in {"PASS", "BOOTSTRAP_REQUIRED"}:
        raise ValueError("Model release has an unsupported quality gate decision")

    checksums = manifest.get("checksums_sha256")
    if not isinstance(checksums, dict) or set(checksums) != SERVING_FILES:
        raise ValueError("Release manifest must list exactly the four serving files")
    if any(
        not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
        for value in checksums.values()
    ):
        raise ValueError("Release manifest contains an invalid SHA256 checksum")
    return manifest


def validate_registration(
    registration: dict[str, Any], release: dict[str, str]
) -> dict[str, Any]:
    if registration.get("model_name") != MODEL_NAME:
        raise ValueError("registration.json has an unexpected model name")
    if str(registration.get("model_version")) != release["version"]:
        raise ValueError("registration.json version does not match the URI")
    if registration.get("run_id") != release["run_id"]:
        raise ValueError("registration.json run ID does not match the URI")
    return registration
