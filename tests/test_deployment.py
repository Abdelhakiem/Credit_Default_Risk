import io
import json

import pytest

from scripts.deploy_runtime import DeploymentFailure, run_deployment_transaction
from scripts.deploy_ssm import preflight_candidate
from scripts.deployment_contract import (
    DEFAULT_ECR_REPOSITORY,
    normalize_image_reference,
    parse_release_uri,
    validate_instance_id,
    validate_registration,
    validate_release_manifest,
)

IMAGE_DIGEST = f"sha256:{'a' * 64}"
IMAGE_REFERENCE = f"{DEFAULT_ECR_REPOSITORY}@{IMAGE_DIGEST}"
RELEASE_URI = (
    "s3://credit-risk-models-396878495367/releases/"
    "credit-default-risk-catboost/v6-05bebef1a7514285a54c5dd1097b3564/"
)
MANIFEST = {
    "model_name": "credit-default-risk-catboost",
    "model_version": "6",
    "run_id": "05bebef1a7514285a54c5dd1097b3564",
    "approval": {"approved": True},
    "quality_gate_decision": "PASS",
    "checksums_sha256": {
        name: "b" * 64
        for name in (
            "model.cbm",
            "manifest.json",
            "evaluation.json",
            "registration.json",
        )
    },
}


def test_exact_image_digest_and_reference_are_accepted():
    assert (
        normalize_image_reference(IMAGE_DIGEST, DEFAULT_ECR_REPOSITORY, "eu-north-1")
        == IMAGE_REFERENCE
    )
    assert (
        normalize_image_reference(IMAGE_REFERENCE, DEFAULT_ECR_REPOSITORY, "eu-north-1")
        == IMAGE_REFERENCE
    )


@pytest.mark.parametrize(
    "image",
    [
        "latest",
        f"{DEFAULT_ECR_REPOSITORY}:latest",
        f"{DEFAULT_ECR_REPOSITORY}@sha256:bad",
    ],
)
def test_tagged_or_malformed_images_are_rejected(image):
    with pytest.raises(ValueError):
        normalize_image_reference(image, DEFAULT_ECR_REPOSITORY, "eu-north-1")


def test_release_uri_and_approved_manifest_are_checked():
    release = parse_release_uri(RELEASE_URI)
    assert release["version"] == "6"
    assert release["run_id"] == "05bebef1a7514285a54c5dd1097b3564"
    assert validate_release_manifest(MANIFEST, release) is MANIFEST


def test_unapproved_or_mismatched_release_is_rejected():
    release = parse_release_uri(RELEASE_URI)
    unapproved = {**MANIFEST, "approval": {"approved": False}}
    with pytest.raises(ValueError, match="not explicitly approved"):
        validate_release_manifest(unapproved, release)
    mismatched = {**MANIFEST, "run_id": "0" * 32}
    with pytest.raises(ValueError, match="run ID"):
        validate_release_manifest(mismatched, release)


def test_registration_identity_is_checked():
    release = parse_release_uri(RELEASE_URI)
    registration = {
        "model_name": "credit-default-risk-catboost",
        "model_version": "6",
        "run_id": "05bebef1a7514285a54c5dd1097b3564",
    }
    assert validate_registration(registration, release) is registration
    with pytest.raises(ValueError, match="model name"):
        validate_registration({**registration, "model_name": "other"}, release)


def test_instance_id_is_exact():
    assert validate_instance_id("i-0123456789abcdef0") == "i-0123456789abcdef0"
    with pytest.raises(ValueError):
        validate_instance_id("i-1234; echo unsafe")


def test_preflight_checks_ecr_digest_and_s3_approval_manifest():
    class FakeEcr:
        def describe_images(self, **kwargs):
            assert kwargs["repositoryName"] == "credit-risk-api"
            assert kwargs["imageIds"] == [{"imageDigest": IMAGE_DIGEST}]
            return {"imageDetails": [{"imageDigest": IMAGE_DIGEST}]}

    class FakeS3:
        def get_object(self, **kwargs):
            assert kwargs["Bucket"] == "credit-risk-models-396878495367"
            assert kwargs["Key"].endswith("release_manifest.json")
            return {"Body": io.BytesIO(json.dumps(MANIFEST).encode())}

    result = preflight_candidate(
        FakeEcr(), FakeS3(), IMAGE_REFERENCE, DEFAULT_ECR_REPOSITORY, RELEASE_URI
    )
    assert result["approval"]["approved"] is True


def test_success_records_candidate_after_health_and_smoke():
    calls = []
    previous = {"image_ref": "previous"}
    candidate = {"image_ref": "candidate"}

    run_deployment_transaction(
        previous=previous,
        candidate=candidate,
        start_candidate=lambda: calls.append("start"),
        candidate_is_active=lambda: False,
        check_ready=lambda record: calls.append(f"ready:{record['image_ref']}"),
        smoke_test=lambda record: calls.append(f"smoke:{record['image_ref']}"),
        restore_previous=lambda record: calls.append(f"restore:{record['image_ref']}"),
        commit_candidate=lambda new, old: calls.append(f"commit:{new['image_ref']}"),
        record_restored_previous=lambda record: calls.append("record-restore"),
    )
    assert calls == ["start", "ready:candidate", "smoke:candidate", "commit:candidate"]


def test_failure_after_container_replacement_restores_previous_deployment():
    calls = []
    previous = {"image_ref": "previous"}
    candidate = {"image_ref": "candidate"}

    def smoke_test(record):
        calls.append(f"smoke:{record['image_ref']}")
        if record["image_ref"] == "candidate":
            raise RuntimeError("synthetic inference failed")

    with pytest.raises(DeploymentFailure, match="rollback succeeded"):
        run_deployment_transaction(
            previous=previous,
            candidate=candidate,
            start_candidate=lambda: calls.append("start-candidate"),
            candidate_is_active=lambda: True,
            check_ready=lambda record: calls.append(f"ready:{record['image_ref']}"),
            smoke_test=smoke_test,
            restore_previous=lambda record: calls.append(
                f"restore:{record['image_ref']}"
            ),
            commit_candidate=lambda new, old: calls.append("commit-candidate"),
            record_restored_previous=lambda record: calls.append(
                f"record:{record['image_ref']}"
            ),
        )

    assert calls == [
        "start-candidate",
        "ready:candidate",
        "smoke:candidate",
        "restore:previous",
        "ready:previous",
        "smoke:previous",
        "record:previous",
    ]


def test_failure_before_container_replacement_leaves_previous_untouched():
    calls = []

    def fail_before_switch():
        raise RuntimeError("compose config rejected")

    with pytest.raises(DeploymentFailure, match="before container replacement"):
        run_deployment_transaction(
            previous={"image_ref": "previous"},
            candidate={"image_ref": "candidate"},
            start_candidate=fail_before_switch,
            candidate_is_active=lambda: False,
            check_ready=lambda record: calls.append("ready"),
            smoke_test=lambda record: calls.append("smoke"),
            restore_previous=lambda record: calls.append("restore"),
            commit_candidate=lambda new, old: calls.append("commit"),
            record_restored_previous=lambda record: calls.append("record"),
        )
    assert calls == []
