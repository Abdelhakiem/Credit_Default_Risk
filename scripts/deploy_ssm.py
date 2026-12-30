#!/usr/bin/env python3
"""Transfer deployment files through SSM Run Command and report completion."""

from __future__ import annotations

import argparse
import base64
import io
import json
import shlex
import tarfile
import time
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

try:
    from .deployment_contract import (
        DEFAULT_ECR_REPOSITORY,
        DEFAULT_REGION,
        image_digest,
        normalize_image_reference,
        parse_release_uri,
        validate_instance_id,
        validate_release_manifest,
    )
except ImportError:
    from deployment_contract import (
        DEFAULT_ECR_REPOSITORY,
        DEFAULT_REGION,
        image_digest,
        normalize_image_reference,
        parse_release_uri,
        validate_instance_id,
        validate_release_manifest,
    )

ROOT = Path(__file__).resolve().parents[1]


def deployment_payload() -> str:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name in (
            "compose.cloud.yml",
            "deploy.sh",
            "deploy_runtime.py",
            "deployment_contract.py",
        ):
            path = (
                ROOT / name if name == "compose.cloud.yml" else ROOT / "scripts" / name
            )
            tar.add(path, arcname=name)
    return base64.b64encode(archive.getvalue()).decode("ascii")


def preflight_candidate(
    ecr: Any,
    s3: Any,
    image_reference: str,
    repository: str,
    release_uri: str,
) -> dict[str, Any]:
    _, repository_name = repository.split("/", maxsplit=1)
    release = parse_release_uri(release_uri)
    image_result = ecr.describe_images(
        repositoryName=repository_name,
        imageIds=[{"imageDigest": image_digest(image_reference)}],
    )
    image_details = image_result.get("imageDetails", [])
    if len(image_details) != 1 or image_details[0].get("imageDigest") != image_digest(
        image_reference
    ):
        raise ValueError("ECR did not confirm the requested image digest")

    response = s3.get_object(
        Bucket=release["bucket"], Key=f"{release['prefix']}/release_manifest.json"
    )
    manifest = json.loads(response["Body"].read())
    return validate_release_manifest(manifest, release)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument(
        "--image", required=True, help="SHA256 digest or exact ECR repository@digest"
    )
    parser.add_argument(
        "--release-uri", required=True, help="Exact approved S3 release URI"
    )
    parser.add_argument("--ecr-repository", default=DEFAULT_ECR_REPOSITORY)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    try:
        validate_instance_id(args.instance_id)
        image_reference = normalize_image_reference(
            args.image, args.ecr_repository, args.region
        )
        release = parse_release_uri(args.release_uri)
    except ValueError as exc:
        parser.error(str(exc))

    ecr = boto3.client("ecr", region_name=args.region)
    s3 = boto3.client("s3", region_name=args.region)
    try:
        manifest = preflight_candidate(
            ecr, s3, image_reference, args.ecr_repository, args.release_uri
        )
    except (BotoCoreError, ClientError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"candidate preflight failed: {exc}")
    print(
        json.dumps(
            {
                "preflight": "PASS",
                "image": image_reference,
                "model_version": release["version"],
                "run_id": release["run_id"],
                "quality_gate_decision": manifest["quality_gate_decision"],
            },
            sort_keys=True,
        )
    )

    payload = deployment_payload()
    remote = "\n".join(
        [
            "set -eu",
            "mkdir -p /opt/credit-risk",
            'INCOMING="$(mktemp -d /opt/credit-risk/.incoming.XXXXXX)"',
            "trap 'rm -rf \"$INCOMING\"' EXIT",
            f"printf '%s' {shlex.quote(payload)} | base64 -d | tar -xz -C \"$INCOMING\"",
            'chmod 0755 "$INCOMING/deploy.sh"',
            (
                '"$INCOMING/deploy.sh" '
                f"{shlex.quote(image_reference)} {shlex.quote(args.release_uri)} "
                f'"$INCOMING/compose.cloud.yml" {shlex.quote(args.ecr_repository)} '
                f"{shlex.quote(args.region)}"
            ),
        ]
    )

    ssm = boto3.client("ssm", region_name=args.region)
    response = ssm.send_command(
        InstanceIds=[args.instance_id],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": [remote], "executionTimeout": [str(args.timeout)]},
        TimeoutSeconds=min(args.timeout, 600),
        Comment="Deploy approved credit-risk inference release",
    )
    command_id = response["Command"]["CommandId"]
    print(f"SSM command: {command_id}")

    terminal = {
        "Success",
        "Cancelled",
        "Canceled",
        "TimedOut",
        "ExecutionTimedOut",
        "DeliveryTimedOut",
        "Failed",
        "Cancelling",
        "Undeliverable",
        "Terminated",
    }
    deadline = time.monotonic() + args.timeout + 120
    while time.monotonic() < deadline:
        try:
            invocation = ssm.get_command_invocation(
                CommandId=command_id,
                InstanceId=args.instance_id,
            )
        except ssm.exceptions.InvocationDoesNotExist:
            time.sleep(3)
            continue
        status = invocation.get("Status", "Pending")
        if status in terminal:
            response_code = invocation.get("ResponseCode")
            print(f"Status: {status} (response_code={response_code})")
            print("--- stdout ---")
            print(invocation.get("StandardOutputContent", ""), end="\n")
            print("--- stderr ---")
            print(invocation.get("StandardErrorContent", ""), end="\n")
            if status != "Success" or response_code != 0:
                return 1
            return 0
        time.sleep(3)

    print(f"SSM command {command_id} did not finish before the local wait timeout")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
