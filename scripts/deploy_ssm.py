#!/usr/bin/env python3
"""Transfer deployment files through SSM Run Command and report completion."""

from __future__ import annotations

import argparse
import base64
import io
import shlex
import tarfile
import time
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]


def deployment_payload() -> str:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        tar.add(ROOT / "compose.cloud.yml", arcname="compose.cloud.yml")
        tar.add(ROOT / "scripts" / "deploy.sh", arcname="deploy.sh")
    return base64.b64encode(archive.getvalue()).decode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument(
        "--image", required=True, help="Exact ECR image digest reference"
    )
    parser.add_argument(
        "--release-uri", required=True, help="Exact approved S3 release URI"
    )
    parser.add_argument("--region", default="eu-north-1")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    payload = deployment_payload()
    remote = "\n".join(
        [
            "set -eu",
            "mkdir -p /opt/credit-risk",
            f"printf '%s' {shlex.quote(payload)} | base64 -d | tar -xz -C /opt/credit-risk",
            "chmod 0755 /opt/credit-risk/deploy.sh",
            (
                "exec /opt/credit-risk/deploy.sh "
                f"{shlex.quote(args.image)} {shlex.quote(args.release_uri)}"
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
