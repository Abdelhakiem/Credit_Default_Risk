"""Validate, switch, health-check, and roll back an inference deployment."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Amazon Linux 2023's system Python is 3.9; datetime.UTC requires Python 3.11.
_UTC = timezone.utc  # noqa: UP017

try:
    from .deployment_contract import (
        DEFAULT_REGION,
        MODEL_NAME,
        SERVING_FILES,
        image_digest,
        normalize_image_reference,
        parse_release_uri,
        validate_registration,
        validate_release_manifest,
    )
except ImportError:
    from deployment_contract import (
        DEFAULT_REGION,
        MODEL_NAME,
        SERVING_FILES,
        image_digest,
        normalize_image_reference,
        parse_release_uri,
        validate_registration,
        validate_release_manifest,
    )


class DeploymentFailure(RuntimeError):
    """Raised when deployment fails, including the result of rollback."""


def run_deployment_transaction(
    *,
    previous: dict[str, Any] | None,
    candidate: dict[str, Any],
    start_candidate: Callable[[], None],
    candidate_is_active: Callable[[], bool],
    check_ready: Callable[[dict[str, Any]], None],
    smoke_test: Callable[[dict[str, Any]], None],
    restore_previous: Callable[[dict[str, Any]], None],
    commit_candidate: Callable[[dict[str, Any], dict[str, Any] | None], None],
    record_restored_previous: Callable[[dict[str, Any]], None],
) -> None:
    """Switch to a candidate and restore the prior deployment after failure."""
    switched = False
    try:
        try:
            start_candidate()
            switched = True
        except (RuntimeError, ValueError, OSError) as start_error:
            try:
                switched = candidate_is_active()
            except (RuntimeError, ValueError, OSError):
                switched = previous is not None
            if not switched:
                raise DeploymentFailure(
                    "candidate failed before container replacement; existing service remains active"
                ) from start_error
            raise

        check_ready(candidate)
        smoke_test(candidate)
        commit_candidate(candidate, previous)
    except (RuntimeError, ValueError, OSError) as candidate_error:
        if not switched:
            raise DeploymentFailure(
                "candidate failed before container replacement; existing service remains active"
            ) from candidate_error
        if previous is None:
            raise DeploymentFailure(
                "candidate failed after replacement and no previous deployment is available"
            ) from candidate_error
        try:
            restore_previous(previous)
            check_ready(previous)
            smoke_test(previous)
            record_restored_previous(previous)
        except (RuntimeError, ValueError, OSError) as rollback_error:
            raise DeploymentFailure(
                f"candidate failed after replacement and rollback failed: {rollback_error}"
            ) from candidate_error
        raise DeploymentFailure(
            f"candidate failed after replacement and rollback succeeded: {candidate_error}"
        ) from candidate_error


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.chmod(temporary, 0o644)
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


class DeploymentRuntime:
    def __init__(
        self,
        root: Path,
        ecr_repository: str,
        region: str,
        command: Callable[..., str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.root = root
        self.ecr_repository = ecr_repository
        self.region = region
        self.registry, self.repository_name = ecr_repository.split("/", maxsplit=1)
        self.command = command or self._run_command
        self.sleep = sleep
        self.deployments_dir = root / "deployments"
        self.releases_dir = root / "releases" / MODEL_NAME

    @staticmethod
    def _run_command(
        argv: list[str],
        *,
        input_text: str | None = None,
        env: dict[str, str] | None = None,
        check: bool = True,
    ) -> str:
        process = subprocess.run(
            argv,
            input=input_text,
            capture_output=True,
            text=True,
            env={**os.environ, **(env or {})},
            check=False,
        )
        if check and process.returncode:
            raise RuntimeError(
                f"Command failed ({process.returncode}): {argv[0]} {argv[1:]}\n"
                f"{process.stderr.strip()}"
            )
        return process.stdout.strip()

    def _compose(
        self, record: dict[str, Any], args: list[str], check: bool = True
    ) -> str:
        return self.command(
            [
                "docker",
                "compose",
                "-p",
                "credit-risk",
                "-f",
                record["compose_file"],
                *args,
            ],
            env={
                "INFERENCE_IMAGE": record["image_ref"],
                "MODEL_DIR": record["model_dir"],
            },
            check=check,
        )

    def _download_release(self, release_uri: str) -> tuple[Path, dict[str, Any]]:
        release = parse_release_uri(release_uri)
        self.releases_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=self.releases_dir))
        try:
            self.command(
                [
                    "aws",
                    "s3",
                    "cp",
                    "--only-show-errors",
                    f"{release_uri.rstrip('/')}/release_manifest.json",
                    str(staging / "release_manifest.json"),
                ]
            )
            manifest = validate_release_manifest(
                _read_json(staging / "release_manifest.json"), release
            )
            for filename in sorted(SERVING_FILES):
                self.command(
                    [
                        "aws",
                        "s3",
                        "cp",
                        "--only-show-errors",
                        f"{release_uri.rstrip('/')}/{filename}",
                        str(staging / filename),
                    ]
                )

            actual = {path.name for path in staging.iterdir() if path.is_file()}
            expected = set(SERVING_FILES) | {"release_manifest.json"}
            if actual != expected:
                raise ValueError(
                    "Downloaded model bundle has missing or unexpected files"
                )
            for filename, expected_hash in manifest["checksums_sha256"].items():
                digest = hashlib.sha256((staging / filename).read_bytes()).hexdigest()
                if digest != expected_hash:
                    raise ValueError(f"SHA256 mismatch for {filename}")

            validate_registration(_read_json(staging / "registration.json"), release)

            target = self.releases_dir / f"v{release['version']}-{release['run_id']}"
            if target.exists():
                target_files = {
                    path.name for path in target.iterdir() if path.is_file()
                }
                if target_files != expected:
                    raise ValueError("Existing version directory has unexpected files")
                for filename in expected:
                    if (staging / filename).read_bytes() != (
                        target / filename
                    ).read_bytes():
                        raise ValueError(
                            f"Existing version directory conflicts at {filename}"
                        )
                shutil.rmtree(staging)
            else:
                for path in staging.iterdir():
                    os.chmod(path, 0o444)
                os.chmod(staging, 0o555)
                staging.replace(target)
            return target, manifest
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise

    def _login_and_pull(self, image_ref: str) -> None:
        password = self.command(
            ["aws", "ecr", "get-login-password", "--region", self.region]
        )
        self.command(
            [
                "docker",
                "login",
                "--username",
                "AWS",
                "--password-stdin",
                self.registry,
            ],
            input_text=password,
        )
        self.command(["docker", "pull", image_ref])
        architecture = self.command(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Os}}/{{.Architecture}}",
                image_ref,
            ]
        )
        if architecture != "linux/amd64":
            raise ValueError(
                f"Inference image has incompatible platform {architecture}"
            )

    def _preflight_model(self, image_ref: str, model_dir: Path) -> None:
        self.command(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--mount",
                f"type=bind,source={model_dir},target=/app/models,readonly",
                "--entrypoint",
                "python",
                image_ref,
                "-c",
                "from credit_default_risk.predict import Predictor; Predictor.from_artifacts('/app/models')",
            ]
        )

    def _discover_running_deployment(self, compose_file: Path) -> dict[str, Any] | None:
        container_id = self.command(
            [
                "docker",
                "ps",
                "-q",
                "--filter",
                "label=com.docker.compose.project=credit-risk",
                "--filter",
                "label=com.docker.compose.service=inference",
            ],
            check=False,
        )
        if not container_id:
            return None
        inspected = json.loads(self.command(["docker", "inspect", container_id]))[0]
        image_ref = inspected.get("Config", {}).get("Image", "")
        try:
            image_ref = normalize_image_reference(
                image_ref, self.ecr_repository, self.region
            )
        except ValueError:
            image_id = inspected.get("Image", "")
            repo_digests = json.loads(
                self.command(
                    [
                        "docker",
                        "image",
                        "inspect",
                        "--format",
                        "{{json .RepoDigests}}",
                        image_id,
                    ]
                )
            )
            image_ref = next(
                (
                    item
                    for item in repo_digests
                    if item.startswith(f"{self.ecr_repository}@sha256:")
                ),
                "",
            )
            image_ref = normalize_image_reference(
                image_ref, self.ecr_repository, self.region
            )

        model_dir = next(
            (
                mount["Source"]
                for mount in inspected.get("Mounts", [])
                if mount.get("Destination") == "/app/models"
            ),
            "",
        )
        if not model_dir:
            raise ValueError("Running container has no /app/models bind mount")
        registration = _read_json(Path(model_dir) / "registration.json")
        version = str(registration.get("model_version", ""))
        run_id = str(registration.get("run_id", ""))
        release_uri = (
            f"s3://credit-risk-models-396878495367/releases/{MODEL_NAME}/"
            f"v{version}-{run_id}/"
        )
        release = parse_release_uri(release_uri)
        validate_registration(registration, release)
        compose_file = compose_file.resolve()
        if not compose_file.is_file():
            raise ValueError(
                "Current Compose configuration is unavailable for rollback"
            )
        return {
            "image_ref": image_ref,
            "release_uri": release_uri,
            "model_dir": str(Path(model_dir).resolve()),
            "compose_file": str(compose_file),
            "model_version": release["version"],
            "run_id": release["run_id"],
            "deployed_at_utc": datetime.now(_UTC).isoformat(),
        }

    def _read_previous(self, compose_file: Path) -> dict[str, Any] | None:
        current_path = self.deployments_dir / "current.json"
        if current_path.is_file():
            current = _read_json(current_path)
            for key in ("image_ref", "release_uri", "model_dir", "compose_file"):
                if not current.get(key):
                    raise ValueError(f"Current deployment record is missing {key}")
            if (
                not Path(current["model_dir"]).is_dir()
                or not Path(current["compose_file"]).is_file()
            ):
                raise ValueError("Current deployment record points to missing files")
            return current
        return self._discover_running_deployment(self.root / "compose.cloud.yml")

    def _candidate_is_active(self, record: dict[str, Any]) -> bool:
        try:
            container_id = self._compose(record, ["ps", "-q", "inference"], check=False)
            if not container_id:
                return False
            image_ref = self.command(
                ["docker", "inspect", "--format", "{{.Config.Image}}", container_id],
                check=False,
            )
            return image_ref == record["image_ref"]
        except (RuntimeError, ValueError, OSError, KeyError):
            return False

    @staticmethod
    def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if payload is None else {"Content-Type": "application/json"}
        request = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(request, timeout=3) as response:
            return json.loads(response.read())

    def _wait_ready(self, record: dict[str, Any]) -> None:
        last_error: Exception | None = None
        for _ in range(60):
            try:
                response = self._http_json("http://127.0.0.1:8000/health")
                if response.get("status") == "ready":
                    return
                last_error = RuntimeError("health endpoint returned an unexpected body")
            except (OSError, ValueError, urllib.error.URLError) as exc:
                last_error = exc
            self.sleep(5)
        raise RuntimeError(f"inference health check did not pass: {last_error}")

    def _smoke_test(self, record: dict[str, Any]) -> None:
        manifest = _read_json(Path(record["model_dir"]) / "manifest.json")
        columns = manifest.get("feature_columns")
        if (
            not isinstance(columns, list)
            or not columns
            or not all(isinstance(column, str) for column in columns)
        ):
            raise ValueError("Model manifest has no usable feature schema")
        features = dict.fromkeys(columns)
        result = self._http_json(
            "http://127.0.0.1:8000/predict", {"features": features}
        )
        probability = result.get("default_probability")
        if (
            not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError("Synthetic inference returned an invalid probability")
        if str(result.get("model_version")) != str(record["model_version"]):
            raise ValueError("Synthetic inference returned the wrong model version")

    def _persist_success(
        self, candidate: dict[str, Any], previous: dict[str, Any] | None
    ) -> None:
        self.deployments_dir.mkdir(parents=True, exist_ok=True)
        if previous is not None:
            _atomic_json(self.deployments_dir / "previous.json", previous)
        _atomic_json(self.deployments_dir / "current.json", candidate)

    def _persist_restored_previous(self, previous: dict[str, Any]) -> None:
        current_path = self.deployments_dir / "current.json"
        if not current_path.exists():
            self.deployments_dir.mkdir(parents=True, exist_ok=True)
            _atomic_json(current_path, previous)

    def deploy(
        self,
        image_ref: str,
        release_uri: str,
        compose_file: Path,
    ) -> dict[str, Any]:
        lock_path = self.root / "deployment.lock"
        self.root.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+") as lock_stream:
            try:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise DeploymentFailure(
                    "another deployment is already running"
                ) from exc

            release = parse_release_uri(release_uri)
            image_ref = normalize_image_reference(
                image_ref, self.ecr_repository, self.region
            )
            if not compose_file.is_file():
                raise ValueError("Compose file is missing")
            previous = self._read_previous(compose_file)
            model_dir, _manifest = self._download_release(release_uri)
            self._login_and_pull(image_ref)
            self._preflight_model(image_ref, model_dir)

            deployment_id = (
                f"v{release['version']}-{release['run_id']}-"
                f"{image_digest(image_ref)[-12:]}-{time.time_ns()}"
            )
            self.deployments_dir.mkdir(parents=True, exist_ok=True)
            candidate_dir = self.deployments_dir / deployment_id
            candidate_dir.mkdir(parents=True, exist_ok=False)
            persistent_compose = candidate_dir / "compose.cloud.yml"
            shutil.copy2(compose_file, persistent_compose)
            candidate = {
                "image_ref": image_ref,
                "release_uri": release_uri.rstrip("/") + "/",
                "model_dir": str(model_dir.resolve()),
                "compose_file": str(persistent_compose.resolve()),
                "model_version": release["version"],
                "run_id": release["run_id"],
                "deployed_at_utc": datetime.now(_UTC).isoformat(),
            }

            env = {"INFERENCE_IMAGE": image_ref, "MODEL_DIR": str(model_dir)}
            self.command(
                [
                    "docker",
                    "compose",
                    "-p",
                    "credit-risk",
                    "-f",
                    str(persistent_compose),
                    "config",
                    "--quiet",
                ],
                env=env,
            )

            def start_candidate() -> None:
                self._compose(
                    candidate,
                    ["up", "-d", "--pull", "never", "--force-recreate"],
                )

            def restore(record: dict[str, Any]) -> None:
                self._compose(
                    record,
                    ["up", "-d", "--pull", "never", "--force-recreate"],
                )

            run_deployment_transaction(
                previous=previous,
                candidate=candidate,
                start_candidate=start_candidate,
                candidate_is_active=lambda: self._candidate_is_active(candidate),
                check_ready=self._wait_ready,
                smoke_test=self._smoke_test,
                restore_previous=restore,
                commit_candidate=self._persist_success,
                record_restored_previous=self._persist_restored_previous,
            )
            return candidate


def main(argv: list[str] | None = None) -> int:
    import argparse

    try:
        from .deployment_contract import DEFAULT_ECR_REPOSITORY
    except ImportError:
        from deployment_contract import DEFAULT_ECR_REPOSITORY

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("release_uri")
    parser.add_argument("compose_file", type=Path)
    parser.add_argument("ecr_repository", nargs="?", default=DEFAULT_ECR_REPOSITORY)
    parser.add_argument("region", nargs="?", default=DEFAULT_REGION)
    args = parser.parse_args(argv)

    root = Path(os.environ.get("CREDIT_RISK_ROOT", "/opt/credit-risk"))
    try:
        record = DeploymentRuntime(root, args.ecr_repository, args.region).deploy(
            args.image, args.release_uri, args.compose_file
        )
    except (DeploymentFailure, RuntimeError, ValueError, OSError) as exc:
        print(f"Deployment failed: {exc}", file=sys.stderr)
        return 1
    print(
        "Deployment ready: "
        f"image={record['image_ref']} model={record['model_version']} "
        f"run_id={record['run_id']} model_dir={record['model_dir']}"
    )
    previous_path = root / "deployments" / "previous.json"
    if previous_path.is_file():
        previous = _read_json(previous_path)
        print(
            "Rollback target: "
            f"image={previous['image_ref']} release_uri={previous['release_uri']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
