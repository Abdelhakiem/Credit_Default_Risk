#!/bin/bash
set -Eeuo pipefail

IMAGE_REF="${1:-}"
RELEASE_URI="${2:-}"
REGION="eu-north-1"
ACCOUNT_ID="396878495367"
REPOSITORY="credit-risk-api"
MODEL_NAME="credit-default-risk-catboost"
BUCKET="credit-risk-models-396878495367"
COMPOSE_FILE="/opt/credit-risk/compose.cloud.yml"

fail() { echo "ERROR: $*" >&2; exit 1; }

[[ "$IMAGE_REF" =~ ^${ACCOUNT_ID}\.dkr\.ecr\.${REGION}\.amazonaws\.com/${REPOSITORY}@sha256:[0-9a-f]{64}$ ]] \
  || fail "image must be an exact $REPOSITORY ECR digest in $REGION"
[[ "$RELEASE_URI" =~ ^s3://${BUCKET}/releases/${MODEL_NAME}/v([0-9]+)-([0-9a-f]{32})/?$ ]] \
  || fail "release URI must identify an immutable approved model release"

VERSION="${BASH_REMATCH[1]}"
RUN_ID="${BASH_REMATCH[2]}"
RELEASE_URI="${RELEASE_URI%/}"
RELEASE_LEAF="v${VERSION}-${RUN_ID}"
RELEASE_ROOT="/opt/credit-risk/releases/${MODEL_NAME}"
TARGET_DIR="${RELEASE_ROOT}/${RELEASE_LEAF}"
STAGING_DIR="$(mktemp -d "${RELEASE_ROOT}/.staging.XXXXXX")"
trap 'rm -rf "$STAGING_DIR"' EXIT

command -v aws >/dev/null || fail "AWS CLI is not installed"
command -v docker >/dev/null || fail "Docker is not installed"
[[ -f "$COMPOSE_FILE" ]] || fail "Compose file missing: $COMPOSE_FILE"

aws ecr get-login-password --region "$REGION" \
  | docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"

aws s3 cp --only-show-errors \
  "${RELEASE_URI}/release_manifest.json" \
  "${STAGING_DIR}/release_manifest.json"

jq -e \
  --arg name "$MODEL_NAME" \
  --arg version "$VERSION" \
  --arg run "$RUN_ID" \
  '.model_name == $name and (.model_version | tostring) == $version and .run_id == $run and .approval.approved == true and (.quality_gate_decision == "PASS" or .quality_gate_decision == "BOOTSTRAP_REQUIRED") and (.checksums_sha256 | type == "object")' \
  "$STAGING_DIR/release_manifest.json" >/dev/null \
  || fail "release manifest identity or checksum map is invalid"

EXPECTED_FILES=(model.cbm manifest.json evaluation.json registration.json)
jq -e '(.checksums_sha256 | keys | sort) == (["model.cbm", "manifest.json", "evaluation.json", "registration.json"] | sort)' \
  "$STAGING_DIR/release_manifest.json" >/dev/null \
  || fail "release manifest has missing or unexpected serving artifacts"

for filename in "${EXPECTED_FILES[@]}"; do
  aws s3 cp --only-show-errors "${RELEASE_URI}/${filename}" "${STAGING_DIR}/${filename}"
  expected="$(jq -r --arg name "$filename" '.checksums_sha256[$name]' "$STAGING_DIR/release_manifest.json")"
  [[ "$expected" =~ ^[0-9a-f]{64}$ ]] || fail "invalid checksum for $filename"
  actual="$(sha256sum "$STAGING_DIR/$filename" | awk '{print $1}')"
  [[ "$actual" == "$expected" ]] || fail "SHA256 mismatch for $filename"
done

actual_files="$(find "$STAGING_DIR" -mindepth 1 -maxdepth 1 -type f -printf '%f\n' | sort)"
expected_files="$(printf '%s\n' "${EXPECTED_FILES[@]}" release_manifest.json | sort)"
[[ "$actual_files" == "$expected_files" ]] || fail "downloaded bundle contains missing or unexpected files"

jq -e \
  --arg name "$MODEL_NAME" \
  --arg version "$VERSION" \
  --arg run "$RUN_ID" \
  '.model_name == $name and (.model_version | tostring) == $version and .run_id == $run' \
  "$STAGING_DIR/registration.json" >/dev/null \
  || fail "registration.json does not match the release"

if [[ -e "$TARGET_DIR" ]]; then
  for filename in "${EXPECTED_FILES[@]}" release_manifest.json; do
    cmp -s "$STAGING_DIR/$filename" "$TARGET_DIR/$filename" \
      || fail "version directory already exists with conflicting $filename"
  done
  rm -rf "$STAGING_DIR"
else
  mv "$STAGING_DIR" "$TARGET_DIR"
fi
trap - EXIT

docker pull "$IMAGE_REF"
INFERENCE_IMAGE="$IMAGE_REF" MODEL_DIR="$TARGET_DIR" \
  docker compose -p credit-risk -f "$COMPOSE_FILE" config --quiet
INFERENCE_IMAGE="$IMAGE_REF" MODEL_DIR="$TARGET_DIR" \
  docker compose -p credit-risk -f "$COMPOSE_FILE" up -d --pull never

container_id="$(INFERENCE_IMAGE="$IMAGE_REF" MODEL_DIR="$TARGET_DIR" \
  docker compose -p credit-risk -f "$COMPOSE_FILE" ps -q inference)"
[[ -n "$container_id" ]] || fail "Compose did not create the inference container"

for attempt in $(seq 1 60); do
  health="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}missing{{end}}' "$container_id" 2>/dev/null || true)"
  if [[ "$health" == "healthy" ]]; then
    curl --fail --silent --show-error --max-time 3 http://127.0.0.1:8000/health >/dev/null \
      || fail "container health check passed but local readiness request failed"
    echo "Deployment ready: version=$VERSION run_id=$RUN_ID image=$IMAGE_REF model_dir=$TARGET_DIR"
    exit 0
  fi
  if [[ "$health" == "unhealthy" || "$health" == "missing" ]]; then
    docker logs "$container_id" >&2 || true
    fail "inference container health is $health"
  fi
  sleep 5
done

docker logs "$container_id" >&2 || true
fail "inference container did not become healthy within 300 seconds"
