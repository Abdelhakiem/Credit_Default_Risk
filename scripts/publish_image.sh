#!/usr/bin/env bash
set -Eeuo pipefail

MODE="${1:-}"
AWS_REGION="${AWS_REGION:-eu-north-1}"
ECR_REPOSITORY="${ECR_REPOSITORY:-396878495367.dkr.ecr.eu-north-1.amazonaws.com/credit-risk-api}"

[[ "$ECR_REPOSITORY" =~ ^396878495367\.dkr\.ecr\.eu-north-1\.amazonaws\.com/credit-risk-api$ ]] \
  || { echo "Unexpected ECR repository: $ECR_REPOSITORY" >&2; exit 2; }
[[ "$AWS_REGION" == "eu-north-1" ]] \
  || { echo "Unexpected AWS region: $AWS_REGION" >&2; exit 2; }
[[ "${GITHUB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] \
  || { echo "GITHUB_SHA must be a full 40-character commit SHA" >&2; exit 2; }

IMAGE_TAG="sha-${GITHUB_SHA}"
REPOSITORY_NAME="${ECR_REPOSITORY##*/}"

lookup_digest() {
  local err_file digest
  err_file="$(mktemp)"
  if digest="$(aws ecr describe-images \
    --region "$AWS_REGION" \
    --repository-name "$REPOSITORY_NAME" \
    --image-ids "imageTag=$IMAGE_TAG" \
    --query 'imageDetails[0].imageDigest' \
    --output text 2>"$err_file")"; then
    rm -f "$err_file"
    [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] \
      || { echo "ECR returned an invalid digest for $IMAGE_TAG" >&2; exit 1; }
    printf '%s\n' "$digest"
    return 0
  fi
  if grep -q 'ImageNotFoundException' "$err_file"; then
    rm -f "$err_file"
    return 1
  fi
  cat "$err_file" >&2
  rm -f "$err_file"
  return 2
}

case "$MODE" in
  lookup)
    if digest="$(lookup_digest)"; then
      printf 'exists=true\ndigest=%s\n' "$digest" >> "$GITHUB_OUTPUT"
      echo "Reusing immutable ECR tag $IMAGE_TAG at $digest"
    else
      status=$?
      [[ "$status" == 1 ]] || exit "$status"
      printf 'exists=false\n' >> "$GITHUB_OUTPUT"
      echo "No ECR image exists for $IMAGE_TAG. The build job will publish it."
    fi
    ;;
  summary)
    digest="$(lookup_digest)" || { echo "Image tag is missing from ECR: $IMAGE_TAG" >&2; exit 1; }
    image_ref="${ECR_REPOSITORY}@${digest}"
    printf 'digest=%s\nimage_ref=%s\n' "$digest" "$image_ref" >> "$GITHUB_OUTPUT"
    {
      echo "### Inference image"
      echo
      echo "- Tag: `$IMAGE_TAG`"
      echo "- Digest: `$digest`"
      echo "- Immutable reference: `$image_ref`"
    } >> "$GITHUB_STEP_SUMMARY"
    echo "Published image reference: $image_ref"
    ;;
  *)
    echo "Usage: $0 lookup|summary" >&2
    exit 2
    ;;
esac
