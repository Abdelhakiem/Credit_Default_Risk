#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "$#" -lt 3 || "$#" -gt 5 ]]; then
  echo "Usage: deploy.sh IMAGE RELEASE_URI COMPOSE_FILE [ECR_REPOSITORY] [AWS_REGION]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/deploy_runtime.py" "$@"
