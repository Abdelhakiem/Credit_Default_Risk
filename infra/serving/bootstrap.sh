#!/bin/bash
set -Eeuo pipefail
exec > >(tee -a /var/log/credit-risk-bootstrap.log | logger -t credit-risk-bootstrap -s 2>/dev/console) 2>&1

COMPOSE_VERSION="2.39.4"
COMPOSE_SHA256="7af95166a730b87e172d4fc9aefea8725d3c6c7327d59149267b452114ddb7d4"

# AL2023 includes curl-minimal, which provides curl and conflicts with curl.
dnf install -y docker awscli-2 jq python3
systemctl enable --now docker

COMPOSE_TMP="$(mktemp)"
trap 'rm -f "$COMPOSE_TMP"' EXIT
curl --fail --location --silent --show-error \
  "https://github.com/docker/compose/releases/download/v${COMPOSE_VERSION}/docker-compose-linux-x86_64" \
  --output "$COMPOSE_TMP"
printf '%s  %s\n' "$COMPOSE_SHA256" "$COMPOSE_TMP" | sha256sum --check --status
install -D -m 0755 "$COMPOSE_TMP" /usr/local/lib/docker/cli-plugins/docker-compose
docker compose version --short | grep -Fx "$COMPOSE_VERSION"

if ! rpm -q amazon-ssm-agent >/dev/null 2>&1; then
  dnf install -y amazon-ssm-agent
fi
systemctl enable --now amazon-ssm-agent
systemctl is-active --quiet amazon-ssm-agent

aws --version
docker --version
mkdir -p /opt/credit-risk/releases/credit-default-risk-catboost /opt/credit-risk/app
chmod 0755 /opt/credit-risk /opt/credit-risk/releases /opt/credit-risk/app
