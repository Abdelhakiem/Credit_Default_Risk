# Local Prometheus and Grafana

This stack is for local dashboards only. Prometheus scrapes the inference API through an SSM port-forwarding session; it does not deploy monitoring to AWS.

## Configure Grafana's local password

Create an ignored local environment file and set a strong password:

```bash
umask 077
cat > .env.monitoring <<'EOF'
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=replace-with-a-strong-local-password
EOF
chmod 600 .env.monitoring
```

`.env.monitoring` matches the repository's `.env.*` ignore rule. Do not commit it.

## Start the SSM tunnel

In terminal 1, make sure local port 9000 is free. The existing `compose.yml` publishes MinIO on port 9000, so stop that local service (or the local Compose stack) before opening the tunnel.

```bash
export AWS_PROFILE=credit-risk
export AWS_REGION=eu-north-1
INSTANCE_ID="$(terraform -chdir=infra/serving output -raw instance_id)"

aws ssm start-session \
  --target "$INSTANCE_ID" \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8000"],"localPortNumber":["9000"]}' \
  --region "$AWS_REGION" \
  --profile "$AWS_PROFILE"
```

Leave this command running. It forwards host `127.0.0.1:9000` to the instance's API on port 8000. Verify it from another host terminal:

```bash
curl -fsS http://127.0.0.1:9000/health
curl -fsS http://127.0.0.1:9000/metrics | head
```

The metrics endpoint must return Prometheus text. Do not expose port 9000 publicly.

## Start and verify monitoring

In terminal 2, from the repository root:

```bash
docker compose --env-file .env.monitoring -f compose.monitoring.yml up -d
docker compose --env-file .env.monitoring -f compose.monitoring.yml ps
```

Open Prometheus at <http://127.0.0.1:9090> and Grafana at <http://127.0.0.1:3000>. Sign in with the values from `.env.monitoring`; the `Credit Risk Overview` dashboard is provisioned automatically.

Check Prometheus readiness and the target state:

```bash
curl -fsS http://127.0.0.1:9090/-/ready
curl -fsS http://127.0.0.1:9090/api/v1/targets
curl -fsS 'http://127.0.0.1:9090/api/v1/query?query=up%7Bjob%3D%22credit-risk-api%22%7D'
```

The target should be `UP` after a scrape. The dashboard displays explicit no-data text until samples arrive. Prometheus adds the `up` metric automatically for every scrape target.

## Stop

Stop only the monitoring containers, keeping both persistent data volumes:

```bash
docker compose --env-file .env.monitoring -f compose.monitoring.yml down
```

Then press Ctrl+C in terminal 1 to close the SSM tunnel. The named Prometheus and Grafana volumes remain so history and Grafana state persist.

## Troubleshooting

- **SSM cannot bind local port 9000:** stop the local MinIO service from `compose.yml` and check for another listener with `lsof -nP -iTCP:9000 -sTCP:LISTEN`.
- **Host curl fails:** confirm the SSM session is still running, the EC2 instance is online in Systems Manager, the API is healthy on instance port 8000, and the local AWS session is valid. If the session expired, authenticate again with the configured `credit-risk` profile.
- **Prometheus target is DOWN:** first test `http://127.0.0.1:9000/metrics` from macOS. Then inspect `docker compose --env-file .env.monitoring -f compose.monitoring.yml logs prometheus`. Docker Desktop reaches the host tunnel through `host.docker.internal:9000`.
- **Grafana does not show the dashboard:** inspect Grafana logs and confirm the provisioning and dashboard directories are mounted read-only from the repository.
- **Grafana login fails after changing the env file:** Grafana stores its initialized admin credentials in its persistent volume. Changing the environment variable later may not reset that existing password.
