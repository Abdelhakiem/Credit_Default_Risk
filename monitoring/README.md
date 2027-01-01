
# Local Prometheus and Grafana

This stack is for local dashboards only. Prometheus scrapes the inference API through an SSM port-forwarding session; it does not deploy monitoring to AWS.

> **Current state (1 January 2027):** The EC2 instance and AWS resources were removed, so the documented SSM target no longer exists and the configured scrape target cannot become healthy. The local Prometheus/Grafana containers and their volumes were also removed. Starting Compose again creates empty local metric history. To exercise the dashboard before recreating AWS, start the API locally and change the Prometheus target from `host.docker.internal:9000` to `host.docker.internal:8000`.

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

## Connect a deployed API through SSM

Use this section only after the serving infrastructure has been recreated and the EC2 instance is online in Systems Manager.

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

Open Prometheus at [http://127.0.0.1:9090](http://127.0.0.1:9090) and Grafana at [http://127.0.0.1:3000](http://127.0.0.1:3000). Sign in with the values from `.env.monitoring`; the `Credit Risk Overview` dashboard is provisioned automatically.

Check Prometheus readiness and the target state:

```bash
curl -fsS http://127.0.0.1:9090/-/ready
curl -fsS http://127.0.0.1:9090/api/v1/targets
curl -fsS 'http://127.0.0.1:9090/api/v1/query?query=up%7Bjob%3D%22credit-risk-api%22%7D'
```

The target should be `UP` after a scrape. The dashboard displays explicit no-data text until samples arrive. Prometheus adds the `up` metric automatically for every scrape target.

To check the dashboard using a local API instead of SSM, start the API with a local model bundle, edit `monitoring/prometheus/prometheus.yml` so the target is `host.docker.internal:8000`, then restart Prometheus. The API can be started with:

```bash
MODEL_SOURCE=local uv run --locked uvicorn credit_default_risk.api.main:app \
  --host 127.0.0.1 --port 8000 --workers 1
```

With the API URL reachable at port 9000 (SSM) or 8000 (local), generate synthetic traffic from a second terminal:

```bash
./scripts/generate_traffic.py --base-url http://127.0.0.1:9000 \
  --count 100 --batch-size 5 --interval 0.25
```

For the local API, change `--base-url` to `http://127.0.0.1:8000`. The generator reads only feature names from the local manifest and submits null-valued synthetic records. Wait through a few 15-second scrape intervals before checking rate panels.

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

## Metric contract

| Metric                                    | Type             | Meaning                                           |
| ----------------------------------------- | ---------------- | ------------------------------------------------- |
| credit_risk_http_requests_total           | Counter          | Requests by method, normalized route, status_code |
| credit_risk_http_request_duration_seconds | Histogram        | HTTP request duration in seconds; method, normalized route, status_code |
| credit_risk_predictions_total             | Counter          | Successfully scored rows, including batch rows    |
| credit_risk_prediction_errors_total       | Counter          | Failed prediction operations                      |
| credit_risk_model_ready                   | Gauge            | Loaded model ready = 1, otherwise 0               |
| up                                        | Prometheus gauge | Scrape succeeded = 1, otherwise 0                 |

The registry is process-local: the deployed API uses one Uvicorn worker. Counter resets are expected on container restart; use rates rather than raw differences. Request IDs and customer feature values must not be metric labels. The /metrics route is excluded from request counters.

Wait several scrapes, then check the provisioned dashboard for throughput, errors, readiness and latency. Distinguish a missing series (no data) from a measured zero.

If you need MinIO and the tunnel simultaneously, choose a different free tunnel port (e.g. 19000) and change the Prometheus target to host.docker.internal:19000, then recreate Prometheus to load the updated configuration. Alternatively stop the local training stack before opening the default tunnel. Do not expose the API or add EC2 ingress to solve the collision.

In the former deployment, inference continued when the laptop was off while local metric collection stopped; a disconnected tunnel caused Prometheus to mark the target down. There is no active EC2 instance or CloudWatch stream now. The project did not install a CloudWatch Agent for guest RAM or filesystem metrics. Continuous drift, delayed-label model performance metrics and alerting are future work.
