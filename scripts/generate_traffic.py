#!/usr/bin/env python3
"""Send synthetic requests to the inference API to populate local metrics."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "artifacts" / "catboost_final" / "manifest.json"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite number at least 0")
    return parsed


def request_json(url: str, payload: object | None, timeout: float) -> object:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = Request(url, data=data, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except HTTPError as exc:
        raise RuntimeError(
            f"API returned HTTP {exc.code} for {url.rsplit('/', 1)[-1]}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach inference API: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError("Inference API request timed out") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Inference API returned invalid JSON") from exc


def load_feature_names(manifest_path: Path) -> list[str]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read model manifest: {manifest_path}") from exc

    columns = manifest.get("feature_columns")
    if (
        not isinstance(columns, list)
        or not columns
        or not all(isinstance(name, str) and name for name in columns)
        or len(columns) != len(set(columns))
    ):
        raise RuntimeError("Model manifest has invalid feature_columns")
    return columns


def validate_prediction_response(result: object, expected_count: int) -> None:
    predictions = result if isinstance(result, list) else [result]
    if len(predictions) != expected_count:
        raise RuntimeError("API returned an unexpected number of predictions")
    for prediction in predictions:
        probability = (
            prediction.get("default_probability")
            if isinstance(prediction, dict)
            else None
        )
        if (
            not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise RuntimeError("API returned an invalid prediction response")


def generate_traffic(args: argparse.Namespace) -> tuple[int, int]:
    base_url = args.base_url.rstrip("/")
    health = request_json(f"{base_url}/health", None, args.timeout)
    if not isinstance(health, dict) or health.get("status") != "ready":
        raise RuntimeError("Inference API is not ready")

    columns = load_feature_names(args.manifest)
    features = dict.fromkeys(columns)
    predictions_sent = 0
    requests_sent = 1  # The readiness request above also appears in HTTP metrics.

    def send(path: str, records: list[dict[str, None]]) -> None:
        nonlocal predictions_sent, requests_sent
        if args.interval:
            time.sleep(args.interval)
        if path == "/predict":
            payload: object = {"features": records[0]}
        else:
            payload = [{"features": record} for record in records]
        result = request_json(f"{base_url}{path}", payload, args.timeout)
        validate_prediction_response(result, len(records))
        predictions_sent += len(records)
        requests_sent += 1

    remaining = args.count
    while remaining:
        send("/predict", [features])
        remaining -= 1
        if remaining:
            batch_count = min(args.batch_size, remaining)
            send("/predict/batch", [features] * batch_count)
            remaining -= batch_count

    return predictions_sent, requests_sent


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic prediction traffic for Prometheus dashboards. "
            "Records contain nulls only and use the local model manifest schema."
        )
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:9000",
        help="Inference API URL (default: SSM tunnel at 127.0.0.1:9000)",
    )
    parser.add_argument(
        "--count", type=positive_int, default=30, help="synthetic rows to score"
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=5,
        help="rows per batch request (single and batch routes are both exercised)",
    )
    parser.add_argument(
        "--interval",
        type=nonnegative_float,
        default=0.25,
        help="seconds to pause between prediction requests",
    )
    parser.add_argument(
        "--timeout", type=positive_int, default=15, help="request timeout in seconds"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    try:
        scored, requests = generate_traffic(args)
    except RuntimeError as exc:
        parser.exit(1, f"Traffic generation failed: {exc}\n")

    print(
        f"Generated {scored} synthetic predictions across {requests} API requests "
        f"using null-valued features from {args.manifest}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
