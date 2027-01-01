from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from prometheus_client.parser import text_string_to_metric_families

from credit_default_risk.api.main import create_app
from credit_default_risk.config import settings
from credit_default_risk.metrics import create_metrics
from credit_default_risk.predict import Predictor


def metric_value(text: str, name: str, labels: dict[str, str] | None = None) -> float:
    expected_labels = labels or {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == name and sample.labels == expected_labels:
                return sample.value
    return 0.0


@pytest.fixture
def fake_predictor(monkeypatch):
    monkeypatch.setattr(settings, "model_source", "registry")
    predictor = Mock(spec=Predictor)
    predictor.version = "7"
    predictor.threshold = 0.5
    predictor.manifest = {"feature_columns": ["amount"]}
    prediction = {
        "default_probability": 0.8,
        "review_flag": True,
        "decision_threshold": 0.5,
        "model_version": "7",
    }
    predictor.predict_one.return_value = prediction
    predictor.predict_batch.return_value = [prediction]
    monkeypatch.setattr(Predictor, "from_registry", Mock(return_value=predictor))
    return predictor, prediction


def test_metric_registries_are_independent():
    first = create_metrics()
    second = create_metrics()
    first.record_predictions(3)

    assert (
        metric_value(
            generate_latest(first.registry).decode(), "credit_risk_predictions_total"
        )
        == 3
    )
    assert (
        metric_value(
            generate_latest(second.registry).decode(), "credit_risk_predictions_total"
        )
        == 0
    )


def test_metrics_exposition_has_expected_content_and_omits_scrape(fake_predictor):
    app = create_app()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/metrics")

    assert response.headers["content-type"] == CONTENT_TYPE_LATEST
    text = response.text
    assert "# TYPE credit_risk_http_requests_total counter" in text
    assert "# TYPE credit_risk_http_request_duration_seconds histogram" in text
    assert "# TYPE credit_risk_predictions_total counter" in text
    assert "# TYPE credit_risk_prediction_errors_total counter" in text
    assert "# TYPE credit_risk_model_ready gauge" in text
    assert (
        metric_value(
            text,
            "credit_risk_http_requests_total",
            {"method": "GET", "route": "/health", "status_code": "200"},
        )
        == 1
    )
    assert 'route="/metrics"' not in text


def test_successful_single_prediction_increments_scored_rows(fake_predictor):
    app = create_app()
    with TestClient(app) as client:
        response = client.post("/predict", json={"features": {"amount": 8}})
        metrics = client.get("/metrics").text

    assert response.status_code == 200
    assert metric_value(metrics, "credit_risk_predictions_total") == 1
    assert metric_value(metrics, "credit_risk_prediction_errors_total") == 0


def test_batch_prediction_counts_each_scored_row(fake_predictor):
    predictor, prediction = fake_predictor
    predictor.predict_batch.return_value = [prediction, prediction, prediction]
    app = create_app()
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch",
            json=[
                {"features": {"amount": 1}},
                {"features": {"amount": 2}},
                {"features": {"amount": 3}},
            ],
        )
        metrics = client.get("/metrics").text

    assert response.status_code == 200
    assert len(response.json()) == 3
    assert metric_value(metrics, "credit_risk_predictions_total") == 3


def test_failed_prediction_counts_error_and_http_500(fake_predictor):
    predictor, _ = fake_predictor
    predictor.predict_one.side_effect = RuntimeError("model failure")
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/predict", json={"features": {"amount": 8}})
        metrics = client.get("/metrics").text

    assert response.status_code == 500
    assert metric_value(metrics, "credit_risk_prediction_errors_total") == 1
    request_labels = {
        "method": "POST",
        "route": "/predict",
        "status_code": "500",
    }
    assert metric_value(metrics, "credit_risk_http_requests_total", request_labels) == 1
    assert (
        metric_value(
            metrics,
            "credit_risk_http_request_duration_seconds_count",
            request_labels,
        )
        == 1
    )


def test_invalid_prediction_request_counts_as_prediction_error(fake_predictor):
    app = create_app()
    with TestClient(app) as client:
        response = client.post("/predict", json={"features": {}})
        metrics = client.get("/metrics").text

    assert response.status_code == 422
    assert metric_value(metrics, "credit_risk_prediction_errors_total") == 1


def test_model_readiness_tracks_success_and_loading_failure(
    monkeypatch, fake_predictor
):
    ready_app = create_app()
    with TestClient(ready_app) as client:
        assert metric_value(client.get("/metrics").text, "credit_risk_model_ready") == 1
    assert (
        metric_value(
            generate_latest(ready_app.state.metrics.registry).decode(),
            "credit_risk_model_ready",
        )
        == 0
    )

    monkeypatch.setattr(
        Predictor, "from_registry", Mock(side_effect=RuntimeError("unavailable"))
    )
    failed_app = create_app()
    with TestClient(failed_app) as client:
        assert client.get("/health").status_code == 503
        assert (
            client.post("/predict", json={"features": {"amount": 8}}).status_code == 503
        )
        failed_metrics = client.get("/metrics").text
        assert metric_value(failed_metrics, "credit_risk_model_ready") == 0
        assert metric_value(failed_metrics, "credit_risk_prediction_errors_total") == 1


def test_http_method_and_route_labels_are_bounded(fake_predictor):
    app = create_app()
    sensitive_path = "/application/customer-identifier-123"
    with TestClient(app) as client:
        response = client.request("CUSTOMVERB", sensitive_path)
        metrics = client.get("/metrics").text

    assert response.status_code == 404
    labels = {"method": "OTHER", "route": "unmatched", "status_code": "404"}
    assert metric_value(metrics, "credit_risk_http_requests_total", labels) == 1
    assert "CUSTOMVERB" not in metrics
    assert "customer-identifier-123" not in metrics
