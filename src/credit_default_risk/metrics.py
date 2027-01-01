"""Prometheus metrics for one FastAPI server process."""

from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})


def normalize_http_method(method: str) -> str:
    """Keep arbitrary HTTP methods from creating unbounded label values."""
    normalized = method.upper()
    return normalized if normalized in _HTTP_METHODS else "OTHER"


def normalize_route_template(route: object) -> str:
    """Return a framework route template, never a request URL."""
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str) and route_path.startswith("/"):
        return route_path
    return "unmatched"


@dataclass(frozen=True)
class PrometheusMetrics:
    """Prometheus instruments registered in an app-local registry."""

    registry: CollectorRegistry
    http_requests_total: Counter
    http_request_duration_seconds: Histogram
    predictions_total: Counter
    prediction_errors_total: Counter
    model_ready: Gauge

    def record_http_request(
        self, method: str, route: object, status_code: int, duration_seconds: float
    ) -> None:
        labels = {
            "method": normalize_http_method(method),
            "route": normalize_route_template(route),
            "status_code": str(status_code),
        }
        self.http_requests_total.labels(**labels).inc()
        self.http_request_duration_seconds.labels(**labels).observe(duration_seconds)

    def record_predictions(self, count: int) -> None:
        """Count successfully scored application rows."""
        if count < 0:
            raise ValueError("Prediction count cannot be negative")
        self.predictions_total.inc(count)

    def record_prediction_error(self) -> None:
        """Count one failed prediction operation."""
        self.prediction_errors_total.inc()

    def set_model_ready(self, ready: bool) -> None:
        self.model_ready.set(1 if ready else 0)


def create_metrics() -> PrometheusMetrics:
    """Create an isolated instrument set for one application instance."""
    registry = CollectorRegistry()
    http_requests_total = Counter(
        "credit_risk_http_requests_total",
        "Total HTTP requests handled by the inference API.",
        ("method", "route", "status_code"),
        registry=registry,
    )
    http_request_duration_seconds = Histogram(
        "credit_risk_http_request_duration_seconds",
        "HTTP request duration in seconds.",
        ("method", "route", "status_code"),
        registry=registry,
    )
    predictions_total = Counter(
        "credit_risk_predictions_total",
        "Successfully scored application rows.",
        registry=registry,
    )
    prediction_errors_total = Counter(
        "credit_risk_prediction_errors_total",
        "Failed prediction operations.",
        registry=registry,
    )
    model_ready = Gauge(
        "credit_risk_model_ready",
        "Whether the inference model is loaded and ready.",
        registry=registry,
    )
    model_ready.set(0)
    return PrometheusMetrics(
        registry=registry,
        http_requests_total=http_requests_total,
        http_request_duration_seconds=http_request_duration_seconds,
        predictions_total=predictions_total,
        prediction_errors_total=prediction_errors_total,
        model_ready=model_ready,
    )
