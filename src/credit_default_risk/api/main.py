"""FastAPI app serving the packaged CatBoost model."""

import logging
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..config import MODEL_NAME, settings
from ..logging_conf import configure_logging, reset_correlation_id, set_correlation_id
from ..metrics import create_metrics
from ..predict import Predictor
from .schemas import PredictionRequest, PredictionResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once per server process at startup."""
    configure_logging()
    app.state.predictor = None
    app.state.metrics.set_model_ready(False)
    try:
        if settings.model_source == "registry":
            app.state.predictor = Predictor.from_registry()
        else:
            app.state.predictor = Predictor.load(source="local")
        app.state.metrics.set_model_ready(True)
    except Exception:
        logger.exception("Model load failure during API startup")
        app.state.predictor = None
        app.state.metrics.set_model_ready(False)
    try:
        yield
    finally:
        app.state.predictor = None
        app.state.metrics.set_model_ready(False)


def create_app() -> FastAPI:
    """Create an API app with an isolated Prometheus registry."""
    app = FastAPI(title="Credit Default Risk API", lifespan=lifespan)
    app.state.metrics = create_metrics()

    @app.middleware("http")
    async def request_id_and_metrics_middleware(request: Request, call_next):
        request_id = str(uuid4())
        token = set_correlation_id(request_id)
        started = perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception:
            status_code = 500
            raise
        finally:
            if request.scope.get("path") != "/metrics":
                request.app.state.metrics.record_http_request(
                    request.method,
                    request.scope.get("route"),
                    status_code,
                    perf_counter() - started,
                )
            reset_correlation_id(token)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """Return concise validation errors without echoing feature values."""
        route_path = getattr(request.scope.get("route"), "path", None)
        if request.method == "POST" and route_path in {"/predict", "/predict/batch"}:
            request.app.state.metrics.record_prediction_error()
        errors = [
            {"location": error["loc"], "message": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        logger.error(
            "Request validation rejected: path=%s errors=%s", request.url.path, errors
        )
        return JSONResponse(status_code=422, content={"detail": errors})

    def loaded_predictor(request: Request) -> Predictor:
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        return predictor

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request):
        return Response(
            content=generate_latest(request.app.state.metrics.registry),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    @app.get("/health")
    def health(request: Request):
        loaded_predictor(request)
        return {"status": "ready"}

    @app.get("/metadata")
    def metadata(request: Request):
        predictor = loaded_predictor(request)
        return {
            "model_name": MODEL_NAME,
            "model_version": predictor.version,
            "feature_count": len(predictor.manifest["feature_columns"]),
            "decision_threshold": predictor.threshold,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest, http_request: Request):
        metrics = http_request.app.state.metrics
        try:
            predictor = loaded_predictor(http_request)
            prediction = predictor.predict_one(request.features)
        except (TypeError, ValueError) as exc:
            metrics.record_prediction_error()
            logger.error("Prediction input rejected: %s", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception:
            metrics.record_prediction_error()
            raise
        metrics.record_predictions(1)
        return prediction

    @app.post("/predict/batch", response_model=list[PredictionResponse])
    def predict_batch(requests: list[PredictionRequest], http_request: Request):
        metrics = http_request.app.state.metrics
        try:
            predictor = loaded_predictor(http_request)
            predictions = predictor.predict_batch([item.features for item in requests])
        except (TypeError, ValueError) as exc:
            metrics.record_prediction_error()
            logger.error("Batch prediction input rejected: %s", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception:
            metrics.record_prediction_error()
            raise
        metrics.record_predictions(len(predictions))
        return predictions

    return app


app = create_app()
