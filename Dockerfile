FROM python:3.12-slim AS builder
WORKDIR /build
RUN pip install --no-cache-dir uv==0.11.29
COPY pyproject.toml uv.lock README.md ./
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
RUN uv sync --locked --no-dev --no-install-project

COPY src/ ./src/
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 1000 appuser
COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser artifacts/catboost_final/model.cbm \
    artifacts/catboost_final/manifest.json \
    artifacts/catboost_final/registration.json /app/models/
WORKDIR /app
ENV PATH=/opt/venv/bin:$PATH \
    ARTIFACT_DIR=/app/models \
    MODEL_SOURCE=local \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "uvicorn", "credit_default_risk.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
