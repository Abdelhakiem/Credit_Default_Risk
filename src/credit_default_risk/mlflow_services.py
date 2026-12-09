"""MLflow experiment history and model releases for the active tracking URI."""

from dataclasses import dataclass
from math import isnan
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.models.model import ModelInfo
from mlflow.tracking.fluent import ActiveRun

from .config import MODEL_ALIAS, MODEL_NAME

MANIFEST_PATH = "inference/manifest.json"


class ExperimentTracker:
    """Track training runs and query history within an experiment."""

    def __init__(self, experiment_name: str = "credit-default-risk") -> None:
        self.experiment_name = experiment_name

    def start_run(
        self, run_name: str, *, tags: dict[str, str] | None = None
    ) -> ActiveRun:
        """Return a context manager that finishes or fails the run on exit."""
        experiment = mlflow.set_experiment(self.experiment_name)
        if experiment.artifact_location.startswith(
            "mlflow-artifacts:"
        ) and not mlflow.get_tracking_uri().startswith(("http://", "https://")):
            raise RuntimeError(
                "This experiment uses mlflow-artifacts:/ and requires an HTTP MLflow "
                "tracking server for artifact uploads. Set MLFLOW_TRACKING_URI to its URL."
            )
        return mlflow.start_run(
            experiment_id=experiment.experiment_id, run_name=run_name, tags=tags
        )

    def log_params(self, params: dict[str, Any]) -> None:
        mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        mlflow.log_metrics(metrics)

    def log_model(
        self,
        model: CatBoostClassifier,
        *,
        name: str = "model",
        input_example: pd.DataFrame | None = None,
    ) -> ModelInfo:
        return mlflow.catboost.log_model(model, name=name, input_example=input_example)

    def log_manifest(self, manifest: dict[str, Any]) -> None:
        mlflow.log_dict(manifest, MANIFEST_PATH)

    def log_report(self, metrics: dict[str, float]) -> None:
        mlflow.log_dict(metrics, "evaluation/report.json")

    def log_artifact(self, path: Path, *, artifact_path: str | None = None) -> None:
        mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def get_run(self, run_id: str) -> Run:
        return mlflow.get_run(run_id)

    def search_runs(
        self,
        *,
        filter_string: str = "",
        max_results: int = 100,
        order_by: list[str] | None = None,
    ) -> list[Run]:
        """Search the configured experiment without creating it."""
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            return []
        return mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=filter_string,
            max_results=max_results,
            order_by=order_by,
            output_format="list",
        )

    def get_best_run(self, metric: str, *, maximize: bool = True) -> Run | None:
        """Rank finished runs that logged the requested metric."""
        direction = "DESC" if maximize else "ASC"
        runs = self.search_runs(
            filter_string="attributes.status = 'FINISHED'",
            order_by=[f"metrics.`{metric}` {direction}", "attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            return None
        value = runs[0].data.metrics.get(metric)
        return runs[0] if value is not None and not isnan(value) else None


@dataclass(frozen=True)
class ModelBundle:
    model: CatBoostClassifier
    manifest: dict[str, Any]
    version: ModelVersion


class ModelRegistry:
    """Manage releases for one registered model."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        *,
        champion_alias: str = MODEL_ALIAS,
        challenger_alias: str = "challenger",
    ) -> None:
        self.model_name = model_name
        self.champion_alias = champion_alias
        self.challenger_alias = challenger_alias
        self.client = mlflow.MlflowClient()

    def register_model(self, model_uri: str) -> ModelVersion:
        return mlflow.register_model(model_uri=model_uri, name=self.model_name)

    def get_version(self, version: str) -> ModelVersion:
        return self.client.get_model_version(self.model_name, version)

    def list_versions(self) -> list[ModelVersion]:
        versions = []
        token = None
        while True:
            page = self.client.search_model_versions(
                filter_string=f"name = {self.model_name!r}", page_token=token
            )
            versions.extend(page)
            token = page.token
            if not token:
                return versions

    def get_champion(self) -> ModelVersion:
        return self.client.get_model_version_by_alias(
            self.model_name, self.champion_alias
        )

    def get_challenger(self) -> ModelVersion:
        return self.client.get_model_version_by_alias(
            self.model_name, self.challenger_alias
        )

    def set_alias(self, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(self.model_name, alias, version)

    def promote_model(self, version: str) -> ModelVersion:
        """Move the champion alias after the caller has approved this version."""
        candidate = self.get_version(version)
        if candidate.status != "READY":
            raise ValueError(f"Model version {version} is not ready for promotion")
        self.set_alias(self.champion_alias, candidate.version)
        return candidate

    def set_version_tag(self, version: str, key: str, value: str) -> None:
        self.client.set_model_version_tag(self.model_name, version, key, value)

    def load_model(self, version: str) -> ModelBundle:
        """Load a fixed version together with its source run manifest."""
        return self._load_bundle(self.get_version(version))

    def load_champion(self) -> ModelBundle:
        """Resolve the alias once so the model and manifest stay paired."""
        return self._load_bundle(self.get_champion())

    def _load_bundle(self, version: ModelVersion) -> ModelBundle:
        if not version.run_id:
            raise ValueError("Registered version has no run ID for its manifest")
        model = mlflow.catboost.load_model(
            f"models:/{self.model_name}/{version.version}"
        )
        manifest = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/{MANIFEST_PATH}")
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("feature_columns"), list
        ):
            raise TypeError("Inference manifest must contain a feature_columns list")
        return ModelBundle(model, manifest, version)
