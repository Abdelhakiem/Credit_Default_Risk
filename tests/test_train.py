from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from credit_default_risk import train
from credit_default_risk.config import ID_COL, TARGET_COL


def test_winning_run_parameters(monkeypatch):
    run = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(
            tags={"model_family": "catboost"},
            params={
                "learning_rate": "0.05",
                "depth": "5",
                "l2_leaf_reg": "9.5",
                "random_strength": "1.2",
                "auto_class_weights": "None",
                "loss_function": "Logloss",
                "eval_metric": "AUC",
                "random_seed": "42",
            },
            metrics={"best_iteration": 1493},
        ),
    )
    monkeypatch.setattr(train.mlflow, "get_run", lambda run_id: run)
    params, source = train.load_winning_params("winner")
    assert source == "winning_run"
    assert params["iterations"] == 1494
    assert params["auto_class_weights"] is None


def test_missing_winning_run_uses_defaults(monkeypatch):
    def missing(run_id):
        raise train.mlflow.exceptions.MlflowException("not found")

    monkeypatch.setattr(train.mlflow, "get_run", missing)
    params, source = train.load_winning_params("missing")
    assert source == "defaults"
    assert params == train.DEFAULT_PARAMS


@pytest.mark.parametrize(
    "ids,targets", [([1, 1], [0, 1]), ([1, 2], [0, 2]), ([1, 2], [0, None])]
)
def test_load_split_rejects_invalid_rows(tmp_path, ids, targets):
    path = tmp_path / "split.parquet"
    pd.DataFrame({ID_COL: ids, TARGET_COL: targets}).to_parquet(path)
    with pytest.raises(ValueError):
        train.load_split(path)


def test_main_logs_validation_test_and_serving_artifacts(monkeypatch, tmp_path):
    columns = train.FINAL_SELECTED_COLUMNS
    rows = []
    categorical = {
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "NAME_TYPE_SUITE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE",
        "OCCUPATION_TYPE",
        "ORGANIZATION_TYPE",
    }
    for index in range(30):
        row = {
            column: ("group" if column in categorical else float(index % 3))
            for column in columns
        }
        row[ID_COL] = index
        row[TARGET_COL] = index % 2
        rows.append(row)
    training = pd.DataFrame(rows)
    test = training.iloc[:10].copy()
    test[ID_COL] += 100

    monkeypatch.setattr(train, "configure_logging", lambda: None)
    monkeypatch.setattr(train.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(
        train,
        "load_split",
        lambda path: (
            training.copy() if path == train.PROCESSED_TRAIN_PATH else test.copy()
        ),
    )
    monkeypatch.setattr(
        train,
        "load_training_config",
        lambda: {
            "catboost": {"iterations": 2},
            "validation": {"test_size": 0.2, "random_state": 42},
        },
    )
    monkeypatch.setattr(
        train,
        "collect_lineage",
        lambda *_: {
            "git_commit": "a" * 40,
            "git_dirty": False,
            "data_version": "b" * 64,
            "raw_dvc_pointer_hashes": {},
            "processed_train_sha256": "c" * 64,
            "processed_test_sha256": "d" * 64,
        },
    )
    monkeypatch.setattr(train, "ARTIFACT_DIR", tmp_path / "bundle")

    class FakeModel:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, frame, target, cat_features):
            assert len(frame) == 24
            assert len(target) == 24

        def predict_proba(self, frame):
            p = np.linspace(0.1, 0.9, len(frame))
            return np.column_stack([1 - p, p])

        def save_model(self, path):
            Path(path).write_bytes(b"catboost")

    monkeypatch.setattr(train, "CatBoostClassifier", FakeModel)
    monkeypatch.setattr(
        train.pickle, "dump", lambda model, stream, protocol: stream.write(b"pickle")
    )

    class Tracker:
        def __init__(self):
            self.logged_metrics = None
            self.logged_params = None
            self.artifacts = []

        def start_run(self, *args, **kwargs):
            return nullcontext(SimpleNamespace(info=SimpleNamespace(run_id="run-5")))

        def log_params(self, params):
            self.logged_params = params

        def log_metrics(self, metrics):
            self.logged_metrics = metrics

        def log_manifest(self, manifest):
            self.manifest = manifest

        def log_report(self, metrics):
            pass

        def log_artifact(self, path, artifact_path=None):
            self.artifacts.append(Path(path).name)

        def log_model(self, model, name, input_example):
            return SimpleNamespace(model_uri="runs:/run-5/model")

    tracker = Tracker()
    monkeypatch.setattr(train, "ExperimentTracker", lambda: tracker)

    class Registry:
        def register_model(self, model_uri):
            return SimpleNamespace(version="5")

        def get_version(self, version):
            return SimpleNamespace(status="READY", run_id="run-5")

        def set_version_tag(self, *args):
            pass

    monkeypatch.setattr(train, "ModelRegistry", Registry)
    result = train.main()
    assert result == ("run-5", "5")
    assert tracker.logged_params["train_rows"] == 24
    assert tracker.logged_params["validation_rows"] == 6
    assert tracker.logged_params["test_rows"] == 10
    assert "val_roc_auc" in tracker.logged_metrics
    assert tracker.manifest["lineage"]["validation_ids_sha256"]
    assert tracker.artifacts == [
        "model.cbm",
        "manifest.json",
        "evaluation.json",
        "registration.json",
    ]
