from io import BytesIO
from types import SimpleNamespace

import pytest

from credit_default_risk import release


def fake_run(metrics=None, tags=None, status="FINISHED", run_id="run-5"):
    return SimpleNamespace(
        info=SimpleNamespace(status=status, run_id=run_id),
        data=SimpleNamespace(metrics=metrics or {}, tags=tags or {}),
    )


def metrics(ap=0.30, auc=0.75, brier=0.15, loss=0.45):
    return {
        "val_average_precision": ap,
        "val_roc_auc": auc,
        "val_brier_score": brier,
        "val_log_loss": loss,
    }


def fingerprints():
    return {key: "a" * 64 for key in ("validation_ids_sha256", "data_version")}


LIMITS = {
    "min_relative_ap_improvement": 0.02,
    "max_absolute_roc_auc_drop": 0.01,
    "max_relative_brier_increase": 0.05,
}


def test_quality_gate_passes_candidate():
    candidate = fake_run(metrics(0.34, 0.75, 0.15), fingerprints())
    champion = fake_run(metrics(0.30, 0.75, 0.15), fingerprints())
    assert release.compare_validation(candidate, champion, LIMITS).status == "PASS"


def test_quality_gate_rejects_insufficient_improvement():
    candidate = fake_run(metrics(0.301), fingerprints())
    champion = fake_run(metrics(), fingerprints())
    assert release.compare_validation(candidate, champion, LIMITS).status == "FAIL"


@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_quality_gate_rejects_missing_or_nonfinite_metric(value):
    values = metrics()
    values["val_roc_auc"] = value
    decision = release.compare_validation(
        fake_run(values, fingerprints()), fake_run(metrics(), fingerprints()), LIMITS
    )
    assert decision.status == "FAIL"


def test_quality_gate_rejects_incompatible_validation_population():
    candidate_tags = fingerprints()
    champion_tags = fingerprints() | {"validation_ids_sha256": "b" * 64}
    decision = release.compare_validation(
        fake_run(metrics(0.5), candidate_tags),
        fake_run(metrics(), champion_tags),
        LIMITS,
    )
    assert decision.status == "FAIL"
    assert "incomparable" in decision.reasons[0]


def test_quality_gate_requires_bootstrap_for_old_champion():
    decision = release.compare_validation(
        fake_run(metrics(), fingerprints()), fake_run({}), LIMITS, bootstrap=True
    )
    assert decision.status == "BOOTSTRAP_REQUIRED"
    assert "baseline only" in decision.reasons[0]


def test_bundle_rejects_registration_version_mismatch(tmp_path):
    for name in release.SERVING_FILES:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "registration.json").write_text(
        '{"model_version":"1","run_id":"run-5","model_name":"m"}', encoding="utf-8"
    )
    version = SimpleNamespace(version="5", run_id="run-5", name="m")
    with pytest.raises(ValueError, match="version"):
        release.validate_bundle(tmp_path, version, fake_run(run_id="run-5"))


class MemoryS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, IfNoneMatch):
        assert IfNoneMatch == "*"
        if Key in self.objects:
            raise RuntimeError("unexpected duplicate")
        self.objects[Key] = Body

    def get_object(self, Bucket, Key):
        return {"Body": BytesIO(self.objects[Key])}


def test_publish_objects_verifies_checksums():
    s3 = MemoryS3()
    checksums = release.publish_objects(
        s3, "bucket", "releases/v5", {"model.cbm": b"model"}
    )
    assert checksums["model.cbm"] == release.sha256_bytes(b"model")


def test_failed_publish_does_not_promote():
    class BrokenS3:
        def put_object(self, **kwargs):
            raise OSError("offline")

    registry = SimpleNamespace(
        set_registered_model_alias=lambda *args: pytest.fail("promoted")
    )
    with pytest.raises(OSError):
        release.publish_then_promote(
            BrokenS3(),
            registry,
            bucket="bucket",
            prefix="release",
            files={"model.cbm": b"model"},
            version=SimpleNamespace(version="5"),
            release_uri="s3://bucket/release/",
        )


def test_publish_cli_requires_approval(monkeypatch):
    monkeypatch.setattr("sys.argv", ["release", "publish", "--version", "5"])
    monkeypatch.setattr(release.mlflow, "set_tracking_uri", lambda _: None)
    monkeypatch.setattr(release.mlflow, "MlflowClient", lambda: object())
    version = SimpleNamespace(version="5")
    run = fake_run()
    monkeypatch.setattr(
        release,
        "evaluate_version",
        lambda *args, **kwargs: (
            release.GateDecision("PASS", (), metrics()),
            version,
            run,
            None,
        ),
    )
    assert release._release_cli() == 2
