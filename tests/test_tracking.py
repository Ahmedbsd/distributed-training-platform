import os

import mlflow
import numpy as np
import pytest
from mlflow.tracking import MlflowClient

from src.config import resolve_path
from src.tracking import registry
from src.tracking.mlflow_tracker import MLflowTracker, resolve_tracking_uri
from src.training import train
from src.training.config import TrackingConfig

SHARDS = resolve_path("data/shards/food101/metadata.json")


@pytest.fixture
def tracking(tmp_path):
    return TrackingConfig(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        local_artifact_dir=str(tmp_path / "artifacts"),
        experiment_name="pytest-tracking",
        registered_model_name="pytest-model",
    )


def test_relative_sqlite_uri_is_made_absolute():
    uri = resolve_tracking_uri("sqlite:///mlruns/mlflow.db")
    assert uri.startswith("sqlite:///") and os.path.isabs(uri[len("sqlite:///") :])
    assert resolve_tracking_uri("http://127.0.0.1:5000") == "http://127.0.0.1:5000"


def test_inactive_tracker_is_a_no_op():
    tracker = MLflowTracker.inactive()
    assert tracker.start("x") is None
    tracker.log_params({"a": 1})
    tracker.log_metrics({"m": 1.0})
    tracker.end()


def test_tracker_reopens_run_and_keeps_changed_params_as_tags(tracking):
    tracker = MLflowTracker(tracking)
    run_id = tracker.start("unit", tags={"strategy": "single"})
    tracker.log_params({"training": {"epochs": 1, "lr": 0.1}})
    tracker.log_metrics({"val_accuracy": 0.5}, step=1)
    tracker.end()

    resumed = MLflowTracker(tracking)
    assert resumed.start("unit", run_id=run_id) == run_id
    resumed.log_params({"training": {"epochs": 2, "lr": 0.1}})
    resumed.log_metrics({"val_accuracy": 0.7}, step=2)
    resumed.end()

    run = MlflowClient().get_run(run_id)
    assert run.data.params["training.epochs"] == "1"
    assert run.data.tags["resume_override.training.epochs"] == "2"
    history = MlflowClient().get_metric_history(run_id, "val_accuracy")
    assert [(m.step, m.value) for m in history] == [(1, 0.5), (2, 0.7)]


@pytest.mark.skipif(not SHARDS.exists(), reason="run `dvc repro` first")
def test_training_run_is_tracked_registered_and_retrievable(tracking, tmp_path):
    overrides = [
        f"tracking.tracking_uri={tracking.tracking_uri}",
        f"tracking.local_artifact_dir={tracking.local_artifact_dir}",
        f"tracking.experiment_name={tracking.experiment_name}",
        f"tracking.registered_model_name={tracking.registered_model_name}",
        f"checkpoint.dir={tmp_path.as_posix()}",
        f"reports_dir={tmp_path.as_posix()}",
        "model.pretrained=false",
        "training.input_size=32",
        "training.max_steps_per_epoch=2",
    ]
    args = [
        "--run-name",
        "pytest-tracked",
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--fresh",
        "--set",
        *overrides,
    ]
    assert train.main(args) == 0

    run = registry.find_run(tracking, "pytest-tracked")
    assert run.info.status == "FINISHED"
    for param in ("learning_rate", "batch_size", "epochs", "num_workers", "optimizer", "model"):
        assert param in run.data.params
    for metric in (
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy",
        "training_duration_s",
        "throughput_img_s",
        "wall_time_s",
        "peak_rss_gb",
    ):
        assert metric in run.data.metrics
    files = {f.path for f in MlflowClient().list_artifacts(run.info.run_id, "checkpoints")}
    assert "checkpoints/best_model.pt" in files and any("step_" in f for f in files)

    _, version = registry.promote_best(tracking, alias="champion")
    assert version.run_id == run.info.run_id
    checkpoint = registry.download_checkpoint(tracking, run.info.run_id, tmp_path / "dl")
    assert checkpoint.exists() and checkpoint.name.startswith("step_")

    model = mlflow.pyfunc.load_model(f"models:/{tracking.registered_model_name}@champion")
    logits = model.predict(np.zeros((2, 3, 32, 32), dtype=np.float32))
    assert np.asarray(logits).shape == (2, 10)


def test_minio_artifact_store(tracking, tmp_path):
    try:
        from src.storage.minio_store import client_from_env

        minio = client_from_env()
        minio.bucket_exists("mlflow")
    except Exception as exc:
        pytest.skip(f"MinIO not reachable: {exc}")

    tracking.artifact_store = "minio"
    tracking.experiment_name = f"pytest-minio-{tmp_path.name}"
    note = tmp_path / "note.txt"
    note.write_text("stored in MinIO")
    tracker = MLflowTracker(tracking)
    run_id = tracker.start("minio-artifacts")
    tracker.log_artifact(note, "notes")
    tracker.end()

    run = MlflowClient().get_run(run_id)
    assert run.info.artifact_uri.startswith("s3://mlflow/")
    prefix = run.info.artifact_uri.removeprefix("s3://mlflow/")
    objects = [o.object_name for o in minio.list_objects("mlflow", prefix=prefix, recursive=True)]
    try:
        assert any(name.endswith("notes/note.txt") for name in objects)
    finally:
        for name in objects:
            minio.remove_object("mlflow", name)
