"""Reusable MLflow logging for training runs.

`MLflowTracker` wraps one MLflow run. It is inert when tracking is disabled, so callers
(e.g. non-zero DDP ranks) can use the same code path without checks. A run can be reopened
by id, which is how a restarted training attempt keeps logging into the same run.
"""

import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
from mlflow.entities import RunStatus  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from src.config import PROJECT_ROOT, resolve_path  # noqa: E402

log = logging.getLogger("tracking")


def resolve_tracking_uri(uri: str) -> str:
    """Make a relative sqlite URI absolute, so every process uses the same database file."""
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        path = Path(uri[len(prefix) :])
        if not path.is_absolute():
            path = resolve_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return prefix + path.as_posix()
    return uri


def configure_minio_env() -> None:
    """Point MLflow's S3 client at MinIO using the credentials from the environment / .env."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    if "MLFLOW_S3_ENDPOINT_URL" not in os.environ:
        scheme = "https" if os.environ.get("MINIO_SECURE", "false").lower() == "true" else "http"
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = (
            f"{scheme}://{os.environ.get('MINIO_ENDPOINT', 'localhost:9000')}"
        )
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        if key not in os.environ:
            raise RuntimeError(
                f"{key} is not set; MinIO artifact storage needs it (see .env.example)"
            )


def artifact_location(cfg) -> str:
    if cfg.artifact_store == "local":
        return resolve_path(cfg.local_artifact_dir).as_uri()
    if cfg.artifact_store == "minio":
        return f"s3://{cfg.minio_bucket}/{cfg.experiment_name}"
    raise ValueError(f"artifact_store must be 'local' or 'minio', got '{cfg.artifact_store}'")


def setup(cfg) -> MlflowClient:
    """Set the tracking URI (and MinIO credentials if needed) for this process."""
    if cfg.artifact_store == "minio":
        configure_minio_env()
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg.tracking_uri))
    return MlflowClient()


def get_or_create_experiment(cfg) -> str:
    client = setup(cfg)
    location = artifact_location(cfg)
    experiment = client.get_experiment_by_name(cfg.experiment_name)
    if experiment is None:
        return client.create_experiment(cfg.experiment_name, artifact_location=location)
    expected_scheme = location.split(":", 1)[0]
    if not experiment.artifact_location.startswith(expected_scheme):
        raise ValueError(
            f"Experiment '{cfg.experiment_name}' stores artifacts at "
            f"{experiment.artifact_location}, not in '{cfg.artifact_store}'. "
            "Use another tracking.experiment_name for that store."
        )
    return experiment.experiment_id


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


class MLflowTracker:
    def __init__(self, cfg, active: bool = True) -> None:
        self.cfg = cfg
        self.active = bool(active and cfg is not None and cfg.enabled)
        self.run_id: str | None = None
        self.resumed = False

    @classmethod
    def inactive(cls) -> "MLflowTracker":
        return cls(None, active=False)

    def start(
        self, run_name: str, run_id: str | None = None, tags: dict | None = None
    ) -> str | None:
        if not self.active:
            return None
        experiment_id = get_or_create_experiment(self.cfg)
        if run_id:
            run = mlflow.start_run(run_id=run_id)
            self.resumed = True
        else:
            run = mlflow.start_run(experiment_id=experiment_id, run_name=run_name)
        self.run_id = run.info.run_id
        if tags:
            mlflow.set_tags({k: str(v) for k, v in tags.items()})
        log.info(
            "MLflow run %s (%s) in experiment '%s'", run_name, self.run_id, self.cfg.experiment_name
        )
        return self.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        """Log params; on a resumed run, changed values are recorded as tags instead of failing."""
        if not self.active:
            return
        existing = mlflow.get_run(self.run_id).data.params
        new = {}
        for key, value in flatten(params).items():
            value = "None" if value is None else str(value)[:6000]
            if key not in existing:
                new[key] = value
            elif existing[key] != value:
                mlflow.set_tag(f"resume_override.{key}", value)
        if new:
            mlflow.log_params(new)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self.active:
            mlflow.log_metrics(
                {k: float(v) for k, v in metrics.items() if v is not None}, step=step
            )

    def set_tags(self, tags: dict[str, Any]) -> None:
        if self.active:
            mlflow.set_tags({k: str(v) for k, v in tags.items()})

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        if self.active and Path(path).exists():
            mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_dict(self, data: dict, filename: str) -> None:
        if self.active:
            mlflow.log_dict(data, filename)

    def log_pytorch_model(self, model, input_size: int, metadata: dict | None = None):
        """Log a PyTorch model with signature, and register it if a model name is configured."""
        if not self.active or not self.cfg.log_model:
            return None
        import numpy as np
        import torch
        import torchvision
        from mlflow.models import infer_signature

        model.eval()
        # A batch of 2 lets torch.export keep the batch dimension dynamic.
        example = np.zeros((2, 3, input_size, input_size), dtype=np.float32)
        with torch.inference_mode():
            output = model(torch.from_numpy(example)).numpy()
        info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            signature=infer_signature(example, output),
            input_example=example,
            registered_model_name=self.cfg.registered_model_name or None,
            pip_requirements=[
                f"torch=={torch.__version__.split('+')[0]}",
                f"torchvision=={torchvision.__version__.split('+')[0]}",
            ],
            metadata=metadata,
        )
        version = getattr(info, "registered_model_version", None)
        if version:
            log.info("Registered %s version %s", self.cfg.registered_model_name, version)
        return info

    def end(self, status: str = "FINISHED") -> None:
        if self.active and mlflow.active_run() is not None:
            mlflow.end_run(status=status)


def update_finished_run(
    cfg, run_id: str, metrics: dict, tags: dict, artifacts: list[Path], status: str
):
    """Add launcher-side data (resources, attempts, report) to a run after its workers exit."""
    client = setup(cfg)
    try:
        for key, value in metrics.items():
            if value is not None:
                client.log_metric(run_id, key, float(value))
        for key, value in tags.items():
            client.set_tag(run_id, key, str(value))
        for path in artifacts:
            if Path(path).exists():
                client.log_artifact(run_id, str(path), artifact_path="reports")
        client.set_terminated(run_id, status=status)
    except MlflowException as exc:
        log.warning("Could not update MLflow run %s: %s", run_id, exc)


FINISHED = RunStatus.to_string(RunStatus.FINISHED)
FAILED = RunStatus.to_string(RunStatus.FAILED)
