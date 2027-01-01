"""Typed training configuration loaded from YAML, with `section.key=value` overrides."""

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from src.config import DEFAULT_CONFIG, load_yaml, resolve_path


@dataclass
class ModelConfig:
    name: str = "resnet50"
    num_classes: int | str = "auto"
    pretrained: bool = True
    freeze_backbone: bool = False


@dataclass
class TrainingConfig:
    device: str = "cpu"
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    optimizer: str = "sgd"
    input_size: int = 224
    max_steps_per_epoch: int | None = None
    max_samples_per_epoch: int | None = None
    log_every_steps: int = 10
    eval_every_steps: int | None = None  # extra validation inside an epoch
    seed: int = 42
    num_workers: int = 0


@dataclass
class CheckpointConfig:
    dir: str = "checkpoints"
    every_steps: int = 50
    keep_last: int = 3
    resume: bool = True


@dataclass
class DistributedConfig:
    backend: str = "gloo"
    world_size: int = 1
    master_addr: str = "127.0.0.1"
    master_port: int = 0
    threads_per_worker: int | str = "auto"
    timeout_seconds: int = 120
    max_restarts: int = 0
    memory_limit_gb: float | None = None


@dataclass
class FaultConfig:
    enabled: bool = False
    rank: int = 0
    step: int = 10


@dataclass
class TrackingConfig:
    enabled: bool = True
    tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    experiment_name: str = "distributed-training-platform"
    artifact_store: str = "local"
    local_artifact_dir: str = "mlruns/artifacts"
    minio_bucket: str = "mlflow"
    registered_model_name: str | None = "food101-resnet50"
    log_model: bool = True
    log_checkpoint: bool = True
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class RunConfig:
    run_name: str = "baseline"
    shards_dir: str = "data/shards/food101"
    reports_dir: str = "reports/training"
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    fault_injection: FaultConfig = field(default_factory=FaultConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    @property
    def run_dir(self) -> Path:
        return resolve_path(self.checkpoint.dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        return _build(cls, data)


def _build(cls, data: dict[str, Any]):
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        default = f.default_factory() if callable(f.default_factory) else None
        kwargs[f.name] = _build(type(default), value) if is_dataclass(default) else value
    return cls(**kwargs)


def load_run_config(
    path: str | Path = DEFAULT_CONFIG, overrides: list[str] | None = None
) -> RunConfig:
    raw = load_yaml(path)
    data = {
        "shards_dir": raw.get("data", {}).get("shards", RunConfig.shards_dir),
        "reports_dir": f"{raw.get('paths', {}).get('reports', 'reports')}/training",
        **{
            key: raw[key]
            for key in (
                "model",
                "training",
                "checkpoint",
                "distributed",
                "fault_injection",
                "tracking",
            )
            if key in raw
        },
    }
    config = RunConfig.from_dict(data)
    for override in overrides or []:
        apply_override(config, override)
    return config


def apply_override(config: RunConfig, override: str) -> None:
    key, sep, raw_value = override.partition("=")
    if not sep:
        raise ValueError(f"Override must look like section.key=value, got '{override}'")
    target: Any = config
    *parents, name = key.strip().split(".")
    for parent in parents:
        target = getattr(target, parent)
    value = yaml.safe_load(raw_value)
    if isinstance(target, dict):
        target[name] = "" if value is None else str(value)
        return
    if not hasattr(target, name):
        raise KeyError(f"Unknown config key '{key}'")
    setattr(target, name, value)
