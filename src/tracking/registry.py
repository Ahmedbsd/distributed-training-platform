"""Query runs, pick the best model, manage registry aliases and fetch checkpoints."""

from pathlib import Path

from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.tracking import MlflowClient

from src.tracking.mlflow_tracker import setup

DEFAULT_METRIC = "best_val_accuracy"


def experiment_id(cfg, client: MlflowClient) -> str:
    experiment = client.get_experiment_by_name(cfg.experiment_name)
    if experiment is None:
        raise LookupError(
            f"No MLflow experiment named '{cfg.experiment_name}' yet; train a model first"
        )
    return experiment.experiment_id


def search_runs(
    cfg, metric: str = DEFAULT_METRIC, status: str | None = "FINISHED", limit: int = 100
):
    client = setup(cfg)
    filter_string = f"attributes.status = '{status}'" if status else ""
    return client.search_runs(
        [experiment_id(cfg, client)],
        filter_string=filter_string,
        order_by=[f"metrics.{metric} DESC", "attributes.start_time DESC"],
        max_results=limit,
    )


def find_run(cfg, name_or_id: str) -> Run:
    """Look a run up by id, or by name (newest run with that name)."""
    client = setup(cfg)
    try:
        return client.get_run(name_or_id)
    except Exception:
        runs = client.search_runs(
            [experiment_id(cfg, client)],
            filter_string=f"attributes.run_name = '{name_or_id}'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            raise LookupError(f"No run with id or name '{name_or_id}'") from None
        return runs[0]


def best_run(cfg, metric: str = DEFAULT_METRIC) -> Run:
    runs = [r for r in search_runs(cfg, metric) if metric in r.data.metrics]
    if not runs:
        raise LookupError(f"No finished run has the metric '{metric}'")
    return runs[0]


def model_version_for_run(cfg, run_id: str) -> ModelVersion | None:
    if not cfg.registered_model_name:
        return None
    client = setup(cfg)
    versions = client.search_model_versions(
        f"name='{cfg.registered_model_name}' and run_id='{run_id}'"
    )
    return max(versions, key=lambda v: int(v.version)) if versions else None


def promote_best(
    cfg, alias: str = "champion", metric: str = DEFAULT_METRIC
) -> tuple[Run, ModelVersion]:
    """Point `alias` at the registered version of the best run."""
    run = best_run(cfg, metric)
    version = model_version_for_run(cfg, run.info.run_id)
    if version is None:
        raise LookupError(f"Best run {run.info.run_name} has no registered model version")
    client = setup(cfg)
    client.set_registered_model_alias(cfg.registered_model_name, alias, version.version)
    client.set_model_version_tag(
        cfg.registered_model_name, version.version, metric, str(run.data.metrics[metric])
    )
    return run, version


def download_checkpoint(cfg, run_id: str, dest: Path, which: str = "latest") -> Path:
    """Download the run's latest training checkpoint or its best model weights."""
    client = setup(cfg)
    files = [f.path for f in client.list_artifacts(run_id, "checkpoints")]
    if which == "best":
        wanted = [p for p in files if p.endswith("best_model.pt")]
    else:
        wanted = sorted(p for p in files if Path(p).name.startswith("step_"))[-1:]
    if not wanted:
        raise LookupError(f"Run {run_id} has no '{which}' checkpoint artifact")
    dest.mkdir(parents=True, exist_ok=True)
    return Path(client.download_artifacts(run_id, wanted[0], str(dest)))
