"""Show and use MLflow results of the distributed-training-platform experiment.

Commands (venv active):
  python scripts\\mlflow_results.py runs                       table of finished runs, best first
  python scripts\\mlflow_results.py compare single ddp-2w      side-by-side params, metrics, curves
  python scripts\\mlflow_results.py best                       best run, its model version and files
  python scripts\\mlflow_results.py promote                    point 'champion' at the best model
  python scripts\\mlflow_results.py fetch-checkpoint --best    download and inspect a checkpoint
  python scripts\\mlflow_results.py predict                    classify val images with the champion

Add --set experiment_name=... (any tracking.* key, repeatable) before the command
to target another experiment or tracking database.
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from tabulate import tabulate  # noqa: E402

from src.tracking import registry  # noqa: E402
from src.training.config import load_run_config  # noqa: E402

COLUMNS = [
    ("run", lambda r: r.info.run_name),
    ("workers", lambda r: r.data.params.get("num_workers")),
    ("batch/w", lambda r: r.data.params.get("batch_size")),
    ("lr", lambda r: r.data.params.get("learning_rate")),
    ("epochs", lambda r: r.data.params.get("epochs")),
    ("optim", lambda r: r.data.params.get("optimizer")),
    ("px", lambda r: r.data.params.get("input_size")),
    ("val_acc", lambda r: _metric(r, "best_val_accuracy")),
    ("val_loss", lambda r: _metric(r, "val_loss")),
    ("train_loss", lambda r: _metric(r, "train_loss")),
    ("train_acc", lambda r: _metric(r, "train_accuracy")),
    ("img/s", lambda r: _metric(r, "throughput_img_s_mean", 1)),
    ("train_s", lambda r: _metric(r, "training_duration_s", 0)),
    ("restarts", lambda r: _metric(r, "restarts", 0)),
    ("model v", lambda r: r.data.tags.get("registered_model_version", "")),
    ("run id", lambda r: r.info.run_id[:8]),
]


def _metric(run, key: str, digits: int = 3):
    value = run.data.metrics.get(key)
    return None if value is None else round(value, digits)


def cmd_runs(cfg, args) -> None:
    runs = registry.search_runs(
        cfg, args.metric, status=None if args.all else "FINISHED", limit=args.limit
    )
    rows = [[get(r) for _, get in COLUMNS] for r in runs]
    print(f"Experiment '{cfg.experiment_name}' - {len(rows)} run(s), sorted by {args.metric}\n")
    print(tabulate(rows, headers=[c for c, _ in COLUMNS], tablefmt="github"))


def cmd_compare(cfg, args) -> None:
    from mlflow.tracking import MlflowClient

    runs = [registry.find_run(cfg, name) for name in args.runs]
    names = [r.info.run_name for r in runs]
    params = sorted({k for r in runs for k in r.data.params})
    differing = [k for k in params if len({r.data.params.get(k) for r in runs}) > 1]
    print("Parameters that differ:\n")
    print(
        tabulate(
            [[k, *[r.data.params.get(k) for r in runs]] for k in differing],
            headers=["param", *names],
            tablefmt="github",
        )
    )
    metrics = [
        "best_val_accuracy",
        "val_loss",
        "train_loss",
        "train_accuracy",
        "throughput_img_s_mean",
        "training_duration_s",
        "wall_time_s",
        "peak_rss_gb",
        "avg_cpu_percent",
        "restarts",
    ]
    print("\nFinal metrics:\n")
    print(
        tabulate(
            [[m, *[_metric(r, m) for r in runs]] for m in metrics],
            headers=["metric", *names],
            tablefmt="github",
        )
    )
    client = MlflowClient()
    print("\nValidation accuracy per epoch:\n")
    histories = {
        r.info.run_name: {
            m.step: round(m.value, 3)
            for m in client.get_metric_history(r.info.run_id, "val_accuracy")
        }
        for r in runs
    }
    epochs = sorted({e for h in histories.values() for e in h})
    print(
        tabulate(
            [[e, *[histories[n].get(e) for n in names]] for e in epochs],
            headers=["epoch", *names],
            tablefmt="github",
        )
    )


def cmd_best(cfg, args) -> None:
    from mlflow.tracking import MlflowClient

    run = registry.best_run(cfg, args.metric)
    version = registry.model_version_for_run(cfg, run.info.run_id)
    print(f"Best run by {args.metric}: {run.info.run_name} ({run.info.run_id})")
    print(f"  {args.metric} = {run.data.metrics[args.metric]:.4f}")
    print(
        f"  params: workers={run.data.params.get('num_workers')} "
        f"batch={run.data.params.get('batch_size')} "
        f"lr={run.data.params.get('learning_rate')} epochs={run.data.params.get('epochs')}"
    )
    if version:
        aliases = (
            MlflowClient().get_model_version(cfg.registered_model_name, version.version).aliases
        )
        print(
            f"  registered model: {cfg.registered_model_name} version {version.version}"
            f"{' aliases ' + ', '.join(aliases) if aliases else ''}"
        )
        print(
            "  load with: mlflow.pyfunc.load_model("
            f"'models:/{cfg.registered_model_name}/{version.version}')"
        )
    print("  checkpoint artifacts:")
    for f in MlflowClient().list_artifacts(run.info.run_id, "checkpoints"):
        print(f"    - {f.path} ({f.file_size / 2**20:.1f} MB)")


def cmd_promote(cfg, args) -> None:
    run, version = registry.promote_best(cfg, args.alias, args.metric)
    print(
        f"'{args.alias}' -> {cfg.registered_model_name} version {version.version} "
        f"(run {run.info.run_name}, {args.metric}={run.data.metrics[args.metric]:.4f})"
    )
    print(f"Model URI: models:/{cfg.registered_model_name}@{args.alias}")


def cmd_fetch(cfg, args) -> None:
    import torch

    run = registry.best_run(cfg, args.metric) if args.best else registry.find_run(cfg, args.run)
    path = registry.download_checkpoint(cfg, run.info.run_id, Path(args.dest), args.which)
    state = torch.load(path, map_location="cpu", weights_only=True)
    print(f"Downloaded {args.which} checkpoint of run {run.info.run_name} to {path}")
    print(f"  size: {path.stat().st_size / 2**20:.1f} MB, keys: {sorted(state)}")
    if "global_step" in state:
        print(
            f"  epoch {state['epoch']}, global step {state['global_step']}, "
            f"world size {state.get('world_size')}, best val acc {state.get('best_accuracy'):.4f}"
        )
        print(
            "  resume training from it: copy it into checkpoints\\<run-name>\\ and run train.py "
            "with that --run-name"
        )
    else:
        print(f"  val accuracy {state['val_accuracy']:.4f}, classes: {', '.join(state['classes'])}")


def cmd_predict(cfg, args) -> None:
    import mlflow
    import numpy as np

    from src.config import resolve_path
    from src.data.sharded_dataset import ShardIndexDataset
    from src.tracking.mlflow_tracker import setup
    from src.training.trainer import prepare_batch

    setup(cfg)
    uri = args.model_uri or f"models:/{cfg.registered_model_name}@{args.alias}"
    model = mlflow.pyfunc.load_model(uri)
    input_size = model.metadata.get_input_schema().inputs[0].shape[-1]
    classes = model.metadata.metadata["classes"]
    dataset = ShardIndexDataset(resolve_path("data/shards/food101"), "val")
    indices = np.random.default_rng(0).choice(len(dataset), size=args.n, replace=False)
    rows, correct = [], 0
    for i in indices:
        image, label = dataset[int(i)]
        batch = prepare_batch(image.unsqueeze(0), input_size).numpy()
        logits = np.asarray(model.predict(batch))[0]
        probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
        pred = int(probs.argmax())
        correct += pred == label
        rows.append(
            [
                int(i),
                classes[label],
                classes[pred],
                f"{probs[pred]:.2f}",
                "yes" if pred == label else "",
            ]
        )
    print(f"Model {uri} (input {input_size}px)\n")
    print(
        tabulate(
            rows,
            headers=["val idx", "true", "predicted", "confidence", "correct"],
            tablefmt="github",
        )
    )
    print(f"\n{correct}/{args.n} correct")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="tracking.* override"
    )
    parser.add_argument("--metric", default=registry.DEFAULT_METRIC)
    sub = parser.add_subparsers(dest="command", required=True)

    runs = sub.add_parser("runs")
    runs.add_argument("--all", action="store_true", help="include failed/running runs")
    runs.add_argument("--limit", type=int, default=50)
    runs.set_defaults(func=cmd_runs)

    compare = sub.add_parser("compare")
    compare.add_argument("runs", nargs="+", help="run names or ids")
    compare.set_defaults(func=cmd_compare)

    sub.add_parser("best").set_defaults(func=cmd_best)

    promote = sub.add_parser("promote")
    promote.add_argument("--alias", default="champion")
    promote.set_defaults(func=cmd_promote)

    fetch = sub.add_parser("fetch-checkpoint")
    target = fetch.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", help="run name or id")
    target.add_argument("--best", action="store_true")
    fetch.add_argument("--which", choices=["latest", "best"], default="latest")
    fetch.add_argument("--dest", default="checkpoints/downloaded")
    fetch.set_defaults(func=cmd_fetch)

    predict = sub.add_parser("predict")
    predict.add_argument("--model-uri")
    predict.add_argument("--alias", default="champion")
    predict.add_argument("--n", type=int, default=10)
    predict.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    cfg = load_run_config(
        overrides=[s if s.startswith("tracking.") else f"tracking.{s}" for s in args.set]
    )
    args.func(cfg.tracking, args)


if __name__ == "__main__":
    main()
