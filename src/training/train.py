"""Train ResNet-50 on the Food-101 shards, on 1 to N CPU processes.

Examples (PowerShell, venv active):
  python -m src.training.train --run-name baseline
  python -m src.training.train --run-name ddp2 --world-size 2 --epochs 1
  python -m src.training.train --run-name quick \
      --set training.input_size=128 training.max_steps_per_epoch=10
  python -m src.training.train --run-name crash --world-size 2 --max-restarts 1 \
      --set fault_injection.enabled=true fault_injection.rank=1 fault_injection.step=6

Inside a torchrun / Kubernetes pod (RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT set),
the process trains as that single rank instead of spawning workers.
"""

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from src.config import resolve_path
from src.distributed.launcher import launch
from src.models.resnet import download_pretrained_weights
from src.tracking.mlflow_tracker import FAILED, FINISHED, update_finished_run
from src.training.config import RunConfig, load_run_config
from src.training.trainer import metrics_path, train_worker

log = logging.getLogger("train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-name")
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--max-restarts", type=int)
    parser.add_argument("--fresh", action="store_true", help="delete this run's checkpoints first")
    parser.add_argument(
        "--set",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="config overrides; repeat the flag or list several after one --set",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> RunConfig:
    shortcuts = {
        "run_name": args.run_name,
        "distributed.world_size": args.world_size,
        "training.epochs": args.epochs,
        "training.batch_size": args.batch_size,
        "training.learning_rate": args.lr,
        "distributed.max_restarts": args.max_restarts,
    }
    overrides = [f"{key}={value}" for key, value in shortcuts.items() if value is not None]
    return load_run_config(resolve_path(args.config), overrides + args.set)


def run_from_env(cfg: RunConfig) -> None:
    """Single-rank mode for torchrun or Kubernetes, where each process is started externally."""
    cfg.distributed.master_addr = os.environ.get("MASTER_ADDR", cfg.distributed.master_addr)
    restart = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
    train_worker(
        int(os.environ["RANK"]),
        cfg.to_dict(),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["MASTER_PORT"]),
        restart,
    )


def write_report(cfg: RunConfig, result, started: datetime) -> Path:
    metrics_file = metrics_path(cfg.run_dir)
    metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
    report = {
        "run_name": cfg.run_name,
        "started": started.isoformat(timespec="seconds"),
        "succeeded": result.succeeded,
        "total_seconds": round(sum(a.seconds for a in result.attempts), 2),
        "attempts": [vars(a) for a in result.attempts],
        "metrics": metrics,
        "config": cfg.to_dict(),
    }
    path = resolve_path(cfg.reports_dir) / f"{cfg.run_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def record_in_mlflow(cfg: RunConfig, result, report: Path) -> None:
    """Attach launcher-side resource usage and the run report to the run's MLflow entry."""
    metrics_file = metrics_path(cfg.run_dir)
    if not cfg.tracking.enabled or not metrics_file.exists():
        return
    run_id = json.loads(metrics_file.read_text(encoding="utf-8")).get("mlflow_run_id")
    if not run_id:
        return
    resources = [a.resources for a in result.attempts]
    update_finished_run(
        cfg.tracking,
        run_id,
        metrics={
            "wall_time_s": sum(a.seconds for a in result.attempts),
            "attempts": len(result.attempts),
            "restarts": len(result.attempts) - 1,
            "peak_rss_gb": max(r.get("peak_rss_gb", 0) for r in resources),
            "peak_worker_rss_gb": max(r.get("peak_worker_rss_gb", 0) for r in resources),
            "avg_cpu_percent": resources[-1].get("avg_cpu_percent_of_machine"),
        },
        tags={"attempt_statuses": ",".join(a.status for a in result.attempts)},
        artifacts=[report],
        status=FINISHED if result.succeeded else FAILED,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    args = parse_args(argv)
    cfg = build_config(args)

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        run_from_env(cfg)
        return 0

    if args.fresh and cfg.run_dir.exists():
        shutil.rmtree(cfg.run_dir)
    if cfg.model.pretrained:
        download_pretrained_weights()

    def force_resume(cfg_dict: dict) -> dict:
        cfg_dict["checkpoint"]["resume"] = True
        return cfg_dict

    started = datetime.now()
    d = cfg.distributed
    result = launch(
        train_worker,
        cfg.to_dict(),
        d.world_size,
        d.master_addr,
        d.master_port,
        d.max_restarts,
        d.memory_limit_gb,
        on_restart=force_resume,
    )
    report = write_report(cfg, result, started)
    record_in_mlflow(cfg, result, report)
    log.info(
        "%s after %d attempt(s); report: %s",
        "Succeeded" if result.succeeded else "FAILED",
        len(result.attempts),
        report,
    )
    return 0 if result.succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
