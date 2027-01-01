"""Training worker: one copy runs per rank; with world_size 1 it is single-process training."""

import json
import logging
import math
import os
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from src.data.sharded_dataset import ShardIndexDataset
from src.distributed.env import (
    DistContext,
    all_reduce_sum,
    barrier,
    cleanup_distributed,
    configure_threads,
    init_distributed,
    max_divergence,
    resolve_threads,
    same_on_all_ranks,
)
from src.distributed.sampler import EvalShardSampler, ResumableDistributedSampler
from src.models.resnet import (
    build_resnet50,
    count_parameters,
    param_checksum,
    set_frozen_batchnorm_eval,
)
from src.tracking.mlflow_tracker import MLflowTracker
from src.training.checkpoint import list_checkpoints, load_latest_valid, save_checkpoint
from src.training.config import RunConfig, resolve_path
from src.training.monitor import cpu_seconds_used

log = logging.getLogger("trainer")

METRICS_NAME = "metrics.json"
FAULT_EXIT_CODE = 17


def setup_logging(rank: int) -> None:
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s [rank {rank}] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


class Terminated(BaseException):
    """Raised in a worker that received SIGTERM (for example a Katib early-stopped trial).

    A BaseException, like KeyboardInterrupt, so library code that catches Exception (such as
    MLflow's HTTP retries) cannot swallow it.
    """


def raise_terminated(signum, frame) -> None:
    raise Terminated(f"received signal {signum}")


def metrics_line(record: dict, cpu_seconds: float) -> str:
    """One `name=value` line per epoch, prefixed by an RFC 3339 timestamp (Katib StdOut format)."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return (
        f"{stamp} epoch={record['epoch']} val_accuracy={record['val_accuracy']:.4f} "
        f"val_loss={record['val_loss']:.4f} train_loss={record['train_loss']:.4f} "
        f"cpu_seconds={cpu_seconds:.1f}"
    )


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def prepare_batch(
    images: torch.Tensor, input_size: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Resize to the input size and, when a generator is given (training), apply random flips."""
    if images.shape[-1] != input_size:
        images = F.interpolate(
            images, size=input_size, mode="bilinear", antialias=True, align_corners=False
        )
    if generator is not None:
        flip = torch.rand(images.shape[0], generator=generator) < 0.5
        images[flip] = images[flip].flip(-1)
    return images


def build_optimizer(model: nn.Module, cfg: RunConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    t = cfg.training
    if t.optimizer == "sgd":
        return torch.optim.SGD(
            params, lr=t.learning_rate, momentum=t.momentum, weight_decay=t.weight_decay
        )
    if t.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=t.learning_rate, weight_decay=t.weight_decay)
    raise ValueError(f"Unknown optimizer '{t.optimizer}'")


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, ctx: DistContext, input_size: int) -> dict:
    model.eval()
    loss_sum, correct, count = 0.0, 0.0, 0.0
    for images, labels in loader:
        logits = model(prepare_batch(images, input_size))
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.numel()
    loss_sum, correct, count = all_reduce_sum(ctx, [loss_sum, correct, count])
    return {
        "val_loss": loss_sum / max(count, 1),
        "val_accuracy": correct / max(count, 1),
        "val_samples": int(count),
    }


class Trainer:
    def __init__(self, cfg: RunConfig, ctx: DistContext, attempt: int, threads: int) -> None:
        self.cfg, self.ctx, self.attempt, self.threads = cfg, ctx, attempt, threads
        self.run_dir = cfg.run_dir
        if ctx.is_main:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        t = cfg.training
        torch.manual_seed(t.seed)

        shards_dir = resolve_path(cfg.shards_dir)
        self.train_set = ShardIndexDataset(shards_dir, "train")
        self.val_set = ShardIndexDataset(shards_dir, "val")
        self.classes = self.train_set.metadata["classes"]
        num_classes = (
            self.train_set.num_classes
            if cfg.model.num_classes == "auto"
            else int(cfg.model.num_classes)
        )

        self.num_classes = num_classes
        model = build_resnet50(num_classes, cfg.model.pretrained, cfg.model.freeze_backbone)
        self.total_params, self.trainable_params = count_parameters(model)
        self.model = DDP(model) if ctx.enabled else model
        self.optimizer = build_optimizer(model, cfg)

        self.sampler = ResumableDistributedSampler(
            self.train_set, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=True, seed=t.seed
        )
        steps = self.sampler.num_samples // t.batch_size
        if t.max_samples_per_epoch:
            steps = min(steps, t.max_samples_per_epoch // (t.batch_size * ctx.world_size))
        self.steps_per_epoch = min(steps, t.max_steps_per_epoch or steps)
        if self.steps_per_epoch == 0:
            raise ValueError("batch_size is larger than the per-worker partition")
        total_steps = t.epochs * self.steps_per_epoch
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)),
        )
        self.val_loader = DataLoader(
            self.val_set,
            batch_size=t.batch_size,
            sampler=EvalShardSampler(len(self.val_set), ctx.rank, ctx.world_size),
            num_workers=t.num_workers,
        )

        self.epoch, self.step_in_epoch, self.global_step = 0, 0, 0
        self.history: list[dict] = []
        self.sync_checks: list[dict] = []
        self.best_accuracy = -1.0
        self.resumed_from: dict | None = None
        self.tracker = MLflowTracker(cfg.tracking, active=ctx.is_main)
        self.mlflow_run_id: str | None = None
        # Timing of this attempt: validation passes and checkpoint saves are tracked apart, so
        # training time excludes evaluation and the cost of checkpointing can be reported.
        self.fit_start = time.perf_counter()
        self.evaluations: list[dict] = []
        self.eval_seconds = 0.0
        self.checkpoint_seconds: list[float] = []

    def augment_generator(self) -> torch.Generator:
        """Seeded by rank and step, so a resumed run repeats exactly the same augmentations."""
        seed = self.cfg.training.seed * 1_000_003 + self.ctx.rank * 100_003 + self.global_step
        return torch.Generator().manual_seed(seed)

    def resume(self) -> None:
        found = load_latest_valid(self.run_dir) if self.cfg.checkpoint.resume else None
        # Each rank reads the checkpoint itself. If one of them could not (a corrupt file, or a
        # failed read under memory pressure) the ranks would train from different steps and
        # block in the first collective, so stop all of them with the same error instead.
        found_step = found[1]["global_step"] if found else -1
        if not same_on_all_ranks(self.ctx, found_step):
            raise RuntimeError(
                f"Workers resumed from different checkpoints (rank {self.ctx.rank}: "
                f"{found[0].name if found else 'none'}); not starting out of step"
            )
        if found is None:
            return
        path, state = found
        unwrap(self.model).load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.epoch, self.step_in_epoch, self.global_step = (
            state["epoch"],
            state["step_in_epoch"],
            state["global_step"],
        )
        self.history = state.get("history", [])
        self.best_accuracy = state.get("best_accuracy", -1.0)
        self.mlflow_run_id = state.get("mlflow_run_id")
        same_layout = (state.get("world_size"), state.get("batch_size")) == (
            self.ctx.world_size,
            self.cfg.training.batch_size,
        )
        if not same_layout and self.step_in_epoch:
            log.warning(
                "World size or batch size changed; restarting epoch %d from its beginning",
                self.epoch,
            )
            self.step_in_epoch = 0
        self.resumed_from = {
            "checkpoint": path.name,
            "epoch": self.epoch,
            "step_in_epoch": self.step_in_epoch,
            "global_step": self.global_step,
        }
        log.info(
            "Resumed from %s (epoch %d, step %d/%d, global step %d)",
            path.name,
            self.epoch,
            self.step_in_epoch,
            self.steps_per_epoch,
            self.global_step,
        )

    def checkpoint(self) -> None:
        started = time.perf_counter()
        if self.ctx.is_main:
            state = {
                "model": unwrap(self.model).state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "epoch": self.epoch,
                "step_in_epoch": self.step_in_epoch,
                "global_step": self.global_step,
                "world_size": self.ctx.world_size,
                "batch_size": self.cfg.training.batch_size,
                "history": self.history,
                "best_accuracy": self.best_accuracy,
                "classes": self.classes,
                "rng_state": torch.get_rng_state(),
                "mlflow_run_id": self.mlflow_run_id,
            }
            path = save_checkpoint(state, self.run_dir, self.cfg.checkpoint.keep_last)
            log.info("Saved checkpoint %s", path.name)
        barrier(self.ctx)
        self.checkpoint_seconds.append(time.perf_counter() - started)

    def validate(self) -> dict:
        """Run a validation pass and record when it happened, in wall and training time."""
        started = time.perf_counter()
        wall = started - self.fit_start
        record = {
            "global_step": self.global_step,
            "epoch": round(self.global_step / self.steps_per_epoch, 3),
            "wall_seconds": round(wall, 2),
            "train_seconds": round(wall - self.eval_seconds, 2),
        }
        metrics = evaluate(
            unwrap(self.model), self.val_loader, self.ctx, self.cfg.training.input_size
        )
        self.eval_seconds += time.perf_counter() - started
        self.evaluations.append(
            {**record, "val_accuracy": metrics["val_accuracy"], "val_loss": metrics["val_loss"]}
        )
        return metrics

    def check_sync(self, label: str) -> None:
        divergence = max_divergence(self.ctx, param_checksum(unwrap(self.model)))
        self.sync_checks.append(
            {"at": label, "global_step": self.global_step, "max_divergence": divergence}
        )
        log.info("Parameter sync check (%s): max divergence across ranks = %.3g", label, divergence)

    def maybe_inject_fault(self) -> None:
        fault = self.cfg.fault_injection
        if (
            fault.enabled
            and self.attempt == 0
            and self.ctx.rank == fault.rank
            and self.global_step == fault.step
        ):
            logging.getLogger("trainer").error(
                "Simulated failure: rank %d crashing at global step %d",
                self.ctx.rank,
                self.global_step,
            )
            sys.stdout.flush()
            os._exit(FAULT_EXIT_CODE)

    def train_epoch(self) -> dict:
        t = self.cfg.training
        self.model.train()
        if self.cfg.model.freeze_backbone:
            set_frozen_batchnorm_eval(self.model)
        self.sampler.set_epoch(self.epoch)
        self.sampler.set_start_index(self.step_in_epoch * t.batch_size)
        loader = DataLoader(
            self.train_set,
            batch_size=t.batch_size,
            sampler=self.sampler,
            num_workers=t.num_workers,
            drop_last=True,
        )

        loss_sum, correct, seen = 0.0, 0.0, 0.0
        start = time.perf_counter()
        for images, labels in loader:
            if self.step_in_epoch >= self.steps_per_epoch:
                break
            augment_rng = self.augment_generator()
            logits = self.model(prepare_batch(images, t.input_size, augment_rng))
            loss = F.cross_entropy(logits, labels)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            self.step_in_epoch += 1
            self.global_step += 1
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.numel()

            if self.global_step == 1 or (self.resumed_from and not self.sync_checks):
                self.check_sync("first step")
            if (
                self.step_in_epoch % t.log_every_steps == 0
                or self.step_in_epoch == self.steps_per_epoch
            ):
                elapsed = time.perf_counter() - start
                log.info(
                    "epoch %d step %d/%d loss %.4f lr %.5f %.1f img/s per worker",
                    self.epoch + 1,
                    self.step_in_epoch,
                    self.steps_per_epoch,
                    loss.item(),
                    self.scheduler.get_last_lr()[0],
                    seen / elapsed,
                )
                self.tracker.log_metrics(
                    {
                        "train_loss_step": loss.item(),
                        "learning_rate": self.scheduler.get_last_lr()[0],
                    },
                    step=self.global_step,
                )
            self.maybe_inject_fault()
            if (
                self.cfg.checkpoint.every_steps
                and self.global_step % self.cfg.checkpoint.every_steps == 0
            ):
                self.checkpoint()
            if (
                t.eval_every_steps
                and self.global_step % t.eval_every_steps == 0
                and self.step_in_epoch < self.steps_per_epoch
            ):
                paused = time.perf_counter()
                self.validate()
                self.model.train()
                if self.cfg.model.freeze_backbone:
                    set_frozen_batchnorm_eval(self.model)
                start += time.perf_counter() - paused

        elapsed = time.perf_counter() - start
        loss_sum, correct, seen, elapsed_sum = all_reduce_sum(
            self.ctx, [loss_sum, correct, seen, elapsed]
        )
        mean_elapsed = elapsed_sum / self.ctx.world_size
        return {
            "train_loss": loss_sum / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "train_samples": int(seen),
            "train_seconds": round(mean_elapsed, 2),
            "throughput_img_s": round(seen / max(mean_elapsed, 1e-9), 2),
        }

    def save_best(self, accuracy: float) -> None:
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            if self.ctx.is_main:
                torch.save(
                    {
                        "model": unwrap(self.model).state_dict(),
                        "classes": self.classes,
                        "val_accuracy": accuracy,
                        "epoch": self.epoch,
                    },
                    self.run_dir / "best_model.pt",
                )

    def write_metrics(self, status: str, wall_seconds: float) -> None:
        if not self.ctx.is_main:
            return
        metrics = {
            "status": status,
            "attempt": self.attempt,
            "world_size": self.ctx.world_size,
            "threads_per_worker": self.threads,
            "steps_per_epoch": self.steps_per_epoch,
            "global_step": self.global_step,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "resumed_from": self.resumed_from,
            "sync_checks": self.sync_checks,
            "best_val_accuracy": self.best_accuracy,
            "wall_seconds_this_attempt": round(wall_seconds, 2),
            "history": self.history,
            "evaluations": self.evaluations,
            "eval_seconds": round(self.eval_seconds, 2),
            "checkpoint_seconds": [round(s, 3) for s in self.checkpoint_seconds],
            "mlflow_run_id": self.mlflow_run_id,
            "mlflow_experiment": self.cfg.tracking.experiment_name
            if self.cfg.tracking.enabled
            else None,
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / METRICS_NAME).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    def fit(self) -> None:
        wall = self.fit_start = time.perf_counter()
        self.resume()
        self.start_tracking()
        log.info(
            "ResNet-50: %.1fM params (%.1fM trainable), %d classes, world size %d, "
            "%d threads/worker, "
            "%d steps/epoch x %d per worker",
            self.total_params / 1e6,
            self.trainable_params / 1e6,
            len(self.classes),
            self.ctx.world_size,
            self.threads,
            self.steps_per_epoch,
            self.cfg.training.batch_size,
        )
        while self.epoch < self.cfg.training.epochs:
            train_metrics = self.train_epoch()
            val_metrics = self.validate()
            record = {"epoch": self.epoch + 1, **train_metrics, **val_metrics}
            self.history.append(record)
            log.info(
                "epoch %d done: train loss %.4f acc %.3f | val loss %.4f acc %.3f | "
                "%.1fs, %.1f img/s",
                record["epoch"],
                record["train_loss"],
                record["train_accuracy"],
                record["val_loss"],
                record["val_accuracy"],
                record["train_seconds"],
                record["throughput_img_s"],
            )
            cpu_seconds = cpu_seconds_used()
            if self.ctx.is_main:
                print(metrics_line(record, cpu_seconds), flush=True)
            self.tracker.log_metrics(
                {
                    "train_loss": record["train_loss"],
                    "train_accuracy": record["train_accuracy"],
                    "val_loss": record["val_loss"],
                    "val_accuracy": record["val_accuracy"],
                    "epoch_seconds": record["train_seconds"],
                    "throughput_img_s": record["throughput_img_s"],
                    "cpu_seconds": cpu_seconds,
                },
                step=record["epoch"],
            )
            self.save_best(val_metrics["val_accuracy"])
            self.epoch += 1
            self.step_in_epoch = 0
            self.checkpoint()
            self.write_metrics("running", time.perf_counter() - wall)
        self.check_sync("end of training")
        self.write_metrics("completed", time.perf_counter() - wall)
        self.finish_tracking()

    def tracking_params(self) -> dict:
        t, d, m = self.cfg.training, self.cfg.distributed, self.cfg.model
        meta = self.train_set.metadata
        return {
            "model": m.name,
            "pretrained": m.pretrained,
            "freeze_backbone": m.freeze_backbone,
            "num_classes": self.num_classes,
            "learning_rate": t.learning_rate,
            "batch_size": t.batch_size,
            "global_batch_size": t.batch_size * self.ctx.world_size,
            "epochs": t.epochs,
            "optimizer": t.optimizer,
            "momentum": t.momentum,
            "weight_decay": t.weight_decay,
            "input_size": t.input_size,
            "max_steps_per_epoch": t.max_steps_per_epoch,
            "steps_per_epoch": self.steps_per_epoch,
            "seed": t.seed,
            "num_workers": self.ctx.world_size,
            "backend": d.backend,
            "threads_per_worker": self.threads,
            "loader_workers": t.num_workers,
            "dataset": meta["dataset"],
            "dataset_revision": meta["source"].get("hf_revision", "")[:12],
            "train_images": len(self.train_set),
            "val_images": len(self.val_set),
            "checkpoint_every_steps": self.cfg.checkpoint.every_steps,
        }

    def start_tracking(self) -> None:
        self.mlflow_run_id = self.tracker.start(
            self.cfg.run_name,
            run_id=self.mlflow_run_id,
            tags={
                "strategy": "ddp" if self.ctx.enabled else "single",
                "framework": f"pytorch {torch.__version__}",
                "data_version": shards_data_version(),
                "classes": ",".join(self.classes),
                **self.cfg.tracking.tags,
            },
        )
        self.tracker.log_params(self.tracking_params())
        if self.resumed_from:
            self.tracker.set_tags(
                {f"resumed_attempt_{self.attempt}": self.resumed_from["checkpoint"]}
            )

    def finish_tracking(self) -> None:
        if not self.tracker.active:
            return
        self.tracker.log_metrics(
            {
                "best_val_accuracy": self.best_accuracy,
                "training_duration_s": sum(h["train_seconds"] for h in self.history),
                "throughput_img_s_mean": sum(h["throughput_img_s"] for h in self.history)
                / max(len(self.history), 1),
            }
        )
        self.tracker.log_dict(self.cfg.to_dict(), "config/run_config.json")
        self.tracker.log_metrics({"cpu_seconds_total": cpu_seconds_used()})
        self.tracker.log_artifact(self.run_dir / METRICS_NAME, "reports")
        if self.cfg.tracking.log_checkpoint:
            checkpoints = list_checkpoints(self.run_dir)
            if checkpoints:
                self.tracker.log_artifact(checkpoints[-1], "checkpoints")
            self.tracker.log_artifact(self.run_dir / "best_model.pt", "checkpoints")
        best = self.run_dir / "best_model.pt"
        if best.exists():
            model = build_resnet50(self.num_classes, pretrained=False)
            model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["model"])
            try:
                info = self.tracker.log_pytorch_model(
                    model,
                    self.cfg.training.input_size,
                    metadata={"classes": self.classes, "val_accuracy": self.best_accuracy},
                )
            except Exception as exc:
                log.error("Model logging failed (training results are kept): %s", exc)
                self.tracker.set_tags({"model_logging_error": f"{type(exc).__name__}: {exc}"[:500]})
                info = None
            version = getattr(info, "registered_model_version", None)
            if version:
                self.tracker.set_tags({"registered_model_version": version})
        self.tracker.end("FINISHED")


def train_worker(
    rank: int, cfg_dict: dict, world_size: int, master_port: int, attempt: int = 0
) -> None:
    setup_logging(rank)
    cfg = RunConfig.from_dict(cfg_dict)
    d = cfg.distributed
    threads = resolve_threads(d.threads_per_worker, world_size)
    configure_threads(threads)
    ctx = init_distributed(
        rank, world_size, d.master_addr, master_port, d.backend, d.timeout_seconds
    )
    signal.signal(signal.SIGTERM, raise_terminated)
    try:
        trainer = Trainer(cfg, ctx, attempt, threads)
        try:
            trainer.fit()
        except Terminated:
            log.warning("Training stopped by SIGTERM after %d epoch(s)", len(trainer.history))
            trainer.tracker.set_tags({"stopped_by": "SIGTERM"})
            trainer.tracker.end("KILLED")
            raise SystemExit(128 + signal.SIGTERM) from None
        except BaseException:
            trainer.tracker.end("FAILED")
            raise
    finally:
        cleanup_distributed()


def metrics_path(run_dir: Path) -> Path:
    return run_dir / METRICS_NAME


def shards_data_version() -> str:
    """DVC hash of the shards the run trained on, for data lineage."""
    import yaml

    lock = resolve_path("dvc.lock")
    if not lock.exists():
        return "unknown"
    stages = yaml.safe_load(lock.read_text(encoding="utf-8")).get("stages", {})
    for out in stages.get("shard", {}).get("outs", []):
        if out.get("path") == "data/shards/food101":
            return out.get("md5", "unknown")
    return "unknown"
