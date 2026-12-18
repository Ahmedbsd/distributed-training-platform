"""CPU FSDP experiments with PyTorch's FSDP2 (`torch.distributed.fsdp.fully_shard`) over Gloo.

Modes:
  compat    Small MLP. Checks that parameters are really sharded, that FSDP training matches a
            single-process reference numerically, and that a sharded checkpoint round-trips.
  resnet50  A few ResNet-50 training steps on the Food-101 shards, recording time and the
            per-rank parameter memory saved by sharding.

Usage:  python -m src.distributed.fsdp_experiment --mode compat --world-size 2
        python -m src.distributed.fsdp_experiment --mode resnet50 --world-size 2 --steps 6
"""

import argparse
import importlib.util
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from src.config import resolve_path
from src.distributed.env import (
    cleanup_distributed,
    configure_threads,
    init_distributed,
    resolve_threads,
)
from src.distributed.launcher import launch

log = logging.getLogger("fsdp")
REPORT_DIR = "reports/fsdp"


def fsdp_support() -> dict:
    info = {"torch": torch.__version__, "gloo": dist.is_available() and dist.is_gloo_available()}
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401

        info["fsdp2_fully_shard"] = True
    except ImportError:
        info["fsdp2_fully_shard"] = False
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel  # noqa: F401

        info["fsdp1_class"] = True
    except ImportError:
        info["fsdp1_class"] = False
    info["distributed_checkpoint"] = (
        importlib.util.find_spec("torch.distributed.checkpoint") is not None
    )
    info["supported"] = info["gloo"] and info["fsdp2_fully_shard"]
    return info


def make_mlp() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 8)
    )


def local_param_bytes(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        local = p.to_local() if hasattr(p, "to_local") else p
        total += local.numel() * local.element_size()
    return total


def full_param_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def run_compat(rank: int, world_size: int, steps: int) -> dict:
    from torch.distributed.fsdp import fully_shard

    generator = torch.Generator().manual_seed(1)
    inputs = torch.randn(steps, 8 * world_size, 64, generator=generator)
    targets = torch.randint(0, 8, (steps, 8 * world_size), generator=generator)

    reference = make_mlp()
    ref_opt = torch.optim.SGD(reference.parameters(), lr=0.05)
    for x, y in zip(inputs, targets, strict=True):
        ref_opt.zero_grad()
        F.cross_entropy(reference(x), y).backward()
        ref_opt.step()

    model = make_mlp()
    for layer in model:
        if isinstance(layer, nn.Linear):
            fully_shard(layer)
    fully_shard(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for x, y in zip(inputs, targets, strict=True):
        local_x = x.chunk(world_size)[rank]
        local_y = y.chunk(world_size)[rank]
        optimizer.zero_grad()
        F.cross_entropy(model(local_x), local_y).backward()
        optimizer.step()

    full = [p.full_tensor() for p in model.parameters()]
    max_diff = max(
        (a - b).abs().max().item() for a, b in zip(full, reference.parameters(), strict=True)
    )
    result = {
        "sharded_param_type": type(next(model.parameters())).__name__,
        "local_param_bytes": local_param_bytes(model),
        "full_param_bytes": full_param_bytes(reference),
        "max_abs_diff_vs_single_process": max_diff,
        "matches_reference": max_diff < 1e-5,
    }
    result["dcp_checkpoint"] = check_distributed_checkpoint(model, rank)
    return result


def check_distributed_checkpoint(model: nn.Module, rank: int) -> str:
    """Save a sharded checkpoint with torch.distributed.checkpoint and load it into a new model."""
    try:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            set_model_state_dict,
        )
        from torch.distributed.fsdp import fully_shard

        directory = [tempfile.mkdtemp(prefix="dcp_")] if rank == 0 else [None]
        dist.broadcast_object_list(directory, src=0)
        dcp.save(get_model_state_dict(model), checkpoint_id=directory[0])

        restored = nn.Sequential(*[type(m)(*_ctor_args(m)) for m in model])
        for layer in restored:
            if isinstance(layer, nn.Linear):
                fully_shard(layer)
        fully_shard(restored)
        state = get_model_state_dict(restored)
        dcp.load(state, checkpoint_id=directory[0])
        set_model_state_dict(restored, state)
        same = all(
            torch.equal(a.full_tensor(), b.full_tensor())
            for a, b in zip(model.parameters(), restored.parameters(), strict=True)
        )
        return "ok" if same else "mismatch after reload"
    except Exception as exc:
        return f"failed: {type(exc).__name__}: {exc}"


def _ctor_args(module: nn.Module) -> tuple:
    if isinstance(module, nn.Linear):
        return module.in_features, module.out_features
    return ()


def run_resnet50(rank: int, world_size: int, steps: int, batch_size: int, input_size: int) -> dict:
    from torch.distributed.fsdp import fully_shard
    from torch.utils.data import DataLoader, DistributedSampler

    from src.data.sharded_dataset import ShardIndexDataset
    from src.models.resnet import build_resnet50
    from src.training.trainer import prepare_batch

    dataset = ShardIndexDataset(resolve_path("data/shards/food101"), "train")
    model = build_resnet50(dataset.num_classes, pretrained=True)
    full_bytes = full_param_bytes(model)
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        for block in stage:
            fully_shard(block)
    fully_shard(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, seed=0)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)
    losses, step_times = [], []
    model.train()
    for step, (images, labels) in enumerate(loader):
        if step >= steps:
            break
        start = time.perf_counter()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(prepare_batch(images, input_size)), labels)
        loss.backward()
        optimizer.step()
        step_times.append(time.perf_counter() - start)
        losses.append(round(loss.item(), 4))
        log.info(
            "FSDP ResNet-50 step %d/%d loss %.4f %.2fs",
            step + 1,
            steps,
            loss.item(),
            step_times[-1],
        )

    timed = step_times[1:] or step_times
    return {
        "steps": len(losses),
        "losses_rank0": losses,
        "mean_step_seconds": round(sum(timed) / len(timed), 3),
        "throughput_img_s": round(batch_size * world_size * len(timed) / sum(timed), 2),
        "local_param_bytes": local_param_bytes(model),
        "full_param_bytes": full_bytes,
    }


def fsdp_worker(rank: int, cfg: dict, world_size: int, port: int, attempt: int = 0) -> None:
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s [rank {rank}] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    configure_threads(resolve_threads("auto", world_size))
    init_distributed(rank, world_size, "127.0.0.1", port, "gloo", timeout_seconds=300)
    try:
        if cfg["mode"] == "compat":
            result = run_compat(rank, world_size, cfg["steps"])
        else:
            result = run_resnet50(
                rank, world_size, cfg["steps"], cfg["batch_size"], cfg["input_size"]
            )
        gathered = [None] * world_size
        dist.all_gather_object(gathered, result)
        if rank == 0:
            Path(cfg["output"]).write_text(json.dumps(gathered, indent=2), encoding="utf-8")
    finally:
        cleanup_distributed()


def run_experiment(
    mode: str, world_size: int, steps: int, batch_size: int = 8, input_size: int = 128
) -> dict:
    support = fsdp_support()
    report = {"mode": mode, "world_size": world_size, "support": support}
    if not support["supported"]:
        report["status"] = "skipped: FSDP2 or Gloo not available in this PyTorch build"
        return report

    output = resolve_path(REPORT_DIR) / f"{mode}_ws{world_size}.ranks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "mode": mode,
        "steps": steps,
        "batch_size": batch_size,
        "input_size": input_size,
        "output": str(output),
    }
    result = launch(fsdp_worker, cfg, world_size)
    attempt = result.attempts[-1]
    report.update(
        {
            "status": attempt.status,
            "error": attempt.error,
            "seconds": attempt.seconds,
            "resources": attempt.resources,
        }
    )
    if output.exists():
        report["ranks"] = json.loads(output.read_text(encoding="utf-8"))
        output.unlink()
    path = resolve_path(REPORT_DIR) / f"{mode}_ws{world_size}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(path)
    return report


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["compat", "resnet50"], default="compat")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--input-size", type=int, default=128)
    args = parser.parse_args()
    report = run_experiment(
        args.mode, args.world_size, args.steps, args.batch_size, args.input_size
    )
    print(json.dumps({k: v for k, v in report.items() if k != "resources"}, indent=2))
    return 0 if report["status"] in ("completed",) or report["status"].startswith("skipped") else 1


if __name__ == "__main__":
    sys.exit(main())
