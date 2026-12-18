"""Verifies DDP gradient synchronization against a single-process reference."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from src.distributed.env import cleanup_distributed, init_distributed, same_on_all_ranks
from src.distributed.launcher import launch


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 4))


def _batch(world_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    return torch.randn(4 * world_size, 16, generator=generator), torch.randint(
        0, 4, (4 * world_size,), generator=generator
    )


def reference_gradients(world_size: int) -> list[torch.Tensor]:
    model = _model()
    x, y = _batch(world_size)
    F.cross_entropy(model(x), y).backward()
    return [p.grad.clone() for p in model.parameters()]


def gradient_worker(rank: int, cfg: dict, world_size: int, port: int, attempt: int = 0) -> None:
    init_distributed(rank, world_size, "127.0.0.1", port)
    try:
        model = DDP(_model())
        x, y = _batch(world_size)
        F.cross_entropy(model(x.chunk(world_size)[rank]), y.chunk(world_size)[rank]).backward()
        grads = [p.grad.tolist() for p in model.parameters()]
        Path(cfg["output"]).with_suffix(f".rank{rank}.json").write_text(json.dumps(grads))
    finally:
        cleanup_distributed()


def check_gradient_sync(world_size: int, workdir: Path) -> dict:
    """Each rank gets its own slice of one batch; synced gradients must equal full-batch ones."""
    output = Path(workdir) / "grads"
    result = launch(gradient_worker, {"output": str(output)}, world_size)
    if not result.succeeded:
        raise RuntimeError(result.attempts[-1].error)
    expected = reference_gradients(world_size)
    per_rank = [
        [torch.tensor(g) for g in json.loads(output.with_suffix(f".rank{r}.json").read_text())]
        for r in range(world_size)
    ]
    diff_vs_reference = max(
        (g - e).abs().max().item()
        for grads in per_rank
        for g, e in zip(grads, expected, strict=True)
    )
    diff_between_ranks = max(
        (a - b).abs().max().item()
        for grads in per_rank[1:]
        for a, b in zip(per_rank[0], grads, strict=True)
    )
    return {
        "max_diff_vs_reference": diff_vs_reference,
        "max_diff_between_ranks": diff_between_ranks,
    }


def agreement_worker(rank: int, cfg: dict, world_size: int, port: int, attempt: int = 0) -> None:
    ctx = init_distributed(rank, world_size, "127.0.0.1", port)
    try:
        agreed = same_on_all_ranks(ctx, cfg["values"][rank])
        Path(cfg["output"]).with_suffix(f".rank{rank}.json").write_text(json.dumps(agreed))
    finally:
        cleanup_distributed()


def check_rank_agreement(values: list[float], workdir: Path) -> list[bool]:
    """What `same_on_all_ranks` returns on each rank when rank r passes values[r]."""
    output = Path(workdir) / "agreement"
    result = launch(agreement_worker, {"values": values, "output": str(output)}, len(values))
    if not result.succeeded:
        raise RuntimeError(result.attempts[-1].error)
    return [
        json.loads(output.with_suffix(f".rank{r}.json").read_text()) for r in range(len(values))
    ]
