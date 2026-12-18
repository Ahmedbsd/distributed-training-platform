"""Process-group setup and small collective helpers that also work without distribution."""

import os
import socket
from dataclasses import dataclass
from datetime import timedelta

import psutil
import torch
import torch.distributed as dist

# PyTorch's Windows build has no libuv, which the TCP store otherwise requires.
os.environ.setdefault("USE_LIBUV", "0")


@dataclass(frozen=True)
class DistContext:
    rank: int = 0
    world_size: int = 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def enabled(self) -> bool:
        return self.world_size > 1


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return sock.getsockname()[1]


def resolve_threads(threads_per_worker: int | str, world_size: int) -> int:
    if threads_per_worker in (None, "auto", 0):
        cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
        return max(1, cores // world_size)
    return int(threads_per_worker)


def configure_threads(threads: int) -> None:
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def init_distributed(
    rank: int,
    world_size: int,
    master_addr: str,
    master_port: int,
    backend: str = "gloo",
    timeout_seconds: int = 120,
) -> DistContext:
    if world_size > 1:
        dist.init_process_group(
            backend=backend,
            init_method=f"tcp://{master_addr}:{master_port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=timeout_seconds),
        )
    return DistContext(rank, world_size)


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier(ctx: DistContext) -> None:
    if ctx.enabled:
        dist.barrier()


def all_reduce_sum(ctx: DistContext, values: list[float]) -> list[float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    if ctx.enabled:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def same_on_all_ranks(ctx: DistContext, value: float) -> bool:
    """True when every rank passes the same value. A collective: all ranks must call it."""
    return max_divergence(ctx, torch.tensor(float(value))) == 0.0


def max_divergence(ctx: DistContext, value: torch.Tensor) -> float:
    """Largest difference of a scalar across ranks (0.0 means all ranks agree)."""
    if not ctx.enabled:
        return 0.0
    high, low = value.detach().double().clone(), -value.detach().double().clone()
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    dist.all_reduce(low, op=dist.ReduceOp.MAX)
    return float(high + low)
