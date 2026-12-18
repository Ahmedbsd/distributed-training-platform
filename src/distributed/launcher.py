"""Spawn-based launcher with resource monitoring and restart-from-checkpoint on failure."""

import logging
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch.multiprocessing as mp

from src.distributed.env import find_free_port
from src.training.monitor import ResourceMonitor

log = logging.getLogger("launcher")


class MemoryLimitExceeded(RuntimeError):
    pass


@dataclass
class AttemptResult:
    attempt: int
    port: int
    status: str
    seconds: float
    resources: dict
    error: str | None = None


@dataclass
class LaunchResult:
    attempts: list[AttemptResult] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return bool(self.attempts) and self.attempts[-1].status == "completed"


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) != 0


def pick_port(host: str, configured: int) -> int:
    if not configured:
        return find_free_port(host)
    if not _port_is_free(host, configured):
        raise RuntimeError(
            f"Port {configured} on {host} is in use; set master_port: 0 to pick one automatically"
        )
    return configured


def _terminate(context: mp.ProcessContext) -> None:
    for process in context.processes:
        if process.is_alive():
            process.terminate()
    for process in context.processes:
        process.join(timeout=10)


def launch(
    worker: Callable,
    cfg_dict: dict,
    world_size: int,
    master_addr: str = "127.0.0.1",
    master_port: int = 0,
    max_restarts: int = 0,
    memory_limit_gb: float | None = None,
    on_restart: Callable[[dict], dict] | None = None,
) -> LaunchResult:
    """Run `worker(rank, cfg_dict, world_size, port, attempt)` in `world_size` spawned processes."""
    result = LaunchResult()
    for attempt in range(max_restarts + 1):
        port = pick_port(master_addr, master_port)
        log.info(
            "Attempt %d: starting %d worker(s) on %s:%d", attempt, world_size, master_addr, port
        )
        start = time.perf_counter()
        context = mp.start_processes(
            worker,
            args=(cfg_dict, world_size, port, attempt),
            nprocs=world_size,
            join=False,
            start_method="spawn",
        )
        monitor = ResourceMonitor(memory_limit_gb=memory_limit_gb).start(context.pids())
        status, error = "completed", None
        try:
            while not context.join(timeout=1):
                if monitor.stats.limit_exceeded:
                    _terminate(context)
                    raise MemoryLimitExceeded(f"workers exceeded memory_limit_gb={memory_limit_gb}")
        except MemoryLimitExceeded as exc:
            status, error = "memory_limit", str(exc)
        except (mp.ProcessExitedException, mp.ProcessRaisedException) as exc:
            status, error = "failed", str(exc).strip().splitlines()[-1]
        finally:
            stats = monitor.stop()

        result.attempts.append(
            AttemptResult(
                attempt, port, status, round(time.perf_counter() - start, 2), stats.as_dict(), error
            )
        )
        if status == "completed":
            break
        log.error("Attempt %d %s: %s", attempt, status, error)
        if status == "memory_limit" or attempt == max_restarts:
            break
        log.info(
            "Restarting from the last valid checkpoint (%d restart(s) left)", max_restarts - attempt
        )
        if on_restart:
            cfg_dict = on_restart(cfg_dict)
    return result
