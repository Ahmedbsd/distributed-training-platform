"""Background sampler of CPU and memory usage for a set of worker processes."""

import threading
from dataclasses import dataclass, field
from pathlib import Path

import psutil

GB = 2**30
CGROUP_CPU_STAT = Path("/sys/fs/cgroup/cpu.stat")


def cpu_seconds_used() -> float:
    """CPU time used so far: the whole container (cgroup v2) when available, else this process."""
    try:
        for line in CGROUP_CPU_STAT.read_text().splitlines():
            key, value = line.split()
            if key == "usage_usec":
                return int(value) / 1e6
    except (OSError, ValueError):
        pass
    times = psutil.Process().cpu_times()
    return times.user + times.system


@dataclass
class ResourceStats:
    samples: int = 0
    peak_rss_gb: float = 0.0
    peak_worker_rss_gb: float = 0.0
    avg_rss_gb: float = 0.0
    avg_cpu_percent: float = 0.0
    peak_cpu_percent: float = 0.0
    min_available_gb: float = float("inf")
    limit_exceeded: bool = False
    _rss_total: float = field(default=0.0, repr=False)
    _cpu_total: float = field(default=0.0, repr=False)

    def as_dict(self) -> dict:
        return {
            "samples": self.samples,
            "peak_rss_gb": round(self.peak_rss_gb, 3),
            "peak_worker_rss_gb": round(self.peak_worker_rss_gb, 3),
            "avg_rss_gb": round(self.avg_rss_gb, 3),
            "avg_cpu_percent_of_machine": round(self.avg_cpu_percent, 1),
            "peak_cpu_percent_of_machine": round(self.peak_cpu_percent, 1),
            "min_system_available_gb": round(self.min_available_gb, 2),
            "memory_limit_exceeded": self.limit_exceeded,
        }


class ResourceMonitor:
    """Samples the workers' total RSS and CPU share; CPU is reported as % of the whole machine."""

    def __init__(self, interval: float = 1.0, memory_limit_gb: float | None = None) -> None:
        self.interval = interval
        self.memory_limit_gb = memory_limit_gb
        self.stats = ResourceStats()
        self._processes: dict[int, psutil.Process] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._cores = psutil.cpu_count(logical=True) or 1

    def start(self, pids: list[int]) -> "ResourceMonitor":
        for pid in pids:
            try:
                process = psutil.Process(pid)
                process.cpu_percent(None)
                self._processes[pid] = process
            except psutil.NoSuchProcess:
                pass
        self._thread.start()
        return self

    def stop(self) -> ResourceStats:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        return self.stats

    def _sample(self) -> None:
        rss, cpu, worker_peak = 0.0, 0.0, 0.0
        for process in list(self._processes.values()):
            try:
                with process.oneshot():
                    memory = process.memory_info().rss / GB
                    cpu += process.cpu_percent(None)
                rss += memory
                worker_peak = max(worker_peak, memory)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if rss == 0.0:
            return
        s = self.stats
        machine_cpu = cpu / self._cores
        s.samples += 1
        s._rss_total += rss
        s._cpu_total += machine_cpu
        s.avg_rss_gb = s._rss_total / s.samples
        s.avg_cpu_percent = s._cpu_total / s.samples
        s.peak_rss_gb = max(s.peak_rss_gb, rss)
        s.peak_worker_rss_gb = max(s.peak_worker_rss_gb, worker_peak)
        s.peak_cpu_percent = max(s.peak_cpu_percent, machine_cpu)
        s.min_available_gb = min(s.min_available_gb, psutil.virtual_memory().available / GB)
        if self.memory_limit_gb and rss > self.memory_limit_gb:
            s.limit_exceeded = True

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()
