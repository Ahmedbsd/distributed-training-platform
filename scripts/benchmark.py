"""Phase 9 training experiments: scalability (Experiment 1) and fault tolerance (Experiment 2).

Every run does the same work: pretrained ResNet-50, full fine-tuning, 128 px input, 10 Food-101
classes (1,600 train / 400 val images), a global batch of 16 images split across the workers,
3 epochs (300 optimizer steps), validation every half epoch, a checkpoint every 50 steps. Only
the number of worker processes changes. The 4 physical cores are shared: 1 worker x 4 threads,
2 x 2 or 4 x 1, so the comparison measures distribution overhead on one CPU, not added hardware.

Usage (venv active, close other heavy programs first):
  python scripts\\benchmark.py scaling          # 1, 2 and 4 workers (about 35 min)
  python scripts\\benchmark.py fault            # 2 crash-and-recover runs (about 25 min)
  python scripts\\benchmark.py scaling --rerun  # repeat runs that already have a report
"""

import argparse
import ctypes
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import psutil  # noqa: E402
import torch  # noqa: E402

from src.training.checkpoint import list_checkpoints  # noqa: E402

RAW = PROJECT_ROOT / "reports" / "evaluation" / "raw"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"
GLOBAL_BATCH = 16
EPOCHS = 3
PROTOCOL = [
    "training.input_size=128",
    "training.eval_every_steps=50",
    "training.log_every_steps=25",
    "checkpoint.every_steps=50",
    "tracking.experiment_name=phase9-evaluation",
    "tracking.registered_model_name=null",
    "tracking.log_model=false",
    "tracking.log_checkpoint=false",
    "reports_dir=reports/evaluation/raw",
]

SCALING = {f"scale-{n}w": n for n in (1, 2, 4)}
# Crash rank 1 just after a checkpoint (10 steps lost) and just before one (49 steps lost).
# The uninterrupted reference is scale-2w: same config, same seed.
FAULTS = {"fault-after-ckpt": 160, "fault-before-ckpt": 199}
FAULT_REFERENCE = "scale-2w"


def train_args(workers: int) -> list[str]:
    args = ["--world-size", str(workers), "--batch-size", str(GLOBAL_BATCH // workers)]
    args += ["--epochs", str(EPOCHS), "--set", *PROTOCOL]
    if workers == 4:
        args.append("distributed.memory_limit_gb=8")
    return args


def environment() -> dict:
    memory = psutil.virtual_memory()
    return {
        "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(),
        "ram_gb": round(memory.total / 2**30, 1),
        "ram_available_gb": round(memory.available / 2**30, 1),
        "cpu_percent_before": psutil.cpu_percent(interval=2),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": "none (CPU only)",
    }


def run(name: str, args: list[str], rerun: bool) -> None:
    report = RAW / f"{name}.json"
    if report.exists() and not rerun:
        print(f"=== {name}: report exists, skipped (use --rerun)", flush=True)
        return
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{name}.env.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    cmd = [sys.executable, "-m", "src.training.train", "--run-name", name, "--fresh", *args]
    print(f"\n=== {name}: {' '.join(cmd[3:])}", flush=True)
    start = time.perf_counter()
    with open(RAW / f"{name}.log", "w", encoding="utf-8") as log:
        process = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in process.stdout:
            log.write(line)
            log.flush()
            if "socket.cpp" not in line:
                print(line, end="", flush=True)
        code = process.wait()
    print(f"=== {name}: exit {code} after {time.perf_counter() - start:.0f}s", flush=True)
    if code != 0:
        raise SystemExit(f"{name} failed (exit {code}); see {RAW / f'{name}.log'}")


def final_weights(name: str) -> dict:
    return torch.load(list_checkpoints(CHECKPOINTS / name)[-1], map_location="cpu")["model"]


def compare_with_reference(name: str) -> dict:
    reference, recovered = final_weights(FAULT_REFERENCE), final_weights(name)
    diff = max(
        (reference[k].double() - recovered[k].double()).abs().max().item() for k in reference
    )
    result = {"reference": FAULT_REFERENCE, "max_abs_param_diff": diff, "identical": diff == 0.0}
    (RAW / f"{name}.weights.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def keep_awake() -> None:
    """Stop Windows (including Modern Standby) from sleeping while this process runs."""
    if sys.platform == "win32":
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("experiment", choices=["scaling", "fault"])
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--only", nargs="+", help="run names to run")
    args = parser.parse_args()
    keep_awake()

    if args.experiment == "scaling":
        for name, workers in SCALING.items():
            if not args.only or name in args.only:
                run(name, train_args(workers), args.rerun)
    else:
        if not (RAW / f"{FAULT_REFERENCE}.json").exists():
            raise SystemExit(f"Run the reference first: scaling --only {FAULT_REFERENCE}")
        for name, step in FAULTS.items():
            if args.only and name not in args.only:
                continue
            fault = [
                "training.log_every_steps=1",
                "fault_injection.enabled=true",
                "fault_injection.rank=1",
                f"fault_injection.step={step}",
            ]
            run(name, [*train_args(2), *fault, "--max-restarts", "1"], args.rerun)
            print(f"=== {name} vs {FAULT_REFERENCE}: {compare_with_reference(name)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
