"""Run the Phase 3 training experiments and write reports/training/summary.md.

Every comparison run does the same work: pretrained ResNet-50, full fine-tuning, 128px input,
a global batch of 16 images (split across workers) and one epoch. Only the worker count changes.

Usage (venv active):  python scripts\\run_experiments.py [--only NAME ...]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.training.checkpoint import list_checkpoints  # noqa: E402

REPORTS = PROJECT_ROOT / "reports" / "training"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"
COMMON = ["training.input_size=128", "training.log_every_steps=25", "checkpoint.every_steps=25"]
RECOVERY = [
    "training.input_size=128",
    "training.max_steps_per_epoch=30",
    "training.log_every_steps=5",
    "checkpoint.every_steps=10",
]

EXPERIMENTS = {
    "single-1w": [["--world-size", "1", "--batch-size", "16", "--epochs", "1", "--set", *COMMON]],
    "ddp-2w": [["--world-size", "2", "--batch-size", "8", "--epochs", "1", "--set", *COMMON]],
    "ddp-4w": [
        [
            "--world-size",
            "4",
            "--batch-size",
            "4",
            "--epochs",
            "1",
            "--set",
            *COMMON,
            "distributed.memory_limit_gb=8",
        ]
    ],
    "resume-demo": [
        [
            "--world-size",
            "1",
            "--batch-size",
            "16",
            "--epochs",
            "1",
            "--set",
            *COMMON,
            "training.max_steps_per_epoch=20",
        ],
        [
            "--world-size",
            "1",
            "--batch-size",
            "16",
            "--epochs",
            "2",
            "--set",
            *COMMON,
            "training.max_steps_per_epoch=20",
        ],
    ],
    "recovery-reference": [
        ["--world-size", "2", "--batch-size", "8", "--epochs", "1", "--set", *RECOVERY]
    ],
    "recovery-crash": [
        [
            "--world-size",
            "2",
            "--batch-size",
            "8",
            "--epochs",
            "1",
            "--max-restarts",
            "1",
            "--set",
            *RECOVERY,
            "fault_injection.enabled=true",
            "fault_injection.rank=1",
            "fault_injection.step=25",
        ]
    ],
}


SHORT = [
    "training.input_size=128",
    "training.max_steps_per_epoch=25",
    "training.log_every_steps=25",
    "checkpoint.every_steps=10",
]
MINIO = [
    "tracking.artifact_store=minio",
    "tracking.experiment_name=distributed-training-platform-minio",
    "tracking.registered_model_name=food101-resnet50-minio",
]

# Short runs that log to MLflow: same data budget, different hyperparameters and worker counts.
MLFLOW_SUITE = {
    "sgd-lr0.01": [["--world-size", "1", "--batch-size", "16", "--epochs", "2", "--set", *SHORT]],
    "sgd-lr0.003": [
        [
            "--world-size",
            "1",
            "--batch-size",
            "16",
            "--epochs",
            "2",
            "--lr",
            "0.003",
            "--set",
            *SHORT,
        ]
    ],
    "adamw-lr0.0005": [
        [
            "--world-size",
            "1",
            "--batch-size",
            "16",
            "--epochs",
            "2",
            "--lr",
            "0.0005",
            "--set",
            *SHORT,
            "training.optimizer=adamw",
        ]
    ],
    "ddp2-sgd-lr0.01": [
        ["--world-size", "2", "--batch-size", "8", "--epochs", "2", "--set", *SHORT]
    ],
    "ddp2-crash-recovery": [
        [
            "--world-size",
            "2",
            "--batch-size",
            "8",
            "--epochs",
            "2",
            "--max-restarts",
            "1",
            "--set",
            *SHORT,
            "fault_injection.enabled=true",
            "fault_injection.rank=1",
            "fault_injection.step=35",
        ]
    ],
    "minio-artifacts": [
        [
            "--world-size",
            "1",
            "--batch-size",
            "16",
            "--epochs",
            "1",
            "--set",
            *SHORT,
            "training.max_steps_per_epoch=10",
            *MINIO,
        ]
    ],
}


def run(name: str, invocations: list[list[str]]) -> None:
    for i, extra in enumerate(invocations):
        fresh = ["--fresh"] if i == 0 else []
        cmd = [sys.executable, "-m", "src.training.train", "--run-name", name, *fresh, *extra]
        print(f"\n=== {name} ({i + 1}/{len(invocations)}): {' '.join(cmd[3:])}", flush=True)
        start = time.perf_counter()
        code = subprocess.call(cmd, cwd=PROJECT_ROOT)
        print(f"=== {name} exit {code} in {time.perf_counter() - start:.0f}s", flush=True)


def run_fsdp() -> None:
    cmd = [
        sys.executable,
        "-m",
        "src.distributed.fsdp_experiment",
        "--mode",
        "resnet50",
        "--world-size",
        "2",
        "--steps",
        "6",
        "--batch-size",
        "8",
        "--input-size",
        "128",
    ]
    print(f"\n=== fsdp-resnet50: {' '.join(cmd[3:])}", flush=True)
    subprocess.call(cmd, cwd=PROJECT_ROOT)


def compare_recovery() -> dict:
    final = {}
    for name in ("recovery-reference", "recovery-crash"):
        checkpoints = list_checkpoints(CHECKPOINTS / name)
        final[name] = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)["model"]
    reference, recovered = final["recovery-reference"], final["recovery-crash"]
    diff = max(
        (reference[k].double() - recovered[k].double()).abs().max().item() for k in reference
    )
    return {"max_abs_param_diff": diff, "identical": diff == 0.0}


def load(name: str) -> dict | None:
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def summarize() -> str:
    lines = [
        "# Phase 3 training results",
        "",
        "Machine: Intel i7-10610U (4 cores / 8 threads), 16 GB RAM, CPU only, PyTorch "
        f"{torch.__version__}. ResNet-50 pretrained on ImageNet, full fine-tuning, 128px input, "
        "10 Food-101 classes (1,600 train / 400 val images).",
        "",
        "## Scaling (same global batch of 16, one epoch)",
        "",
        "| Run | Workers | Batch/worker | Threads/worker | Train img/s | Epoch time (s) | Wall time (s) "
        "| Val acc | Peak RSS all workers (GB) | Peak RSS per worker (GB) | Avg CPU (% machine) "
        "| Param sync |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in ("single-1w", "ddp-2w", "ddp-4w"):
        report = load(name)
        if not report:
            continue
        m = report["metrics"]
        epoch = m["history"][-1]
        res = report["attempts"][-1]["resources"]
        sync = max(c["max_divergence"] for c in m["sync_checks"])
        lines.append(
            f"| {name} | {m['world_size']} | {report['config']['training']['batch_size']} "
            f"| {m['threads_per_worker']} | {epoch['throughput_img_s']} | {epoch['train_seconds']} "
            f"| {report['total_seconds']} | {epoch['val_accuracy']:.3f} | {res['peak_rss_gb']} "
            f"| {res['peak_worker_rss_gb']} | {res['avg_cpu_percent_of_machine']} | {sync} |"
        )

    resume = load("resume-demo")
    if resume:
        m = resume["metrics"]
        lines += [
            "",
            "## Resume from checkpoint (second launch with `--epochs 2`)",
            "",
            f"- Resumed from: `{m['resumed_from']}`",
            "- Epoch history: "
            + "; ".join(
                f"epoch {h['epoch']}: train loss {h['train_loss']:.3f}, val acc {h['val_accuracy']:.3f}"
                for h in m["history"]
            ),
        ]

    crash = load("recovery-crash")
    if crash:
        m = crash["metrics"]
        lines += [
            "",
            "## Worker failure and recovery (2 workers, rank 1 crashes at step 25)",
            "",
            "| Attempt | Status | Seconds | Error |",
            "|---|---|---|---|",
            *[
                f"| {a['attempt']} | {a['status']} | {a['seconds']} | {a['error'] or ''} |"
                for a in crash["attempts"]
            ],
            "",
            f"- Resumed from: `{m['resumed_from']}`",
            f"- Final global step: {m['global_step']}",
        ]
        if (CHECKPOINTS / "recovery-reference").exists():
            comparison = compare_recovery()
            lines.append(
                "- Final weights vs. an uninterrupted reference run: max abs difference "
                f"{comparison['max_abs_param_diff']} (identical: {comparison['identical']})"
            )

    fsdp = load_fsdp()
    if fsdp:
        rank0 = fsdp["ranks"][0]
        lines += [
            "",
            "## FSDP2 (`fully_shard`) on CPU / Gloo, ResNet-50, 2 workers",
            "",
            f"- Status: {fsdp['status']}, {rank0['steps']} steps, losses (rank 0): {rank0['losses_rank0']}",
            f"- Mean step time: {rank0['mean_step_seconds']} s, throughput {rank0['throughput_img_s']} img/s",
            f"- Parameters held per rank: {rank0['local_param_bytes'] / 2**20:.1f} MB "
            f"of {rank0['full_param_bytes'] / 2**20:.1f} MB",
            f"- Peak RSS all workers: {fsdp['resources']['peak_rss_gb']} GB",
        ]
    return "\n".join(lines) + "\n"


def load_fsdp() -> dict | None:
    path = PROJECT_ROOT / "reports" / "fsdp" / "resnet50_ws2.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["phase3", "mlflow"], default="phase3")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    experiments = EXPERIMENTS if args.suite == "phase3" else MLFLOW_SUITE
    if not args.summary_only:
        for name, invocations in experiments.items():
            if not args.only or name in args.only:
                run(name, invocations)
        if args.suite == "phase3" and (not args.only or "fsdp" in args.only):
            run_fsdp()
    if args.suite == "mlflow":
        results = [sys.executable, "scripts/mlflow_results.py"]
        subprocess.call([*results, "runs"], cwd=PROJECT_ROOT)
        subprocess.call([*results, "promote"], cwd=PROJECT_ROOT)
        return
    summary = summarize()
    (REPORTS / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
