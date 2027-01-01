"""Build the Phase 9 results: CSV files, charts and results.md in reports/evaluation/.

Reads the run reports and logs written by scripts/benchmark.py (Experiments 1-2), the Phase 6
Katib summary (Experiment 3) and reports/evaluation/raw/infrastructure.json (Experiment 4).
Experiments without data are listed as not performed.

Usage (venv active):  python scripts\\evaluation_report.py
"""

import csv
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tabulate import tabulate  # noqa: E402

from scripts.benchmark import FAULT_REFERENCE, FAULTS, SCALING  # noqa: E402
from src.evaluation import charts  # noqa: E402
from src.evaluation.results import (  # noqa: E402
    curve_rows,
    fault_rows,
    hpo_rows,
    load,
    scalability_rows,
)

OUT = PROJECT_ROOT / "reports" / "evaluation"
RAW = OUT / "raw"
HPO_SUMMARY = PROJECT_ROOT / "reports" / "hpo" / "summary.json"
TARGET = 0.75  # fixed before the runs


def cpu_name(env: dict) -> str:
    """platform.processor() only gives the CPU family on Windows; prefer the marketing name."""
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        )
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        return env.get("cpu", "the laptop CPU")


def write_csv(name: str, rows: list[dict]) -> Path:
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def fmt(value, suffix: str = "", digits: int = 1) -> str:
    if value is None:
        return "not reached"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def table(rows: list[list], headers: list[str]) -> str:
    return tabulate(rows, headers=headers, tablefmt="github", disable_numparse=True)


def scalability_section(lines: list[str]) -> None:
    reports = {n: r for n in SCALING if (r := load(RAW / f"{n}.json")) and r["succeeded"]}
    lines += ["## Experiment 1: distributed training scalability", ""]
    if not reports:
        lines += ["**Not performed**: no completed run report in `raw/`.", ""]
        return
    env = load(RAW / f"{next(iter(reports))}.env.json") or {}
    rows = scalability_rows(reports, TARGET)
    curves = curve_rows(reports)
    write_csv("scalability.csv", rows)
    write_csv("scalability_accuracy_curve.csv", curves)
    charts.scaling_chart(rows, OUT / "scaling.png")
    charts.accuracy_chart(curves, TARGET, OUT / "accuracy_vs_time.png")
    charts.time_breakdown_chart(rows, OUT / "time_breakdown.png")
    charts.resources_chart(rows, OUT / "resources.png")
    lines += [
        f"CPU-only runs on {cpu_name(env)} "
        f"({env.get('physical_cores')} physical cores, {env.get('logical_cpus')} logical CPUs, "
        f"{env.get('ram_gb')} GB RAM), PyTorch {env.get('torch')}, `gloo` backend, no GPU. "
        "The workers share the same 4 cores (threads per worker = 4 / N), so N workers do not add "
        "compute; the global batch stays 16, so every run performs the same 300 optimizer steps.",
        f"Target accuracy (fixed before the runs): {TARGET:.2f}.",
        "",
        table(
            [
                [
                    r["workers"],
                    f"{r['threads_per_worker']} x {r['batch_per_worker']}",
                    fmt(r["train_seconds"] / 60, digits=2),
                    fmt(r["wall_seconds"] / 60, digits=2),
                    fmt(r["throughput_img_s"], digits=2),
                    f"{r['speedup']:.2f}",
                    f"{r['efficiency_percent']:.0f}%",
                    f"{r['final_val_accuracy']:.3f}",
                    f"{r['best_val_accuracy']:.3f}",
                    fmt(r["time_to_target_train_s"] and r["time_to_target_train_s"] / 60, digits=2),
                    fmt(r["epochs_to_target"]),
                    f"{r['avg_cpu_percent']:.0f}% / {r['peak_cpu_percent']:.0f}%",
                    f"{r['peak_rss_gb']:.2f} ({r['peak_rss_per_worker_gb']:.2f})",
                ]
                for r in rows
            ],
            [
                "Workers",
                "Threads x batch per worker",
                "Training time (min)",
                "Wall time (min)",
                "Throughput (img/s)",
                "Speedup T1/TN",
                "Efficiency",
                "Final val acc",
                "Best val acc",
                "Time to target (min)",
                "Epochs to target",
                "CPU avg / peak",
                "Peak RSS GB (per worker)",
            ],
        ),
        "",
        "Training time excludes validation passes and process start-up; wall time is the whole "
        "launch. CPU use is a percentage of all 8 logical CPUs (100% = every hyper-thread busy).",
        "",
        table(
            [
                [
                    r["workers"],
                    fmt(r["compute_seconds"]),
                    fmt(r["eval_seconds"]),
                    f"{r['checkpoint_seconds']:.1f} ({r['checkpoint_mean_seconds']:.2f} each)",
                    fmt(r["startup_shutdown_seconds"]),
                    f"{r['speedup_wall']:.2f}",
                    fmt(r["speedup_to_target"], digits=2),
                ]
                for r in rows
            ],
            [
                "Workers",
                "Compute (s)",
                "Validation (s)",
                "Checkpoint saves (s)",
                "Start-up + shutdown (s)",
                "Speedup (wall)",
                "Speedup (time to target)",
            ],
        ),
        "",
        "![Scaling](scaling.png)",
        "![Accuracy over time](accuracy_vs_time.png)",
        "![Time breakdown](time_breakdown.png)",
        "![Resources](resources.png)",
        "",
    ]


def fault_section(lines: list[str]) -> None:
    rows = fault_rows(RAW, list(FAULTS), FAULT_REFERENCE)
    lines += ["## Experiment 2: fault tolerance", ""]
    if not rows:
        lines += ["**Not performed**: no crash-and-recover run report in `raw/`.", ""]
        return
    write_csv("fault_tolerance.csv", rows)
    charts.recovery_chart(rows, OUT / "fault_recovery.png")
    lines += [
        f"Two workers, same protocol as Experiment 1; the uninterrupted reference is "
        f"`{FAULT_REFERENCE}`. Rank 1 is killed (`os._exit`) at a chosen step; the launcher "
        "detects the dead process, stops the survivor, relaunches both and they resume from the "
        "newest valid checkpoint (saved every 50 steps).",
        "",
        table(
            [
                [
                    r["run"],
                    r["crash_step"],
                    f"{r['resume_checkpoint']} (step {r['resume_step']})",
                    r["lost_steps"],
                    fmt(r["detection_s"], digits=0),
                    fmt(r["restart_s"], digits=0),
                    fmt(r["recompute_s"], digits=0),
                    fmt(r["recovery_s"], digits=0),
                    f"{r['total_seconds'] / 60:.2f} vs {r['reference_total_seconds'] / 60:.2f}",
                    f"{r['final_val_accuracy']:.3f} vs {r['reference_final_val_accuracy']:.3f}",
                    "yes"
                    if r["final_weights_identical"]
                    else f"no ({r['max_abs_param_diff']:.2e})",
                ]
                for r in rows
            ],
            [
                "Run",
                "Crash at step",
                "Resumed from",
                "Steps lost",
                "Detection (s)",
                "Restart + load (s)",
                "Recompute (s)",
                "Recovery (s)",
                "Total min (recovered vs uninterrupted)",
                "Final val acc (recovered vs uninterrupted)",
                "Final weights identical",
            ],
        ),
        "",
        "Timestamps come from the training log (1 s resolution).",
        "",
        "![Recovery](fault_recovery.png)",
        "",
    ]


def hpo_section(lines: list[str]) -> None:
    summary = load(HPO_SUMMARY)
    lines += ["## Experiment 3: hyperparameter optimization", ""]
    if summary is None:
        lines += ["**Not performed**: `reports/hpo/summary.json` is missing.", ""]
        return
    rows = hpo_rows(summary)
    write_csv("hpo_strategies.csv", rows)
    lines += [
        "Measured with Katib on minikube in Phase 6 (2026-12-17) and re-analysed here, not re-run. "
        "Same search space, budget (10 trials, 2 in parallel) and early-stopping rule for every "
        "strategy; CPU-minutes are the CPU time the trial pods actually used. Details: "
        "[reports/hpo/README.md](../hpo/README.md).",
        "",
        table(
            [
                [
                    r["algorithm"],
                    r["trials"],
                    r["early_stopped"],
                    f"{r['best_val_accuracy']:.3f}",
                    fmt(r["duration_minutes"]),
                    fmt(r["cpu_minutes"]),
                    fmt(r["minutes_to_target"]),
                    fmt(r["minutes_to_relative_target"]),
                    fmt(r["trials_to_relative_target"]),
                    fmt(r["cpu_minutes_to_relative_target"]),
                ]
                for r in rows
            ],
            [
                "Strategy",
                "Trials",
                "Early-stopped",
                "Best val acc",
                "Duration (min)",
                "CPU-min used",
                f"Min to {rows[0]['target_val_accuracy']:.2f}",
                f"Min to {rows[0]['relative_target']:.3f} (90% of best)",
                "Trials to 90%",
                "CPU-min to 90%",
            ],
        ),
        "",
        "![HPO comparison](../hpo/comparison.png)",
        "![HPO convergence](../hpo/convergence.png)",
        "",
    ]


def infrastructure_section(lines: list[str]) -> None:
    data = load(RAW / "infrastructure.json")
    lines += ["## Experiment 4: infrastructure evaluation", ""]
    if data is None:
        lines += ["**Not performed**: `raw/infrastructure.json` is missing.", ""]
        return
    rows = data["rows"]
    write_csv("infrastructure.csv", rows)
    lines += [
        data.get("note", ""),
        "",
        table(
            [[r["component"], r["metric"], r["value"], r["unit"], r["source"]] for r in rows],
            ["Component", "Measurement", "Value", "Unit", "Source"],
        ),
        "",
    ]
    for name in data.get("charts", []):
        lines.append(f"![{name}]({name})")
    lines.append("")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 9 results (generated)",
        "",
        f"Generated {datetime.now().isoformat(timespec='seconds')} by "
        "`scripts/evaluation_report.py` from real runs only. Analysis: [README.md](README.md).",
        "",
    ]
    scalability_section(lines)
    fault_section(lines)
    hpo_section(lines)
    infrastructure_section(lines)
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
