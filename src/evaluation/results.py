"""Turn the raw Phase 9 run reports into result rows (one dict per CSV row)."""

import json
from pathlib import Path

from src.evaluation.analysis import efficiency, recovery_timeline, speedup, time_to_target


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_summary(report: dict) -> dict:
    """Timing, accuracy and resource figures of one completed training run."""
    metrics = report["metrics"]
    attempt = report["attempts"][-1]
    history = metrics["history"]
    resources = attempt["resources"]
    checkpoints = metrics.get("checkpoint_seconds", [])
    fit_seconds = metrics["wall_seconds_this_attempt"]
    eval_seconds = metrics.get("eval_seconds", 0.0)
    return {
        "workers": metrics["world_size"],
        "threads_per_worker": metrics["threads_per_worker"],
        "batch_per_worker": report["config"]["training"]["batch_size"],
        "epochs": len(history),
        "steps": metrics["global_step"],
        "train_seconds": round(sum(h["train_seconds"] for h in history), 1),
        "wall_seconds": round(report["total_seconds"], 1),
        "throughput_img_s": round(
            sum(h["train_samples"] for h in history) / sum(h["train_seconds"] for h in history), 2
        ),
        "final_val_accuracy": history[-1]["val_accuracy"],
        "best_val_accuracy": metrics["best_val_accuracy"],
        "startup_shutdown_seconds": round(attempt["seconds"] - fit_seconds, 1),
        "eval_seconds": round(eval_seconds, 1),
        "checkpoint_seconds": round(sum(checkpoints), 1),
        "checkpoint_mean_seconds": round(sum(checkpoints) / len(checkpoints), 2)
        if checkpoints
        else None,
        "compute_seconds": round(fit_seconds - eval_seconds - sum(checkpoints), 1),
        "avg_cpu_percent": resources["avg_cpu_percent_of_machine"],
        "peak_cpu_percent": resources["peak_cpu_percent_of_machine"],
        "peak_rss_gb": resources["peak_rss_gb"],
        "peak_rss_per_worker_gb": resources["peak_worker_rss_gb"],
        "min_system_available_gb": resources["min_system_available_gb"],
    }


def scalability_rows(reports: dict[str, dict], target: float) -> list[dict]:
    rows = []
    for report in sorted(reports.values(), key=lambda r: r["metrics"]["world_size"]):
        evaluations = report["metrics"]["evaluations"]
        rows.append(
            {
                **run_summary(report),
                "time_to_target_train_s": time_to_target(evaluations, target, "train_seconds"),
                "time_to_target_wall_s": time_to_target(evaluations, target, "wall_seconds"),
                "epochs_to_target": time_to_target(evaluations, target, "epoch"),
            }
        )
    base = next((r for r in rows if r["workers"] == 1), None)
    for row in rows if base else []:
        s = speedup(base["train_seconds"], row["train_seconds"])
        row["speedup"] = round(s, 3)
        row["efficiency_percent"] = round(efficiency(s, row["workers"]), 1)
        row["speedup_wall"] = round(speedup(base["wall_seconds"], row["wall_seconds"]), 3)
        t1, tn = base["time_to_target_train_s"], row["time_to_target_train_s"]
        row["speedup_to_target"] = round(t1 / tn, 3) if t1 and tn else None
    return rows


def curve_rows(reports: dict[str, dict]) -> list[dict]:
    rows = []
    for report in reports.values():
        for e in report["metrics"]["evaluations"]:
            rows.append({"workers": report["metrics"]["world_size"], **e})
    return sorted(rows, key=lambda r: (r["workers"], r["global_step"]))


def fault_rows(raw: Path, names: list[str], reference: str) -> list[dict]:
    ref = load(raw / f"{reference}.json")
    rows = []
    for name in names:
        report = load(raw / f"{name}.json")
        if report is None or ref is None:
            continue
        timeline = recovery_timeline((raw / f"{name}.log").read_text(encoding="utf-8").splitlines())
        weights = load(raw / f"{name}.weights.json") or {}
        ref_hist, hist = ref["metrics"]["history"], report["metrics"]["history"]
        rows.append(
            {
                "run": name,
                "workers": report["metrics"]["world_size"],
                "attempts": len(report["attempts"]),
                **timeline,
                "total_seconds": round(report["total_seconds"], 1),
                "reference_total_seconds": round(ref["total_seconds"], 1),
                "overhead_seconds": round(report["total_seconds"] - ref["total_seconds"], 1),
                "final_val_accuracy": hist[-1]["val_accuracy"],
                "reference_final_val_accuracy": ref_hist[-1]["val_accuracy"],
                "same_epoch_accuracies": [h["val_accuracy"] for h in hist]
                == [h["val_accuracy"] for h in ref_hist],
                "final_weights_identical": weights.get("identical"),
                "max_abs_param_diff": weights.get("max_abs_param_diff"),
            }
        )
    return rows


def hpo_rows(summary: dict) -> list[dict]:
    keys = [
        "algorithm",
        "trials",
        "succeeded",
        "early_stopped",
        "best_val_accuracy",
        "duration_minutes",
        "trial_minutes_total",
        "cpu_minutes",
        "reserved_cpu_minutes",
        "target_val_accuracy",
        "minutes_to_target",
        "trials_to_target",
        "cpu_minutes_to_target",
        "relative_target",
        "minutes_to_relative_target",
        "trials_to_relative_target",
        "cpu_minutes_to_relative_target",
    ]
    return [
        {k: (round(s[k], 3) if isinstance(s[k], float) else s[k]) for k in keys}
        for s in summary["strategies"]
    ]
