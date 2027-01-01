"""Benchmark charts (PNG) for the Phase 9 evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.optimization.charts import COLORS, GRID, MUTED, TEXT, style  # noqa: E402

CPU_NOTE = "CPU only: Intel i7-10610U, 4 physical cores shared by all workers, no GPU"
PARTS = [
    ("Compute (forward, backward, all-reduce)", "compute_seconds", "#257de0"),
    ("Validation", "eval_seconds", "#f47230"),
    ("Checkpoint saves", "checkpoint_seconds", "#00b894"),
    ("Process start-up and shutdown", "startup_shutdown_seconds", "#9aa5b1"),
]


def worker_color(workers: int) -> str:
    return COLORS[{1: 0, 2: 1, 4: 2}.get(workers, 0)]


def label_bars(ax, bars, fmt: str) -> None:
    for bar in bars:
        ax.annotate(
            fmt.format(bar.get_height()),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=TEXT,
        )


def finish(fig, title: str, path: Path) -> Path:
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.text(0.01, 0.005, CPU_NOTE, color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def scaling_chart(rows: list[dict], path: Path) -> Path:
    workers = [r["workers"] for r in rows]
    names = [f"{n} worker{'s' if n > 1 else ''}" for n in workers]
    colors = [worker_color(n) for n in workers]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    ax = axes[0]
    bars = ax.bar(names, [r["throughput_img_s"] for r in rows], color=colors, width=0.6)
    label_bars(ax, bars, "{:.1f}")
    ax.set_title("Training throughput (images/s)", loc="left", color=TEXT, fontsize=10)

    ax = axes[1]
    ax.plot(workers, workers, "--", color=MUTED, linewidth=1)
    ax.annotate(
        "ideal (linear)",
        (workers[-1], workers[-1]),
        xytext=(-10, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8,
        color=MUTED,
    )
    ax.plot(workers, [r["speedup"] for r in rows], color=TEXT, linewidth=2, zorder=2)
    ax.scatter(
        workers,
        [r["speedup"] for r in rows],
        c=colors,
        s=70,
        zorder=3,
        edgecolors="white",
        linewidths=2,
    )
    for n, r in zip(workers, rows, strict=True):
        ax.annotate(
            f"{r['speedup']:.2f}x",
            (n, r["speedup"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            color=TEXT,
        )
    ax.set_xticks(workers)
    ax.set_xlabel("Workers", color=TEXT, fontsize=9)
    ax.set_ylim(0, max(workers) + 0.5)
    ax.set_title("Speedup T1 / TN (training time)", loc="left", color=TEXT, fontsize=10)

    ax = axes[2]
    bars = ax.bar(names, [r["efficiency_percent"] for r in rows], color=colors, width=0.6)
    label_bars(ax, bars, "{:.0f}%")
    ax.axhline(100, color=MUTED, linestyle="--", linewidth=1)
    ax.set_ylim(0, 115)
    ax.set_title("Parallel efficiency (speedup / N)", loc="left", color=TEXT, fontsize=10)

    for ax in axes:
        style(ax)
    return finish(fig, "Distributed data parallel scaling on one CPU (ResNet-50, 3 epochs)", path)


def accuracy_chart(curves: list[dict], target: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for workers in sorted({c["workers"] for c in curves}):
        points = [c for c in curves if c["workers"] == workers]
        x = [p["train_seconds"] / 60 for p in points]
        y = [p["val_accuracy"] for p in points]
        color = worker_color(workers)
        ax.plot(x, y, color=color, linewidth=2)
        ax.plot(x, y, "o", color=color, markersize=6, markeredgecolor="white")
        ax.annotate(
            f"{workers} worker{'s' if workers > 1 else ''}",
            (x[-1], y[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.axhline(target, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate(
        f"target {target:.2f}",
        (0, target),
        xytext=(2, 4),
        textcoords="offset points",
        fontsize=8,
        color=MUTED,
    )
    ax.set_xlabel("Training time (minutes, validation time excluded)", color=TEXT, fontsize=10)
    ax.set_ylabel("Validation accuracy", color=TEXT, fontsize=10)
    ax.margins(x=0.12)
    style(ax)
    return finish(fig, "Validation accuracy over training time (evaluated every half epoch)", path)


def time_breakdown_chart(rows: list[dict], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    names = [f"{r['workers']} worker{'s' if r['workers'] > 1 else ''}" for r in rows]
    left = [0.0] * len(rows)
    for label, key, color in PARTS:
        values = [r[key] / 60 for r in rows]
        ax.barh(
            names,
            values,
            left=left,
            color=color,
            label=label,
            height=0.55,
            edgecolor="white",
            linewidth=2,
        )
        left = [a + b for a, b in zip(left, values, strict=True)]
    for i, total in enumerate(left):
        ax.annotate(
            f"{total:.1f} min",
            (total, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.invert_yaxis()
    ax.set_xlabel("Wall-clock minutes", color=TEXT, fontsize=10)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8)
    return finish(fig, "Where the wall-clock time goes", path)


def resources_chart(rows: list[dict], path: Path) -> Path:
    names = [f"{r['workers']} worker{'s' if r['workers'] > 1 else ''}" for r in rows]
    colors = [worker_color(r["workers"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    bars = axes[0].bar(names, [r["avg_cpu_percent"] for r in rows], color=colors, width=0.6)
    label_bars(axes[0], bars, "{:.0f}%")
    axes[0].set_ylim(0, 100)
    axes[0].set_title(
        "Average CPU use (% of all 8 logical CPUs)", loc="left", color=TEXT, fontsize=10
    )
    bars = axes[1].bar(names, [r["peak_rss_gb"] for r in rows], color=colors, width=0.6)
    label_bars(axes[1], bars, "{:.2f} GB")
    axes[1].set_title("Peak memory of all workers (RSS)", loc="left", color=TEXT, fontsize=10)
    for ax in axes:
        style(ax)
    return finish(fig, "Resource usage during training", path)


def recovery_chart(rows: list[dict], path: Path) -> Path:
    parts = [
        ("Detection", "detection_s", "#9aa5b1"),
        ("Restart and checkpoint load", "restart_s", "#257de0"),
        ("Recomputing lost steps", "recompute_s", "#f47230"),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    names = [f"{r['run']}\n({r['lost_steps']} steps lost)" for r in rows]
    left = [0.0] * len(rows)
    for label, key, color in parts:
        values = [r[key] for r in rows]
        ax.barh(
            names,
            values,
            left=left,
            color=color,
            label=label,
            height=0.5,
            edgecolor="white",
            linewidth=2,
        )
        left = [a + b for a, b in zip(left, values, strict=True)]
    for i, total in enumerate(left):
        ax.annotate(
            f"{total:.0f} s",
            (total, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.invert_yaxis()
    ax.set_xlabel(
        "Seconds from the crash until training is back at the crashed step", color=TEXT, fontsize=9
    )
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=8)
    return finish(fig, "Recovery from a worker crash (2 workers)", path)
