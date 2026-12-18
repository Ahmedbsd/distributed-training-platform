"""Static comparison charts (PNG) for the HPO strategies."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# First three categorical slots of the validated reference palette (all-pairs safe).
COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = {
    "random": "Random search",
    "bayesianoptimization": "Bayesian optimization",
    "tpe": "TPE",
}


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def color_map(summaries: list[dict]) -> dict[str, str]:
    return {s["algorithm"]: COLORS[i] for i, s in enumerate(summaries)}


def convergence_chart(curves: dict[str, list], summaries: list[dict], path: Path) -> Path:
    """Best validation accuracy so far against experiment wall time, one step line per strategy."""
    colors = color_map(summaries)
    target = summaries[0]["target_val_accuracy"]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for summary in summaries:
        algo = summary["algorithm"]
        points = curves.get(algo) or []
        if not points:
            continue
        x, y = zip(*points, strict=True)
        ax.step(x, y, where="post", color=colors[algo], linewidth=2)
        ax.plot(x, y, "o", color=colors[algo], markersize=5, markeredgecolor="white")
        ax.annotate(
            f"{LABELS.get(algo, algo)} {y[-1]:.3f}",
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
    style(ax)
    ax.set_xlabel("Minutes since the experiment started", color=TEXT, fontsize=10)
    ax.set_ylabel("Best validation accuracy so far", color=TEXT, fontsize=10)
    ax.set_title("Search progress: best trial found over time", loc="left", color=TEXT, fontsize=12)
    ax.margins(x=0.22)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def comparison_chart(summaries: list[dict], path: Path) -> Path:
    """Small multiples, one axis per measure: accuracy, CPU-minutes, time to target, duration."""
    colors = [color_map(summaries)[s["algorithm"]] for s in summaries]
    names = [LABELS.get(s["algorithm"], s["algorithm"]) for s in summaries]
    panels = [
        ("Best validation accuracy", [s["best_val_accuracy"] or 0 for s in summaries], "{:.3f}"),
        ("CPU-minutes consumed (measured)", [s["cpu_minutes"] for s in summaries], "{:.0f}"),
        (
            f"Minutes to reach {summaries[0].get('relative_target') or 0:.3f} (90% of best)",
            [s.get("minutes_to_relative_target") for s in summaries],
            "{:.1f}",
        ),
        ("Experiment duration (minutes)", [s["duration_minutes"] for s in summaries], "{:.1f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), dpi=150)
    for ax, (title, values, fmt) in zip(axes, panels, strict=True):
        shown = [v if v is not None else 0 for v in values]
        bars = ax.bar(names, shown, color=colors, width=0.6, edgecolor="white", linewidth=2)
        for bar, value in zip(bars, values, strict=True):
            label = fmt.format(value) if value is not None else "not reached"
            ax.annotate(
                label,
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=TEXT,
            )
        style(ax)
        ax.set_title(title, loc="left", color=TEXT, fontsize=10)
        ax.tick_params(axis="x", labelrotation=15)
        ax.margins(y=0.15)
    fig.suptitle(
        "Search strategies compared (CPU only, no GPU used)", x=0.01, ha="left", color=TEXT
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def outcomes_chart(summaries: list[dict], path: Path) -> Path:
    """Trials per strategy, split into succeeded, early-stopped and unsuccessful."""
    names = [LABELS.get(s["algorithm"], s["algorithm"]) for s in summaries]
    parts = [
        ("Succeeded", "succeeded", "#257de0", None),
        ("Early-stopped (median rule)", "early_stopped", "#9cc3f0", None),
        ("Unsuccessful", "unsuccessful", "#ffffff", "//"),
    ]
    fig, ax = plt.subplots(figsize=(7, 3), dpi=150)
    left = [0] * len(summaries)
    for label, key, color, hatch in parts:
        values = [s[key] for s in summaries]
        ax.barh(
            names,
            values,
            left=left,
            color=color,
            hatch=hatch,
            edgecolor=MUTED if hatch else "white",
            linewidth=1 if hatch else 2,
            label=label,
            height=0.55,
        )
        for i, value in enumerate(values):
            if value:
                ax.annotate(
                    str(value),
                    (left[i] + value / 2, i),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=TEXT,
                )
        left = [a + b for a, b in zip(left, values, strict=True)]
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Trials", color=TEXT, fontsize=10)
    ax.set_title("Trial outcomes per strategy", loc="left", color=TEXT, fontsize=12, pad=26)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def search_space_chart(rows: list, summaries: list[dict], path: Path) -> Path:
    """Every trial's learning rate against its accuracy; circle = SGD, square = AdamW."""
    colors = color_map(summaries)
    fig, axes = plt.subplots(
        1, len(summaries), figsize=(4.2 * len(summaries), 3.6), dpi=150, sharex=True, sharey=True
    )
    for ax, summary in zip(axes, summaries, strict=True):
        algo = summary["algorithm"]
        for row in (r for r in rows if r.algorithm == algo and r.val_accuracy is not None):
            ax.scatter(
                row.learning_rate,
                row.val_accuracy,
                s=18 + row.batch_size * 2,
                marker="o" if row.optimizer == "sgd" else "s",
                color=colors[algo],
                edgecolor="white",
                linewidth=1.5,
                alpha=0.55 if row.state == "EarlyStopped" else 1.0,
            )
        ax.set_xscale("log")
        style(ax)
        ax.set_title(LABELS.get(algo, algo), loc="left", color=TEXT, fontsize=10)
        ax.set_xlabel("Learning rate (log scale)", color=TEXT, fontsize=9)
    axes[0].set_ylabel("Validation accuracy", color=TEXT, fontsize=10)
    fig.suptitle(
        "Where each strategy searched (circle SGD, square AdamW; size = batch size; "
        "faded = early-stopped)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
