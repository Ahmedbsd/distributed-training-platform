"""Run and report the Katib hyperparameter search (random, Bayesian optimization, TPE).

Usage (PowerShell, venv active, minikube + Katib running, MLflow server on :5000):
  python scripts/hpo.py run                  # the three experiments, one after another
  python scripts/hpo.py run --only food101-tpe --replace
  python scripts/hpo.py status
  python scripts/hpo.py report               # tables, CSV/JSON and charts in reports/hpo/
  python scripts/hpo.py register             # register the best trial's model in MLflow

All costs are CPU measurements from this machine; no GPU is used or estimated.
"""

import argparse
import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_yaml, resolve_path  # noqa: E402
from src.optimization.charts import (  # noqa: E402
    comparison_chart,
    convergence_chart,
    outcomes_chart,
    search_space_chart,
)
from src.optimization.katib import (  # noqa: E402
    KatibView,
    add_relative_target,
    best_so_far,
    parse_time,
    summarize,
    trial_row,
    trial_state,
)
from src.training.config import load_run_config  # noqa: E402

CONFIG = "configs/hpo.yaml"
HOST_TRACKING_URI = "http://127.0.0.1:5000"
RELATIVE_FRACTION = 0.9


def hpo_settings() -> dict:
    return load_yaml(resolve_path(CONFIG))["hpo"]


def manifests(only: list[str] | None) -> list[dict]:
    docs = [
        yaml.safe_load(resolve_path(p).read_text(encoding="utf-8"))
        for p in hpo_settings()["experiments"]
    ]
    selected = [d for d in docs if not only or d["metadata"]["name"] in only]
    if only and len(selected) != len(set(only)):
        known = [d["metadata"]["name"] for d in docs]
        raise SystemExit(f"--only {only}: unknown experiment name; choose from {known}")
    return selected


def experiment_state(experiment: dict) -> str:
    conditions = experiment.get("status", {}).get("conditions", [])
    return conditions[-1]["type"] if conditions else "Pending"


def wait_for(view: KatibView, name: str, timeout: float) -> str:
    deadline, seen = time.monotonic() + timeout, {}
    while time.monotonic() < deadline:
        for trial in view.trials(name):
            state = trial_state(trial)
            if seen.get(trial["metadata"]["name"]) != state:
                seen[trial["metadata"]["name"]] = state
                stamp = datetime.now().strftime("%H:%M:%S")
                print(f"{stamp}  {trial['metadata']['name']:<28} {state}", flush=True)
        state = experiment_state(view.experiment(name))
        if state in ("Succeeded", "Failed"):
            return state
        time.sleep(15)
    raise TimeoutError(f"{name} did not finish within {timeout:.0f}s")


def cmd_run(args, view: KatibView) -> None:
    for body in manifests(args.only):
        name = body["metadata"]["name"]
        if args.replace:
            try:
                view.delete(name)
                print(f"Deleted the previous {name}; waiting for its trials to go")
                while view.trials(name):
                    time.sleep(5)
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, "status", None) != 404:
                    raise
        view.create(body)
        print(f"Created {name} ({body['spec']['algorithm']['algorithmName']})", flush=True)
        state = wait_for(view, name, args.timeout)
        print(f"{name}: {state}\n", flush=True)


def host_pauses() -> list[tuple[datetime, datetime]]:
    return [(parse_time(a), parse_time(b)) for a, b in hpo_settings().get("host_pauses") or []]


def collect(view: KatibView) -> tuple[list[dict], list, dict]:
    target, pauses = hpo_settings()["target_val_accuracy"], host_pauses()
    summaries, rows, curves, by_algorithm, starts = [], [], {}, {}, {}
    for body in manifests(None):
        try:
            experiment = view.experiment(body["metadata"]["name"])
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status", None) == 404:
                continue
            raise
        algorithm = experiment["spec"]["algorithm"]["algorithmName"]
        trials = view.trials(experiment["metadata"]["name"])
        trial_rows = [trial_row(t, algorithm, pauses) for t in trials]
        trial_rows.sort(key=lambda r: r.start or datetime.max.replace(tzinfo=UTC))
        rows.extend(trial_rows)
        summaries.append(summarize(experiment, trial_rows, target, pauses))
        start = parse_time(experiment.get("status", {}).get("startTime"))
        by_algorithm[algorithm], starts[algorithm] = trial_rows, start
        if start:
            curves[algorithm] = best_so_far(trial_rows, start, pauses)
    add_relative_target(summaries, by_algorithm, starts, RELATIVE_FRACTION, pauses)
    return summaries, rows, curves


def overall_best(summaries: list[dict]) -> dict:
    scored = [s for s in summaries if s["best_val_accuracy"] is not None]
    return max(scored, key=lambda s: s["best_val_accuracy"])


def fmt(value, spec: str = ".3f") -> str:
    return "-" if value is None else format(value, spec)


def comparison_table(summaries: list[dict]) -> list[list]:
    return [
        [
            s["algorithm"],
            s["trials"],
            fmt(s["best_val_accuracy"]),
            fmt(s["duration_minutes"], ".1f"),
            fmt(s["trial_minutes_total"], ".1f"),
            fmt(s["cpu_minutes"], ".1f") + ("" if s["cpu_minutes_complete"] else "*"),
            fmt(s["reserved_cpu_minutes"], ".1f"),
            fmt(s["minutes_to_target"], ".1f") if s["minutes_to_target"] else "not reached",
            fmt(s.get("minutes_to_relative_target"), ".1f")
            if s.get("minutes_to_relative_target") is not None
            else "not reached",
            s.get("trials_to_relative_target") or "-",
            fmt(s.get("cpu_minutes_to_relative_target"), ".1f"),
            s["early_stopped"],
            s["unsuccessful"],
        ]
        for s in summaries
    ]


HEADERS = [
    "Strategy",
    "Trials",
    "Best val acc",
    "Duration (min)",
    "Trial time (min)",
    "CPU-min used",
    "CPU-min reserved",
    "Min to target",
    "Min to 90% best",
    "Trials to 90% best",
    "CPU-min to 90% best",
    "Early-stopped",
    "Unsuccessful",
]


def cmd_status(args, view: KatibView) -> None:
    summaries, rows, _ = collect(view)
    print(tabulate(comparison_table(summaries), HEADERS, tablefmt="simple"))
    print()
    print(
        tabulate(
            [
                [
                    r.trial,
                    r.state,
                    f"{r.learning_rate:.2e}",
                    r.batch_size,
                    f"{r.weight_decay:.1e}",
                    r.optimizer,
                    fmt(r.val_accuracy),
                    fmt(r.seconds and r.seconds / 60, ".1f"),
                    fmt(r.cpu_minutes, ".1f"),
                ]
                for r in rows
            ],
            ["Trial", "State", "LR", "Batch", "WD", "Opt", "Val acc", "Min", "CPU-min"],
        )
    )


def cmd_report(args, view: KatibView) -> None:
    settings = hpo_settings()
    out = resolve_path(settings["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    summaries, rows, curves = collect(view)

    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].as_dict()))
        writer.writeheader()
        writer.writerows(r.as_dict() for r in rows)
    (out / "summary.json").write_text(
        json.dumps({"strategies": summaries, "curves": curves}, indent=2, default=str),
        encoding="utf-8",
    )
    charts = [
        convergence_chart(curves, summaries, out / "convergence.png"),
        comparison_chart(summaries, out / "comparison.png"),
        outcomes_chart(summaries, out / "trial_outcomes.png"),
        search_space_chart(rows, summaries, out / "search_space.png"),
    ]
    table = tabulate(comparison_table(summaries), HEADERS, tablefmt="github")
    best = overall_best(summaries)
    lines = [
        "# Katib HPO: random search vs Bayesian optimization vs TPE",
        "",
        f"Generated {datetime.now().isoformat(timespec='seconds')}.",
        f"Fixed target (set before the runs): validation accuracy >= "
        f"{settings['target_val_accuracy']:.2f}.",
        f"Relative target: {RELATIVE_FRACTION:.0%} of the best accuracy any strategy found "
        f"(= {summaries[0].get('relative_target') or 0:.3f}); the same threshold for all three.",
        "",
        table,
        "",
        "* = some trials reported no CPU measurement (for example a trial that failed before",
        "its first epoch); their cost appears only in the reserved column.",
        "",
        "**CPU only.** Every number was measured on this laptop's CPU (Intel i7-10610U,",
        "trial pods limited to 2 cores). No GPU was used, and no GPU-minutes are reported",
        "or estimated. *CPU-min used* is the CPU time the trial containers really consumed",
        "(cgroup counter); *CPU-min reserved* is trial wall time x 2 reserved cores.",
        "",
        *(
            [
                "**Host standby left out.** The laptop went into standby during the runs "
                "(Windows Kernel-Power events 506/507), which froze the cluster. These intervals "
                "(UTC) are subtracted from every wall-clock figure; timestamps in `trials.csv` "
                "are as recorded:",
                *[f"- {a:%Y-%m-%d %H:%M:%S} to {b:%H:%M:%S}" for a, b in host_pauses()],
                "",
            ]
            if host_pauses()
            else []
        ),
        f"Best overall: `{best['best_trial']}` ({best['algorithm']}), validation accuracy "
        f"{best['best_val_accuracy']:.3f}, with {best['best_params']}.",
        "",
        *[f"![{c.stem}]({c.name})" for c in charts],
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table)
    print(f"\nReport written to {out}")


def cmd_register(args, view: KatibView) -> None:
    import mlflow

    from src.tracking.mlflow_tracker import setup

    settings = hpo_settings()
    summaries, _, _ = collect(view)
    best = overall_best(summaries)
    cfg = load_run_config(resolve_path(CONFIG)).tracking
    cfg.tracking_uri = args.tracking_uri
    client = setup(cfg)
    experiment = client.get_experiment_by_name(cfg.experiment_name)
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"attributes.run_name = '{best['best_trial']}'",
        max_results=1,
    )
    if not runs:
        raise LookupError(f"No MLflow run named {best['best_trial']}")
    run = runs[0]
    models = client.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
    )
    if not models:
        raise LookupError(f"Run {run.info.run_id} logged no model")
    name = settings["registered_model_name"]
    version = mlflow.register_model(models[0].model_uri, name)
    tags = {
        "search_algorithm": best["algorithm"],
        "katib_experiment": best["experiment"],
        "katib_trial": best["best_trial"],
        "val_accuracy": f"{best['best_val_accuracy']:.4f}",
        **{k: str(v) for k, v in best["best_params"].items()},
    }
    for key, value in tags.items():
        client.set_model_version_tag(name, version.version, key, value)
    client.set_registered_model_alias(name, "hpo-best", version.version)
    client.set_tag(run.info.run_id, "registered_as", f"{name}/{version.version}")
    print(
        f"Registered {name} version {version.version} (alias hpo-best) from run "
        f"{run.info.run_id} = trial {best['best_trial']} ({best['algorithm']}), "
        f"val_accuracy {best['best_val_accuracy']:.4f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="create the experiments one after another and wait")
    run.add_argument("--only", nargs="+", help="experiment names, e.g. food101-tpe")
    run.add_argument("--replace", action="store_true", help="delete an existing experiment first")
    run.add_argument("--timeout", type=float, default=7200, help="seconds per experiment")
    sub.add_parser("status", help="comparison table and every trial")
    sub.add_parser("report", help="write tables, CSV, JSON and charts")
    register = sub.add_parser("register", help="register the best trial's model in MLflow")
    register.add_argument("--tracking-uri", default=HOST_TRACKING_URI)
    args = parser.parse_args(argv)

    view = KatibView(hpo_settings()["namespace"])
    {"run": cmd_run, "status": cmd_status, "report": cmd_report, "register": cmd_register}[
        args.command
    ](args, view)
    return 0


if __name__ == "__main__":
    sys.exit(main())
