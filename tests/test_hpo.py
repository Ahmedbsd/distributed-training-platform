import re

import yaml

from src.config import load_yaml, resolve_path
from src.optimization.katib import (
    add_relative_target,
    best_so_far,
    elapsed_minutes,
    parse_time,
    summarize,
    trial_row,
    trial_state,
)
from src.training.config import load_run_config
from src.training.trainer import metrics_line

EXPERIMENTS = ["random", "bayesian", "tpe"]


def load_experiment(name: str) -> dict:
    return yaml.safe_load(resolve_path(f"kubernetes/hpo/food101-{name}.yaml").read_text("utf-8"))


def test_experiments_differ_only_in_algorithm():
    docs = {name: load_experiment(name) for name in EXPERIMENTS}
    algorithms = {name: d["spec"]["algorithm"]["algorithmName"] for name, d in docs.items()}
    assert algorithms == {"random": "random", "bayesian": "bayesianoptimization", "tpe": "tpe"}

    def comparable(doc: dict) -> str:
        spec = dict(doc["spec"])
        spec.pop("algorithm")
        return (
            yaml.safe_dump(spec)
            .replace(doc["metadata"]["name"], "NAME")
            .replace(doc["spec"]["algorithm"]["algorithmName"], "ALGO")
        )

    assert len({comparable(d) for d in docs.values()}) == 1


def test_experiment_searches_the_four_hyperparameters():
    spec = load_experiment("tpe")["spec"]
    params = {p["name"]: p for p in spec["parameters"]}
    assert set(params) == {"learning_rate", "batch_size", "weight_decay", "optimizer"}
    assert params["optimizer"]["feasibleSpace"]["list"] == ["sgd", "adamw"]
    assert spec["objective"]["objectiveMetricName"] == "val_accuracy"
    assert spec["earlyStopping"]["algorithmName"] == "medianstop"

    template = spec["trialTemplate"]
    command = template["trialSpec"]["spec"]["trainer"]["command"]
    assert command[:2] == ["sh", "-c"] and "exec " not in command[2]
    used = set(re.findall(r"\$\{trialParameters\.(\w+)\}", command[2]))
    assert used == {p["name"] for p in template["trialParameters"]}
    assert template["trialSpec"]["metadata"]["labels"]["kueue.x-k8s.io/queue-name"]


def test_trial_config_and_overrides():
    cfg = load_run_config(
        resolve_path("configs/hpo.yaml"),
        ["training.batch_size=32", "training.optimizer=adamw", "tracking.tags.katib_trial=t-1"],
    )
    assert cfg.training.max_samples_per_epoch == 192
    assert cfg.tracking.registered_model_name is None
    assert cfg.tracking.tags == {"katib_trial": "t-1"}
    assert load_yaml(resolve_path("configs/hpo.yaml"))["hpo"]["target_val_accuracy"] == 0.70


def test_metrics_line_is_katib_stdout_format():
    line = metrics_line({"epoch": 2, "val_accuracy": 0.5, "val_loss": 1.2, "train_loss": 1.4}, 90)
    stamp, rest = line.split(" ", 1)
    assert parse_time(stamp) is not None
    assert dict(re.findall(r"(\w+)=([\d.]+)", rest))["val_accuracy"] == "0.5000"


def fake_trial(name, state, acc, start, end, cpu_seconds=120.0):
    metrics = []
    if acc is not None:
        metrics = [
            {"name": "val_accuracy", "min": "0.1", "max": str(acc), "latest": str(acc)},
            {"name": "val_loss", "min": "1.0", "max": "2.0", "latest": "1.0"},
            {"name": "cpu_seconds", "min": "10", "max": str(cpu_seconds), "latest": "1"},
        ]
    return {
        "metadata": {"name": name, "labels": {"katib.kubeflow.org/experiment": "exp"}},
        "spec": {
            "parameterAssignments": [
                {"name": "learning_rate", "value": "0.001"},
                {"name": "batch_size", "value": "16"},
                {"name": "weight_decay", "value": "1e-05"},
                {"name": "optimizer", "value": "adamw"},
            ],
            "runSpec": {
                "spec": {"trainer": {"numNodes": 1, "resourcesPerNode": {"limits": {"cpu": "2"}}}}
            },
        },
        "status": {
            "startTime": f"2026-12-16T10:{start:02d}:00Z",
            "completionTime": f"2026-12-16T10:{end:02d}:00Z",
            "conditions": [
                {"type": "Running", "status": "False"},
                {"type": state, "status": "True"},
            ],
            "observation": {"metrics": metrics},
        },
    }


def test_trial_rows_and_strategy_summary():
    trials = [
        fake_trial("a", "Succeeded", 0.55, 0, 5),
        fake_trial("b", "Succeeded", 0.72, 0, 6),
        fake_trial("c", "EarlyStopped", 0.30, 5, 7, cpu_seconds=60),
        fake_trial("d", "Failed", None, 6, 8),
    ]
    assert trial_state(trials[3]) == "Failed"
    rows = [trial_row(t, "tpe") for t in trials]
    assert rows[0].reserved_cpu_minutes == 10.0 and rows[0].cpu_minutes == 2.0
    assert rows[3].val_accuracy is None and rows[3].cpu_minutes is None

    stopped = fake_trial("e", "EarlyStopped", 0.2, 1, 4)
    del stopped["status"]["completionTime"]
    stopped["status"]["conditions"][-1]["lastTransitionTime"] = "2026-12-16T10:03:00Z"
    assert trial_row(stopped, "tpe").seconds == 120.0

    experiment = {
        "metadata": {"name": "exp"},
        "spec": {"algorithm": {"algorithmName": "tpe"}},
        "status": {"startTime": "2026-12-16T10:00:00Z", "completionTime": "2026-12-16T10:08:00Z"},
    }
    s = summarize(experiment, rows, target=0.70)
    assert (s["trials"], s["succeeded"], s["early_stopped"], s["unsuccessful"]) == (4, 2, 1, 1)
    assert s["best_trial"] == "b" and s["best_val_accuracy"] == 0.72
    assert s["minutes_to_target"] == 6.0 and s["trials_to_target"] == 2
    assert s["cpu_minutes"] == 5.0 and not s["cpu_minutes_complete"]
    assert s["duration_minutes"] == 8.0

    curve = best_so_far(rows, parse_time("2026-12-16T10:00:00Z"))
    assert curve == [(5.0, 0.55), (6.0, 0.72), (7.0, 0.72), (8.0, 0.72)]
    assert summarize(experiment, rows, target=0.9)["minutes_to_target"] is None


def test_relative_target_uses_the_best_of_all_strategies():
    fast = [trial_row(fake_trial("a", "Succeeded", 0.50, 0, 2), "random")]
    slow = [
        trial_row(fake_trial("b", "Succeeded", 0.30, 0, 3), "tpe"),
        trial_row(fake_trial("c", "Succeeded", 0.46, 3, 9), "tpe"),
    ]
    summaries = [
        {"algorithm": "random", "best_val_accuracy": 0.50},
        {"algorithm": "tpe", "best_val_accuracy": 0.46},
    ]
    start = parse_time("2026-12-16T10:00:00Z")
    threshold = add_relative_target(
        summaries, {"random": fast, "tpe": slow}, {"random": start, "tpe": start}
    )
    assert threshold == 0.45
    assert summaries[0]["minutes_to_relative_target"] == 2.0
    assert summaries[1]["trials_to_relative_target"] == 2
    assert summaries[1]["cpu_minutes_to_relative_target"] == 4.0


def test_host_pauses_are_left_out_of_wall_time():
    t = parse_time
    pause = [(t("2026-01-01T10:10:00Z"), t("2026-01-01T10:40:00Z"))]
    assert elapsed_minutes(t("2026-01-01T10:00:00Z"), t("2026-01-01T10:50:00Z"), pause) == 20
    assert elapsed_minutes(t("2026-01-01T10:20:00Z"), t("2026-01-01T10:50:00Z"), pause) == 10
    assert elapsed_minutes(t("2026-01-01T10:00:00Z"), t("2026-01-01T10:05:00Z"), pause) == 5
    assert elapsed_minutes(t("2026-01-01T09:00:00Z"), t("2026-01-01T09:30:00Z")) == 30
