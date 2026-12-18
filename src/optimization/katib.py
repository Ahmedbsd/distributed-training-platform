"""Read Katib Experiments and Trials and turn them into per-trial rows and per-strategy summaries.

Trial costs are measured on CPU only. `cpu_minutes` is the CPU time the trial container really
used (cgroup usage reported by the training code at each epoch); `reserved_cpu_minutes` is the
trial's wall time multiplied by its CPU limit. No GPU is involved, so no GPU-minutes exist here.

Wall-clock figures leave out `pauses`: intervals when the host was suspended (laptop standby). A
pause freezes the cluster, but it would otherwise count as trial time. Timestamps are kept as
recorded. The CPU counter does not advance while the host sleeps, so CPU figures need no correction.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from statistics import median

KATIB_GROUP = "kubeflow.org"
KATIB_VERSION = "v1beta1"
EXPERIMENT_LABEL = "katib.kubeflow.org/experiment"
TERMINAL_STATES = ("Succeeded", "EarlyStopped", "Failed", "MetricsUnavailable", "Killed")
UNSUCCESSFUL_STATES = ("Failed", "MetricsUnavailable", "Killed")

Pauses = Sequence[tuple[datetime, datetime]]


@dataclass
class TrialRow:
    experiment: str
    algorithm: str
    trial: str
    state: str
    learning_rate: float
    batch_size: int
    weight_decay: float
    optimizer: str
    val_accuracy: float | None
    val_loss: float | None
    start: datetime | None
    end: datetime | None
    seconds: float | None
    cpu_minutes: float | None
    reserved_cpu_minutes: float | None

    def as_dict(self) -> dict:
        data = asdict(self)
        for key in ("start", "end"):
            data[key] = data[key].isoformat() if data[key] else None
        return data


def parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def elapsed_minutes(start: datetime, end: datetime, pauses: Pauses = ()) -> float:
    """Minutes from start to end, without the parts that fall inside a host pause."""
    paused = sum(
        max(0.0, (min(end, p_end) - max(start, p_start)).total_seconds())
        for p_start, p_end in pauses
    )
    return ((end - start).total_seconds() - paused) / 60


def trial_state(trial: dict) -> str:
    """The last true condition among the terminal ones, else Running / Created."""
    conditions = {
        c["type"]: c for c in trial.get("status", {}).get("conditions", []) if c["status"] == "True"
    }
    for state in TERMINAL_STATES:
        if state in conditions:
            return state
    return "Running" if "Running" in conditions else "Created"


def terminal_time(trial: dict) -> datetime | None:
    """When the trial reached a terminal state; early-stopped trials have no completionTime."""
    for c in trial.get("status", {}).get("conditions", []):
        if c["type"] in TERMINAL_STATES and c["status"] == "True":
            return parse_time(c.get("lastTransitionTime"))
    return None


def metric(trial: dict, name: str, field: str = "max") -> float | None:
    for m in trial.get("status", {}).get("observation", {}).get("metrics", []) or []:
        if m["name"] == name and m.get(field) not in (None, "", "unavailable"):
            return float(m[field])
    return None


def cpu_limit(trial: dict) -> float:
    """CPU limit of the trial's TrainJob, in cores."""
    trainer = trial["spec"]["runSpec"]["spec"]["trainer"]
    value = str(trainer["resourcesPerNode"]["limits"]["cpu"])
    cores = float(value[:-1]) / 1000 if value.endswith("m") else float(value)
    return cores * int(trainer.get("numNodes", 1))


def trial_row(trial: dict, algorithm: str, pauses: Pauses = ()) -> TrialRow:
    params = {p["name"]: p["value"] for p in trial["spec"].get("parameterAssignments", [])}
    status = trial.get("status", {})
    start = parse_time(status.get("startTime"))
    end = parse_time(status.get("completionTime")) or terminal_time(trial)
    seconds = elapsed_minutes(start, end, pauses) * 60 if start and end else None
    cpu_seconds = metric(trial, "cpu_seconds")
    return TrialRow(
        experiment=trial["metadata"]["labels"][EXPERIMENT_LABEL],
        algorithm=algorithm,
        trial=trial["metadata"]["name"],
        state=trial_state(trial),
        learning_rate=float(params["learning_rate"]),
        batch_size=int(params["batch_size"]),
        weight_decay=float(params["weight_decay"]),
        optimizer=params["optimizer"],
        val_accuracy=metric(trial, "val_accuracy"),
        val_loss=metric(trial, "val_loss", "min"),
        start=start,
        end=end,
        seconds=seconds,
        cpu_minutes=cpu_seconds / 60 if cpu_seconds is not None else None,
        reserved_cpu_minutes=seconds * cpu_limit(trial) / 60 if seconds is not None else None,
    )


def best_so_far(
    rows: list[TrialRow], experiment_start: datetime, pauses: Pauses = ()
) -> list[tuple[float, float]]:
    """(minutes since the experiment started, best val_accuracy so far), one point per trial end."""
    points, best = [], None
    for row in sorted((r for r in rows if r.end), key=lambda r: r.end):
        if row.val_accuracy is not None and (best is None or row.val_accuracy > best):
            best = row.val_accuracy
        if best is not None:
            points.append((elapsed_minutes(experiment_start, row.end, pauses), best))
    return points


def time_to(
    rows: list[TrialRow], start: datetime | None, threshold: float, pauses: Pauses = ()
) -> dict:
    """Wall minutes, trials and measured CPU-minutes until a trial first reached `threshold`."""
    finished = sorted((r for r in rows if r.end), key=lambda r: r.end)
    reached = next((i for i, r in enumerate(finished) if (r.val_accuracy or 0) >= threshold), None)
    if reached is None or start is None:
        return {"minutes": None, "trials": None, "cpu_minutes": None}
    return {
        "minutes": elapsed_minutes(start, finished[reached].end, pauses),
        "trials": reached + 1,
        "cpu_minutes": sum(r.cpu_minutes or 0 for r in finished[: reached + 1]),
    }


def summarize(experiment: dict, rows: list[TrialRow], target: float, pauses: Pauses = ()) -> dict:
    """Comparison figures for one search strategy."""
    status = experiment.get("status", {})
    start = parse_time(status.get("startTime"))
    end = parse_time(status.get("completionTime"))
    finished = sorted((r for r in rows if r.end), key=lambda r: r.end)
    scored = [r for r in rows if r.val_accuracy is not None]
    best = max(scored, key=lambda r: r.val_accuracy) if scored else None
    to_target = time_to(rows, start, target, pauses)
    measured = [r.cpu_minutes for r in rows if r.cpu_minutes is not None]
    return {
        "experiment": experiment["metadata"]["name"],
        "algorithm": experiment["spec"]["algorithm"]["algorithmName"],
        "trials": len(rows),
        "succeeded": sum(r.state == "Succeeded" for r in rows),
        "early_stopped": sum(r.state == "EarlyStopped" for r in rows),
        "unsuccessful": sum(r.state in UNSUCCESSFUL_STATES for r in rows),
        "best_val_accuracy": best.val_accuracy if best else None,
        "best_trial": best.trial if best else None,
        "best_params": {
            "learning_rate": best.learning_rate,
            "batch_size": best.batch_size,
            "weight_decay": best.weight_decay,
            "optimizer": best.optimizer,
        }
        if best
        else None,
        "duration_minutes": elapsed_minutes(start, end, pauses) if start and end else None,
        "trial_minutes_total": sum(r.seconds or 0 for r in rows) / 60,
        "median_trial_minutes": median(r.seconds for r in finished) / 60 if finished else None,
        "cpu_minutes": sum(measured),
        "cpu_minutes_complete": len(measured) == len(rows),
        "reserved_cpu_minutes": sum(r.reserved_cpu_minutes or 0 for r in rows),
        "target_val_accuracy": target,
        "minutes_to_target": to_target["minutes"],
        "trials_to_target": to_target["trials"],
        "cpu_minutes_to_target": to_target["cpu_minutes"],
    }


def add_relative_target(
    summaries: list[dict],
    rows_by_algorithm: dict[str, list[TrialRow]],
    starts: dict,
    fraction: float = 0.9,
    pauses: Pauses = (),
) -> float | None:
    """Time to reach `fraction` of the best accuracy found by any strategy, for every strategy."""
    scores = [s["best_val_accuracy"] for s in summaries if s["best_val_accuracy"] is not None]
    if not scores:
        return None
    threshold = fraction * max(scores)
    for s in summaries:
        reached = time_to(
            rows_by_algorithm.get(s["algorithm"], []),
            starts.get(s["algorithm"]),
            threshold,
            pauses,
        )
        s["relative_target"] = threshold
        s["minutes_to_relative_target"] = reached["minutes"]
        s["trials_to_relative_target"] = reached["trials"]
        s["cpu_minutes_to_relative_target"] = reached["cpu_minutes"]
    return threshold


class KatibView:
    """Thin reader over the Katib custom resources of one namespace."""

    def __init__(self, namespace: str) -> None:
        from kubernetes import client, config

        config.load_kube_config()
        self.api = client.CustomObjectsApi()
        self.namespace = namespace

    def experiment(self, name: str) -> dict:
        return self.api.get_namespaced_custom_object(
            KATIB_GROUP, KATIB_VERSION, self.namespace, "experiments", name
        )

    def trials(self, experiment: str) -> list[dict]:
        return self.api.list_namespaced_custom_object(
            KATIB_GROUP,
            KATIB_VERSION,
            self.namespace,
            "trials",
            label_selector=f"{EXPERIMENT_LABEL}={experiment}",
        )["items"]

    def create(self, body: dict) -> dict:
        return self.api.create_namespaced_custom_object(
            KATIB_GROUP, KATIB_VERSION, self.namespace, "experiments", body
        )

    def delete(self, name: str) -> None:
        self.api.delete_namespaced_custom_object(
            KATIB_GROUP, KATIB_VERSION, self.namespace, "experiments", name
        )
