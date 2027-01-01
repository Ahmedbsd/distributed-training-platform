"""Phase 9, Experiment 4: measurements of the platform's infrastructure components.

  python scripts\\infra_eval.py kueue     # 2 TrainJobs competing for the quota + 1 oversized job
  python scripts\\infra_eval.py kserve    # cold start and latency at 1/2/4/8 concurrent clients
  python scripts\\infra_eval.py mlflow    # tracking and registry latency, artifact throughput
  python scripts\\infra_eval.py katib     # orchestration figures from the Phase 6 trials
  python scripts\\infra_eval.py collect   # merge everything into raw/infrastructure.json

The first three need the stack running (Docker Desktop, minikube, MinIO, the MLflow server).
Each step writes reports/evaluation/raw/infra_<step>.json.
"""

import argparse
import csv
import json
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml  # noqa: E402

from scripts.predict import in_cluster_load_test, kubectl  # noqa: E402
from src.config import load_yaml  # noqa: E402
from src.k8s.jobs import condition, owner_trainjob  # noqa: E402

RAW = PROJECT_ROOT / "reports" / "evaluation" / "raw"
OUT = PROJECT_ROOT / "reports" / "evaluation"
NAMESPACE = "training"
JOBS = {
    "phase9-job-a": "kubernetes/trainjobs/food101-ddp2.yaml",
    "phase9-job-b": "kubernetes/trainjobs/food101-ddp2.yaml",
    "phase9-oversized": "kubernetes/trainjobs/oversized.yaml",
}
CONCURRENCY = [1, 2, 4, 8]
LOAD_SECONDS = 45
TEST_IMAGES = PROJECT_ROOT / "data" / "samples" / "food101-test"
LOCAL_REFERENCE = RAW / "scale-2w.json"  # same per-rank setup as the TrainJob pods


def now() -> datetime:
    return datetime.now(UTC)


def ts(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def seconds(a: datetime | None, b: datetime | None) -> float | None:
    """Kubernetes timestamps have 1 s resolution, so sub-second negatives are clamped to 0."""
    return max(round((b - a).total_seconds(), 1), 0.0) if a and b else None


def true_since(obj: dict, kind: str) -> datetime | None:
    """When a condition became True; None while it is False (e.g. a Workload without quota)."""
    item = condition(obj, kind)
    return ts(item["lastTransitionTime"]) if item and item.get("status") == "True" else None


def get_json(*args: str) -> dict:
    return json.loads(kubectl("get", *args, "-o", "json"))


def save(name: str, data: dict) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"infra_{name}.json"
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {path}")
    return path


# --- Kueue, quotas and TrainJob execution -------------------------------------------------


def create_trainjob(name: str, manifest: str) -> datetime:
    spec = yaml.safe_load((PROJECT_ROOT / manifest).read_text(encoding="utf-8"))
    spec["metadata"].pop("generateName", None)
    spec["metadata"]["name"] = name
    kubectl("create", "-f", "-", stdin=json.dumps(spec))
    return now()


def workload_for(trainjob: str) -> dict | None:
    for item in get_json("workloads", "-n", NAMESPACE)["items"]:
        if owner_trainjob(item) == trainjob:
            return item
    return None


def pod_times(trainjob: str) -> list[dict]:
    pods = get_json("pods", "-n", NAMESPACE, "-l", f"jobset.sigs.k8s.io/jobset-name={trainjob}")
    rows = []
    for pod in pods["items"]:
        status = pod["status"]
        scheduled = condition(pod, "PodScheduled")
        scheduled = scheduled if scheduled and scheduled.get("status") == "True" else None
        state = (status.get("containerStatuses") or [{}])[0].get("state", {})
        run = state.get("running") or state.get("terminated") or {}
        rows.append(
            {
                "pod": pod["metadata"]["name"],
                "created": pod["metadata"]["creationTimestamp"],
                "scheduled": scheduled and scheduled.get("lastTransitionTime"),
                "started": run.get("startedAt"),
                "finished": state.get("terminated", {}).get("finishedAt"),
                "exit_code": state.get("terminated", {}).get("exitCode"),
            }
        )
    return rows


def training_log(trainjob: str) -> dict:
    """Throughput and timings that rank 0 printed inside its pod."""
    pods = pod_times(trainjob)
    node0 = next((p["pod"] for p in pods if "node-0" in p["pod"]), None)
    if node0 is None:
        return {}
    text = kubectl("logs", node0, "-n", NAMESPACE)
    epochs = [line for line in text.splitlines() if " done: train loss" in line]
    throughput = [float(line.split(", ")[-1].split()[0]) for line in epochs]
    first_model_line = next((ln for ln in text.splitlines() if "ResNet-50:" in ln), "")
    return {
        "pod": node0,
        "epoch_lines": epochs,
        "throughput_img_s": throughput,
        "model_ready_at": first_model_line[:8] or None,
    }


def cmd_kueue(args) -> int:
    for name in JOBS:
        kubectl("delete", "trainjob", name, "-n", NAMESPACE, "--ignore-not-found", "--wait=true")
    submitted = {name: create_trainjob(name, manifest) for name, manifest in JOBS.items()}
    queue_samples = []
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        cq = get_json("clusterqueue", "training-cluster-queue")
        usage = cq["status"].get("flavorsReservation", [{}])[0].get("resources", [])
        queue_samples.append(
            {
                "time": now().isoformat(),
                "cpu_reserved": next((r["total"] for r in usage if r["name"] == "cpu"), "0"),
                "pending": cq["status"].get("pendingWorkloads", 0),
                "admitted": cq["status"].get("admittedWorkloads", 0),
            }
        )
        done = [
            (w := workload_for(n)) is not None and true_since(w, "Finished") is not None
            for n in ("phase9-job-a", "phase9-job-b")
        ]
        if all(done):
            break
        time.sleep(3)

    jobs = {}
    for name, created in submitted.items():
        workload = workload_for(name) or {}
        reserved, admitted, finished = (
            true_since(workload, kind) for kind in ("QuotaReserved", "Admitted", "Finished")
        )
        pending = condition(workload, "QuotaReserved")
        pods = pod_times(name)
        started = [ts(p["started"]) for p in pods if p["started"]]
        ended = [ts(p["finished"]) for p in pods if p["finished"]]
        jobs[name] = {
            "submitted": created.isoformat(),
            "admitted": admitted and admitted.isoformat(),
            "finished": finished and finished.isoformat(),
            "queue_wait_s": seconds(created, admitted),
            "admission_to_containers_s": seconds(admitted, min(started)) if started else None,
            "containers_run_s": seconds(min(started), max(ended)) if started and ended else None,
            "submit_to_finish_s": seconds(created, finished),
            "pods": pods,
            "admitted_ever": admitted is not None,
            "message": pending and pending.get("message"),
            "quota_reserved": reserved and reserved.isoformat(),
            "log": training_log(name) if pods else {},
        }
    kubectl("delete", "trainjob", "phase9-oversized", "-n", NAMESPACE, "--ignore-not-found")
    save("kueue", {"recorded": now().isoformat(), "jobs": jobs, "queue": queue_samples})
    return 0


# --- KServe ---------------------------------------------------------------------------------


def predictor_pods(k: dict) -> list[dict]:
    selector = f"serving.kserve.io/inferenceservice={k['name']}"
    return get_json("pods", "-n", k["namespace"], "-l", selector)["items"]


def wait_ready_pod(k: dict, exclude: set[str], timeout: int = 300) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        for pod in predictor_pods(k):
            ready = condition(pod, "Ready")
            if pod["metadata"]["name"] not in exclude and ready and ready["status"] == "True":
                return pod
        time.sleep(1)
    raise SystemExit("predictor pod did not become Ready")


def set_replicas(k: dict, low: int, high: int) -> None:
    patch = {"spec": {"predictor": {"minReplicas": low, "maxReplicas": high}}}
    kubectl(
        "patch", "inferenceservice", k["name"], "-n", k["namespace"],
        "--type=merge", "-p", json.dumps(patch),
    )  # fmt: skip


def cold_start(k: dict) -> dict:
    old = {p["metadata"]["name"] for p in predictor_pods(k)}
    deleted = now()
    kubectl("delete", "pod", *old, "-n", k["namespace"], "--wait=false")
    pod = wait_ready_pod(k, exclude=old)
    ready_seen = now()
    init = next(
        (s for s in pod["status"].get("initContainerStatuses", [])
         if s["name"] == "storage-initializer"),
        {},
    )  # fmt: skip
    init_state = init.get("state", {}).get("terminated", {})
    container = pod["status"]["containerStatuses"][0]["state"].get("running", {})
    ready = ts(condition(pod, "Ready")["lastTransitionTime"])
    created = ts(pod["metadata"]["creationTimestamp"])
    return {
        "pod": pod["metadata"]["name"],
        "deleted_to_ready_s": seconds(deleted, ready_seen),
        "pod_created_to_ready_s": seconds(created, ready),
        "storage_initializer_s": seconds(ts(init_state.get("startedAt")),
                                         ts(init_state.get("finishedAt"))),
        "server_start_to_ready_s": seconds(ts(container.get("startedAt")), ready),
    }  # fmt: skip


def cmd_kserve(args) -> int:
    k = load_yaml("configs/serving.yaml")["kserve"]
    images = sorted(p for p in TEST_IMAGES.rglob("*.jpg"))
    if not images:
        raise SystemExit(f"No test images in {TEST_IMAGES}; run scripts/fetch_test_images.py")
    set_replicas(k, 1, 1)  # one replica, so latency reflects one pod's capacity
    try:
        wait_ready_pod(k, exclude=set())
        time.sleep(10)
        result = {"recorded": now().isoformat(), "cold_starts": [], "sweep": []}
        for _ in range(args.cold_starts):
            result["cold_starts"].append(cold_start(k))
            save("kserve", result)  # keep finished measurements if a later step fails
        for clients in CONCURRENCY:
            print(f"--- {clients} concurrent clients for {LOAD_SECONDS}s", flush=True)
            summary = in_cluster_load_test(images, LOAD_SECONDS, clients, k)
            result["sweep"].append({"concurrency": clients, **summary})
            save("kserve", result)
    finally:
        set_replicas(k, 1, 2)
    return 0


# --- MLflow --------------------------------------------------------------------------------


def timed(fn, repeat: int) -> list[float]:
    out = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        out.append((time.perf_counter() - start) * 1000)
    return out


def summarize_ms(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "mean_ms": round(statistics.fmean(values), 2),
        "p50_ms": round(ordered[len(ordered) // 2], 2),
        "p95_ms": round(ordered[int(len(ordered) * 0.95) - 1], 2),
        "n": len(values),
    }


def bench_store(uri: str, artifact: Path) -> dict:
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("phase9-mlflow-bench")
    client = mlflow.MlflowClient(uri)
    with mlflow.start_run(run_name=f"bench-{datetime.now():%H%M%S}") as run:
        step = iter(range(10**6))
        log_metric = timed(lambda: mlflow.log_metric("loss", 0.5, step=next(step)), 200)
        log_batch = timed(lambda: mlflow.log_metrics({f"m{i}": i for i in range(50)}), 20)
        start = time.perf_counter()
        mlflow.log_artifact(str(artifact), "bench")
        upload = time.perf_counter() - start
        run_id = run.info.run_id
    search = timed(lambda: client.search_runs([run.info.experiment_id], max_results=50), 20)
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        client.download_artifacts(run_id, f"bench/{artifact.name}", tmp)
        download = time.perf_counter() - start
    size_mb = artifact.stat().st_size / 2**20
    return {
        "uri": uri.split("@")[-1],
        "log_metric": summarize_ms(log_metric),
        "log_batch_50": summarize_ms(log_batch),
        "search_runs": summarize_ms(search),
        "artifact_mb": round(size_mb, 1),
        "upload_s": round(upload, 2),
        "upload_mb_s": round(size_mb / upload, 1),
        "download_s": round(download, 2),
        "download_mb_s": round(size_mb / download, 1),
    }


def phase9_runs(uri: str) -> dict:
    """What MLflow recorded for the Phase 9 training runs."""
    import mlflow

    client = mlflow.MlflowClient(uri)
    experiment = client.get_experiment_by_name("phase9-evaluation")
    if experiment is None:
        return {}
    runs = client.search_runs([experiment.experiment_id], max_results=100)
    return {
        "runs": len(runs),
        "finished": sum(r.info.status == "FINISHED" for r in runs),
        "metric_keys": sorted({k for r in runs for k in r.data.metrics}),
        "params_per_run": round(statistics.fmean(len(r.data.params) for r in runs), 1),
    }


def cmd_mlflow(args) -> int:
    import mlflow

    artifact = next((PROJECT_ROOT / "checkpoints" / "scale-1w").glob("best_model.pt"), None)
    if artifact is None:
        raise SystemExit("Run Experiment 1 first: the benchmark uploads its best_model.pt")
    local_uri = f"sqlite:///{(PROJECT_ROOT / 'mlruns' / 'mlflow.db').as_posix()}"
    result = {
        "recorded": now().isoformat(),
        "local": bench_store(local_uri, artifact),
        "phase9_runs": phase9_runs(local_uri),
    }
    try:
        mlflow.MlflowClient(args.server).search_experiments(max_results=1)
        result["server"] = bench_store(args.server, artifact)
        client = mlflow.MlflowClient(args.server)
        result["registry_alias_lookup"] = summarize_ms(
            timed(lambda: client.get_model_version_by_alias("food101-resnet50-hpo", "hpo-best"), 20)
        )
    except Exception as exc:  # the server is optional; record why it was skipped
        result["server_error"] = str(exc)[:300]
    save("mlflow", result)
    return 0


# --- Katib (from the Phase 6 trials) -------------------------------------------------------


def cmd_katib(args) -> int:
    with open(PROJECT_ROOT / "reports" / "hpo" / "trials.csv", encoding="utf-8") as f:
        trials = list(csv.DictReader(f))
    result = {}
    for algo in sorted({t["algorithm"] for t in trials}):
        rows = sorted((t for t in trials if t["algorithm"] == algo), key=lambda t: t["start"])
        starts = [ts(t["start"]) for t in rows]
        # start + measured run time: the laptop slept during two Phase 6 trials, so the
        # recorded end timestamps include a pause that is not orchestration time
        ends = [
            b + timedelta(seconds=float(t["seconds"])) for b, t in zip(starts, rows, strict=True)
        ]
        paused = (max(ts(t["end"]) for t in rows) - max(ends)).total_seconds()
        gaps = []
        for start in starts[2:]:  # 2 trials run in parallel; later ones wait for a free slot
            freed = [e for e in ends if e <= start]
            if freed:
                gaps.append((start - max(freed)).total_seconds())
        span = (max(ends) - min(starts)).total_seconds()
        busy = sum(float(t["seconds"]) for t in rows)
        stopped = [t for t in rows if t["state"] == "EarlyStopped"]
        done = [t for t in rows if t["state"] == "Succeeded"]
        result[algo] = {
            "trials": len(rows),
            "span_minutes": round(span / 60, 1),
            "excluded_pause_minutes": round(max(paused, 0) / 60, 1),
            "slot_utilisation_percent": round(busy / (2 * span) * 100, 1),
            "mean_slot_gap_s": round(statistics.fmean(gaps), 1) if gaps else None,
            "max_slot_gap_s": max(gaps) if gaps else None,
            "early_stopped": len(stopped),
            "mean_minutes_early_stopped": round(
                statistics.fmean(float(t["seconds"]) for t in stopped) / 60, 2
            )
            if stopped
            else None,
            "mean_minutes_succeeded": round(
                statistics.fmean(float(t["seconds"]) for t in done) / 60, 2
            )
            if done
            else None,
            "cpu_minutes_used": round(sum(float(t["cpu_minutes"]) for t in rows), 1),
            "cpu_minutes_reserved": round(sum(float(t["reserved_cpu_minutes"]) for t in rows), 1),
        }
    save("katib", {"source": "reports/hpo/trials.csv (Phase 6, 2026-12-17)", "strategies": result})
    return 0


# --- Merge ----------------------------------------------------------------------------------


def row(component: str, metric: str, value, unit: str, source: str) -> dict:
    return {"component": component, "metric": metric, "value": value, "unit": unit,
            "source": source}  # fmt: skip


def cmd_collect(args) -> int:
    def load(name: str) -> dict | None:
        path = RAW / f"infra_{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def measured(data: dict) -> str:
        return "measured " + data["recorded"][:10]

    rows, charts = [], []
    kueue = load("kueue")
    if kueue:
        today = measured(kueue)
        a, b, big = (kueue["jobs"][n] for n in ("phase9-job-a", "phase9-job-b", "phase9-oversized"))
        rows += [
            row("Kueue", "Job A: submit to admission", a["queue_wait_s"], "s", today),
            row("Kueue", "Job B: queue wait while A held the quota", b["queue_wait_s"], "s", today),
            row("Kueue", "Job B admitted after A finished",
                seconds(ts(a["finished"]), ts(b["admitted"])), "s", today),
            row("Resource quota", "Oversized job (6 CPU > 4 CPU quota) admitted",
                "no" if not big["admitted_ever"] else "yes", "", today),
            row("Resource quota", "Oversized job pods created", len(big["pods"]), "pods", today),
            row("Resource quota", "Peak CPU reserved in the 4-CPU ClusterQueue",
                max(float(q["cpu_reserved"]) for q in kueue["queue"]), "CPU", today),
            row("Resource quota", "Most workloads admitted at once",
                max(q["admitted"] for q in kueue["queue"]), "jobs", today),
            row("TrainJob", "Admission to containers running", a["admission_to_containers_s"],
                "s", today),
            row("TrainJob", "Containers running (data sync + 2 epochs x 25 steps + MLflow upload)",
                a["containers_run_s"], "s", today),
            row("TrainJob", "Job A: submit to finished", a["submit_to_finish_s"], "s", today),
        ]  # fmt: skip
        tput = a["log"].get("throughput_img_s") or []
        local = json.loads(LOCAL_REFERENCE.read_text()) if LOCAL_REFERENCE.exists() else None
        if tput:
            rows.append(row("TrainJob", "Throughput in pods (2 pods x 2 CPU, batch 8 per rank)",
                            round(statistics.fmean(tput), 2), "img/s", today))  # fmt: skip
        if local:
            hist = local["metrics"]["history"]
            rows.append(row("TrainJob", "Same per-rank setup run locally (scale-2w)",
                            round(statistics.fmean(h["throughput_img_s"] for h in hist), 2),
                            "img/s", today))  # fmt: skip
    kserve = load("kserve")
    if kserve:
        today = measured(kserve)
        for i, start in enumerate(kserve["cold_starts"], 1):
            rows += [
                row("KServe", f"Cold start {i}: pod deleted to new pod Ready",
                    start["deleted_to_ready_s"], "s", today),
                row("KServe", f"Cold start {i}: storage initializer (model download from MinIO)",
                    start["storage_initializer_s"], "s", today),
                row("KServe", f"Cold start {i}: server start to Ready (model load + warm-up)",
                    start["server_start_to_ready_s"], "s", today),
            ]  # fmt: skip
        for point in kserve["sweep"]:
            n = point["concurrency"]
            label = f"{n} client{'s' if n > 1 else ''}"
            rows += [
                row("KServe", f"{label}: throughput", point.get("throughput_rps"), "req/s", today),
                row("KServe", f"{label}: latency p50", point.get("latency_ms_p50"), "ms", today),
                row("KServe", f"{label}: latency p95", point.get("latency_ms_p95"), "ms", today),
                row("KServe", f"{label}: errors", point.get("errors"), "requests", today),
            ]
        charts.append(kserve_chart(kserve["sweep"]))
    mlf = load("mlflow")
    if mlf:
        today = measured(mlf)
        for store in ("local", "server"):
            if store not in mlf:
                continue
            s, label = mlf[store], "SQLite file store" if store == "local" else "tracking server"
            rows += [
                row("MLflow", f"{label}: log_metric latency p50 / p95",
                    f"{s['log_metric']['p50_ms']} / {s['log_metric']['p95_ms']}", "ms", today),
                row("MLflow", f"{label}: log_metrics (50 values) p50",
                    s["log_batch_50"]["p50_ms"], "ms", today),
                row("MLflow", f"{label}: search_runs p50", s["search_runs"]["p50_ms"], "ms",
                    today),
                row("MLflow", f"{label}: upload {s['artifact_mb']} MB artifact",
                    s["upload_mb_s"], "MB/s", today),
                row("MLflow", f"{label}: download {s['artifact_mb']} MB artifact",
                    s["download_mb_s"], "MB/s", today),
            ]  # fmt: skip
        if "registry_alias_lookup" in mlf:
            rows.append(row("MLflow", "Registry: resolve alias hpo-best (p50)",
                            mlf["registry_alias_lookup"]["p50_ms"], "ms", today))  # fmt: skip
        if "server_error" in mlf:
            rows.append(row("MLflow", "Tracking server benchmark", "not performed", "",
                            mlf["server_error"]))  # fmt: skip
        runs = mlf.get("phase9_runs", {})
        if runs:
            rows.append(row("MLflow", "Phase 9 training runs recorded (finished)",
                            f"{runs['runs']} ({runs['finished']})", "runs", today))  # fmt: skip
    katib = load("katib")
    if katib:
        for algo, s in katib["strategies"].items():
            src = "Phase 6 trials (2026-12-17)"
            rows += [
                row("Katib", f"{algo}: parallel slot utilisation", s["slot_utilisation_percent"],
                    "%", src),
                row("Katib", f"{algo}: mean gap before a queued trial starts",
                    s["mean_slot_gap_s"], "s", src),
                row("Katib", f"{algo}: experiment span (laptop sleep excluded)",
                    f"{s['span_minutes']} ({s['excluded_pause_minutes']} excluded)", "min", src),
                row("Katib", f"{algo}: early-stopped trials (mean minutes vs completed)",
                    f"{s['early_stopped']} ({s['mean_minutes_early_stopped']} vs "
                    f"{s['mean_minutes_succeeded']})", "", src),
            ]  # fmt: skip
    note = (
        "Each row says where it comes from: measured during Phase 9, or re-analysed from the "
        "Phase 6 Katib trials. Missing components are not performed."
    )
    data = {"note": note, "rows": rows, "charts": [c for c in charts if c]}
    (RAW / "infrastructure.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {RAW / 'infrastructure.json'} ({len(rows)} rows)")
    return 0


def kserve_chart(sweep: list[dict]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.optimization.charts import COLORS, MUTED, TEXT, style

    clients = [p["concurrency"] for p in sweep]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    series = (("latency_ms_p50", "p50", COLORS[0]), ("latency_ms_p95", "p95", COLORS[1]))
    for key, label, color in series:
        values = [p.get(key) for p in sweep]
        axes[0].plot(clients, values, "o-", color=color, linewidth=2, markeredgecolor="white")
        axes[0].annotate(
            label,
            (clients[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    axes[0].set_title("Latency (ms) per request", loc="left", color=TEXT, fontsize=10)
    rps = [p.get("throughput_rps") for p in sweep]
    axes[1].plot(clients, rps, "o-", color=COLORS[2], linewidth=2, markeredgecolor="white")
    for c, v in zip(clients, rps, strict=True):
        axes[1].annotate(
            f"{v:.1f}",
            (c, v),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=TEXT,
        )
    axes[1].set_title("Throughput (requests/s)", loc="left", color=TEXT, fontsize=10)
    axes[1].set_ylim(0, max(p["throughput_rps"] for p in sweep) * 1.25)
    for ax in axes:
        style(ax)
        ax.set_xticks(clients)
        ax.set_xlabel("Concurrent clients (in-cluster load generator)", color=TEXT, fontsize=9)
    fig.suptitle(
        "KServe predictor, 1 replica (1 CPU limit, 1 inference thread)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=12,
    )
    fig.text(
        0.01,
        0.005,
        "CPU only, minikube on the laptop; ResNet-50 at 112 px",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    name = "kserve_latency.png"
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    return name


def main() -> int:
    # MLflow prints emoji ("View run ..."); the Windows console codepage cannot encode them
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    kp = sub.add_parser("kueue")
    kp.add_argument("--timeout", type=int, default=1500)
    sp = sub.add_parser("kserve")
    sp.add_argument("--cold-starts", type=int, default=2)
    mp = sub.add_parser("mlflow")
    mp.add_argument("--server", default="http://127.0.0.1:5000")
    sub.add_parser("katib")
    sub.add_parser("collect")
    args = parser.parse_args()
    handler = {"kueue": cmd_kueue, "kserve": cmd_kserve, "mlflow": cmd_mlflow,
               "katib": cmd_katib, "collect": cmd_collect}[args.cmd]  # fmt: skip
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
