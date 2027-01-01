"""Send food images to the deployed model; show the predicted class, confidence and timing.

  python scripts/predict.py data/samples/food101-test/ramen/12345.jpg            # KServe (default)
  python scripts/predict.py data/samples/food101-test --target fastapi --url http://127.0.0.1:8080
  python scripts/predict.py data/samples/food101-test --repeat 5 --save reports/serving/kserve.json
  python scripts/predict.py data/samples/food101-test --load 180 --concurrency 4   # autoscaling

KServe target: without --url, a `kubectl port-forward` to the predictor Service is opened for the
duration of the run. A port-forward reaches a single pod, so `--load` against KServe instead runs
a load-generator Job inside the cluster that calls the Service, which spreads requests over every
replica the autoscaler starts.

Latency is measured on the client (full HTTP round trip, including upload and image preprocessing
on the server); `server ms` is the model's own preprocessing + forward pass.
"""

import argparse
import base64
import json
import socket
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_yaml, resolve_path  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(paths: list[str]) -> list[Path]:
    images = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            images += sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file():
            images.append(path)
        else:
            raise SystemExit(f"Not found: {path}")
    if not images:
        raise SystemExit("No images given")
    return images


def true_label(path: Path, classes: set[str]) -> str | None:
    """Sample images live in <class>/<id>.jpg; the folder name is the label when it is a class."""
    return path.parent.name if path.parent.name in classes else None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def port_forward(namespace: str, service: str, remote_port: int = 80):
    port = free_port()
    process = subprocess.Popen(
        ["kubectl", "port-forward", "-n", namespace, f"svc/{service}", f"{port}:{remote_port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise SystemExit(f"kubectl port-forward failed: {process.stderr.read().strip()}")
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.3)
        yield f"http://127.0.0.1:{port}"
    finally:
        process.terminate()
        process.wait(timeout=10)


class Client:
    def __init__(self, target: str, url: str, model_name: str, top_k: int) -> None:
        self.target, self.url, self.model_name, self.top_k = (
            target,
            url.rstrip("/"),
            model_name,
            top_k,
        )
        self.session = requests.Session()

    def predict(self, path: Path) -> dict:
        data = path.read_bytes()
        started = time.perf_counter()
        if self.target == "kserve":
            body = {
                "instances": [{"image": {"b64": base64.b64encode(data).decode("ascii")}}],
                "top_k": self.top_k,
            }
            response = self.session.post(
                f"{self.url}/v1/models/{self.model_name}:predict", json=body, timeout=60
            )
        else:
            response = self.session.post(
                f"{self.url}/predict",
                params={"top_k": self.top_k},
                files={"file": (path.name, data, "application/octet-stream")},
                timeout=60,
            )
        latency_ms = (time.perf_counter() - started) * 1000
        response.raise_for_status()
        payload = response.json()
        prediction = payload["predictions"][0] if self.target == "kserve" else payload
        return {
            **prediction,
            "latency_ms": round(latency_ms, 1),
            "server_ms": payload.get("inference_ms"),
            "model_version": payload.get("model_version"),
        }


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def run_predictions(
    client: Client, images: list[Path], classes: set[str], repeat: int
) -> list[dict]:
    rows = []
    print(
        f"{'image':<36} {'true label':<22} {'predicted':<22} {'conf':>6} {'ms':>7} {'server ms':>9}"
    )
    for path in images:
        for i in range(repeat):
            result = client.predict(path)
            if i == 0:
                label = true_label(path, classes)
                mark = "" if label is None else (" ok" if label == result["label"] else " x")
                print(
                    f"{path.name:<36} {label or '-':<22} {result['label']:<22} "
                    f"{result['confidence']:>6.3f} {result['latency_ms']:>7.1f} "
                    f"{result['server_ms'] or 0:>9.1f}{mark}"
                )
                rows.append({"image": str(path), "true_label": label, **result, "latencies": []})
            rows[-1]["latencies"].append(result["latency_ms"])
    return rows


def summarize(rows: list[dict], target: str) -> dict:
    latencies = [ms for r in rows for ms in r["latencies"]]
    labelled = [r for r in rows if r["true_label"]]
    summary = {
        "target": target,
        "model_version": rows[0]["model_version"],
        "images": len(rows),
        "requests": len(latencies),
        "latency_ms_mean": round(statistics.mean(latencies), 1),
        "latency_ms_p50": round(percentile(latencies, 0.5), 1),
        "latency_ms_p95": round(percentile(latencies, 0.95), 1),
        "server_ms_mean": round(statistics.mean(r["server_ms"] or 0 for r in rows), 1),
    }
    if labelled:
        correct = sum(r["true_label"] == r["label"] for r in labelled)
        summary["accuracy"] = round(correct / len(labelled), 3)
        summary["correct"] = f"{correct}/{len(labelled)}"
    return summary


def load_test(client: Client, images: list[Path], seconds: float, concurrency: int) -> dict:
    """Send requests from `concurrency` threads for `seconds`; report throughput and latency."""
    latencies, errors, lock = [], 0, threading.Lock()
    stop = time.monotonic() + seconds

    def worker(offset: int) -> None:
        nonlocal errors
        i = offset
        while time.monotonic() < stop:
            try:
                ms = client.predict(images[i % len(images)])["latency_ms"]
                with lock:
                    latencies.append(ms)
            except requests.RequestException:
                with lock:
                    errors += 1
            i += concurrency

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(concurrency)]
    started = time.monotonic()
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        with lock:
            done = len(latencies)
        print(f"  {time.monotonic() - started:5.0f}s  {done} requests, {errors} errors", flush=True)
    elapsed = time.monotonic() - started
    return {
        "seconds": round(elapsed, 1),
        "concurrency": concurrency,
        "requests": len(latencies),
        "errors": errors,
        "throughput_rps": round(len(latencies) / elapsed, 2),
        "latency_ms_p50": round(percentile(latencies, 0.5), 1) if latencies else None,
        "latency_ms_p95": round(percentile(latencies, 0.95), 1) if latencies else None,
    }


def kubectl(*args: str, stdin: str | None = None) -> str:
    result = subprocess.run(
        ["kubectl", *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",  # pod logs are UTF-8; the Windows default codepage cannot decode them
        errors="replace",
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip())
    return result.stdout


def in_cluster_load_test(images: list[Path], seconds: float, concurrency: int, k: dict) -> dict:
    """Run src.deployment.loadgen as a Job next to the model and return its summary."""
    name, namespace = f"{k['name']}-loadtest", k["namespace"]
    sample = {}
    for path in images:  # one image per class keeps the ConfigMap far below its 1 MiB limit
        sample.setdefault(path.parent.name, path)
    files = [f"--from-file={label}{path.suffix}={path}" for label, path in sample.items()]
    # foreground: the previous run's pod must be gone, or the readiness wait below matches it
    kubectl(
        "delete",
        "job,configmap",
        name,
        "-n",
        namespace,
        "--ignore-not-found",
        "--wait=true",
        "--cascade=foreground",
    )
    kubectl("create", "configmap", name, "-n", namespace, *files)
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {
            "backoffLimit": 0,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "loadgen",
                            "image": "dtp-inference:0.1.0",
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["python", "-m", "src.deployment.loadgen"],
                            "args": [
                                f"--url=http://{k['name']}-predictor.{namespace}",
                                f"--model={k['name']}",
                                "--images=/images",
                                f"--seconds={seconds}",
                                f"--concurrency={concurrency}",
                            ],
                            "resources": {
                                "requests": {"cpu": "200m", "memory": "128Mi"},
                                "limits": {"cpu": "500m", "memory": "256Mi"},
                            },
                            "volumeMounts": [{"name": "images", "mountPath": "/images"}],
                        }
                    ],
                    "volumes": [{"name": "images", "configMap": {"name": name}}],
                }
            },
        },
    }
    kubectl("apply", "-f", "-", stdin=json.dumps(job))
    uid = kubectl("get", "job", name, "-n", namespace, "-o", "jsonpath={.metadata.uid}").strip()
    try:
        kubectl(
            "wait",
            "--for=condition=Ready",
            "pod",
            "-l",
            f"batch.kubernetes.io/controller-uid={uid}",  # only this run's pod, not a leftover
            "-n",
            namespace,
            "--timeout=120s",
        )
        lines = []
        with subprocess.Popen(
            ["kubectl", "logs", "-f", f"job/{name}", "-n", namespace],
            stdout=subprocess.PIPE,
            text=True,
        ) as logs:
            for line in logs.stdout:
                print("  " + line.rstrip(), flush=True)
                lines.append(line)
        return json.loads(lines[-1])
    finally:
        kubectl("delete", "job,configmap", name, "-n", namespace, "--ignore-not-found")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("images", nargs="+", help="image files or folders")
    parser.add_argument("--target", choices=["kserve", "fastapi"], default="kserve")
    parser.add_argument("--url", help="server URL; default: port-forward to KServe")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=1, help="requests per image (timing)")
    parser.add_argument("--load", type=float, help="run a load test for this many seconds")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--save", help="write the results as JSON")
    args = parser.parse_args(argv)

    cfg = load_yaml(resolve_path("configs/serving.yaml"))
    k = cfg["kserve"]
    images = collect_images(args.images)
    bundle_info = resolve_path(cfg["bundle"]["local_dir"]) / "serving.json"
    classes = (
        set(json.loads(bundle_info.read_text("utf-8"))["classes"])
        if bundle_info.exists()
        else set()
    )

    if args.target == "fastapi" and not args.url:
        args.url = "http://127.0.0.1:8080"
    if args.load and args.target == "kserve" and not args.url:
        print(f"In-cluster load test: {args.concurrency} parallel clients for {args.load:.0f}s")
        result = in_cluster_load_test(images, args.load, args.concurrency, k)
        print("  ".join(f"{key}={value}" for key, value in result.items()))
        save(result, args.save)
        return 0
    forward = port_forward(k["namespace"], f"{k['name']}-predictor") if not args.url else None
    with forward or nullcontext(args.url) as url:
        client = Client(args.target, url, k["name"], args.top_k)
        if args.load:
            print(f"Load test: {args.concurrency} parallel clients for {args.load:.0f}s on {url}")
            result = load_test(client, images, args.load, args.concurrency)
        else:
            client.predict(images[0])  # first request opens the connection; not timed below
            rows = run_predictions(client, images, classes, args.repeat)
            result = {"summary": summarize(rows, args.target), "predictions": rows}
            result_summary = result["summary"]
            print("\n" + "  ".join(f"{key}={value}" for key, value in result_summary.items()))
    if args.load:
        print("  ".join(f"{key}={value}" for key, value in result.items()))
    save(result, args.save)
    return 0


def save(result: dict, path: str | None) -> None:
    if path:
        out = resolve_path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved {out}")


if __name__ == "__main__":
    sys.exit(main())
