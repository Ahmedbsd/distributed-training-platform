"""In-cluster load generator for the autoscaling test (run as a Job by `scripts/predict.py --load`).

Requests go to the predictor's Service, so Kubernetes spreads them over all ready replicas
(`kubectl port-forward` would pin every request to one pod). Prints one JSON summary line,
including how many requests each pod served.

  python -m src.deployment.loadgen --url http://food101-classifier-predictor.serving \
      --model food101-classifier --images /images --seconds 180 --concurrency 4
"""

import argparse
import base64
import json
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    bodies = [
        json.dumps(
            {"instances": [{"image": {"b64": base64.b64encode(p.read_bytes()).decode()}}]}
        ).encode()
        for p in sorted(Path(args.images).iterdir())
        if p.is_file()
    ]
    endpoint = f"{args.url.rstrip('/')}/v1/models/{args.model}:predict"
    latencies, pods, errors, lock, ended = [], Counter(), 0, threading.Lock(), []
    stop = time.monotonic() + args.seconds

    def worker(offset: int) -> None:
        nonlocal errors
        i = offset
        while time.monotonic() < stop:
            request = urllib.request.Request(
                endpoint, data=bodies[i % len(bodies)], headers={"Content-Type": "application/json"}
            )
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = json.loads(response.read())
                with lock:
                    latencies.append((time.perf_counter() - started) * 1000)
                    pods[payload.get("served_by", "?")] += 1
            except OSError:
                with lock:
                    errors += 1
            i += args.concurrency
        with lock:
            ended.append(time.monotonic())

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(args.concurrency)]
    started = time.monotonic()
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        with lock:
            print(
                f"{time.monotonic() - started:5.0f}s  {len(latencies)} requests, {errors} errors, "
                f"per pod {dict(pods)}",
                flush=True,
            )
    elapsed = max(ended) - started  # when the last request returned, not the next progress tick
    print(
        json.dumps(
            {
                "seconds": round(elapsed, 1),
                "concurrency": args.concurrency,
                "requests": len(latencies),
                "errors": errors,
                "throughput_rps": round(len(latencies) / elapsed, 2),
                "latency_ms_p50": percentile(latencies, 0.5),
                "latency_ms_p95": percentile(latencies, 0.95),
                "requests_per_pod": dict(pods),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
