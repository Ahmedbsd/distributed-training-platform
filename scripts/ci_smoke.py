"""CPU smoke test of the whole pipeline, for CI (and locally): data -> training -> checkpoints ->
resume -> MLflow model -> serving bundle -> inference API. Needs no GPU, network, MinIO or cluster.

  python scripts/ci_smoke.py            # all stages; report in ci-artifacts/smoke_report.json

Stages:
  data    a tiny synthetic image dataset (3 colour classes) in the project's shard format
  train   ResNet-50 for 2 epochs with 2 DDP workers (configs/ci.yaml); checks the step
          checkpoints, best_model.pt and metrics.json
  resume  1 more epoch without --fresh; checks that training continued from the last checkpoint
  serve   the MLflow-logged model as a serving bundle, served by the real FastAPI app (uvicorn
          subprocess); checks /health, /model, /predict with uploads and the error responses
"""

import argparse
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import resolve_path  # noqa: E402

CONFIG = "configs/ci.yaml"
OUT = resolve_path("ci-artifacts")
RUN_NAME = "ci-smoke"
CLASSES = {"blue_food": 2, "green_food": 1, "red_food": 0}  # name -> dominant RGB channel
IMAGE_SIZE = 96
PER_CLASS = {"train": 8, "val": 4}  # 24 train images = 3 steps/epoch for 2 workers x batch 4


class SmokeFailure(AssertionError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


def synthetic_image(channel: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 90, size=(IMAGE_SIZE + 20, IMAGE_SIZE + 40, 3), dtype=np.uint8)
    array[..., channel] = rng.integers(150, 256, size=array.shape[:2], dtype=np.uint8)
    return Image.fromarray(array)


def jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def stage_data() -> dict:
    from src.data.preprocess import resize_center_crop
    from src.data.shard import build_shards

    processed, shards = OUT / "data" / "processed", OUT / "data" / "shards"
    for path in (processed, shards):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
    rows, pixels, seed = ["split,path,label"], [], 0
    for split, count in PER_CLASS.items():
        for label, channel in CLASSES.items():
            for i in range(count):
                seed += 1
                image = resize_center_crop(synthetic_image(channel, seed), IMAGE_SIZE)
                relative = f"{split}/{label}/{i:03d}.jpg"
                (processed / relative).parent.mkdir(parents=True, exist_ok=True)
                (processed / relative).write_bytes(jpeg(image))
                rows.append(f"{split},{relative},{label}")
                pixels.append(np.asarray(image, dtype=np.float32) / 255)
    (processed / "splits.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    stacked = np.stack(pixels)
    info = {
        "image_size": IMAGE_SIZE,
        "val_split": 1 / 3,
        "dataset_mean": stacked.mean(axis=(0, 1, 2)).round(6).tolist(),
        "dataset_std": stacked.std(axis=(0, 1, 2)).round(6).tolist(),
    }
    metadata = build_shards(processed, shards, 12, 42, info, "dataset", {"name": "synthetic"})
    (shards / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    check(metadata["classes"] == sorted(CLASSES), "unexpected classes in shard metadata")
    return {
        "classes": metadata["classes"],
        "samples": {s: v["num_samples"] for s, v in metadata["splits"].items()},
        "shards": {s: v["num_shards"] for s, v in metadata["splits"].items()},
    }


def train(epochs: int, fresh: bool) -> tuple[dict, float]:
    command = [sys.executable, "-m", "src.training.train", "--config", CONFIG]
    command += ["--run-name", RUN_NAME, "--epochs", str(epochs)] + (["--fresh"] if fresh else [])
    started = time.perf_counter()
    result = subprocess.run(command, cwd=resolve_path("."), check=False)
    seconds = time.perf_counter() - started
    check(result.returncode == 0, f"training exited with {result.returncode}")
    metrics = json.loads((OUT / "checkpoints" / RUN_NAME / "metrics.json").read_text("utf-8"))
    return metrics, seconds


def checkpoint_summary(run_dir: Path) -> list[dict]:
    from src.training.checkpoint import load_checkpoint

    summary = []
    for path in sorted(run_dir.glob("step_*.pt")):
        state = load_checkpoint(path)  # raises if a required key is missing
        summary.append(
            {
                "file": path.name,
                "mib": round(path.stat().st_size / 2**20, 1),
                "global_step": state["global_step"],
                "epoch": state["epoch"],
                "keys": sorted(state),
            }
        )
    return summary


def stage_train() -> dict:
    import torch

    from src.models.resnet import build_resnet50

    metrics, seconds = train(epochs=2, fresh=True)
    run_dir = OUT / "checkpoints" / RUN_NAME
    checkpoints = checkpoint_summary(run_dir)
    expected_steps = 2 * metrics["steps_per_epoch"]
    check(metrics["world_size"] == 2, "expected 2 DDP workers")
    check(len(metrics["history"]) == 2, "expected 2 finished epochs")
    check(metrics["global_step"] == expected_steps, f"global_step != {expected_steps}")
    check(
        len(checkpoints) == 2, f"keep_last=2 should leave 2 checkpoints, found {len(checkpoints)}"
    )
    check(
        checkpoints[-1]["global_step"] == expected_steps, "latest checkpoint is not the last step"
    )
    best = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model = build_resnet50(len(CLASSES), pretrained=False)
    model.load_state_dict(best["model"])  # strict: every tensor must match the architecture
    check(metrics["mlflow_run_id"], "the run was not tracked in MLflow")
    return {
        "seconds": round(seconds, 1),
        "world_size": metrics["world_size"],
        "steps_per_epoch": metrics["steps_per_epoch"],
        "global_step": metrics["global_step"],
        "val_accuracy_per_epoch": [h["val_accuracy"] for h in metrics["history"]],
        "checkpoints": checkpoints,
        "best_model_mib": round((run_dir / "best_model.pt").stat().st_size / 2**20, 1),
        "mlflow_run_id": metrics["mlflow_run_id"],
    }


def stage_resume(previous_step: int) -> dict:
    metrics, seconds = train(epochs=3, fresh=False)
    resumed = metrics["resumed_from"] or {}
    check(bool(resumed), "training did not resume from a checkpoint")
    check(resumed.get("global_step") == previous_step, "resumed from the wrong checkpoint")
    check(len(metrics["history"]) == 3, "expected 3 epochs after resuming")
    check(metrics["global_step"] == previous_step + metrics["steps_per_epoch"], "wrong final step")
    return {
        "seconds": round(seconds, 1),
        "resumed_from": resumed,
        "global_step": metrics["global_step"],
        "epochs": len(metrics["history"]),
    }


def build_bundle(run_id: str, bundle_dir: Path) -> dict:
    import mlflow
    import torch
    from mlflow import MlflowClient
    from mlflow.models import Model

    from src.deployment.bundle import serving_info
    from src.deployment.classifier import MODEL_FILE, SERVING_FILE
    from src.tracking.mlflow_tracker import resolve_tracking_uri
    from src.training.config import load_run_config

    cfg = load_run_config(resolve_path(CONFIG))
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg.tracking.tracking_uri))
    client = MlflowClient()
    experiment = client.get_experiment_by_name(cfg.tracking.experiment_name)
    logged = client.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        order_by=[{"field_name": "creation_timestamp", "ascending": False}],
    )
    check(bool(logged), "no logged model for the training run")
    model_dir = Path(mlflow.artifacts.download_artifacts(f"models:/{logged[0].model_id}"))
    shutil.rmtree(bundle_dir, ignore_errors=True)
    bundle_dir.mkdir(parents=True)
    shutil.copy2(model_dir / "data" / MODEL_FILE, bundle_dir / MODEL_FILE)
    info = serving_info(
        registered_model="ci-smoke",
        alias="ci",
        version="0",
        model_tags={},
        logged_model_id=logged[0].model_id,
        run_id=run_id,
        model_metadata=Model.load(model_dir).metadata or {},
        run_params=client.get_run(run_id).data.params,
        dataset_metadata=json.loads((OUT / "data/shards/metadata.json").read_text("utf-8")),
        torch_version=torch.__version__,
    )
    (bundle_dir / SERVING_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stage_serve(run_id: str) -> dict:
    import requests

    bundle_dir = OUT / "bundle"
    info = build_bundle(run_id, bundle_dir)
    port = free_port()
    log_file = (OUT / "uvicorn.log").open("w", encoding="utf-8")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.deployment.api:app", "--port", str(port)],
        cwd=resolve_path("."),
        env={**os.environ, "SERVING_BUNDLE_DIR": str(bundle_dir)},
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 120
        while True:
            check(server.poll() is None, "the API server exited; see ci-artifacts/uvicorn.log")
            try:
                health = requests.get(f"{url}/health", timeout=2).json()
                break
            except requests.RequestException:
                check(time.monotonic() < deadline, "the API server did not start in 120 s")
                time.sleep(1)
        check(health == {"status": "ok", "model_version": "ci-smoke/0"}, f"health: {health}")
        check(requests.get(f"{url}/model").json()["classes"] == info["classes"], "wrong /model")

        predictions = []
        for label, channel in CLASSES.items():
            data = jpeg(synthetic_image(channel, seed=10_000 + channel))
            started = time.perf_counter()
            response = requests.post(
                f"{url}/predict",
                files={"file": (f"{label}.jpg", data, "image/jpeg")},
                params={"top_k": 3},
                timeout=60,
            )
            latency = (time.perf_counter() - started) * 1000
            check(response.status_code == 200, f"/predict returned {response.status_code}")
            body = response.json()
            check(body["label"] in info["classes"], f"unknown label {body['label']}")
            check(0 < body["confidence"] <= 1, "confidence outside (0, 1]")
            check(len(body["top_k"]) == 3, "top_k should list 3 classes")
            predictions.append(
                {
                    "image": f"{label}.jpg",
                    "predicted": body["label"],
                    "confidence": body["confidence"],
                    "latency_ms": round(latency, 1),
                }
            )
        bad = requests.post(f"{url}/predict", files={"file": ("x.jpg", b"not an image")})
        check(bad.status_code == 400, f"a bad image should give 400, got {bad.status_code}")
        missing = requests.post(f"{url}/predict")
        check(
            missing.status_code == 422, f"a missing file should give 422, got {missing.status_code}"
        )
    finally:
        server.terminate()
        server.wait(timeout=30)
        log_file.close()
    return {
        "bundle": {p.name: round(p.stat().st_size / 2**20, 2) for p in bundle_dir.iterdir()},
        "health": health,
        "predictions": predictions,
        "error_responses": {"bad_image": 400, "missing_file": 422},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    report: dict = {"passed": False}
    report_path = OUT / "smoke_report.json"
    try:
        for name, stage in (
            ("data", stage_data),
            ("train", stage_train),
            ("resume", lambda: stage_resume(report["train"]["global_step"])),
            ("serve", lambda: stage_serve(report["train"]["mlflow_run_id"])),
        ):
            print(f"\n=== smoke stage: {name} ===", flush=True)
            started = time.perf_counter()
            report[name] = stage()
            print(f"=== {name} passed in {time.perf_counter() - started:.1f}s ===", flush=True)
        report["passed"] = True
    except SmokeFailure as exc:
        report["failure"] = str(exc)
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
    finally:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report: {report_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
