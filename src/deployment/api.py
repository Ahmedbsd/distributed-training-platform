"""Standalone FastAPI inference server for local testing without Kubernetes.

  uvicorn src.deployment.api:app --port 8080
  GET  /health                  -> {"status": "ok", "model_version": ...}
  GET  /model                   -> classes, preprocessing and MLflow source of the served model
  POST /predict?top_k=3         multipart upload, field "file" -> predicted class and confidence

The bundle directory comes from SERVING_BUNDLE_DIR, or `bundle.local_dir` in configs/serving.yaml
(written by `scripts/serve.py export`).
"""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src.deployment.classifier import FoodClassifier
from src.deployment.preprocess import InvalidImage

SERVING_CONFIG = "configs/serving.yaml"


def default_bundle_dir() -> Path:
    from src.config import load_yaml, resolve_path

    cfg = load_yaml(resolve_path(SERVING_CONFIG))
    return resolve_path(cfg["bundle"]["local_dir"])


def max_upload_bytes() -> int:
    return int(float(os.environ.get("MAX_IMAGE_MB", "10")) * 2**20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = os.environ.get("SERVING_BUNDLE_DIR") or default_bundle_dir()
    app.state.classifier = FoodClassifier(bundle)
    yield


app = FastAPI(title="Food-101 classifier", version="1.0", lifespan=lifespan)


def classifier() -> FoodClassifier:
    return app.state.classifier


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": classifier().model_version}


@app.get("/model")
def model_info() -> dict:
    return {**classifier().info, "load_seconds": round(classifier().load_seconds, 2)}


@app.post("/predict")
async def predict(
    file: Annotated[UploadFile, File(description="A food photo (JPEG, PNG, WebP, ...)")],
    top_k: Annotated[int, Query(ge=1, le=101)] = 3,
) -> dict:
    data = await file.read(max_upload_bytes() + 1)
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    if len(data) > max_upload_bytes():
        raise HTTPException(status_code=413, detail="image too large")
    started = time.perf_counter()
    try:
        [prediction] = classifier().predict([data], top_k)
    except InvalidImage as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {
        "filename": file.filename,
        **prediction,
        "model_version": classifier().model_version,
        "inference_ms": round((time.perf_counter() - started) * 1000, 1),
    }
