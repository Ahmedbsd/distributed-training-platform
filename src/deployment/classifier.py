"""Food classifier used by both the KServe predictor and the standalone FastAPI server.

A serving bundle is a directory with:
  model.pt2      the trained ResNet-50 as a torch.export program (copied from MLflow, unchanged)
  serving.json   class names, preprocessing settings and where the model came from
"""

import json
import os
import time
from pathlib import Path

import torch

from src.deployment.preprocess import Preprocessing, to_batch

MODEL_FILE = "model.pt2"
SERVING_FILE = "serving.json"


class FoodClassifier:
    def __init__(self, bundle_dir: str | Path, threads: int | None = None) -> None:
        bundle_dir = Path(bundle_dir)
        self.info = json.loads((bundle_dir / SERVING_FILE).read_text(encoding="utf-8"))
        self.classes: list[str] = self.info["classes"]
        self.preprocessing = Preprocessing.from_dict(self.info["preprocessing"])
        torch.set_num_threads(threads or int(os.environ.get("INFERENCE_THREADS", "1")))
        started = time.perf_counter()
        self.model = torch.export.load(bundle_dir / MODEL_FILE).module()
        self.load_seconds = time.perf_counter() - started
        self.warm_up()

    @property
    def model_version(self) -> str:
        source = self.info["source"]
        return f"{source['registered_model']}/{source['version']}"

    def warm_up(self) -> None:
        size = self.preprocessing.input_size
        with torch.inference_mode():
            self.model(torch.zeros(1, 3, size, size))

    def predict(self, images: list[bytes], top_k: int = 3) -> list[dict]:
        """For each image: the predicted class, its probability and the `top_k` classes."""
        batch = to_batch(images, self.preprocessing)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(batch), dim=1)
        top_k = max(1, min(top_k, len(self.classes)))
        values, indices = probabilities.topk(top_k, dim=1)
        results = []
        for row_values, row_indices in zip(values.tolist(), indices.tolist(), strict=True):
            ranked = [
                {"label": self.classes[i], "confidence": round(p, 4)}
                for p, i in zip(row_values, row_indices, strict=True)
            ]
            results.append({**ranked[0], "top_k": ranked})
        return results
