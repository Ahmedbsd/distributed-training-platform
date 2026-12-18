import io
import json
import re

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import nn

from src.config import load_yaml, resolve_path
from src.data.preprocess import resize_center_crop as training_crop
from src.deployment.bundle import serving_info
from src.deployment.classifier import MODEL_FILE, SERVING_FILE, FoodClassifier
from src.deployment.preprocess import InvalidImage, Preprocessing, to_batch
from src.training.trainer import prepare_batch

CLASSES = ["donuts", "ramen", "sashimi"]
PREP = {"crop_size": 64, "input_size": 32, "mean": [0.5, 0.45, 0.4], "std": [0.25, 0.25, 0.25]}


def image_bytes(width: int, height: int, fmt: str = "PNG", seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=fmt)
    return buffer.getvalue()


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.fc = nn.Linear(4, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).mean(dim=(2, 3)))


@pytest.fixture
def bundle(tmp_path):
    torch.manual_seed(0)
    model = TinyNet().eval()
    example = torch.zeros(2, 3, PREP["input_size"], PREP["input_size"])
    batch = torch.export.Dim("batch", min=1)
    program = torch.export.export(model, (example,), dynamic_shapes={"x": {0: batch}})
    torch.export.save(program, tmp_path / MODEL_FILE)
    info = {
        "classes": CLASSES,
        "preprocessing": PREP,
        "source": {"registered_model": "food101-test", "version": "7"},
    }
    (tmp_path / SERVING_FILE).write_text(json.dumps(info), encoding="utf-8")
    return tmp_path


def test_preprocessing_matches_the_training_pipeline():
    cfg = Preprocessing.from_dict(PREP)
    data = image_bytes(150, 90)

    # Training: crop to crop_size (data pipeline), normalize (dataset), resize (trainer).
    cropped = np.asarray(training_crop(Image.open(io.BytesIO(data)), cfg.crop_size), np.uint8)
    tensor = torch.from_numpy(cropped.copy()).permute(2, 0, 1).float() / 255
    tensor = (tensor - torch.tensor(cfg.mean).view(3, 1, 1)) / torch.tensor(cfg.std).view(3, 1, 1)
    expected = prepare_batch(tensor.unsqueeze(0), cfg.input_size)

    served = to_batch([data], cfg)
    assert served.shape == (1, 3, cfg.input_size, cfg.input_size)
    assert torch.allclose(served, expected, atol=1e-5)


def test_preprocessing_accepts_common_formats_and_rejects_garbage():
    cfg = Preprocessing.from_dict(PREP)
    batch = to_batch([image_bytes(40, 120, "JPEG"), image_bytes(64, 64, "WEBP", seed=1)], cfg)
    assert batch.shape == (2, 3, 32, 32)
    with pytest.raises(InvalidImage):
        to_batch([b"not an image"], cfg)


def test_classifier_returns_label_confidence_and_top_k(bundle):
    classifier = FoodClassifier(bundle)
    assert classifier.model_version == "food101-test/7"
    results = classifier.predict([image_bytes(80, 60), image_bytes(60, 80, seed=2)], top_k=2)
    assert len(results) == 2
    for result in results:
        assert result["label"] in CLASSES
        assert result["label"] == result["top_k"][0]["label"]
        assert len(result["top_k"]) == 2
        confidences = [r["confidence"] for r in result["top_k"]]
        assert confidences == sorted(confidences, reverse=True)
        assert 0 < confidences[0] <= 1
    assert len(classifier.predict([image_bytes(50, 50)], top_k=99)[0]["top_k"]) == len(CLASSES)


def test_fastapi_upload_endpoint(bundle, monkeypatch):
    from fastapi.testclient import TestClient

    from src.deployment.api import app

    monkeypatch.setenv("SERVING_BUNDLE_DIR", str(bundle))
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_version": "food101-test/7"}
        assert client.get("/model").json()["classes"] == CLASSES

        files = {"file": ("ramen.jpg", image_bytes(90, 70, "JPEG"), "image/jpeg")}
        response = client.post("/predict", files=files, params={"top_k": 3})
        assert response.status_code == 200
        body = response.json()
        assert body["filename"] == "ramen.jpg"
        assert body["label"] in CLASSES and 0 < body["confidence"] <= 1
        assert len(body["top_k"]) == 3 and body["inference_ms"] >= 0

        bad = client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
        assert bad.status_code == 400
        assert (
            client.post("/predict", files={"file": ("e.jpg", b"", "image/jpeg")}).status_code == 400
        )
        assert client.post("/predict").status_code == 422


def test_serving_info_records_preprocessing_and_provenance():
    common = {
        "registered_model": "food101-resnet50-hpo",
        "alias": "hpo-best",
        "version": 3,
        "model_tags": {"katib_trial": "food101-bayesian-x", "search_algorithm": "tpe"},
        "logged_model_id": "m-1",
        "run_id": "r-1",
        "run_params": {"input_size": "112"},
        "torch_version": "2.15.0",
    }
    dataset = {
        "classes": CLASSES,
        "image_size": 224,
        "normalization": {"mean": [0.5, 0.4, 0.3], "std": [0.2, 0.2, 0.2]},
    }
    info = serving_info(
        **common, model_metadata={"classes": CLASSES, "val_accuracy": 0.6}, dataset_metadata=dataset
    )
    assert info["preprocessing"] == {
        "crop_size": 224,
        "input_size": 112,
        "mean": [0.5, 0.4, 0.3],
        "std": [0.2, 0.2, 0.2],
    }
    assert info["source"]["model_uri"] == "models:/food101-resnet50-hpo/3"
    assert info["source"]["katib_trial"] == "food101-bayesian-x"
    with pytest.raises(ValueError, match="classes"):
        serving_info(**common, model_metadata={"classes": CLASSES[::-1]}, dataset_metadata=dataset)


def test_kserve_manifests_fit_together():
    cfg = load_yaml(resolve_path("configs/serving.yaml"))
    docs = {}
    for name in ("20-servingruntime.yaml", "30-inferenceservice.yaml"):
        doc = yaml.safe_load(resolve_path(f"kubernetes/serving/{name}").read_text("utf-8"))
        docs[doc["kind"]] = doc
    runtime, isvc = docs["ServingRuntime"], docs["InferenceService"]
    predictor = isvc["spec"]["predictor"]

    assert isvc["metadata"]["name"] == cfg["kserve"]["name"]
    assert isvc["metadata"]["namespace"] == runtime["metadata"]["namespace"] == "serving"
    assert isvc["metadata"]["annotations"]["serving.kserve.io/deploymentMode"] == "Standard"
    assert predictor["model"]["runtime"] == runtime["metadata"]["name"]
    formats = [f["name"] for f in runtime["spec"]["supportedModelFormats"]]
    assert predictor["model"]["modelFormat"]["name"] in formats
    bucket, prefix = cfg["bundle"]["bucket"], cfg["bundle"]["prefix"]
    assert predictor["model"]["storageUri"].startswith(f"s3://{bucket}/{prefix}/v")
    assert predictor["serviceAccountName"] == "food101-model-reader"

    [metric] = predictor["autoScaling"]["metrics"]
    assert metric["resource"]["name"] == "cpu"
    assert predictor["minReplicas"] >= 1 and predictor["maxReplicas"] > predictor["minReplicas"]

    container = runtime["spec"]["containers"][0]
    assert "--model_dir=/mnt/models" in container["args"]
    assert container["resources"]["requests"]["cpu"]  # the HPA needs a CPU request
    setup = resolve_path("scripts/k8s_setup.ps1").read_text(encoding="utf-8")
    image = re.search(r'\$InferenceImage = "([^"]+)"', setup).group(1)
    assert container["image"] == image
