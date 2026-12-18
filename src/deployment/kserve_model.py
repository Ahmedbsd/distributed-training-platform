"""KServe predictor (custom ServingRuntime `food101-pytorch-export`).

KServe's storage initializer copies the serving bundle into /mnt/models; this server loads it and
answers the KServe v1 protocol:

  POST /v1/models/<name>:predict
  {"instances": [{"image": {"b64": "<base64 JPEG/PNG>"}}], "top_k": 3}
  -> {"predictions": [{"label": ..., "confidence": ..., "top_k": [...]}],
      "model_version": ..., "inference_ms": ..., "served_by": <pod name>}
"""

import argparse
import base64
import binascii
import json
import logging
import socket
import time

from kserve import Model, ModelServer, model_server
from kserve.errors import InvalidInput

from src.deployment.classifier import FoodClassifier
from src.deployment.preprocess import InvalidImage

log = logging.getLogger(__name__)


def parse_request(payload: dict | bytes) -> tuple[list[bytes], int]:
    """Decoded images and top_k from a v1 request body."""
    if isinstance(payload, bytes | bytearray):  # body sent without a JSON content type
        try:
            payload = json.loads(payload)
        except ValueError:
            raise InvalidInput("the request body is not JSON") from None
    instances = payload.get("instances") if isinstance(payload, dict) else None
    if not isinstance(instances, list) or not instances:
        raise InvalidInput('expected {"instances": [{"image": {"b64": "..."}}, ...]}')
    images = []
    for i, instance in enumerate(instances):
        image = instance.get("image") if isinstance(instance, dict) else None
        encoded = image.get("b64") if isinstance(image, dict) else None
        if not isinstance(encoded, str):
            raise InvalidInput(f'instance {i}: expected {{"image": {{"b64": "..."}}}}')
        try:
            images.append(base64.b64decode(encoded, validate=True))
        except binascii.Error as exc:
            raise InvalidInput(f"instance {i}: invalid base64 ({exc})") from None
    try:
        top_k = int(payload.get("top_k", 3))
    except (TypeError, ValueError):
        raise InvalidInput("top_k must be an integer") from None
    return images, top_k


class FoodModel(Model):
    def __init__(self, name: str, model_dir: str) -> None:
        super().__init__(name)
        self.model_dir = model_dir
        self.classifier: FoodClassifier | None = None

    def load(self) -> bool:
        self.classifier = FoodClassifier(self.model_dir)
        log.info(
            "Loaded %s (%d classes) in %.1fs",
            self.classifier.model_version,
            len(self.classifier.classes),
            self.classifier.load_seconds,
        )
        self.ready = True
        return self.ready

    async def predict(self, payload: dict | bytes, headers=None, response_headers=None) -> dict:
        images, top_k = parse_request(payload)
        started = time.perf_counter()
        try:
            predictions = self.classifier.predict(images, top_k)
        except InvalidImage as exc:
            raise InvalidInput(str(exc)) from None
        return {
            "predictions": predictions,
            "model_version": self.classifier.model_version,
            "inference_ms": round((time.perf_counter() - started) * 1000, 1),
            "served_by": socket.gethostname(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(parents=[model_server.parser])
    parser.add_argument("--model_dir", default="/mnt/models")
    args, _ = parser.parse_known_args()
    model = FoodModel(args.model_name, args.model_dir)
    model.load()
    ModelServer().start([model])


if __name__ == "__main__":
    main()
