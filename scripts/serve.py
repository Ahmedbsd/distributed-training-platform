"""Deploy the best registered model with KServe.

Usage (PowerShell, venv active; MinIO, the MLflow server and minikube with KServe running):
  python scripts/serve.py export     # MLflow model @hpo-best -> serving bundle (local + MinIO)
  python scripts/serve.py deploy     # create/update the InferenceService, wait until Ready
  python scripts/serve.py status     # InferenceService, pods and autoscaler
  python scripts/serve.py delete
  uvicorn src.deployment.api:app --port 8080   # the same bundle, served without Kubernetes
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_yaml, resolve_path  # noqa: E402
from src.deployment.bundle import serving_info  # noqa: E402
from src.deployment.classifier import MODEL_FILE, SERVING_FILE  # noqa: E402

CONFIG = "configs/serving.yaml"
BUNDLE_TAG = "serving_bundle"


def settings() -> dict:
    return load_yaml(resolve_path(CONFIG))


def mlflow_client(cfg: dict):
    import mlflow
    from mlflow import MlflowClient

    from src.tracking.mlflow_tracker import configure_minio_env

    configure_minio_env()
    mlflow.set_tracking_uri(cfg["model"]["tracking_uri"])
    return MlflowClient()


def best_version(client, cfg: dict):
    return client.get_model_version_by_alias(cfg["model"]["registered_name"], cfg["model"]["alias"])


def storage_uri(cfg: dict, version: str) -> str:
    return f"s3://{cfg['bundle']['bucket']}/{cfg['bundle']['prefix']}/v{version}"


def dataset_metadata(minio, cfg: dict) -> dict:
    response = minio.get_object("shards", cfg["bundle"]["dataset_metadata"])
    try:
        return json.loads(response.read())
    finally:
        response.close()
        response.release_conn()


def cmd_export(args) -> None:
    import mlflow
    import torch
    from mlflow.models import Model

    from src.storage.minio_store import client_from_env, ensure_buckets, upload_dir

    cfg = settings()
    client = mlflow_client(cfg)
    version = best_version(client, cfg)
    logged_model_id = version.source.removeprefix("models:/")
    run = client.get_run(version.run_id)
    minio = client_from_env()
    print(
        f"{cfg['model']['registered_name']}@{cfg['model']['alias']} = version {version.version} "
        f"(run {version.run_id}, trial {version.tags.get('katib_trial')})"
    )

    out = resolve_path(cfg["bundle"]["local_dir"])
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(mlflow.artifacts.download_artifacts(version.source, dst_path=tmp))
        info = serving_info(
            registered_model=cfg["model"]["registered_name"],
            alias=cfg["model"]["alias"],
            version=version.version,
            model_tags=version.tags,
            logged_model_id=logged_model_id,
            run_id=version.run_id,
            model_metadata=Model.load(model_dir).metadata or {},
            run_params=run.data.params,
            dataset_metadata=dataset_metadata(minio, cfg),
            torch_version=torch.__version__,
        )
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        shutil.copy2(model_dir / "data" / MODEL_FILE, out / MODEL_FILE)
    (out / SERVING_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")

    uri = storage_uri(cfg, version.version)
    bucket, prefix = uri.removeprefix("s3://").split("/", 1)
    ensure_buckets(minio, (bucket,))
    for item in upload_dir(minio, bucket, out, prefix):
        print(f"  uploaded s3://{bucket}/{item.key} ({item.size / 2**20:.1f} MiB)")
    client.set_model_version_tag(cfg["model"]["registered_name"], version.version, BUNDLE_TAG, uri)
    print(f"Serving bundle: {out} and {uri}")


def kubectl(*args: str, stdin: str | None = None) -> str:
    result = subprocess.run(
        ["kubectl", *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or f"kubectl {' '.join(args)} failed")
    return result.stdout


def inference_service(cfg: dict) -> dict | None:
    k = cfg["kserve"]
    result = subprocess.run(
        ["kubectl", "get", "inferenceservice", k["name"], "-n", k["namespace"], "-o", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    return json.loads(result.stdout) if result.returncode == 0 else None


def ready(isvc: dict | None) -> bool:
    conditions = (isvc or {}).get("status", {}).get("conditions", [])
    return any(c["type"] == "Ready" and c["status"] == "True" for c in conditions)


def cmd_deploy(args) -> None:
    cfg = settings()
    client = mlflow_client(cfg)
    version = best_version(client, cfg)
    uri = version.tags.get(BUNDLE_TAG)
    if not uri:
        raise SystemExit("No serving bundle for this model version; run `serve.py export` first")
    manifest = yaml.safe_load(resolve_path(cfg["kserve"]["manifest"]).read_text(encoding="utf-8"))
    manifest["spec"]["predictor"]["model"]["storageUri"] = uri
    manifest["metadata"].setdefault("labels", {}).update(
        {"model-name": cfg["model"]["registered_name"], "model-version": str(version.version)}
    )
    print(kubectl("apply", "-f", "-", stdin=yaml.safe_dump(manifest)).strip())
    print(f"storageUri {uri} (model version {version.version})")
    if args.no_wait:
        return
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        isvc = inference_service(cfg)
        current = (
            isvc and isvc["status"].get("observedGeneration", 0) >= isvc["metadata"]["generation"]
        )
        if ready(isvc) and current:
            print(f"Ready: {isvc['status'].get('url')}")
            return
        time.sleep(5)
    raise SystemExit(f"InferenceService not Ready after {args.timeout:.0f}s; see `serve.py status`")


def cmd_status(args) -> None:
    cfg = settings()
    k = cfg["kserve"]
    isvc = inference_service(cfg)
    if not isvc:
        print(f"No InferenceService {k['name']} in namespace {k['namespace']}")
        return
    status = isvc.get("status", {})
    print(f"{k['name']}: ready={ready(isvc)} url={status.get('url')}")
    print(f"  storageUri {isvc['spec']['predictor']['model'].get('storageUri')}")
    for c in status.get("conditions", []):
        print(f"  {c['type']:<24} {c['status']:<6} {c.get('message', '')}")
    print(kubectl("get", "pods,svc,hpa", "-n", k["namespace"], "-o", "wide"))


def cmd_delete(args) -> None:
    k = settings()["kserve"]
    print(
        kubectl("delete", "inferenceservice", k["name"], "-n", k["namespace"], "--ignore-not-found")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("export", help="build the serving bundle from the MLflow model").set_defaults(
        func=cmd_export
    )
    deploy = sub.add_parser("deploy", help="apply the InferenceService and wait until Ready")
    deploy.add_argument("--timeout", type=float, default=600)
    deploy.add_argument("--no-wait", action="store_true")
    deploy.set_defaults(func=cmd_deploy)
    sub.add_parser("status").set_defaults(func=cmd_status)
    sub.add_parser("delete").set_defaults(func=cmd_delete)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
