"""Upload and download project artifacts to MinIO (S3-compatible object storage).

Credentials come from environment variables, optionally loaded from the project's .env:
MINIO_ENDPOINT, MINIO_SECURE, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from dotenv import load_dotenv
from minio import Minio

from src.config import PROJECT_ROOT

BUCKETS = ("datasets", "shards", "checkpoints", "mlflow")
SHA256_META = "sha256"


@dataclass(frozen=True)
class Transfer:
    key: str
    path: Path
    size: int
    sha256: str


def client_from_env() -> Minio:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    try:
        access_key = os.environ["AWS_ACCESS_KEY_ID"]
        secret_key = os.environ["AWS_SECRET_ACCESS_KEY"]
    except KeyError as missing:
        raise RuntimeError(f"Missing environment variable {missing}; see .env.example") from None
    return Minio(
        os.environ.get("MINIO_ENDPOINT", "localhost:9000"),
        access_key=access_key,
        secret_key=secret_key,
        secure=os.environ.get("MINIO_SECURE", "false").lower() == "true",
    )


def ensure_buckets(client: Minio, buckets: tuple[str, ...] = BUCKETS) -> list[str]:
    created = []
    for bucket in buckets:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
            created.append(bucket)
    return created


def sha256_file(path: Path, chunk_size: int = 2**20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _join_key(prefix: str, relative: str) -> str:
    return str(PurePosixPath(prefix.strip("/"), relative)) if prefix.strip("/") else relative


def upload_dir(client: Minio, bucket: str, local_dir: Path, prefix: str = "") -> list[Transfer]:
    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        raise FileNotFoundError(local_dir)
    transfers = []
    for path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
        key = _join_key(prefix, path.relative_to(local_dir).as_posix())
        digest = sha256_file(path)
        client.fput_object(bucket, key, str(path), metadata={SHA256_META: digest})
        transfers.append(Transfer(key, path, path.stat().st_size, digest))
    return transfers


def download_prefix(client: Minio, bucket: str, prefix: str, dest_dir: Path) -> list[Transfer]:
    dest_dir = Path(dest_dir)
    prefix = prefix.strip("/")
    transfers = []
    objects = client.list_objects(bucket, prefix=f"{prefix}/" if prefix else None, recursive=True)
    for obj in objects:
        relative = PurePosixPath(obj.object_name)
        if prefix:
            relative = relative.relative_to(prefix)
        target = dest_dir.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        client.fget_object(bucket, obj.object_name, str(target))

        digest = sha256_file(target)
        metadata = client.stat_object(bucket, obj.object_name).metadata
        expected = metadata.get(f"x-amz-meta-{SHA256_META}")
        if expected and expected != digest:
            raise OSError(f"Checksum mismatch for {bucket}/{obj.object_name}")
        transfers.append(Transfer(obj.object_name, target, target.stat().st_size, digest))
    return transfers
