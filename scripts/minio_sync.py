"""MinIO helper: create buckets, upload/download folders, run a round-trip test.

Examples (PowerShell, venv active):
  python scripts\\minio_sync.py buckets
  python scripts\\minio_sync.py upload shards data\\shards\\food101 --prefix food101
  python scripts\\minio_sync.py download shards food101 data\\restored\\food101
  python scripts\\minio_sync.py roundtrip
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_params, resolve_path  # noqa: E402
from src.storage.minio_store import (  # noqa: E402
    client_from_env,
    download_prefix,
    ensure_buckets,
    sha256_file,
    upload_dir,
)


def summarize(action: str, transfers: list, seconds: float) -> None:
    size_mb = sum(t.size for t in transfers) / 2**20
    print(f"{action} {len(transfers)} files ({size_mb:.1f} MB) in {seconds:.1f}s")


def cmd_buckets(args) -> None:
    client = client_from_env()
    created = ensure_buckets(client)
    print(f"created: {created or 'none'}; buckets: {[b.name for b in client.list_buckets()]}")


def cmd_upload(args) -> None:
    start = time.perf_counter()
    client = client_from_env()
    transfers = upload_dir(client, args.bucket, resolve_path(args.source), args.prefix)
    summarize(f"Uploaded to {args.bucket}/{args.prefix}:", transfers, time.perf_counter() - start)


def cmd_download(args) -> None:
    start = time.perf_counter()
    client = client_from_env()
    transfers = download_prefix(client, args.bucket, args.prefix, resolve_path(args.dest))
    elapsed = time.perf_counter() - start
    summarize(f"Downloaded from {args.bucket}/{args.prefix}:", transfers, elapsed)


def cmd_roundtrip(args) -> None:
    """Upload the shards and the processed dataset, download them again and compare hashes."""
    params = load_params()
    client = client_from_env()
    ensure_buckets(client)
    name = params["dataset"]["name"]
    targets = [
        ("shards", resolve_path(params["paths"]["shards"]), f"{name}/shards"),
        ("datasets", resolve_path(params["paths"]["processed"]), f"{name}/processed"),
    ]
    failures = 0
    for bucket, source, prefix in targets:
        start = time.perf_counter()
        uploaded = upload_dir(client, bucket, source, prefix)
        summarize(f"[{bucket}] uploaded", uploaded, time.perf_counter() - start)

        with tempfile.TemporaryDirectory() as tmp:
            start = time.perf_counter()
            downloaded = download_prefix(client, bucket, prefix, Path(tmp))
            summarize(f"[{bucket}] downloaded", downloaded, time.perf_counter() - start)
            local = {t.key: t.sha256 for t in uploaded}
            remote = {t.key: sha256_file(t.path) for t in downloaded}
            mismatched = [k for k in local if remote.get(k) != local[k]]
            failures += len(mismatched) + len(set(remote) ^ set(local))
            print(f"[{bucket}] verified {len(local)} files, mismatches: {len(mismatched)}")

    print("Round-trip test " + ("PASSED" if failures == 0 else f"FAILED ({failures} problems)"))
    sys.exit(1 if failures else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="MinIO helper")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("buckets").set_defaults(func=cmd_buckets)

    up = sub.add_parser("upload")
    up.add_argument("bucket")
    up.add_argument("source")
    up.add_argument("--prefix", default="")
    up.set_defaults(func=cmd_upload)

    down = sub.add_parser("download")
    down.add_argument("bucket")
    down.add_argument("prefix")
    down.add_argument("dest")
    down.set_defaults(func=cmd_download)

    sub.add_parser("roundtrip").set_defaults(func=cmd_roundtrip)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
