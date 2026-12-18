import uuid

import pytest

from src.storage.minio_store import BUCKETS, client_from_env, download_prefix, upload_dir


@pytest.fixture(scope="module")
def client():
    try:
        client = client_from_env()
        client.list_buckets()
    except Exception as exc:
        pytest.skip(f"MinIO not reachable: {exc}")
    return client


def test_buckets_exist(client):
    names = {b.name for b in client.list_buckets()}
    assert set(BUCKETS) <= names


def test_upload_download_roundtrip(client, tmp_path):
    source = tmp_path / "src"
    (source / "nested").mkdir(parents=True)
    (source / "a.txt").write_text("alpha")
    (source / "nested" / "b.bin").write_bytes(bytes(range(256)))

    prefix = f"tests/{uuid.uuid4().hex}"
    try:
        uploaded = upload_dir(client, "checkpoints", source, prefix)
        downloaded = download_prefix(client, "checkpoints", prefix, tmp_path / "dst")
        assert {t.sha256 for t in uploaded} == {t.sha256 for t in downloaded}
        assert (tmp_path / "dst" / "nested" / "b.bin").read_bytes() == bytes(range(256))
    finally:
        for obj in client.list_objects("checkpoints", prefix=prefix, recursive=True):
            client.remove_object("checkpoints", obj.object_name)
