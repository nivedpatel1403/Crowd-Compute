from __future__ import annotations

from unittest.mock import MagicMock, patch

from core.common.storage import MinIOStorageBackend


def test_minio_presigned_urls_use_internal_and_public_endpoints():
    internal_client = MagicMock()
    worker_client = MagicMock()
    public_client = MagicMock()

    internal_client.generate_presigned_url.return_value = "http://minio:9000/crowdcompute/k?sig=int"
    worker_client.generate_presigned_url.return_value = "http://minio:9000/crowdcompute/k?sig=wrk"
    public_client.generate_presigned_url.return_value = "http://localhost:9000/crowdcompute/k?sig=pub"

    with patch("core.common.storage.boto3.client", side_effect=[internal_client, public_client]):
        backend = MinIOStorageBackend(
            endpoint_url="http://minio:9000",
            access_key="minioadmin",
            secret_key="minioadmin",
            bucket="crowdcompute",
            worker_endpoint_url="http://minio:9000",
            public_endpoint_url="http://localhost:9000",
        )

    worker_get = backend.generate_presigned_get("jobs/1/chunk_0.txt", public=False)
    public_get = backend.generate_presigned_get("jobs/1/chunk_0.txt", public=True)
    worker_put = backend.generate_presigned_put("results/1/out.txt")

    assert worker_get.startswith("http://minio:9000/")
    assert public_get.startswith("http://localhost:9000/")
    assert worker_put.startswith("http://minio:9000/")


def test_download_endpoint_streams_or_redirects(test_client):
    client, _, storage = test_client
    storage.upload_bytes("results/demo/hello.txt", b"hello minio")

    resp = client.get("/download/results/demo/hello.txt")
    assert resp.status_code == 200
    assert resp.content == b"hello minio"

    missing = client.get("/download/results/demo/nope.txt")
    assert missing.status_code == 404
