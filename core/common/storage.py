from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Dict, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


class StorageBackend(ABC):
    """Abstract object storage interface for CrowdCompute artifacts and chunks."""

    @abstractmethod
    def ensure_bucket(self) -> None:
        pass

    @abstractmethod
    def upload_file(self, key: str, local_path: str) -> str:
        pass

    @abstractmethod
    def upload_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        pass

    @abstractmethod
    def download_file(self, key: str, local_path: str) -> None:
        pass

    @abstractmethod
    def download_bytes(self, key: str) -> bytes:
        pass

    @abstractmethod
    def object_exists(self, key: str) -> bool:
        pass

    @abstractmethod
    def generate_presigned_get(
        self,
        key: str,
        expires_in: int = 3600,
        public: bool = False,
    ) -> str:
        pass

    @abstractmethod
    def generate_presigned_put(self, key: str, expires_in: int = 3600) -> str:
        pass


class MinIOStorageBackend(StorageBackend):
    """S3 / MinIO storage backend supporting internal and browser-facing pre-signed URLs."""

    def __init__(
        self,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket: str = "crowdcompute",
        region: str = "us-east-1",
        worker_endpoint_url: Optional[str] = None,
        public_endpoint_url: Optional[str] = None,
    ):
        self.bucket = bucket
        self.endpoint_url = endpoint_url
        self.worker_endpoint_url = worker_endpoint_url or endpoint_url
        self.public_endpoint_url = public_endpoint_url or endpoint_url

        s3_cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"})
        common_kwargs = {
            "aws_access_key_id": access_key,
            "aws_secret_access_key": secret_key,
            "region_name": region,
            "config": s3_cfg,
        }
        self._internal = boto3.client("s3", endpoint_url=self.endpoint_url, **common_kwargs)
        self._worker = (
            self._internal
            if self.worker_endpoint_url == self.endpoint_url
            else boto3.client("s3", endpoint_url=self.worker_endpoint_url, **common_kwargs)
        )
        self._public = (
            self._internal
            if self.public_endpoint_url == self.endpoint_url
            else boto3.client("s3", endpoint_url=self.public_endpoint_url, **common_kwargs)
        )

    @classmethod
    def from_env(cls) -> "MinIOStorageBackend":
        endpoint = os.environ.get("S3_ENDPOINT_URL", "http://localhost:9000")
        return cls(
            endpoint_url=endpoint,
            access_key=os.environ.get("S3_ACCESS_KEY", "minioadmin"),
            secret_key=os.environ.get("S3_SECRET_KEY", "minioadmin"),
            bucket=os.environ.get("S3_BUCKET", "crowdcompute"),
            region=os.environ.get("S3_REGION", "us-east-1"),
            worker_endpoint_url=os.environ.get("S3_WORKER_ENDPOINT_URL", endpoint),
            public_endpoint_url=os.environ.get("S3_PUBLIC_ENDPOINT_URL", endpoint),
        )

    def ensure_bucket(self) -> None:
        try:
            self._internal.head_bucket(Bucket=self.bucket)
        except ClientError:
            self._internal.create_bucket(Bucket=self.bucket)

    def upload_file(self, key: str, local_path: str) -> str:
        self._internal.upload_file(local_path, self.bucket, key)
        return key

    def upload_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        self._internal.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )
        return key

    def download_file(self, key: str, local_path: str) -> None:
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        self._internal.download_file(self.bucket, key, local_path)

    def download_bytes(self, key: str) -> bytes:
        resp = self._internal.get_object(Bucket=self.bucket, Key=key)
        return resp["Body"].read()

    def object_exists(self, key: str) -> bool:
        try:
            self._internal.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def generate_presigned_get(
        self,
        key: str,
        expires_in: int = 3600,
        public: bool = False,
    ) -> str:
        client = self._public if public else self._worker
        return client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )

    def generate_presigned_put(self, key: str, expires_in: int = 3600) -> str:
        return self._worker.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )


class InMemoryStorageBackend(StorageBackend):
    """In-memory storage backend for deterministic unit and integration tests."""

    def __init__(self, base_url: str = "http://testserver"):
        self.base_url = base_url.rstrip("/")
        self._objects: Dict[str, bytes] = {}

    def ensure_bucket(self) -> None:
        return None

    def upload_file(self, key: str, local_path: str) -> str:
        with open(local_path, "rb") as f:
            self._objects[key] = f.read()
        return key

    def upload_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        self._objects[key] = data
        return key

    def download_file(self, key: str, local_path: str) -> None:
        if key not in self._objects:
            raise FileNotFoundError(f"Object not found: {key}")
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(self._objects[key])

    def download_bytes(self, key: str) -> bytes:
        if key not in self._objects:
            raise FileNotFoundError(f"Object not found: {key}")
        return self._objects[key]

    def object_exists(self, key: str) -> bool:
        return key in self._objects

    def generate_presigned_get(
        self,
        key: str,
        expires_in: int = 3600,
        public: bool = False,
    ) -> str:
        return f"{self.base_url}/download/{key}"

    def generate_presigned_put(self, key: str, expires_in: int = 3600) -> str:
        return f"{self.base_url}/storage/presigned-put/{key}"
