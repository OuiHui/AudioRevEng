"""Artifact storage abstraction supporting local filesystem and S3/R2-compatible buckets."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO

from .config import settings


class StorageBackend(ABC):
    """Abstract storage interface so deployments can swap local disk for S3/R2."""

    @abstractmethod
    def job_dir(self, job_id: str) -> Path:
        """Return a local working directory containing materialized artifacts for `job_id`."""

    @abstractmethod
    def save_upload(self, job_id: str, filename: str, stream: BinaryIO, max_bytes: int) -> str:
        """Persist an uploaded source audio stream and return its URI."""

    @abstractmethod
    def resolve_local_path(self, job_id: str, relative_path: str) -> Path:
        """Resolve a safe path inside the job's artifact directory."""

    @abstractmethod
    def exists(self, job_id: str, relative_path: str) -> bool:
        """Return True if the artifact exists."""

    @abstractmethod
    def delete_artifact(self, job_id: str, relative_path: str) -> None:
        """Remove an artifact if present."""

    @abstractmethod
    def sync_to_remote(self, job_id: str) -> None:
        """Push generated artifacts from the local working directory to remote storage if applicable."""


class LocalStorageBackend(StorageBackend):
    """Stores artifacts under `artifacts/{job_id}/` on the local filesystem."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        safe_id = _validate_job_id(job_id)
        path = (self.root / safe_id).resolve()
        if not _is_within(path, self.root):
            raise ValueError("Invalid job directory path.")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_upload(self, job_id: str, filename: str, stream: BinaryIO, max_bytes: int) -> str:
        jdir = self.job_dir(job_id)
        safe_name = Path(filename).name.replace("..", "_")
        target = (jdir / f"source_{safe_name}").resolve()
        if not _is_within(target, jdir):
            raise ValueError("Unsafe upload filename.")

        total_written = 0
        with target.open("wb") as out:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    out.close()
                    target.unlink(missing_ok=True)
                    raise ValueError(
                        f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
                    )
                out.write(chunk)

        if total_written == 0:
            target.unlink(missing_ok=True)
            raise ValueError("Uploaded file is empty.")
        return str(target)

    def resolve_local_path(self, job_id: str, relative_path: str) -> Path:
        jdir = self.job_dir(job_id)
        candidate = (jdir / relative_path).resolve()
        if not _is_within(candidate, jdir):
            raise ValueError("Path traversal outside job artifact directory is forbidden.")
        return candidate

    def exists(self, job_id: str, relative_path: str) -> bool:
        try:
            return self.resolve_local_path(job_id, relative_path).is_file()
        except ValueError:
            return False

    def delete_artifact(self, job_id: str, relative_path: str) -> None:
        path = self.resolve_local_path(job_id, relative_path)
        if path.is_file():
            path.unlink()

    def sync_to_remote(self, job_id: str) -> None:
        return None


class S3StorageBackend(LocalStorageBackend):
    """S3/Cloudflare R2-compatible storage backed by a local scratch cache for ML tools."""

    def __init__(self, root: Path, bucket: str, endpoint_url: str = "") -> None:
        super().__init__(root)
        self.bucket = bucket
        self.endpoint_url = endpoint_url or None

    def _client(self):
        try:
            import boto3  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install 'boto3' to use STORAGE_BACKEND=s3.") from exc
        kwargs = {"endpoint_url": self.endpoint_url} if self.endpoint_url else {}
        return boto3.client("s3", **kwargs)

    def sync_to_remote(self, job_id: str) -> None:
        if not self.bucket:
            return
        client = self._client()
        jdir = self.job_dir(job_id)
        for file_path in jdir.rglob("*"):
            if file_path.is_file():
                key = f"artifacts/{job_id}/{file_path.relative_to(jdir).as_posix()}"
                client.upload_file(str(file_path), self.bucket, key)


def _validate_job_id(job_id: str) -> str:
    if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
        raise ValueError(f"Invalid job_id: '{job_id}'")
    return job_id


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def get_storage() -> StorageBackend:
    if settings.storage_backend == "s3":
        return S3StorageBackend(
            root=settings.artifacts_dir,
            bucket=settings.s3_bucket,
            endpoint_url=settings.s3_endpoint_url,
        )
    return LocalStorageBackend(root=settings.artifacts_dir)


def clear_job_artifacts(storage: StorageBackend, job_id: str) -> None:
    safe_id = _validate_job_id(job_id)
    if isinstance(storage, LocalStorageBackend):
        jdir = (storage.root / safe_id).resolve()
        if _is_within(jdir, storage.root) and jdir.is_dir():
            shutil.rmtree(jdir, ignore_errors=True)
        return
    jdir = storage.job_dir(safe_id)
    if jdir.is_dir():
        shutil.rmtree(jdir, ignore_errors=True)
