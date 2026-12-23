"""Artifact storage abstraction supporting local filesystem and MongoDB GridFS."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, BinaryIO

from .config import settings


class StorageBackend(ABC):
    """Abstract storage interface so deployments can swap local disk for MongoDB GridFS."""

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


class MongoStorageBackend(LocalStorageBackend):
    """MongoDB GridFS remote storage backed by a local scratch cache for ML tools."""

    def __init__(
        self,
        root: Path,
        mongo_uri: str = "mongodb://localhost:27017",
        db_name: str = "song_to_notes",
        bucket_name: str = "artifacts",
        client: Any | None = None,
        bucket: Any | None = None,
    ) -> None:
        super().__init__(root)
        self.mongo_uri = mongo_uri
        self.db_name = db_name
        self.bucket_name = bucket_name
        self._client = client
        self._bucket = bucket

    def _get_bucket(self):
        if self._bucket is not None:
            return self._bucket
        if self._client is None:
            try:
                from pymongo import MongoClient  # type: ignore
            except ImportError as exc:
                raise RuntimeError("Install 'pymongo' to use STORAGE_BACKEND=mongo.") from exc
            self._client = MongoClient(self.mongo_uri)
        try:
            import gridfs  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install 'pymongo' (with gridfs) to use STORAGE_BACKEND=mongo.") from exc
        db = self._client[self.db_name]
        self._bucket = gridfs.GridFSBucket(db, bucket_name=self.bucket_name)
        return self._bucket

    @staticmethod
    def _remote_key(job_id: str, relative_path: str) -> str:
        clean_rel = Path(relative_path).as_posix().lstrip("/")
        return f"artifacts/{job_id}/{clean_rel}"

    def _delete_remote_key(self, bucket: Any, key: str) -> None:
        for doc in bucket.find({"filename": key}):
            file_id = doc._id if hasattr(doc, "_id") else doc["_id"]
            bucket.delete(file_id)

    def _download_if_remote(self, job_id: str, relative_path: str, local_target: Path) -> bool:
        bucket = self._get_bucket()
        key = self._remote_key(job_id, relative_path)
        cursor = list(bucket.find({"filename": key}))
        if not cursor:
            return False
        local_target.parent.mkdir(parents=True, exist_ok=True)
        with local_target.open("wb") as out:
            bucket.download_to_stream_by_name(key, out)
        return True

    def resolve_local_path(self, job_id: str, relative_path: str) -> Path:
        candidate = super().resolve_local_path(job_id, relative_path)
        if not candidate.is_file():
            self._download_if_remote(job_id, relative_path, candidate)
        return candidate

    def exists(self, job_id: str, relative_path: str) -> bool:
        try:
            candidate = super().resolve_local_path(job_id, relative_path)
        except ValueError:
            return False
        if candidate.is_file():
            return True
        bucket = self._get_bucket()
        key = self._remote_key(job_id, relative_path)
        return len(list(bucket.find({"filename": key}))) > 0

    def delete_artifact(self, job_id: str, relative_path: str) -> None:
        super().delete_artifact(job_id, relative_path)
        bucket = self._get_bucket()
        self._delete_remote_key(bucket, self._remote_key(job_id, relative_path))

    def sync_to_remote(self, job_id: str) -> None:
        bucket = self._get_bucket()
        jdir = self.job_dir(job_id)
        for file_path in jdir.rglob("*"):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(jdir).as_posix()
            key = self._remote_key(job_id, rel)
            self._delete_remote_key(bucket, key)
            with file_path.open("rb") as src:
                bucket.upload_from_stream(
                    key,
                    src,
                    metadata={"job_id": job_id, "relative_path": rel},
                )

    def sync_from_remote(self, job_id: str) -> Path:
        """Materialize all remote GridFS artifacts for `job_id` into the local scratch cache."""
        bucket = self._get_bucket()
        jdir = self.job_dir(job_id)
        prefix = f"artifacts/{job_id}/"
        for doc in bucket.find({"metadata.job_id": job_id}):
            filename = doc.filename if hasattr(doc, "filename") else doc["filename"]
            meta = getattr(doc, "metadata", None) or (doc.get("metadata") if isinstance(doc, dict) else {}) or {}
            rel = meta.get("relative_path") or filename.removeprefix(prefix)
            target = super().resolve_local_path(job_id, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as out:
                bucket.download_to_stream_by_name(filename, out)
        return jdir

    def clear_remote_job(self, job_id: str) -> None:
        bucket = self._get_bucket()
        for doc in bucket.find({"metadata.job_id": job_id}):
            file_id = doc._id if hasattr(doc, "_id") else doc["_id"]
            bucket.delete(file_id)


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
    if settings.storage_backend in ("mongo", "mongodb"):
        return MongoStorageBackend(
            root=settings.artifacts_dir,
            mongo_uri=settings.mongo_uri,
            db_name=settings.mongo_db,
            bucket_name=settings.mongo_bucket,
        )
    return LocalStorageBackend(root=settings.artifacts_dir)


def clear_job_artifacts(storage: StorageBackend, job_id: str) -> None:
    safe_id = _validate_job_id(job_id)
    if isinstance(storage, MongoStorageBackend):
        storage.clear_remote_job(safe_id)
    if isinstance(storage, LocalStorageBackend):
        jdir = (storage.root / safe_id).resolve()
        if _is_within(jdir, storage.root) and jdir.is_dir():
            shutil.rmtree(jdir, ignore_errors=True)
        return
    jdir = storage.job_dir(safe_id)
    if jdir.is_dir():
        shutil.rmtree(jdir, ignore_errors=True)
