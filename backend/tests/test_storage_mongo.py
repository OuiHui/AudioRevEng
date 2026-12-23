"""Tests for MongoDB GridFS remote storage backend (`MongoStorageBackend`)."""

from __future__ import annotations

import dataclasses
import io
import shutil
from pathlib import Path

import pytest

import app.config as app_config
import app.storage as app_storage
from app.storage import (
    LocalStorageBackend,
    MongoStorageBackend,
    clear_job_artifacts,
    get_storage,
)
from tests.conftest import InMemoryGridFSBucket


def test_mongo_storage_sync_roundtrip_lazy_download_and_delete(tmp_path: Path):
    bucket = InMemoryGridFSBucket()
    scratch_root = tmp_path / "scratch"
    storage = MongoStorageBackend(root=scratch_root, bucket=bucket)

    job_id = "mongo-job-001"
    uri = storage.save_upload(job_id, "demo.mp3", io.BytesIO(b"ID3_FAKE_MP3"), max_bytes=1024 * 1024)
    assert Path(uri).is_file()

    jdir = storage.job_dir(job_id)
    (jdir / "stems").mkdir(parents=True, exist_ok=True)
    (jdir / "stems" / "other.wav").write_bytes(b"RIFF_OTHER")
    (jdir / "score.musicxml").write_text("<score-partwise/>", encoding="utf-8")

    # Push all local artifacts to Mongo GridFS
    storage.sync_to_remote(job_id)
    assert len(bucket.find({"metadata.job_id": job_id})) == 3

    # Wipe local scratch directory (simulating another container / pod restart)
    shutil.rmtree(jdir)
    assert not (jdir / "score.musicxml").exists()

    # Remote existence check still reports True
    assert storage.exists(job_id, "score.musicxml") is True
    assert storage.exists(job_id, "stems/other.wav") is True
    assert storage.exists(job_id, "missing.txt") is False

    # resolve_local_path lazily downloads missing artifacts from GridFS
    resolved_xml = storage.resolve_local_path(job_id, "score.musicxml")
    assert resolved_xml.is_file()
    assert resolved_xml.read_text(encoding="utf-8") == "<score-partwise/>"

    # Full sync_from_remote restores the rest
    storage.sync_from_remote(job_id)
    assert (jdir / "stems" / "other.wav").read_bytes() == b"RIFF_OTHER"

    # Path traversal is blocked even when GridFS is configured
    with pytest.raises(ValueError, match="Path traversal"):
        storage.resolve_local_path(job_id, "../../etc/passwd")
    assert storage.exists(job_id, "../../etc/passwd") is False

    # Re-syncing updated artifact overwrites cleanly without duplicate GridFS entries
    resolved_xml.write_text("<score-partwise version='4.0'/>", encoding="utf-8")
    storage.sync_to_remote(job_id)
    assert len(bucket.find({"filename": f"artifacts/{job_id}/score.musicxml"})) == 1

    # Single artifact deletion removes both local & remote copies
    storage.delete_artifact(job_id, "score.musicxml")
    assert not resolved_xml.exists()
    assert storage.exists(job_id, "score.musicxml") is False

    # Full job cleanup removes remaining local & remote GridFS objects
    clear_job_artifacts(storage, job_id)
    assert not jdir.exists()
    assert bucket.find({"metadata.job_id": job_id}) == []


def test_get_storage_factory_selects_mongo_and_local(tmp_path: Path, monkeypatch):
    local_settings = dataclasses.replace(
        app_config.settings,
        artifacts_dir=tmp_path,
        storage_backend="local",
    )
    monkeypatch.setattr(app_storage, "settings", local_settings)
    assert type(get_storage()) is LocalStorageBackend

    mongo_settings = dataclasses.replace(
        app_config.settings,
        artifacts_dir=tmp_path,
        storage_backend="mongo",
        mongo_uri="mongodb://mongo:27017",
        mongo_db="song_db",
        mongo_bucket="art_bucket",
    )
    monkeypatch.setattr(app_storage, "settings", mongo_settings)
    st = get_storage()
    assert isinstance(st, MongoStorageBackend)
    assert st.mongo_uri == "mongodb://mongo:27017"
    assert st.db_name == "song_db"
    assert st.bucket_name == "art_bucket"


def test_mongo_storage_missing_pymongo_raises_clear_error(tmp_path: Path, monkeypatch):
    real_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pymongo":
            raise ImportError("No module named 'pymongo'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)
    storage = MongoStorageBackend(root=tmp_path)
    with pytest.raises(RuntimeError, match="pymongo"):
        storage._get_bucket()
