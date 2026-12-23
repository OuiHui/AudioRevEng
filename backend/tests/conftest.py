"""Shared test fixtures, audio generators, and in-memory Mongo GridFS doubles."""

from __future__ import annotations

import dataclasses
import io
import math
import struct
import subprocess
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import app.config as app_config
import app.main as app_main
import app.storage as app_storage
import app.worker as app_worker
from app.db import SessionLocal, init_db
from app.models import Job
from pipeline.common import find_ffmpeg


def write_test_wav(
    path: Path,
    duration_sec: float = 2.0,
    sr: int = 44100,
    amplitude: float = 0.25,
    freq_hz: float = 440.0,
    channels: int = 2,
) -> Path:
    """Write a deterministic sine-wave PCM-16 WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_sec * sr)
    frames = bytearray()
    for i in range(n_samples):
        val = int(amplitude * 32767 * math.sin(2.0 * math.pi * freq_hz * (i / sr)))
        frames += struct.pack("<" + "h" * channels, *([val] * channels))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    return path


def write_test_mp3(
    path: Path,
    duration_sec: float = 2.0,
    amplitude: float = 0.25,
    freq_hz: float = 440.0,
) -> Path:
    """Write a deterministic stereo MP3 file via ffmpeg (libmp3lame)."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("ffmpeg is required to synthesize MP3 test fixtures.")
    wav_tmp = path.with_suffix(".tmp.wav")
    write_test_wav(wav_tmp, duration_sec=duration_sec, amplitude=amplitude, freq_hz=freq_hz)
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(wav_tmp),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    wav_tmp.unlink(missing_ok=True)
    if proc.returncode != 0 or not path.is_file():
        raise RuntimeError(f"Failed to synthesize MP3 fixture: {proc.stderr}")
    return path


@dataclass
class _FakeGridFileDoc:
    _id: str
    filename: str
    metadata: dict[str, Any] = field(default_factory=dict)
    data: bytes = b""


class InMemoryGridFSBucket:
    """Deterministic in-memory stand-in for pymongo/gridfs.GridFSBucket."""

    def __init__(self) -> None:
        self._files: dict[str, _FakeGridFileDoc] = {}

    def upload_from_stream(
        self,
        filename: str,
        source: Any,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        file_id = str(uuid.uuid4())
        payload = source.read() if hasattr(source, "read") else bytes(source)
        self._files[file_id] = _FakeGridFileDoc(
            _id=file_id,
            filename=filename,
            metadata=dict(metadata or {}),
            data=payload,
        )
        return file_id

    def download_to_stream_by_name(self, filename: str, destination: Any) -> None:
        matches = [doc for doc in self._files.values() if doc.filename == filename]
        if not matches:
            raise FileNotFoundError(f"GridFS file not found: {filename}")
        destination.write(matches[-1].data)

    def find(self, query: dict[str, Any] | None = None) -> list[_FakeGridFileDoc]:
        if not query:
            return list(self._files.values())
        out: list[_FakeGridFileDoc] = []
        for doc in self._files.values():
            matched = True
            for key, expected in query.items():
                if key == "filename":
                    if doc.filename != expected:
                        matched = False
                        break
                elif key.startswith("metadata."):
                    meta_key = key.split(".", 1)[1]
                    if doc.metadata.get(meta_key) != expected:
                        matched = False
                        break
                elif getattr(doc, key, None) != expected:
                    matched = False
                    break
            if matched:
                out.append(doc)
        return out

    def delete(self, file_id: str) -> None:
        self._files.pop(file_id, None)


@pytest.fixture()
def isolated_job_env(tmp_path: Path, monkeypatch):
    """Isolate artifacts_dir on a temp directory and clean up created DB jobs afterward."""
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    patched_settings = dataclasses.replace(app_config.settings, artifacts_dir=art_dir)
    for mod in (app_config, app_storage, app_main, app_worker):
        monkeypatch.setattr(mod, "settings", patched_settings)
    init_db()
    created_ids: list[str] = []
    yield art_dir, created_ids
    if created_ids:
        with SessionLocal() as db:
            for jid in created_ids:
                job = db.get(Job, jid)
                if job is not None:
                    db.delete(job)
            db.commit()
