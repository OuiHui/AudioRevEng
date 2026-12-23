"""Tests for FastAPI endpoints, PDF export caching, and Celery/local worker orchestration."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db import SessionLocal, init_db
from app.main import app
from app.models import Job, JobStatus
from app.worker import execute_full_pipeline
from pipeline.common import NoteEvent, PipelineSettings, RawEvents
from pipeline.quantize import build_beat_grid
from pipeline.separate import SeparationResult
from tests.conftest import write_test_mp3, write_test_wav


def test_api_post_mp3_upload_validation_and_list_jobs(isolated_job_env, monkeypatch):
    _art_dir, created_ids = isolated_job_env
    enqueued: list[str] = []
    monkeypatch.setattr("app.main.enqueue_full_pipeline", enqueued.append)

    client = TestClient(app)

    # 1. Valid MP3 upload -> 202 Accepted
    mp3_file = write_test_mp3(_art_dir / "_upload_src.mp3", duration_sec=1.5, amplitude=0.3)
    resp = client.post(
        "/api/v1/jobs",
        files={"file": ("my_test_song.mp3", mp3_file.read_bytes(), "audio/mpeg")},
        data={"stems": '["vocals", "other"]', "skip_separation": "false"},
    )
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["job_id"]
    created_ids.append(job_id)
    assert resp.json()["status"] == "QUEUED"
    assert enqueued == [job_id]

    # Check GET /api/v1/jobs includes our uploaded job
    listed = client.get("/api/v1/jobs?limit=50")
    assert listed.status_code == 200
    assert any(item["id"] == job_id for item in listed.json())

    # 2. Invalid stems JSON -> 400
    bad_stems = client.post(
        "/api/v1/jobs",
        files={"file": ("ok.mp3", mp3_file.read_bytes(), "audio/mpeg")},
        data={"stems": '["drums"]'},
    )
    assert bad_stems.status_code == 400

    # 3. Empty upload -> 400
    empty = client.post(
        "/api/v1/jobs",
        files={"file": ("empty.mp3", io.BytesIO(b""), "audio/mpeg")},
    )
    assert empty.status_code == 400

    # 4. Duration > 300s -> 400
    monkeypatch.setattr("app.main.probe_audio_duration", lambda _uri: 360.0)
    too_long = client.post(
        "/api/v1/jobs",
        files={"file": ("long.mp3", mp3_file.read_bytes(), "audio/mpeg")},
    )
    assert too_long.status_code == 400
    assert "300s" in too_long.json()["detail"]


def test_api_export_pdf_503_when_missing_and_200_cached_when_available(isolated_job_env, monkeypatch):
    art_dir, created_ids = isolated_job_env
    job_id = "pdf-export-test-001"
    created_ids.append(job_id)
    jdir = art_dir / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "score.musicxml").write_text("<score-partwise version='3.1'/>", encoding="utf-8")
    src = write_test_wav(jdir / "source_pdf_song.wav", duration_sec=1.0)

    with SessionLocal() as db:
        db.add(
            Job(
                id=job_id,
                title="PDF Song",
                status=JobStatus.READY.value,
                progress_pct=100,
                source_audio_uri=str(src),
                settings_json=PipelineSettings().to_dict(),
                artifacts_json={"musicxml": "score.musicxml"},
            )
        )
        db.commit()

    client = TestClient(app)

    # Without MuseScore -> 503
    monkeypatch.setattr("pipeline.export.find_musescore", lambda: None)
    resp_503 = client.get(f"/api/v1/jobs/{job_id}/export/pdf")
    assert resp_503.status_code == 503

    # With mocked export_pdf -> 200 and caches artifacts["pdf"]
    render_calls = 0

    def fake_export_pdf(xml_path, pdf_path, timeout_sec=120):
        nonlocal render_calls
        render_calls += 1
        Path(pdf_path).write_bytes(b"%PDF-1.4\n%fake\n")
        return Path(pdf_path)

    monkeypatch.setattr("app.main.export_pdf", fake_export_pdf)
    resp_200 = client.get(f"/api/v1/jobs/{job_id}/export/pdf")
    assert resp_200.status_code == 200
    assert resp_200.content.startswith(b"%PDF-1.4")
    assert render_calls == 1

    # Second call serves cached score.pdf without re-invoking export_pdf
    resp_cached = client.get(f"/api/v1/jobs/{job_id}/export/pdf")
    assert resp_cached.status_code == 200
    assert render_calls == 1

    # Missing cached raw_events on reprocess -> 409 Conflict
    reproc_409 = client.post(
        f"/api/v1/jobs/{job_id}/reprocess",
        json={"quantize_grid": "1/16", "min_velocity": 0.25, "min_duration_ms": 50, "split_point_midi": 60},
    )
    assert reproc_409.status_code == 409


def test_execute_full_pipeline_transitions_and_failure_persistence(isolated_job_env, monkeypatch):
    art_dir, created_ids = isolated_job_env
    job_id = "worker-pipeline-001"
    created_ids.append(job_id)
    jdir = art_dir / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    mp3_src = write_test_mp3(jdir / "source_worker_demo.mp3", duration_sec=2.0)

    with SessionLocal() as db:
        db.add(
            Job(
                id=job_id,
                title="Worker Demo",
                status=JobStatus.QUEUED.value,
                progress_pct=0,
                source_audio_uri=str(mp3_src),
                settings_json=PipelineSettings(stems=["other"], skip_separation=True).to_dict(),
                artifacts_json={},
            )
        )
        db.commit()

    seen_statuses: list[str] = []
    from app import worker as worker_mod

    orig_update = worker_mod._update_job

    def spy_update(jid, **kwargs):
        if kwargs.get("status") is not None:
            val = kwargs["status"].value
            if not seen_statuses or seen_statuses[-1] != val:
                seen_statuses.append(val)
        return orig_update(jid, **kwargs)

    monkeypatch.setattr(worker_mod, "_update_job", spy_update)

    def fake_run_transcription(job_id, stem_paths, job_dir, **kwargs):
        raw = RawEvents(
            job_id=job_id,
            stems={
                "vocals": [],
                "bass": [],
                "other": [
                    NoteEvent(pitch_midi=60, start_sec=0.5, end_sec=0.95, amplitude=0.8),
                    NoteEvent(pitch_midi=64, start_sec=1.0, end_sec=1.45, amplitude=0.8),
                    NoteEvent(pitch_midi=67, start_sec=1.5, end_sec=1.95, amplitude=0.8),
                ],
            },
        )
        raw.save(Path(job_dir) / "raw_events.json")
        return raw

    def fake_run_beat_tracking(full_mix_wav_path, job_dir, **kwargs):
        bg = build_beat_grid([0.5, 1.0, 1.5, 2.0], [0.5])
        bg.save(Path(job_dir) / "beat_grid.json")
        return bg

    monkeypatch.setattr(worker_mod, "run_transcription", fake_run_transcription)
    monkeypatch.setattr(worker_mod, "run_beat_tracking", fake_run_beat_tracking)

    summary = execute_full_pipeline(job_id)
    assert Path(summary["musicxml"]).is_file()
    assert seen_statuses == ["SEPARATING", "TRANSCRIBING", "QUANTIZING", "ENGRAVING", "READY"]

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        assert job is not None
        assert job.status == "READY"
        assert job.progress_pct == 100
        assert job.detected_key is not None
        assert job.artifacts_json["musicxml"] == "score.musicxml"

    # Verify failure path sets FAILED + error_message
    fail_id = "worker-pipeline-fail-001"
    created_ids.append(fail_id)
    fail_dir = art_dir / fail_id
    fail_dir.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        db.add(
            Job(
                id=fail_id,
                title="Fail Demo",
                status=JobStatus.QUEUED.value,
                progress_pct=0,
                source_audio_uri=str(fail_dir / "missing.mp3"),
                settings_json=PipelineSettings().to_dict(),
                artifacts_json={},
            )
        )
        db.commit()

    with pytest.raises(ValueError, match="missing or empty"):
        execute_full_pipeline(fail_id)

    with SessionLocal() as db:
        failed = db.get(Job, fail_id)
        assert failed is not None
        assert failed.status == "FAILED"
        assert "missing or empty" in (failed.error_message or "")
