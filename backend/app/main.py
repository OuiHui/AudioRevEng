"""FastAPI application implementing the Song-to-Notes REST + SSE contract."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import settings
from .db import SessionLocal, engine, get_db, init_db
from .models import (
    TERMINAL_STATUSES,
    CapabilitiesResponse,
    Job,
    JobArtifactsUrls,
    JobCreateResponse,
    JobResponse,
    JobSettingsSchema,
    JobStatus,
    JobUpdateRequest,
    ReprocessRequest,
)
from .storage import clear_job_artifacts, get_storage
from .worker import enqueue_full_pipeline, execute_reprocess_score
from pipeline.common import (
    PITCHED_STEMS,
    find_ffmpeg,
    find_ffprobe,
    find_musescore,
    probe_audio_duration,
    validate_audio_extension,
)
from pipeline.export import export_pdf

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _artifact_url(job_id: str, rel_path: str) -> str:
    return f"{settings.api_prefix}/jobs/{job_id}/artifacts/{rel_path}"


def _export_url(job_id: str, fmt: str) -> str:
    return f"{settings.api_prefix}/jobs/{job_id}/export/{fmt}"


def _default_job_title(source_audio_uri: str) -> str:
    return (
        Path(source_audio_uri).stem.removeprefix("source_")
        .replace("_", " ")
        .replace("-", " ")
        .strip()
        or "Untitled Song"
    )


def _job_title(job: Job) -> str:
    if job.title and job.title.strip():
        return job.title.strip()
    return _default_job_title(job.source_audio_uri)


def _safe_export_basename(job: Job) -> str:
    raw = _job_title(job)
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw).strip(" ._")
    return cleaned or job.id


def _serialize_job(job: Job, reprocess_elapsed_ms: float | None = None) -> JobResponse:
    artifacts_raw = job.artifacts_json or {}
    stems_raw = artifacts_raw.get("stems") or {}
    storage = get_storage()

    stems_urls = {
        stem: _artifact_url(job.id, rel)
        for stem, rel in stems_raw.items()
        if storage.exists(job.id, rel)
    }

    pdf_exists = storage.exists(job.id, "score.pdf")
    artifacts = JobArtifactsUrls(
        stems=stems_urls,
        raw_events=_artifact_url(job.id, artifacts_raw["raw_events"])
        if artifacts_raw.get("raw_events") and storage.exists(job.id, artifacts_raw["raw_events"])
        else None,
        beat_grid=_artifact_url(job.id, artifacts_raw["beat_grid"])
        if artifacts_raw.get("beat_grid") and storage.exists(job.id, artifacts_raw["beat_grid"])
        else None,
        musicxml=_artifact_url(job.id, artifacts_raw["musicxml"])
        if artifacts_raw.get("musicxml") and storage.exists(job.id, artifacts_raw["musicxml"])
        else None,
        sync_map=_artifact_url(job.id, artifacts_raw["sync_map"])
        if artifacts_raw.get("sync_map") and storage.exists(job.id, artifacts_raw["sync_map"])
        else None,
        midi=_artifact_url(job.id, artifacts_raw["midi"])
        if artifacts_raw.get("midi") and storage.exists(job.id, artifacts_raw["midi"])
        else None,
        pdf=_artifact_url(job.id, "score.pdf") if pdf_exists else None,
    )

    filename = Path(job.source_audio_uri).name.removeprefix("source_")
    return JobResponse(
        id=job.id,
        title=_job_title(job),
        status=job.status,
        progress_pct=job.progress_pct,
        error_message=job.error_message,
        filename=filename,
        duration_sec=job.duration_sec,
        detected_bpm=job.detected_bpm,
        detected_key=job.detected_key,
        key_candidates=list(artifacts_raw.get("key_candidates") or []),
        time_signature=job.time_signature,
        settings=job.settings_json or {},
        artifacts=artifacts,
        export_urls={
            "musicxml": _export_url(job.id, "musicxml"),
            "midi": _export_url(job.id, "midi"),
            "pdf": _export_url(job.id, "pdf"),
        },
        reprocess_elapsed_ms=reprocess_elapsed_ms,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@app.get(f"{settings.api_prefix}/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get(f"{settings.api_prefix}/capabilities", response_model=CapabilitiesResponse)
def capabilities() -> CapabilitiesResponse:
    has_audio_sep = _has_module("audio_separator")
    has_basic_pitch = _has_module("basic_pitch")
    has_onnx = _has_module("onnxruntime")
    has_beat_this = _has_module("beat_this")
    has_music21 = _has_module("music21")
    return CapabilitiesResponse(
        task_backend=settings.task_backend,
        storage_backend=settings.storage_backend,
        database_dialect=engine.dialect.name,
        ffmpeg_available=find_ffmpeg() is not None,
        ffprobe_available=find_ffprobe() is not None,
        musescore_available=find_musescore() is not None,
        audio_separator_available=has_audio_sep,
        basic_pitch_available=has_basic_pitch,
        onnxruntime_available=has_onnx,
        beat_this_available=has_beat_this,
        music21_available=has_music21,
        full_pipeline_ready=(
            has_audio_sep and has_basic_pitch and has_onnx and has_beat_this and has_music21
        ),
    )


@app.get(f"{settings.api_prefix}/jobs", response_model=list[JobResponse])
def list_jobs(limit: int = 20, db: Session = Depends(get_db)) -> list[JobResponse]:
    safe_limit = max(1, min(limit, 100))
    rows = db.scalars(select(Job).order_by(Job.created_at.desc()).limit(safe_limit)).all()
    return [_serialize_job(job) for job in rows]


@app.post(f"{settings.api_prefix}/jobs", response_model=JobCreateResponse, status_code=202)
def create_job(
    file: UploadFile = File(...),
    stems: str | None = Form(default=None),
    skip_separation: bool = Form(default=False),
    db: Session = Depends(get_db),
) -> JobCreateResponse:
    filename = file.filename or ""
    try:
        validate_audio_extension(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parsed_stems = list(PITCHED_STEMS)
    if stems:
        try:
            candidate = json.loads(stems)
            if not isinstance(candidate, list) or not all(s in PITCHED_STEMS for s in candidate):
                raise ValueError(f"stems must be a JSON list subset of {list(PITCHED_STEMS)}")
            parsed_stems = [s for s in candidate if s in PITCHED_STEMS] or list(PITCHED_STEMS)
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid stems parameter: {exc}") from exc

    job_id = str(uuid.uuid4())
    storage = get_storage()
    try:
        saved_uri = storage.save_upload(
            job_id=job_id,
            filename=filename,
            stream=file.file,
            max_bytes=settings.max_upload_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        duration_sec = probe_audio_duration(saved_uri)
    except ValueError as exc:
        Path(saved_uri).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if duration_sec > settings.max_duration_sec:
        Path(saved_uri).unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Audio duration ({duration_sec:.1f}s) exceeds the MVP limit of "
                f"{int(settings.max_duration_sec)}s (5 minutes)."
            ),
        )

    if skip_separation:
        parsed_stems = ["other"]

    default_settings = JobSettingsSchema(
        stems=parsed_stems,
        skip_separation=skip_separation,
    ).model_dump()
    job = Job(
        id=job_id,
        title=_default_job_title(saved_uri),
        status=JobStatus.QUEUED.value,
        progress_pct=0,
        error_message=None,
        source_audio_uri=saved_uri,
        duration_sec=round(duration_sec, 3),
        settings_json=default_settings,
        artifacts_json={},
    )
    db.add(job)
    db.commit()

    enqueue_full_pipeline(job_id)
    return JobCreateResponse(job_id=job_id, status=JobStatus.QUEUED.value)


@app.get(f"{settings.api_prefix}/jobs/{{job_id}}/events")
async def job_events(job_id: str) -> StreamingResponse:
    # Verify job exists immediately before opening SSE stream.
    with SessionLocal() as check_db:
        if check_db.get(Job, job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found.")

    async def event_generator() -> AsyncGenerator[str, None]:
        last_snapshot: tuple[str, int, str | None] | None = None
        while True:
            with SessionLocal() as session:
                job = session.get(Job, job_id)
                if job is None:
                    payload = {"status": JobStatus.FAILED.value, "progress_pct": 0, "error_message": "Job deleted."}
                    yield f"data: {json.dumps(payload)}\n\n"
                    return
                snapshot = (job.status, job.progress_pct, job.error_message)

            if snapshot != last_snapshot:
                payload = {
                    "status": snapshot[0],
                    "progress_pct": snapshot[1],
                    "error_message": snapshot[2],
                }
                yield f"data: {json.dumps(payload)}\n\n"
                last_snapshot = snapshot
            else:
                # Keepalive comment prevents proxy timeouts during long GPU inference.
                yield ": keepalive\n\n"

            if snapshot[0] in TERMINAL_STATUSES:
                return
            await asyncio.sleep(settings.sse_poll_interval_sec)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get(f"{settings.api_prefix}/jobs/{{job_id}}", response_model=JobResponse)
def get_job(job_id: str, db: Session = Depends(get_db)) -> JobResponse:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _serialize_job(job)


@app.patch(f"{settings.api_prefix}/jobs/{{job_id}}", response_model=JobResponse)
def update_job(
    job_id: str,
    payload: JobUpdateRequest,
    db: Session = Depends(get_db),
) -> JobResponse:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    job.title = payload.title
    job.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(job)
    return _serialize_job(job)


@app.delete(f"{settings.api_prefix}/jobs/{{job_id}}")
def delete_job(job_id: str, db: Session = Depends(get_db)) -> dict[str, object]:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    db.delete(job)
    db.commit()
    clear_job_artifacts(get_storage(), job_id)
    return {"deleted": True, "id": job_id}


@app.post(f"{settings.api_prefix}/jobs/{{job_id}}/reprocess", response_model=JobResponse)
def reprocess_job(
    job_id: str,
    payload: ReprocessRequest,
    db: Session = Depends(get_db),
) -> JobResponse:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    try:
        summary = execute_reprocess_score(job_id, payload.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Reprocess failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    db.expire_all()
    refreshed = db.get(Job, job_id)
    assert refreshed is not None
    return _serialize_job(refreshed, reprocess_elapsed_ms=float(summary["elapsed_ms"]))


@app.get(f"{settings.api_prefix}/jobs/{{job_id}}/artifacts/{{artifact_path:path}}")
def get_artifact(job_id: str, artifact_path: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    storage = get_storage()
    try:
        resolved = storage.resolve_local_path(job_id, artifact_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")

    media_types = {
        ".musicxml": "application/vnd.recordare.musicxml+xml",
        ".xml": "application/xml",
        ".json": "application/json",
        ".wav": "audio/wav",
        ".mid": "audio/midi",
        ".pdf": "application/pdf",
    }
    media_type = media_types.get(resolved.suffix.lower(), "application/octet-stream")
    return FileResponse(path=str(resolved), media_type=media_type)


@app.get(f"{settings.api_prefix}/jobs/{{job_id}}/export/{{fmt}}")
def export_artifact(
    job_id: str,
    fmt: Literal["musicxml", "midi", "pdf"],
    db: Session = Depends(get_db),
):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    storage = get_storage()
    stem_base = _safe_export_basename(job)

    if fmt == "musicxml":
        path = storage.resolve_local_path(job_id, "score.musicxml")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="MusicXML score is not ready yet.")
        return FileResponse(
            path=str(path),
            media_type="application/vnd.recordare.musicxml+xml",
            filename=f"{stem_base}.musicxml",
        )

    if fmt == "midi":
        path = storage.resolve_local_path(job_id, "score.mid")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="MIDI file is not ready yet.")
        return FileResponse(
            path=str(path),
            media_type="audio/midi",
            filename=f"{stem_base}.mid",
        )

    # Lazy PDF rendering via MuseScore 4 CLI
    xml_path = storage.resolve_local_path(job_id, "score.musicxml")
    if not xml_path.is_file():
        raise HTTPException(status_code=404, detail="MusicXML score is not ready yet.")
    pdf_path = storage.resolve_local_path(job_id, "score.pdf")
    if not pdf_path.is_file():
        try:
            export_pdf(xml_path, pdf_path)
            artifacts = dict(job.artifacts_json or {})
            artifacts["pdf"] = "score.pdf"
            job.artifacts_json = artifacts
            db.commit()
            storage.sync_to_remote(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"{stem_base}_{stamp}.pdf",
    )
