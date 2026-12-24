"""Celery worker tasks (`full_pipeline`, `reprocess_score`) with local-thread dev mode."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings
from .db import SessionLocal, init_db
from .models import Job, JobStatus
from .storage import get_storage
from pipeline.cli import run_reprocess
from pipeline.common import DEFAULT_STEMS, PipelineSettings
from pipeline.quantize import run_beat_tracking
from pipeline.separate import detect_solo_instrument_bypass, run_separation
from pipeline.transcribe import run_transcription

logger = logging.getLogger(__name__)

# Configure Celery lazily so local dev mode never requires a running Redis broker.
celery_app = None
try:
    from celery import Celery  # type: ignore

    celery_app = Celery(
        "song_to_notes",
        broker=settings.redis_url,
        backend=settings.redis_url,
    )
    celery_app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_track_started=True,
        worker_prefetch_multiplier=1,
        task_acks_late=True,
    )
except ImportError:
    celery_app = None


def select_initial_preset(
    raw_events: dict[str, list[dict[str, Any]]],
    detected_bpm: float,
    duration_sec: float,
) -> dict[str, Any]:
    """Choose an initial quantization/filter preset from time-domain onset density and BPM.

    Uses 40 ms onset-cluster rate alongside BPM so half/double-time beat tracking never
    misclassifies a slow solo piano piece as dense dance/pop.
    """
    all_notes = [n for stem, evs in raw_events.items() if stem != "drums" for n in evs]
    strong = sorted(
        (n for n in all_notes if float(n.get("amplitude", 0.0)) >= 0.25),
        key=lambda x: float(x.get("start_sec", 0.0)),
    )

    clusters: list[float] = []
    for n in strong:
        t = float(n.get("start_sec", 0.0))
        if not clusters or (t - clusters[-1]) > 0.04:
            clusters.append(t)

    attacks_per_sec = len(clusters) / max(float(duration_sec), 1.0)
    other_share = len(raw_events.get("other", [])) / max(len(all_notes), 1)

    # 1. Slow / sparse solo instrument -> Ballad / Solo Piano
    if (detected_bpm <= 85.0 or attacks_per_sec < 2.2) and attacks_per_sec < 2.8 and other_share >= 0.80:
        return {
            "preset": "ballad_solo_piano",
            "quantize_grid": "1/8",
            "min_velocity": 0.35,
            "min_duration_ms": 120.0,
        }

    # 2. Fallback to clean Standard (1/16) rather than 1/16_triplets to avoid spurious tuplets.
    return {
        "preset": "standard",
        "quantize_grid": "1/16",
        "min_velocity": 0.25,
        "min_duration_ms": 60.0,
    }


def _update_job(
    job_id: str,
    *,
    status: JobStatus | None = None,
    progress_pct: int | None = None,
    error_message: str | None = None,
    duration_sec: float | None = None,
    detected_bpm: float | None = None,
    detected_key: str | None = None,
    time_signature: str | None = None,
    artifacts_json: dict[str, Any] | None = None,
    settings_json: dict[str, Any] | None = None,
) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None:
            logger.warning("Job %s vanished before status update.", job_id)
            return
        if status is not None:
            job.status = status.value
        if progress_pct is not None:
            job.progress_pct = progress_pct
        if error_message is not None:
            job.error_message = error_message
        if duration_sec is not None:
            job.duration_sec = duration_sec
        if detected_bpm is not None:
            job.detected_bpm = detected_bpm
        if detected_key is not None:
            job.detected_key = detected_key
        if time_signature is not None:
            job.time_signature = time_signature
        if artifacts_json is not None:
            job.artifacts_json = artifacts_json
        if settings_json is not None:
            job.settings_json = settings_json
        job.updated_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()


def _resolve_job_title(job: Job, source_audio_path: Path) -> str:
    if job.title and job.title.strip():
        return job.title.strip()
    return (
        source_audio_path.stem.removeprefix("source_")
        .replace("_", " ")
        .replace("-", " ")
        .strip()
        or "Song-to-Notes Transcription"
    )


def execute_full_pipeline(job_id: str) -> dict[str, Any]:
    """Run Stages 1 -> 5 (lazy PDF by default) and persist progress updates in the DB."""
    init_db()
    storage = get_storage()
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None:
            raise ValueError(f"Job '{job_id}' not found.")
        source_audio_path = Path(job.source_audio_uri)
        pipeline_settings = PipelineSettings.from_dict(job.settings_json)
        title = _resolve_job_title(job, source_audio_path)
    finally:
        db.close()

    job_dir = storage.job_dir(job_id)
    artifacts: dict[str, Any] = {"stems": {}}

    try:
        # Stage 1: Standardization & Source Separation
        _update_job(job_id, status=JobStatus.SEPARATING, progress_pct=10, error_message="")
        last_sep_pct = 10

        def _on_sep_progress(fraction: float) -> None:
            nonlocal last_sep_pct
            pct = 10 + int(round(max(0.0, min(1.0, fraction)) * 24))
            if pct > last_sep_pct:
                last_sep_pct = pct
                _update_job(job_id, status=JobStatus.SEPARATING, progress_pct=pct)

        sep_result = run_separation(
            input_audio_path=source_audio_path,
            job_dir=job_dir,
            chunk_duration_sec=pipeline_settings.chunk_duration_sec,
            progress_callback=_on_sep_progress,
            skip_separation=pipeline_settings.skip_separation,
        )
        artifacts["stems"] = {
            stem: f"stems/{stem}.wav"
            for stem in DEFAULT_STEMS
            if (job_dir / "stems" / f"{stem}.wav").is_file()
        }
        _update_job(
            job_id,
            progress_pct=35,
            duration_sec=sep_result.duration_sec,
            artifacts_json=artifacts,
        )

        # Stage 2: Polyphonic Transcription (basic-pitch ONNX)
        # If separation revealed a solo instrument (near-zero vocals & drums), transcribe
        # directly from input_std.wav to avoid Demucs bass-bleed and transient smearing.
        tx_stem_paths = sep_result.stem_paths
        tx_active_stems = list(pipeline_settings.stems)
        is_solo_piano = pipeline_settings.skip_separation
        if not pipeline_settings.skip_separation and detect_solo_instrument_bypass(
            sep_result.input_std_path, sep_result.stem_paths
        ):
            tx_stem_paths = {"other": sep_result.input_std_path}
            tx_active_stems = ["other"]
            pipeline_settings.stems = ["other"]
            artifacts["solo_bypass_applied"] = True
            is_solo_piano = True

        _update_job(job_id, status=JobStatus.TRANSCRIBING, progress_pct=40)
        raw_events = run_transcription(
            job_id=job_id,
            stem_paths=tx_stem_paths,
            job_dir=job_dir,
            active_stems=tx_active_stems,
            onset_threshold=pipeline_settings.onset_threshold,
            frame_threshold=pipeline_settings.frame_threshold,
            minimum_note_length_ms=pipeline_settings.min_duration_ms,
            transcription_backend=pipeline_settings.transcription_backend,
            is_solo_piano=is_solo_piano,
        )
        artifacts["raw_events"] = "raw_events.json"
        _update_job(job_id, progress_pct=65, artifacts_json=artifacts)

        # Stage 3: Beat tracking & metric quantization
        _update_job(job_id, status=JobStatus.QUANTIZING, progress_pct=70)
        beat_grid = run_beat_tracking(
            full_mix_wav_path=sep_result.input_std_path,
            job_dir=job_dir,
            fallback_duration_sec=sep_result.duration_sec,
        )
        artifacts["beat_grid"] = "beat_grid.json"

        # Auto-select initial engraving preset when upload did not specify one explicitly.
        if not pipeline_settings.preset:
            raw_dict = raw_events.to_dict().get("stems", {})
            chosen = select_initial_preset(
                raw_events=raw_dict,
                detected_bpm=beat_grid.bpm,
                duration_sec=sep_result.duration_sec,
            )
            pipeline_settings.preset = str(chosen["preset"])
            pipeline_settings.quantize_grid = str(chosen["quantize_grid"])
            pipeline_settings.min_velocity = float(chosen["min_velocity"])
            pipeline_settings.min_duration_ms = float(chosen["min_duration_ms"])
            logger.info(
                "Auto-selected initial preset '%s' for job %s (grid=%s, min_v=%.2f, min_d=%.0fms)",
                pipeline_settings.preset,
                job_id,
                pipeline_settings.quantize_grid,
                pipeline_settings.min_velocity,
                pipeline_settings.min_duration_ms,
            )

        _update_job(
            job_id,
            progress_pct=82,
            detected_bpm=beat_grid.bpm,
            time_signature=beat_grid.time_signature,
            settings_json=pipeline_settings.to_dict(),
            artifacts_json=artifacts,
        )

        # Stage 4 + Stage 5 (MIDI; PDF rendered lazily on first export request)
        _update_job(job_id, status=JobStatus.ENGRAVING, progress_pct=88)
        summary = run_reprocess(
            job_dir=job_dir,
            settings=pipeline_settings,
            title=title,
            generate_pdf=False,
        )
        artifacts["musicxml"] = "score.musicxml"
        artifacts["sync_map"] = "sync_map.json"
        artifacts["midi"] = "score.mid"
        artifacts["key_candidates"] = list(summary.get("key_candidates") or [])
        artifacts.pop("pdf", None)

        storage.sync_to_remote(job_id)

        _update_job(
            job_id,
            status=JobStatus.READY,
            progress_pct=100,
            error_message=None,
            detected_bpm=float(summary["detected_bpm"]),
            detected_key=str(summary["detected_key"]),
            time_signature=str(summary["time_signature"]),
            artifacts_json=artifacts,
        )
        return summary
    except Exception as exc:
        logger.exception("Pipeline failed for job %s", job_id)
        _update_job(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(exc),
        )
        raise


def execute_reprocess_score(job_id: str, new_settings: dict[str, Any]) -> dict[str, Any]:
    """Fast CPU-only regeneration from cached `raw_events.json` and `beat_grid.json`."""
    init_db()
    storage = get_storage()
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None:
            raise ValueError(f"Job '{job_id}' not found.")
        merged = dict(job.settings_json or {})
        for key, value in new_settings.items():
            if key in ("key_override", "time_signature_override"):
                cleaned = str(value).strip() if value is not None else ""
                merged[key] = cleaned or None
            elif key == "preset":
                cleaned = str(value).strip() if value is not None else ""
                merged["preset"] = cleaned or None
            elif value is not None:
                merged[key] = value
        # Clear stale auto-preset label when user explicitly tweaks parameters without naming a preset.
        if "preset" not in new_settings:
            merged["preset"] = None
        pipeline_settings = PipelineSettings.from_dict(merged)
        source_path = Path(job.source_audio_uri)
        title = _resolve_job_title(job, source_path)
        artifacts = dict(job.artifacts_json or {})
    finally:
        db.close()

    job_dir = storage.job_dir(job_id)
    if not (job_dir / "raw_events.json").is_file() or not (job_dir / "beat_grid.json").is_file():
        raise FileNotFoundError(
            "Cached raw_events.json or beat_grid.json is missing for this job; re-upload the track."
        )

    summary = run_reprocess(
        job_dir=job_dir,
        settings=pipeline_settings,
        title=title,
        generate_pdf=False,
    )
    artifacts["musicxml"] = "score.musicxml"
    artifacts["sync_map"] = "sync_map.json"
    artifacts["midi"] = "score.mid"
    artifacts["key_candidates"] = list(summary.get("key_candidates") or [])
    artifacts.pop("pdf", None)
    storage.sync_to_remote(job_id)

    _update_job(
        job_id,
        status=JobStatus.READY,
        progress_pct=100,
        error_message=None,
        detected_bpm=float(summary["detected_bpm"]),
        detected_key=str(summary["detected_key"]),
        time_signature=str(summary["time_signature"]),
        settings_json=pipeline_settings.to_dict(),
        artifacts_json=artifacts,
    )
    return summary


if celery_app is not None:

    @celery_app.task(name="song_to_notes.full_pipeline", bind=True)
    def full_pipeline(self, job_id: str) -> dict[str, Any]:
        return execute_full_pipeline(job_id)

    @celery_app.task(name="song_to_notes.reprocess_score", bind=True)
    def reprocess_score(self, job_id: str, new_settings: dict[str, Any]) -> dict[str, Any]:
        return execute_reprocess_score(job_id, new_settings)


def enqueue_full_pipeline(job_id: str) -> None:
    """Dispatch `full_pipeline` via Celery+Redis or local background thread."""
    if settings.task_backend == "celery" and celery_app is not None:
        full_pipeline.delay(job_id)  # type: ignore[name-defined]
        return

    thread = threading.Thread(
        target=_safe_local_run,
        args=(job_id,),
        daemon=True,
        name=f"pipeline-{job_id[:8]}",
    )
    thread.start()


def _safe_local_run(job_id: str) -> None:
    try:
        execute_full_pipeline(job_id)
    except Exception:
        # Failure is already persisted onto the job record by execute_full_pipeline.
        pass
