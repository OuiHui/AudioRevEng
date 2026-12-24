"""SQLAlchemy ORM models and Pydantic v2 API schemas matching the MVP spec."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import JSON, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    SEPARATING = "SEPARATING"
    TRANSCRIBING = "TRANSCRIBING"
    QUANTIZING = "QUANTIZING"
    ENGRAVING = "ENGRAVING"
    READY = "READY"
    FAILED = "FAILED"


TERMINAL_STATUSES = {JobStatus.READY.value, JobStatus.FAILED.value}


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=JobStatus.QUEUED.value)
    progress_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_audio_uri: Mapped[str] = mapped_column(Text, nullable=False)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    detected_bpm: Mapped[float | None] = mapped_column(Float, nullable=True)
    detected_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    time_signature: Mapped[str | None] = mapped_column(String(16), nullable=True)
    settings_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    artifacts_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class JobSettingsSchema(BaseModel):
    stems: list[Literal["vocals", "bass", "other"]] = Field(
        default_factory=lambda: ["vocals", "bass", "other"]
    )
    quantize_grid: Literal["1/8", "1/16", "1/16_triplets"] = "1/16"
    min_velocity: float = Field(default=0.25, ge=0.05, le=0.95)
    min_duration_ms: float = Field(default=60.0, ge=20.0, le=300.0)
    split_point_midi: int = Field(default=60, ge=36, le=84)
    key_override: str | None = None
    time_signature_override: str | None = None
    preset: str | None = None
    skip_separation: bool = False


class ReprocessRequest(BaseModel):
    quantize_grid: Literal["1/8", "1/16", "1/16_triplets"] = "1/16_triplets"
    min_velocity: float = Field(default=0.25, ge=0.1, le=0.9)
    min_duration_ms: float = Field(default=50.0, ge=30.0, le=150.0)
    split_point_midi: int = Field(default=60, ge=48, le=72)
    stems: list[Literal["vocals", "bass", "other"]] | None = None
    key_override: str | None = None
    time_signature_override: str | None = None

    @field_validator("key_override", "time_signature_override")
    @classmethod
    def _normalize_optional_override(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("stems")
    @classmethod
    def _ensure_non_empty_stems(cls, value):
        if value is not None and len(value) == 0:
            raise ValueError("At least one pitched stem must be enabled.")
        return value


class JobUpdateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Title cannot be empty.")
        return cleaned


class JobCreateResponse(BaseModel):
    job_id: str
    status: str


class JobEventPayload(BaseModel):
    status: str
    progress_pct: int
    error_message: str | None = None


class JobArtifactsUrls(BaseModel):
    stems: dict[str, str] = Field(default_factory=dict)
    raw_events: str | None = None
    beat_grid: str | None = None
    musicxml: str | None = None
    sync_map: str | None = None
    midi: str | None = None
    pdf: str | None = None


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    status: str
    progress_pct: int
    error_message: str | None = None
    filename: str
    duration_sec: float | None = None
    detected_bpm: float | None = None
    detected_key: str | None = None
    key_candidates: list[str] = Field(default_factory=list)
    time_signature: str | None = None
    settings: dict[str, Any]
    artifacts: JobArtifactsUrls
    export_urls: dict[str, str]
    reprocess_elapsed_ms: float | None = None
    created_at: datetime
    updated_at: datetime


class CapabilitiesResponse(BaseModel):
    task_backend: str
    storage_backend: str
    database_dialect: str
    ffmpeg_available: bool
    ffprobe_available: bool
    musescore_available: bool
    audio_separator_available: bool
    basic_pitch_available: bool
    onnxruntime_available: bool
    beat_this_available: bool
    music21_available: bool
    full_pipeline_ready: bool
