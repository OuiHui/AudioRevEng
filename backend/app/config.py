"""Environment configuration and pipeline defaults."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

BASE_DIR = Path(__file__).resolve().parent.parent


def _parse_origins(raw: str) -> list[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str = "Song-to-Notes API"
    api_prefix: str = "/api/v1"
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            f"sqlite:///{(BASE_DIR / 'song_to_notes.db').as_posix()}",
        )
    )
    redis_url: str = field(
        default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0")
    )
    task_backend: str = field(
        default_factory=lambda: os.getenv("TASK_BACKEND", "local").strip().lower()
    )
    storage_backend: str = field(
        default_factory=lambda: os.getenv("STORAGE_BACKEND", "local").strip().lower()
    )
    artifacts_dir: Path = field(
        default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", str(BASE_DIR / "artifacts"))).resolve()
    )
    mongo_uri: str = field(
        default_factory=lambda: os.getenv("MONGO_URI", "mongodb://localhost:27017")
    )
    mongo_db: str = field(default_factory=lambda: os.getenv("MONGO_DB", "song_to_notes"))
    mongo_bucket: str = field(
        default_factory=lambda: os.getenv("MONGO_BUCKET", "artifacts")
    )
    cors_origins: list[str] = field(
        default_factory=lambda: _parse_origins(
            os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
            )
        )
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_BYTES", str(120 * 1024 * 1024)))
    )
    max_duration_sec: float = 300.0
    sse_poll_interval_sec: float = field(
        default_factory=lambda: float(os.getenv("SSE_POLL_INTERVAL_SEC", "0.5"))
    )


settings = Settings()
settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
