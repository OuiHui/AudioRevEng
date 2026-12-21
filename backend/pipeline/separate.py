"""Stage 1: Audio standardization (ffmpeg) and 4-stem source separation (audio-separator / htdemucs)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .common import (
    DEFAULT_STEMS,
    MAX_DURATION_SEC,
    check_audio_not_silent,
    find_ffmpeg,
    probe_audio_duration,
)

logger = logging.getLogger(__name__)

STANDARD_SAMPLE_RATE = 44100
STANDARD_CHANNELS = 2
HTDEMUCS_MODEL = "htdemucs.yaml"


@dataclass
class SeparationResult:
    input_std_path: Path
    duration_sec: float
    stem_paths: dict[str, Path]


class StemSeparator(Protocol):
    """Modular interface for Stage 1 separation so V2 ensembles can drop in cleanly."""

    def separate(
        self,
        input_std_path: Path,
        stems_dir: Path,
        chunk_duration_sec: int = 90,
    ) -> dict[str, Path]: ...


def standardize_audio(
    input_path: str | Path,
    output_wav_path: str | Path,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> float:
    """Validate and transcode uploaded audio to 44.1 kHz, 32-bit float, stereo WAV.

    Returns the validated duration in seconds.
    """
    src = Path(input_path)
    dst = Path(output_wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    duration_sec = probe_audio_duration(src)
    if duration_sec > max_duration_sec:
        raise ValueError(
            f"Audio duration ({duration_sec:.1f}s) exceeds the MVP limit of {max_duration_sec:.0f}s (5 minutes)."
        )

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vn",
            "-ac",
            str(STANDARD_CHANNELS),
            "-ar",
            str(STANDARD_SAMPLE_RATE),
            "-c:a",
            "pcm_f32le",
            str(dst),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed to standardize '{src.name}': {result.stderr.strip()}"
            )
    else:
        # Pure-Python fallback for WAV/FLAC when ffmpeg is unavailable in local dev
        if src.suffix.lower() not in (".wav", ".flac"):
            raise RuntimeError(
                "ffmpeg is required to decode compressed audio formats such as .mp3. "
                "Install ffmpeg or run inside the Docker worker image."
            )
        _standardize_with_soundfile(src, dst)

    std_duration = probe_audio_duration(dst)
    check_audio_not_silent(dst)
    return std_duration


def _standardize_with_soundfile(src: Path, dst: Path) -> None:
    import numpy as np

    try:
        import soundfile as sf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Neither ffmpeg nor soundfile is available to standardize audio."
        ) from exc

    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]

    if sr != STANDARD_SAMPLE_RATE:
        from scipy.signal import resample_poly  # type: ignore
        from math import gcd

        divisor = gcd(STANDARD_SAMPLE_RATE, sr)
        up = STANDARD_SAMPLE_RATE // divisor
        down = sr // divisor
        data = resample_poly(data, up, down, axis=0).astype(np.float32)

    sf.write(str(dst), data, STANDARD_SAMPLE_RATE, subtype="FLOAT")


class AudioSeparatorEngine:
    """Default MVP Stage 1 engine using audio-separator with htdemucs."""

    def __init__(self, model_filename: str = HTDEMUCS_MODEL) -> None:
        self.model_filename = model_filename

    def separate(
        self,
        input_std_path: Path,
        stems_dir: Path,
        chunk_duration_sec: int = 90,
    ) -> dict[str, Path]:
        try:
            from audio_separator.separator import Separator  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency 'audio-separator'. Install backend[ml] "
                "(e.g. `pip install audio-separator`) or run inside Dockerfile.worker."
            ) from exc

        stems_dir.mkdir(parents=True, exist_ok=True)
        raw_out_dir = stems_dir / "_raw"
        raw_out_dir.mkdir(parents=True, exist_ok=True)

        # Clamp chunk duration between 60 and 120s unless overridden smaller for tests.
        safe_chunk = max(30, min(int(chunk_duration_sec), 120))
        logger.info(
            "Running audio-separator (%s) with chunk_duration=%ss on %s",
            self.model_filename,
            safe_chunk,
            input_std_path,
        )

        separator = Separator(
            output_dir=str(raw_out_dir),
            output_format="WAV",
            chunk_duration=safe_chunk,
            use_autocast=True,
            demucs_params={
                "segment_size": "Default",
                "shifts": 1,
                "overlap": 0.25,
                "segments_enabled": True,
            },
        )
        separator.load_model(model_filename=self.model_filename)
        generated_files = separator.separate(str(input_std_path))

        stem_paths: dict[str, Path] = {}
        for generated in generated_files:
            gen_path = Path(generated)
            if not gen_path.is_absolute():
                gen_path = raw_out_dir / gen_path
            lower_name = gen_path.stem.lower()
            matched_stem = next(
                (stem for stem in DEFAULT_STEMS if f"({stem})" in lower_name or lower_name.endswith(f"_{stem}")),
                None,
            )
            if matched_stem is None:
                continue
            target = stems_dir / f"{matched_stem}.wav"
            shutil.move(str(gen_path), str(target))
            stem_paths[matched_stem] = target

        shutil.rmtree(raw_out_dir, ignore_errors=True)

        missing = [s for s in DEFAULT_STEMS if s not in stem_paths]
        if missing:
            raise RuntimeError(
                f"Source separation finished but expected stems are missing: {missing}"
            )
        return stem_paths


def run_separation(
    input_audio_path: str | Path,
    job_dir: str | Path,
    chunk_duration_sec: int = 90,
    separator: StemSeparator | None = None,
) -> SeparationResult:
    """Execute Stage 1 end-to-end into `artifacts/{job_id}/`."""
    out_dir = Path(job_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_std_path = out_dir / "input_std.wav"
    stems_dir = out_dir / "stems"

    duration_sec = standardize_audio(input_audio_path, input_std_path)
    engine = separator or AudioSeparatorEngine()
    stem_paths = engine.separate(
        input_std_path=input_std_path,
        stems_dir=stems_dir,
        chunk_duration_sec=chunk_duration_sec,
    )
    return SeparationResult(
        input_std_path=input_std_path,
        duration_sec=duration_sec,
        stem_paths=stem_paths,
    )
