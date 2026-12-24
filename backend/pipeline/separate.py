"""Stage 1: Audio standardization (ffmpeg) and 4-stem source separation (audio-separator / htdemucs)."""

from __future__ import annotations

import contextlib
import logging
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .common import (
    DEFAULT_STEMS,
    MAX_DURATION_SEC,
    check_audio_not_silent,
    compute_audio_rms,
    ensure_ffmpeg_on_path,
    find_ffmpeg,
    find_ffprobe,
    probe_audio_duration,
)

logger = logging.getLogger(__name__)
_DEMUCS_PROGRESS_LOCK = threading.Lock()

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
            "-af",
            "highpass=f=28",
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


@contextlib.contextmanager
def _demucs_progress_hook(
    total_duration_sec: float,
    progress_callback: Callable[[float], None] | None,
):
    """Temporarily wrap demucs_separator.apply_model to emit live segment progress."""
    if progress_callback is None or total_duration_sec <= 0:
        yield
        return

    try:
        from audio_separator.separator.architectures import demucs_separator as demucs_mod  # type: ignore
    except ImportError:
        yield
        return

    orig_apply_model = getattr(demucs_mod, "apply_model", None)
    if orig_apply_model is None:
        yield
        return

    completed_sec = 0.0
    chunk_index = 0
    last_reported = -1.0

    def emit(fraction: float) -> None:
        nonlocal last_reported
        clamped = max(0.0, min(1.0, fraction))
        if clamped > last_reported:
            last_reported = clamped
            try:
                progress_callback(clamped)
            except Exception:
                logger.debug("Separation progress callback failed", exc_info=True)

    def wrapped_apply_model(model, mix, *args, **kwargs):
        nonlocal completed_sec, chunk_index
        chunk_index += 1
        sample_rate = float(getattr(model, "samplerate", STANDARD_SAMPLE_RATE) or STANDARD_SAMPLE_RATE)
        chunk_sec = float(mix.shape[-1]) / sample_rate if hasattr(mix, "shape") else 0.0
        base_sec = completed_sec
        chunk_id = chunk_index
        orig_set_progress = kwargs.get("set_progress_bar")

        def on_segment_progress(base: float, rel: float) -> None:
            # apply_model reports rel in (0, 0.8] across segments of the current chunk.
            chunk_frac = max(0.0, min(1.0, float(rel) / 0.8))
            global_frac = (base_sec + chunk_sec * chunk_frac) / total_duration_sec
            logger.info(
                "Demucs chunk %d progress: %d%% (overall %d%%)",
                chunk_id,
                int(round(chunk_frac * 100)),
                int(round(max(0.0, min(1.0, global_frac)) * 100)),
            )
            emit(global_frac)
            if orig_set_progress is not None:
                orig_set_progress(base, rel)

        kwargs["set_progress_bar"] = on_segment_progress
        try:
            return orig_apply_model(model, mix, *args, **kwargs)
        finally:
            completed_sec += chunk_sec
            emit(completed_sec / total_duration_sec)

    with _DEMUCS_PROGRESS_LOCK:
        demucs_mod.apply_model = wrapped_apply_model
        try:
            yield
        finally:
            demucs_mod.apply_model = orig_apply_model


def _cuda_info() -> tuple[bool, int]:
    """Return (has_cuda, compute_capability_major) for device 0."""
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return False, 0
        try:
            major, _minor = torch.cuda.get_device_capability(0)
            return True, int(major)
        except Exception:
            return True, 0
    except ImportError:
        return False, 0


def _should_use_autocast(has_cuda: bool, compute_major: int) -> bool:
    """Only enable PyTorch autocast on Tensor Core GPUs (Volta+ / sm_70+).

    CPU autocast defaults to bfloat16, which is >100x slower on AVX2-only CPUs,
    and pre-Volta GPUs (e.g. Maxwell GTX 980 / sm_52) lack Tensor Cores.
    """
    return has_cuda and compute_major >= 7


def _demucs_params_for_device(has_cuda: bool) -> dict[str, object]:
    """Tune Demucs inference parameters for GPU quality vs CPU latency."""
    if has_cuda:
        return {
            "segment_size": "Default",
            "shifts": 1,
            "overlap": 0.25,
            "segments_enabled": True,
        }
    # CPU fast defaults: skip random shift padding and lower segment overlap (1.33x -> 1.11x work).
    return {
        "segment_size": "Default",
        "shifts": 0,
        "overlap": 0.1,
        "segments_enabled": True,
    }


class AudioSeparatorEngine:
    """Default MVP Stage 1 engine using audio-separator with htdemucs."""

    def __init__(self, model_filename: str = HTDEMUCS_MODEL) -> None:
        self.model_filename = model_filename

    def separate(
        self,
        input_std_path: Path,
        stems_dir: Path,
        chunk_duration_sec: int = 90,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, Path]:
        ffmpeg_bin = ensure_ffmpeg_on_path()
        if not ffmpeg_bin:
            raise RuntimeError(
                "ffmpeg is required by audio-separator but was not found on PATH and "
                "imageio-ffmpeg is unavailable. Install ffmpeg or `pip install imageio-ffmpeg`."
            )
        try:
            from pydub import AudioSegment  # type: ignore

            AudioSegment.converter = ffmpeg_bin
        except ImportError:
            pass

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
        input_duration_sec = probe_audio_duration(input_std_path)
        separator_input_path = input_std_path

        # audio-separator's AudioChunker uses pydub.AudioSegment.from_file(), which falls
        # back to ffprobe for 32-bit float WAVs. If ffprobe is missing and chunking will
        # trigger, provide a PCM_16 copy so pydub reads it via stdlib wave.
        if find_ffprobe() is None and input_duration_sec > safe_chunk:
            import soundfile as sf  # type: ignore

            pcm16_path = raw_out_dir / "_input_pcm16.wav"
            data, sr = sf.read(str(input_std_path), dtype="float32", always_2d=True)
            sf.write(str(pcm16_path), data, sr, subtype="PCM_16")
            separator_input_path = pcm16_path

        has_cuda, compute_major = _cuda_info()
        use_autocast = _should_use_autocast(has_cuda, compute_major)
        demucs_params = _demucs_params_for_device(has_cuda)

        if not has_cuda:
            logger.info(
                "Running %s on CPU (no CUDA GPU detected); using fp32 (autocast disabled), "
                "shifts=%s, overlap=%s for %.1fs of audio.",
                self.model_filename,
                demucs_params["shifts"],
                demucs_params["overlap"],
                input_duration_sec,
            )
        elif not use_autocast:
            logger.info(
                "Running %s on CUDA sm_%d.x without autocast (no Tensor Cores detected).",
                self.model_filename,
                compute_major,
            )

        logger.info(
            "Running audio-separator (%s) with chunk_duration=%ss, use_autocast=%s, "
            "demucs_params=%s on %s",
            self.model_filename,
            safe_chunk,
            use_autocast,
            demucs_params,
            separator_input_path,
        )

        separator = Separator(
            output_dir=str(raw_out_dir),
            output_format="WAV",
            chunk_duration=safe_chunk,
            use_autocast=use_autocast,
            demucs_params=demucs_params,
        )
        separator.load_model(model_filename=self.model_filename)
        with _demucs_progress_hook(input_duration_sec, progress_callback):
            generated_files = separator.separate(str(separator_input_path))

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


def detect_solo_instrument_bypass(
    input_std_path: str | Path,
    stem_paths: dict[str, Path],
    vocals_max_ratio: float = 0.015,
    drums_max_ratio: float = 0.02,
    min_other_ratio: float = 0.80,
) -> bool:
    """Detect solo-instrument recordings (e.g. solo piano) after separation.

    When `vocals` and `drums` contain near-zero energy and `other` holds nearly the
    entire signal, transcribing directly from `input_std.wav` avoids Demucs bass-bleed
    loss (typically ~5-10% RMS on solo piano) and high-harmonic smearing.
    """
    in_path = Path(input_std_path)
    other_path = stem_paths.get("other")
    if not in_path.is_file() or other_path is None or not Path(other_path).is_file():
        return False

    try:
        in_rms = compute_audio_rms(in_path)
        if in_rms <= 1e-5:
            return False
        other_rms = compute_audio_rms(other_path)
        vocals_rms = compute_audio_rms(stem_paths["vocals"]) if "vocals" in stem_paths and Path(stem_paths["vocals"]).is_file() else 0.0
        drums_rms = compute_audio_rms(stem_paths["drums"]) if "drums" in stem_paths and Path(stem_paths["drums"]).is_file() else 0.0
    except Exception:
        logger.debug("Solo-instrument bypass RMS probe failed", exc_info=True)
        return False

    other_ratio = other_rms / in_rms
    vocals_ratio = vocals_rms / in_rms
    drums_ratio = drums_rms / in_rms
    is_solo = (
        other_ratio >= min_other_ratio
        and vocals_ratio < vocals_max_ratio
        and drums_ratio < drums_max_ratio
    )
    if is_solo:
        logger.info(
            "Detected solo-instrument mix (other=%.1f%%, vocals=%.2f%%, drums=%.2f%% of input RMS); "
            "using full standardized mix for transcription to avoid Demucs bleed.",
            other_ratio * 100.0,
            vocals_ratio * 100.0,
            drums_ratio * 100.0,
        )
    return is_solo


def run_separation(
    input_audio_path: str | Path,
    job_dir: str | Path,
    chunk_duration_sec: int = 90,
    separator: StemSeparator | None = None,
    progress_callback: Callable[[float], None] | None = None,
    skip_separation: bool = False,
) -> SeparationResult:
    """Execute Stage 1 end-to-end into `artifacts/{job_id}/`.

    When `skip_separation=True`, skips `htdemucs` and copies `input_std.wav` directly to
    `stems/other.wav` for solo-instrument or pre-isolated tracks.
    """
    out_dir = Path(job_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_std_path = out_dir / "input_std.wav"
    stems_dir = out_dir / "stems"

    duration_sec = standardize_audio(input_audio_path, input_std_path)
    if skip_separation:
        stems_dir.mkdir(parents=True, exist_ok=True)
        other_path = stems_dir / "other.wav"
        shutil.copy2(str(input_std_path), str(other_path))
        logger.info(
            "Skipping source separation; using standardized audio directly at %s",
            other_path,
        )
        if progress_callback is not None:
            progress_callback(1.0)
        return SeparationResult(
            input_std_path=input_std_path,
            duration_sec=duration_sec,
            stem_paths={"other": other_path},
        )

    engine = separator or AudioSeparatorEngine()
    if isinstance(engine, AudioSeparatorEngine):
        stem_paths = engine.separate(
            input_std_path=input_std_path,
            stems_dir=stems_dir,
            chunk_duration_sec=chunk_duration_sec,
            progress_callback=progress_callback,
        )
    else:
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
