"""Shared data contracts, validation, binary discovery, and IO helpers for the pipeline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

DEFAULT_STEMS: tuple[str, ...] = ("vocals", "bass", "other", "drums")
PITCHED_STEMS: tuple[str, ...] = ("vocals", "bass", "other")
SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".flac")
MAX_DURATION_SEC: float = 300.0  # 5 minutes strict MVP cap

DEFAULT_QUANTIZE_GRID = "1/16_triplets"
DEFAULT_MIN_VELOCITY = 0.25
DEFAULT_MIN_DURATION_MS = 50.0
DEFAULT_SPLIT_POINT_MIDI = 60  # C4
DEFAULT_MIN_STEM_RMS_RATIO = 0.05  # Skip stems < 5% (-26 dB) of loudest stem RMS
DEFAULT_MIN_STEM_RMS_ABS = 5e-4  # Absolute near-silence floor (~-66 dBFS)

QuantizeGridKey = Literal["1/8", "1/16", "1/16_triplets"]

QUANTIZE_DIVISORS: dict[str, tuple[int, ...]] = {
    "1/8": (2,),
    "1/16": (4,),
    "1/16_triplets": (4, 3),
}

QUANTIZE_MIN_QL: dict[str, float] = {
    "1/8": 0.5,
    "1/16": 0.25,
    "1/16_triplets": 0.25,
}


def quantize_grid_to_divisors(grid: str) -> tuple[int, ...]:
    """Map UI/API quantization grid identifier to music21 quarterLengthDivisors."""
    normalized = grid.strip().lower()
    if normalized in QUANTIZE_DIVISORS:
        return QUANTIZE_DIVISORS[normalized]
    if normalized in ("1/16 + triplets", "1/16+triplets", "sixteenth_triplets"):
        return QUANTIZE_DIVISORS["1/16_triplets"]
    raise ValueError(
        f"Unsupported quantize_grid '{grid}'. Expected one of: {list(QUANTIZE_DIVISORS)}"
    )


def quantize_grid_min_ql(grid: str) -> float:
    """Minimum allowed note duration (quarter-lengths) for a given quantization grid."""
    normalized = grid.strip().lower()
    if normalized in QUANTIZE_MIN_QL:
        return QUANTIZE_MIN_QL[normalized]
    if normalized in ("1/16 + triplets", "1/16+triplets", "sixteenth_triplets"):
        return QUANTIZE_MIN_QL["1/16_triplets"]
    return 0.25


@dataclass
class NoteEvent:
    pitch_midi: int
    start_sec: float
    end_sec: float
    amplitude: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitch_midi": int(self.pitch_midi),
            "start_sec": round(float(self.start_sec), 6),
            "end_sec": round(float(self.end_sec), 6),
            "amplitude": round(float(self.amplitude), 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NoteEvent:
        return cls(
            pitch_midi=int(data["pitch_midi"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            amplitude=float(data.get("amplitude", 0.7)),
        )


@dataclass
class RawEvents:
    job_id: str
    stems: dict[str, list[NoteEvent]] = field(
        default_factory=lambda: {stem: [] for stem in PITCHED_STEMS}
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "stems": {
                stem: [ev.to_dict() for ev in events]
                for stem, events in self.stems.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RawEvents:
        stems_raw = data.get("stems", {})
        stems = {
            stem: [NoteEvent.from_dict(ev) for ev in stems_raw.get(stem, [])]
            for stem in stems_raw
        }
        for stem in PITCHED_STEMS:
            stems.setdefault(stem, [])
        return cls(job_id=str(data.get("job_id", "")), stems=stems)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> RawEvents:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass
class BeatGrid:
    bpm: float
    time_signature: str
    beats_sec: list[float]
    downbeats_sec: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bpm": round(float(self.bpm), 3),
            "time_signature": self.time_signature,
            "beats_sec": [round(float(t), 6) for t in self.beats_sec],
            "downbeats_sec": [round(float(t), 6) for t in self.downbeats_sec],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BeatGrid:
        return cls(
            bpm=float(data["bpm"]),
            time_signature=str(data.get("time_signature", "4/4")),
            beats_sec=[float(t) for t in data.get("beats_sec", [])],
            downbeats_sec=[float(t) for t in data.get("downbeats_sec", [])],
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> BeatGrid:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass
class SyncPoint:
    measure: int
    beat: float
    time_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "measure": int(self.measure),
            "beat": round(float(self.beat), 4),
            "time_sec": round(float(self.time_sec), 6),
        }


@dataclass
class SyncMap:
    bpm: float
    time_signature: str
    points: list[SyncPoint]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bpm": round(float(self.bpm), 3),
            "time_signature": self.time_signature,
            "points": [pt.to_dict() for pt in self.points],
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


@dataclass
class PipelineSettings:
    stems: list[str] = field(default_factory=lambda: list(PITCHED_STEMS))
    quantize_grid: str = DEFAULT_QUANTIZE_GRID
    min_velocity: float = DEFAULT_MIN_VELOCITY
    min_duration_ms: float = DEFAULT_MIN_DURATION_MS
    split_point_midi: int = DEFAULT_SPLIT_POINT_MIDI
    key_override: str | None = None
    time_signature_override: str | None = None
    preset: str | None = None
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    chunk_duration_sec: int = 90
    skip_separation: bool = False
    transcription_backend: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PipelineSettings:
        if not data:
            return cls()
        skip_separation = bool(data.get("skip_separation", False))
        stems = [s for s in data.get("stems", list(PITCHED_STEMS)) if s in PITCHED_STEMS]
        if skip_separation:
            stems = ["other"]
        elif not stems:
            stems = list(PITCHED_STEMS)
        raw_key = data.get("key_override")
        key_override = str(raw_key).strip() if raw_key is not None and str(raw_key).strip() else None
        raw_ts = data.get("time_signature_override")
        time_signature_override = (
            str(raw_ts).strip() if raw_ts is not None and str(raw_ts).strip() else None
        )
        raw_preset = data.get("preset")
        preset = str(raw_preset).strip() if raw_preset is not None and str(raw_preset).strip() else None
        return cls(
            stems=stems,
            quantize_grid=str(data.get("quantize_grid", DEFAULT_QUANTIZE_GRID)),
            min_velocity=float(data.get("min_velocity", DEFAULT_MIN_VELOCITY)),
            min_duration_ms=float(data.get("min_duration_ms", DEFAULT_MIN_DURATION_MS)),
            split_point_midi=int(data.get("split_point_midi", DEFAULT_SPLIT_POINT_MIDI)),
            key_override=key_override,
            time_signature_override=time_signature_override,
            preset=preset,
            onset_threshold=float(data.get("onset_threshold", 0.5)),
            frame_threshold=float(data.get("frame_threshold", 0.3)),
            chunk_duration_sec=int(data.get("chunk_duration_sec", 90)),
            skip_separation=skip_separation,
            transcription_backend=str(data.get("transcription_backend", "auto")).strip() or "auto",
        )


def find_ffmpeg() -> str | None:
    """Locate ffmpeg binary from env, PATH, or optional imageio-ffmpeg package."""
    explicit = os.getenv("FFMPEG_BIN")
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ensure_ffmpeg_on_path() -> str | None:
    """Ensure a callable `ffmpeg` executable is on PATH, shimming imageio-ffmpeg if needed."""
    existing = shutil.which("ffmpeg")
    if existing:
        return existing

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None

    ffmpeg_path = Path(ffmpeg)
    target_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    shim_dir = Path(tempfile.gettempdir()) / "song_to_notes_bin"
    shim_path = shim_dir / target_name

    try:
        shim_dir.mkdir(parents=True, exist_ok=True)
        src_size = ffmpeg_path.stat().st_size
        if not shim_path.is_file() or shim_path.stat().st_size != src_size:
            if shim_path.exists() or shim_path.is_symlink():
                shim_path.unlink()
            if os.name == "nt":
                try:
                    os.link(ffmpeg_path, shim_path)
                except OSError:
                    shutil.copy2(ffmpeg_path, shim_path)
            else:
                os.symlink(ffmpeg_path, shim_path)
        shim_dir_str = str(shim_dir)
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if shim_dir_str not in path_parts:
            os.environ["PATH"] = os.pathsep.join([shim_dir_str, *path_parts])
        return shutil.which("ffmpeg") or str(shim_path)
    except OSError:
        return str(ffmpeg_path)


def find_ffprobe() -> str | None:
    """Locate ffprobe binary from env or PATH."""
    explicit = os.getenv("FFPROBE_BIN")
    if explicit and Path(explicit).is_file():
        return explicit
    return shutil.which("ffprobe")


def find_musescore() -> str | None:
    """Locate MuseScore 4 CLI binary across Linux, macOS, and Windows."""
    explicit = os.getenv("MUSESCORE_BIN")
    if explicit and Path(explicit).is_file():
        return explicit
    for candidate in ("mscore", "musescore4", "musescore", "MuseScore4"):
        found = shutil.which(candidate)
        if found:
            return found
    common_paths = [
        Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"),
        Path(r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe"),
        Path(r"C:\Program Files (x86)\MuseScore 4\bin\MuseScore4.exe"),
        Path("/Applications/MuseScore 4.app/Contents/MacOS/mscore"),
        Path("/usr/bin/mscore"),
        Path("/usr/local/bin/mscore"),
    ]
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        common_paths.extend(
            [
                Path(local_app_data) / "Programs" / "MuseScore 4" / "bin" / "MuseScore4.exe",
                Path(local_app_data) / "Programs" / "MuseScore 3" / "bin" / "MuseScore3.exe",
            ]
        )
    for path in common_paths:
        if path.is_file():
            return str(path)
    return None


def validate_audio_extension(filename: str) -> str:
    """Validate audio file extension against MVP allowlist."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_AUDIO_EXTENSIONS)
        raise ValueError(f"Unsupported audio format '{ext or 'unknown'}'. Allowed: {allowed}")
    return ext


def probe_audio_duration(audio_path: str | Path) -> float:
    """Return audio duration in seconds using ffprobe, soundfile, or stdlib wave."""
    path = Path(audio_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Audio file is missing or empty: {path}")

    ffprobe = find_ffprobe()
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0 and result.stdout.strip():
            try:
                duration = float(result.stdout.strip())
                if duration > 0:
                    return duration
            except ValueError:
                pass

    # Fallback: soundfile handles WAV/FLAC (and MP3 on modern libsndfile)
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(path))
        if info.duration and info.duration > 0:
            return float(info.duration)
    except Exception:
        pass

    # Fallback: stdlib wave for PCM WAV
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0 and frames > 0:
                    return frames / float(rate)
        except Exception as exc:
            raise ValueError(f"Corrupt or unreadable WAV file: {path}") from exc

    # Last fallback: ffmpeg stderr duration parse
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-i", str(path), "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stderr.splitlines():
            if "Duration:" in line:
                part = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
                if part and part != "N/A":
                    h, m, s = part.split(":")
                    duration = int(h) * 3600 + int(m) * 60 + float(s)
                    if duration > 0:
                        return duration

    raise ValueError(
        f"Unable to decode or determine duration for '{path.name}'. "
        "Ensure the file is a valid audio recording (or install ffmpeg/ffprobe)."
    )


def compute_audio_rms(wav_path: str | Path) -> float:
    """Return mono-equivalent RMS energy of a WAV file (0.0 if empty/unreadable)."""
    import numpy as np

    path = Path(wav_path)
    try:
        import soundfile as sf  # type: ignore

        data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        with wave.open(str(path), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            sample_width = wf.getsampwidth()
            if sample_width == 2:
                data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sample_width == 4:
                data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))


def filter_active_stems_by_energy(
    stem_paths: dict[str, Path],
    active_stems: list[str] | tuple[str, ...],
    min_rms_ratio: float = DEFAULT_MIN_STEM_RMS_RATIO,
    min_rms_abs: float = DEFAULT_MIN_STEM_RMS_ABS,
) -> tuple[list[str], list[str]]:
    """Drop near-silent/bleed stems before transcription or engraving.

    `basic-pitch` normalizes CQT loudness per file, so silence or Demucs bleed
    (-30 dB to -60 dB below the main stem) would otherwise produce phantom notes.
    Only gates stems whose WAV file actually exists on disk.

    Returns `(kept_stems, silent_stems)`.
    """
    rms_by_stem: dict[str, float] = {}
    for stem, wav_path in stem_paths.items():
        path = Path(wav_path)
        if not path.is_file():
            continue
        try:
            rms_by_stem[stem] = compute_audio_rms(path)
        except Exception:
            continue

    if not rms_by_stem:
        return list(active_stems), []

    max_rms = max(rms_by_stem.values())
    if max_rms <= 0.0:
        return list(active_stems), []

    kept: list[str] = []
    silent: list[str] = []
    for stem in active_stems:
        if stem not in rms_by_stem:
            kept.append(stem)
            continue
        rms = rms_by_stem[stem]
        if rms < min_rms_abs or (rms / max_rms) < min_rms_ratio:
            silent.append(stem)
        else:
            kept.append(stem)

    # Safety fallback: never drop every active stem.
    if not kept:
        return list(active_stems), []
    return kept, silent


def check_audio_not_silent(wav_path: str | Path, min_rms: float = 1e-5) -> float:
    """Return RMS energy of a WAV file and raise ValueError if completely silent."""
    rms = compute_audio_rms(wav_path)
    if rms == 0.0:
        path = Path(wav_path)
        if path.stat().st_size == 0:
            raise ValueError("Audio file contains zero samples.")
    if rms < min_rms:
        raise ValueError(
            f"Audio appears to be silent (RMS={rms:.2e} < {min_rms:.2e}). "
            "Upload a track with audible musical content."
        )
    return rms
