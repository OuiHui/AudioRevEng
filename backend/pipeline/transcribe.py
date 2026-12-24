"""Stage 2: Polyphonic audio-to-note transcription using basic-pitch (ONNX Runtime)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

# Prevent slow/stalled numba cache writes into read-only site-packages on Windows.
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

from .common import (
    DEFAULT_MIN_STEM_RMS_ABS,
    DEFAULT_MIN_STEM_RMS_RATIO,
    PITCHED_STEMS,
    NoteEvent,
    RawEvents,
    filter_active_stems_by_energy,
)

logger = logging.getLogger(__name__)

DEFAULT_ONSET_THRESHOLD = 0.5
DEFAULT_FRAME_THRESHOLD = 0.3
DEFAULT_MINIMUM_NOTE_LENGTH_MS = 50.0


class StemTranscriber(Protocol):
    """Modular interface for Stage 2 transcription so V2 vocal/piano models can drop in."""

    def transcribe_stem(
        self,
        wav_path: Path,
        onset_threshold: float,
        frame_threshold: float,
        minimum_note_length_ms: float,
        raw_midi_out: Path | None = None,
    ) -> list[NoteEvent]: ...


def _resolve_onnx_model_path() -> str:
    """Explicitly locate basic-pitch's bundled ONNX model so TensorFlow is never required."""
    import basic_pitch  # type: ignore

    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH  # type: ignore

        candidate = Path(str(ICASSP_2022_MODEL_PATH))
        if candidate.suffix == ".onnx" and candidate.is_file():
            return str(candidate)
        onnx_sibling = candidate.with_suffix(".onnx")
        if onnx_sibling.is_file():
            return str(onnx_sibling)
    except Exception:
        pass

    pkg_dir = Path(basic_pitch.__file__).resolve().parent
    onnx_files = list(pkg_dir.rglob("*.onnx"))
    if not onnx_files:
        raise RuntimeError(
            "Could not locate basic-pitch ONNX model weights (*.onnx). "
            "Verify `basic-pitch` and `onnxruntime` are installed without TensorFlow."
        )
    return str(onnx_files[0])


class BasicPitchOnnxTranscriber:
    """Spotify basic-pitch transcriber strictly backed by ONNX Runtime."""

    def __init__(self) -> None:
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        try:
            import onnxruntime  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency 'onnxruntime'. Install `onnxruntime` (do NOT install TensorFlow)."
            ) from exc
        try:
            from basic_pitch.inference import Model  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency 'basic-pitch'. Install backend[ml] "
                "or run inside Dockerfile.worker."
            ) from exc

        model_path = _resolve_onnx_model_path()
        logger.info("Loading basic-pitch ONNX model from %s", model_path)
        self._model = Model(model_path)
        return self._model

    def transcribe_stem(
        self,
        wav_path: Path,
        onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
        frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
        minimum_note_length_ms: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
        raw_midi_out: Path | None = None,
    ) -> list[NoteEvent]:
        from basic_pitch.inference import predict  # type: ignore

        model = self._ensure_model()
        _, midi_data, note_events = predict(
            audio_path=str(wav_path),
            model_or_model_path=model,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=minimum_note_length_ms,
        )

        if raw_midi_out is not None and midi_data is not None:
            raw_midi_out.parent.mkdir(parents=True, exist_ok=True)
            midi_data.write(str(raw_midi_out))

        events: list[NoteEvent] = []
        for event in note_events:
            # basic-pitch yields (start_time_s, end_time_s, pitch_midi, amplitude, pitch_bends)
            start_sec = float(event[0])
            end_sec = float(event[1])
            pitch_midi = int(event[2])
            amplitude = float(event[3])
            if (end_sec - start_sec) * 1000.0 < minimum_note_length_ms:
                continue
            if end_sec <= start_sec:
                continue
            events.append(
                NoteEvent(
                    pitch_midi=pitch_midi,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    amplitude=max(0.0, min(1.0, amplitude)),
                )
            )
        events.sort(key=lambda e: (e.start_sec, e.pitch_midi))
        return events


class TranskunTranscriber:
    """Dedicated PyTorch piano AMT backend wrapping `transkun` (SOTA on MAESTRO)."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device

    def _resolve_device(self) -> str:
        if self.device:
            return self.device
        try:
            import torch  # type: ignore

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def transcribe_stem(
        self,
        wav_path: Path,
        onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
        frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
        minimum_note_length_ms: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
        raw_midi_out: Path | None = None,
    ) -> list[NoteEvent]:
        transkun_bin = shutil.which("transkun")
        if not transkun_bin:
            raise RuntimeError(
                "Missing dependency 'transkun'. Install optional piano AMT extra "
                "(`pip install transkun`) to use the Transkun piano transcriber."
            )

        device = self._resolve_device()
        with tempfile.TemporaryDirectory() as tmp_dir:
            midi_tmp = Path(raw_midi_out) if raw_midi_out is not None else (Path(tmp_dir) / "transkun.mid")
            midi_tmp.parent.mkdir(parents=True, exist_ok=True)
            cmd = [transkun_bin, str(wav_path), str(midi_tmp), "--device", device]
            logger.info("Running Transkun piano AMT: %s", " ".join(cmd))
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not midi_tmp.is_file():
                raise RuntimeError(
                    f"Transkun transcription failed (exit {proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )
            return _load_midi_note_events(midi_tmp, minimum_note_length_ms=minimum_note_length_ms)


class PianoTranscriptionInferenceTranscriber:
    """Dedicated PyTorch piano AMT backend wrapping ByteDance `piano_transcription_inference`.

    Explicitly models sustain pedal and produces crisp velocity + note offsets.
    """

    def __init__(self, device: str | None = None, checkpoint_path: str | None = None) -> None:
        self.device = device
        self.checkpoint_path = checkpoint_path
        self._transcriptor = None

    def _ensure_model(self):
        if self._transcriptor is not None:
            return self._transcriptor
        try:
            import torch  # type: ignore
            from piano_transcription_inference import PianoTranscription  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency 'piano-transcription-inference'. Install optional piano AMT "
                "extra (`pip install piano-transcription-inference`) to use the ByteDance backend."
            ) from exc

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading ByteDance PianoTranscription model on device=%s", device)
        self._transcriptor = PianoTranscription(
            device=device,
            checkpoint_path=self.checkpoint_path,
        )
        return self._transcriptor

    def transcribe_stem(
        self,
        wav_path: Path,
        onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
        frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
        minimum_note_length_ms: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
        raw_midi_out: Path | None = None,
    ) -> list[NoteEvent]:
        model = self._ensure_model()
        from piano_transcription_inference import load_audio, sample_rate  # type: ignore

        audio, _ = load_audio(str(wav_path), sr=sample_rate, mono=True)
        with tempfile.TemporaryDirectory() as tmp_dir:
            midi_tmp = Path(raw_midi_out) if raw_midi_out is not None else (Path(tmp_dir) / "bytedance.mid")
            midi_tmp.parent.mkdir(parents=True, exist_ok=True)
            model.transcribe(audio, str(midi_tmp))
            if not midi_tmp.is_file():
                raise RuntimeError("ByteDance piano transcription produced no MIDI output.")
            return _load_midi_note_events(midi_tmp, minimum_note_length_ms=minimum_note_length_ms)


def _load_midi_note_events(
    midi_path: Path,
    minimum_note_length_ms: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
) -> list[NoteEvent]:
    """Convert a transcribed MIDI file into sorted `NoteEvent` objects."""
    import pretty_midi  # type: ignore

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    events: list[NoteEvent] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            start_sec = float(n.start)
            end_sec = float(n.end)
            if end_sec <= start_sec:
                continue
            if (end_sec - start_sec) * 1000.0 < minimum_note_length_ms:
                continue
            events.append(
                NoteEvent(
                    pitch_midi=int(n.pitch),
                    start_sec=start_sec,
                    end_sec=end_sec,
                    amplitude=max(0.0, min(1.0, float(n.velocity) / 127.0)),
                )
            )
    events.sort(key=lambda e: (e.start_sec, e.pitch_midi))
    return events


def build_transcriber(
    backend: str = "auto",
    is_solo_piano: bool = False,
) -> StemTranscriber:
    """Instantiate the requested Stage 2 transcription backend.

    - `basic_pitch`: Spotify basic-pitch ONNX (default for vocals/bass/mixed stems).
    - `transkun`: Transkun PyTorch piano AMT (must be installed).
    - `bytedance` / `piano_transcription_inference`: ByteDance piano AMT (must be installed).
    - `auto`: prefers Transkun -> ByteDance when `is_solo_piano=True` and installed;
      otherwise falls back cleanly to `BasicPitchOnnxTranscriber`.
    """
    import importlib.util

    norm = (backend or "auto").strip().lower()
    if norm in ("basic_pitch", "basic-pitch"):
        return BasicPitchOnnxTranscriber()
    if norm == "transkun":
        return TranskunTranscriber()
    if norm in ("bytedance", "piano_transcription_inference", "piano-transcription-inference"):
        return PianoTranscriptionInferenceTranscriber()
    if norm == "auto":
        if is_solo_piano:
            if shutil.which("transkun"):
                logger.info("Auto-selected Transkun piano AMT backend for solo piano.")
                return TranskunTranscriber()
            if importlib.util.find_spec("piano_transcription_inference") is not None:
                logger.info("Auto-selected ByteDance piano AMT backend for solo piano.")
                return PianoTranscriptionInferenceTranscriber()
            logger.info(
                "No dedicated piano AMT backend installed (transkun / piano-transcription-inference); "
                "falling back to basic-pitch ONNX."
            )
        return BasicPitchOnnxTranscriber()
    raise ValueError(
        f"Unsupported transcription_backend '{backend}'. "
        "Expected one of: auto, basic_pitch, transkun, bytedance."
    )


def run_transcription(
    job_id: str,
    stem_paths: dict[str, Path],
    job_dir: str | Path,
    active_stems: list[str] | tuple[str, ...] = PITCHED_STEMS,
    onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
    minimum_note_length_ms: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
    save_raw_midi: bool = True,
    transcriber: StemTranscriber | None = None,
    min_stem_rms_ratio: float = DEFAULT_MIN_STEM_RMS_RATIO,
    min_stem_rms_abs: float = DEFAULT_MIN_STEM_RMS_ABS,
    transcription_backend: str = "auto",
    is_solo_piano: bool = False,
) -> RawEvents:
    """Execute Stage 2 on pitched stems (`vocals`, `bass`, `other`) skipping `drums` and silent stems."""
    out_dir = Path(job_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_midi_dir = out_dir / "raw_midi"
    engine = transcriber or build_transcriber(
        backend=transcription_backend,
        is_solo_piano=is_solo_piano,
    )

    gated_stems, silent_stems = filter_active_stems_by_energy(
        stem_paths=stem_paths,
        active_stems=active_stems,
        min_rms_ratio=min_stem_rms_ratio,
        min_rms_abs=min_stem_rms_abs,
    )
    if silent_stems:
        logger.info(
            "Skipping near-silent/bleed stems before basic-pitch: %s (keeping %s)",
            silent_stems,
            gated_stems,
        )

    raw_events = RawEvents(job_id=job_id)
    for stem in PITCHED_STEMS:
        if stem not in gated_stems or stem not in stem_paths:
            raw_events.stems[stem] = []
            continue
        wav_path = Path(stem_paths[stem])
        midi_out = (raw_midi_dir / f"{stem}.mid") if save_raw_midi else None
        logger.info("Transcribing stem '%s' from %s", stem, wav_path)
        events = engine.transcribe_stem(
            wav_path=wav_path,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length_ms=minimum_note_length_ms,
            raw_midi_out=midi_out,
        )
        raw_events.stems[stem] = events

    raw_events.save(out_dir / "raw_events.json")
    return raw_events
