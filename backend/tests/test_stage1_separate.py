"""Stage 1 tests: audio standardization, MP3 decoding, soundfile fallback, and separation hooks."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pipeline.common import probe_audio_duration
from pipeline.separate import (
    STANDARD_CHANNELS,
    STANDARD_SAMPLE_RATE,
    AudioSeparatorEngine,
    _demucs_progress_hook,
    _standardize_with_soundfile,
    standardize_audio,
)
from tests.conftest import write_test_mp3, write_test_wav


def test_standardize_mp3_produces_44k_stereo_float_wav(tmp_path: Path):
    mp3_path = write_test_mp3(tmp_path / "tone.mp3", duration_sec=1.5, amplitude=0.3, freq_hz=440.0)
    out_wav = tmp_path / "input_std.wav"

    duration = standardize_audio(mp3_path, out_wav, max_duration_sec=300.0)
    assert out_wav.is_file()
    assert math.isclose(duration, 1.5, abs_tol=0.15)

    info = sf.info(str(out_wav))
    assert info.samplerate == STANDARD_SAMPLE_RATE
    assert info.channels == STANDARD_CHANNELS
    assert info.subtype == "FLOAT"


def test_standardize_with_soundfile_upmixes_downmixes_and_resamples(tmp_path: Path):
    # 1. Mono 22.05 kHz -> Stereo 44.1 kHz FLOAT
    sr_in = 22050
    t = np.linspace(0, 0.5, int(sr_in * 0.5), endpoint=False, dtype=np.float32)
    mono = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    mono_path = tmp_path / "mono_22k.wav"
    sf.write(str(mono_path), mono, sr_in, subtype="PCM_16")

    out_mono = tmp_path / "std_from_mono.wav"
    _standardize_with_soundfile(mono_path, out_mono)
    info = sf.info(str(out_mono))
    assert info.samplerate == STANDARD_SAMPLE_RATE
    assert info.channels == 2
    assert info.subtype == "FLOAT"
    data, _ = sf.read(str(out_mono), dtype="float32")
    assert np.allclose(data[:, 0], data[:, 1], atol=1e-5)

    # 2. Quadraphonic (4ch) 44.1 kHz -> Stereo 2ch
    quad = np.stack([mono, -mono, mono * 0.5, mono * 0.25], axis=1)
    quad_path = tmp_path / "quad.wav"
    sf.write(str(quad_path), quad, STANDARD_SAMPLE_RATE, subtype="PCM_16")
    out_quad = tmp_path / "std_from_quad.wav"
    _standardize_with_soundfile(quad_path, out_quad)
    assert sf.info(str(out_quad)).channels == 2


def test_standardize_mp3_without_ffmpeg_raises_clear_error(tmp_path: Path, monkeypatch):
    fake_mp3 = tmp_path / "song.mp3"
    fake_mp3.write_bytes(b"ID3" + b"\x00" * 64)
    monkeypatch.setattr("pipeline.separate.find_ffmpeg", lambda: None)
    monkeypatch.setattr("pipeline.separate.probe_audio_duration", lambda _p: 2.0)

    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        standardize_audio(fake_mp3, tmp_path / "out.wav")


def test_audio_separator_chunking_pcm16_fallback_and_missing_stem_error(tmp_path: Path, monkeypatch):
    captured: dict[str, object] = {}

    class FakeSeparatorIncomplete:
        def __init__(self, **kwargs):
            self.output_dir = Path(kwargs["output_dir"])

        def load_model(self, model_filename):
            captured["model_filename"] = model_filename

        def separate(self, input_path):
            captured["input_path"] = Path(input_path)
            # Verify PCM_16 copy was created because ffprobe is missing & duration > chunk_duration.
            info = sf.info(str(input_path))
            captured["input_subtype"] = info.subtype
            # Deliberately omit 'drums' to verify missing-stem validation.
            paths = []
            for stem in ("vocals", "bass", "other"):
                p = self.output_dir / f"track_({stem}).wav"
                p.write_bytes(b"RIFF")
                paths.append(str(p))
            return paths

    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FakeSeparatorIncomplete
    monkeypatch.setitem(sys.modules, "audio_separator", types.ModuleType("audio_separator"))
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)
    monkeypatch.setattr("pipeline.separate.ensure_ffmpeg_on_path", lambda: "ffmpeg")
    monkeypatch.setattr("pipeline.separate.find_ffprobe", lambda: None)
    monkeypatch.setattr("pipeline.separate._cuda_info", lambda: (False, 0))

    # 35s std float WAV > safe_chunk=30s triggers PCM_16 fallback
    t = np.linspace(0, 35.0, int(STANDARD_SAMPLE_RATE * 35.0), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.1 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1)
    src = tmp_path / "long_std.wav"
    sf.write(str(src), stereo, STANDARD_SAMPLE_RATE, subtype="FLOAT")

    with pytest.raises(RuntimeError, match="expected stems are missing.*drums"):
        AudioSeparatorEngine().separate(src, tmp_path / "stems", chunk_duration_sec=30)

    assert captured["input_subtype"] == "PCM_16"


def test_demucs_progress_hook_emits_monotonic_progress(monkeypatch):
    class FakeMix:
        shape = (1, 2, STANDARD_SAMPLE_RATE * 10)  # 10 seconds

    class FakeModel:
        samplerate = STANDARD_SAMPLE_RATE

    def fake_apply_model(model, mix, *args, **kwargs):
        cb = kwargs.get("set_progress_bar")
        if cb:
            cb(0.0, 0.2)
            cb(0.0, 0.4)
            cb(0.0, 0.8)
        return "ok"

    demucs_mod = types.ModuleType("audio_separator.separator.architectures.demucs_separator")
    demucs_mod.apply_model = fake_apply_model
    arch_mod = types.ModuleType("audio_separator.separator.architectures")
    arch_mod.demucs_separator = demucs_mod
    sep_pkg = types.ModuleType("audio_separator.separator")
    sep_pkg.architectures = arch_mod
    root_pkg = types.ModuleType("audio_separator")
    root_pkg.separator = sep_pkg

    monkeypatch.setitem(sys.modules, "audio_separator", root_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", sep_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator.architectures", arch_mod)
    monkeypatch.setitem(sys.modules, "audio_separator.separator.architectures.demucs_separator", demucs_mod)

    reported: list[float] = []
    with _demucs_progress_hook(total_duration_sec=20.0, progress_callback=reported.append):
        assert demucs_mod.apply_model(FakeModel(), FakeMix()) == "ok"

    assert len(reported) >= 3
    assert all(0.0 <= a <= b <= 1.0 for a, b in zip(reported, reported[1:]))
    assert math.isclose(reported[-1], 0.5, abs_tol=1e-4)
    # Restores original apply_model on exit
    assert demucs_mod.apply_model is fake_apply_model
