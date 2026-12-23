"""Stage 2 tests: BasicPitchOnnxTranscriber, ONNX path resolution, and stem transcription."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from pipeline.transcribe import BasicPitchOnnxTranscriber, _resolve_onnx_model_path
from tests.conftest import write_test_wav


def test_resolve_onnx_model_path_finds_bundled_onnx_model():
    pytest.importorskip("basic_pitch")
    model_path = _resolve_onnx_model_path()
    assert model_path.endswith(".onnx")
    assert Path(model_path).is_file()


def test_basic_pitch_transcriber_filters_clamps_sorts_and_writes_midi(tmp_path: Path, monkeypatch):
    class FakeMidi:
        def __init__(self):
            self.written_to: str | None = None

        def write(self, path: str) -> None:
            self.written_to = path
            Path(path).write_bytes(b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0")

    fake_midi = FakeMidi()
    captured: dict[str, object] = {}

    def fake_predict(**kwargs):
        captured.update(kwargs)
        # Tuple format: (start_s, end_s, pitch_midi, amplitude, pitch_bends)
        raw = [
            (1.20, 1.80, 67, 1.4, []),     # amplitude > 1.0 -> clamped to 1.0
            (0.50, 0.52, 64, 0.8, []),     # 20ms < 50ms -> dropped
            (0.90, 0.90, 62, 0.7, []),     # zero-length -> dropped
            (0.30, 0.75, 60, -0.2, []),    # amplitude < 0 -> clamped to 0.0; earlier start -> sorted first
        ]
        return None, fake_midi, raw

    fake_inf_mod = types.ModuleType("basic_pitch.inference")
    fake_inf_mod.predict = fake_predict
    fake_inf_mod.Model = lambda p: f"MODEL:{p}"
    monkeypatch.setitem(sys.modules, "basic_pitch.inference", fake_inf_mod)

    tr = BasicPitchOnnxTranscriber()
    tr._model = "MOCK_ONNX_MODEL"
    wav_in = write_test_wav(tmp_path / "vocals.wav", duration_sec=2.0)
    midi_out = tmp_path / "raw_midi" / "vocals.mid"

    events = tr.transcribe_stem(
        wav_path=wav_in,
        onset_threshold=0.55,
        frame_threshold=0.35,
        minimum_note_length_ms=50.0,
        raw_midi_out=midi_out,
    )

    assert captured["model_or_model_path"] == "MOCK_ONNX_MODEL"
    assert captured["onset_threshold"] == 0.55
    assert captured["frame_threshold"] == 0.35
    assert len(events) == 2
    assert [e.pitch_midi for e in events] == [60, 67]
    assert events[0].amplitude == 0.0
    assert events[1].amplitude == 1.0
    assert midi_out.is_file()
    assert fake_midi.written_to == str(midi_out)


def test_basic_pitch_transcriber_missing_onnxruntime_error(monkeypatch):
    real_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "onnxruntime":
            raise ImportError("No module named 'onnxruntime'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)
    tr = BasicPitchOnnxTranscriber()
    with pytest.raises(RuntimeError, match="onnxruntime"):
        tr._ensure_model()


def test_basic_pitch_onnx_real_inference_on_synthetic_a4_tone(tmp_path: Path):
    pytest.importorskip("basic_pitch")
    pytest.importorskip("onnxruntime")

    wav_in = write_test_wav(tmp_path / "a4.wav", duration_sec=2.0, amplitude=0.5, freq_hz=440.0)
    midi_out = tmp_path / "raw_midi" / "a4.mid"
    events = BasicPitchOnnxTranscriber().transcribe_stem(
        wav_path=wav_in,
        onset_threshold=0.4,
        frame_threshold=0.25,
        minimum_note_length_ms=50.0,
        raw_midi_out=midi_out,
    )
    pitches = {ev.pitch_midi for ev in events}
    assert 69 in pitches, f"Expected A4 (MIDI 69) in ONNX predictions, got {pitches}"
    assert midi_out.is_file()
