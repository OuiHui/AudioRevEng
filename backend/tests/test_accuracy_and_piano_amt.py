"""Tests for `eval.accuracy` (mir_eval harness) and pluggable piano AMT backends."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from eval.accuracy import (
    ablate_separation,
    evaluate_beats_and_meter,
    evaluate_score_vs_reference,
    evaluate_transcription,
    summarize_raw_events,
)
from pipeline.common import BeatGrid, NoteEvent
from pipeline.transcribe import (
    BasicPitchOnnxTranscriber,
    PianoTranscriptionInferenceTranscriber,
    TranskunTranscriber,
    build_transcriber,
)


def test_evaluate_transcription_scores_perfect_and_offset_errors():
    ref = [
        NoteEvent(pitch_midi=60, start_sec=0.5, end_sec=1.5, amplitude=0.8),
        NoteEvent(pitch_midi=64, start_sec=1.0, end_sec=2.0, amplitude=0.8),
        NoteEvent(pitch_midi=67, start_sec=1.5, end_sec=2.5, amplitude=0.8),
    ]
    perfect = evaluate_transcription(ref, ref)
    assert perfect["onset_f1"] == 1.0
    assert perfect["onset_pitch_f1"] == 1.0
    assert perfect["onset_offset_pitch_f1"] == 1.0

    # Correct onsets & pitches, badly truncated offsets -> offset F1 collapses while onset+pitch stays 1.0
    short_offsets = [
        NoteEvent(pitch_midi=e.pitch_midi, start_sec=e.start_sec, end_sec=e.start_sec + 0.1, amplitude=e.amplitude)
        for e in ref
    ]
    est = evaluate_transcription(short_offsets, ref)
    assert est["onset_pitch_f1"] == 1.0
    assert est["onset_offset_pitch_f1"] == 0.0


def test_evaluate_beats_and_meter():
    ref_beats = [0.5 * i for i in range(16)]
    bg_good = BeatGrid(bpm=120.0, time_signature="3/4", beats_sec=ref_beats, downbeats_sec=ref_beats[::3])
    rep = evaluate_beats_and_meter(bg_good, ref_beats, ref_time_signature="3/4")
    assert rep["beat_f_measure"] == 1.0
    assert rep["meter_match"] is True

    bg_wrong_meter = BeatGrid(bpm=120.0, time_signature="4/4", beats_sec=ref_beats, downbeats_sec=ref_beats[::4])
    rep2 = evaluate_beats_and_meter(bg_wrong_meter, ref_beats, ref_time_signature="3/4")
    assert rep2["beat_f_measure"] == 1.0
    assert rep2["meter_match"] is False


def test_evaluate_score_vs_reference_voice_ratio_and_hand_accuracy(tmp_path: Path):
    from music21 import clef, meter, note, stream  # type: ignore

    def _build_score(path: Path, rh_notes: list[tuple[float, float, int]], lh_notes: list[tuple[float, float, int]], lh_two_voice: bool):
        sc = stream.Score()
        rh = stream.PartStaff(id="rh")
        lh = stream.PartStaff(id="lh")
        m_rh = stream.Measure(number=1)
        m_rh.insert(0.0, clef.TrebleClef())
        m_rh.insert(0.0, meter.TimeSignature("3/4"))
        for off, dur, p in rh_notes:
            m_rh.insert(off, note.Note(p, quarterLength=dur))
        rh.append(m_rh)

        m_lh = stream.Measure(number=1)
        m_lh.insert(0.0, clef.BassClef())
        m_lh.insert(0.0, meter.TimeSignature("3/4"))
        if lh_two_voice:
            v1 = stream.Voice(id="1")
            v2 = stream.Voice(id="2")
            v1.insert(0.0, note.Rest(quarterLength=1.0))
            for off, dur, p in lh_notes[1:]:
                v1.insert(off, note.Note(p, quarterLength=dur))
            off0, dur0, p0 = lh_notes[0]
            v2.insert(off0, note.Note(p0, quarterLength=dur0))
            m_lh.insert(0.0, v1)
            m_lh.insert(0.0, v2)
        else:
            for off, dur, p in lh_notes:
                m_lh.insert(off, note.Note(p, quarterLength=dur))
        lh.append(m_lh)

        sc.insert(0.0, rh)
        sc.insert(0.0, lh)
        sc.write("musicxml", fp=str(path))

    ref_xml = tmp_path / "ref.musicxml"
    est_xml = tmp_path / "est.musicxml"
    _build_score(ref_xml, [(0.0, 3.0, 71)], [(0.0, 1.0, 52), (1.0, 1.0, 55), (2.0, 1.0, 55)], lh_two_voice=False)
    _build_score(est_xml, [(0.0, 3.0, 71)], [(0.0, 3.0, 52), (1.0, 1.0, 55), (2.0, 1.0, 55)], lh_two_voice=True)

    res = evaluate_score_vs_reference(est_xml, ref_xml)
    assert res["lh_voice_count_ratio"] == 2.0
    assert res["hand_assignment_accuracy"] == 1.0
    assert res["hand_matched_notes"] == 4


def test_ablate_separation_and_summary():
    class FakeTranscriber:
        def transcribe_stem(self, wav_path: Path, **_kwargs):
            if "mix" in wav_path.name:
                return [
                    NoteEvent(40, 0.5, 1.0, 0.7),
                    NoteEvent(55, 1.0, 1.5, 0.8),
                    NoteEvent(79, 1.5, 2.0, 0.6),
                ]
            return [NoteEvent(55, 1.0, 1.5, 0.8)]

    res = ablate_separation(
        Path("input_mix.wav"),
        Path("other_sep.wav"),
        transcriber=FakeTranscriber(),
    )
    assert res["raw_mix"]["count"] == 3
    assert res["separated_other"]["count"] == 1
    assert res["raw_mix"]["notes_ge_g5"] == 1
    assert res["mix_vs_sep_agreement"]["onset_pitch_recall"] < 1.0

    # Reference-free summary detects sub-octave suspect
    summ = summarize_raw_events([
        NoteEvent(40, 0.81, 1.2, 0.43),
        NoteEvent(52, 0.81, 1.3, 0.65),
    ])
    assert summ["sub_octave_suspects"] == 1


def test_build_transcriber_auto_and_missing_dep_errors(tmp_path: Path, monkeypatch):
    assert isinstance(build_transcriber("basic_pitch"), BasicPitchOnnxTranscriber)
    assert isinstance(build_transcriber("transkun"), TranskunTranscriber)
    assert isinstance(build_transcriber("bytedance"), PianoTranscriptionInferenceTranscriber)

    with pytest.raises(ValueError, match="Unsupported transcription_backend"):
        build_transcriber("unknown_model")

    # Auto falls back cleanly to basic-pitch when dedicated piano backends are absent
    monkeypatch.setattr("pipeline.transcribe.shutil.which", lambda _name: None)
    import importlib.util
    orig_find = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "piano_transcription_inference" else orig_find(name),
    )
    assert isinstance(build_transcriber("auto", is_solo_piano=True), BasicPitchOnnxTranscriber)

    # Explicit Transkun without binary -> clear RuntimeError
    with pytest.raises(RuntimeError, match="transkun"):
        TranskunTranscriber(device="cpu").transcribe_stem(tmp_path / "piano.wav")

    # Explicit ByteDance without package -> clear RuntimeError
    real_import = __import__

    def fail_bytedance(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("piano_transcription_inference"):
            raise ImportError("missing")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fail_bytedance)
    with pytest.raises(RuntimeError, match="piano-transcription-inference"):
        PianoTranscriptionInferenceTranscriber(device="cpu").transcribe_stem(tmp_path / "piano.wav")


def test_transkun_mocked_cli_parses_midi(tmp_path: Path, monkeypatch):
    import pretty_midi  # type: ignore

    wav = tmp_path / "piano.wav"
    wav.write_bytes(b"RIFF")

    def fake_run(cmd, **_kwargs):
        out_mid = Path(cmd[2])
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=0)
        inst.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=0.5, end=1.2))
        inst.notes.append(pretty_midi.Note(velocity=100, pitch=64, start=1.0, end=1.7))
        inst.notes.append(pretty_midi.Note(velocity=40, pitch=67, start=1.5, end=1.52))  # < 50ms dropped
        pm.instruments.append(inst)
        pm.write(str(out_mid))
        return types.SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr("pipeline.transcribe.shutil.which", lambda name: "/usr/bin/transkun" if name == "transkun" else None)
    monkeypatch.setattr("pipeline.transcribe.subprocess.run", fake_run)

    evs = TranskunTranscriber(device="cpu").transcribe_stem(wav, minimum_note_length_ms=50.0)
    assert [(e.pitch_midi, round(e.start_sec, 2)) for e in evs] == [(60, 0.5), (64, 1.0)]
