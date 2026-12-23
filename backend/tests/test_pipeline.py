"""Unit and integration tests for Song-to-Notes pipeline, benchmark, and FastAPI endpoints."""

from __future__ import annotations

import io
import json
import math
import struct
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.db import SessionLocal, init_db
from app.main import app
from app.models import Job, JobStatus
from eval.benchmark import evaluate_musicxml
from pipeline.cli import run_reprocess
from pipeline.common import (
    BeatGrid,
    NoteEvent,
    PipelineSettings,
    RawEvents,
    check_audio_not_silent,
    probe_audio_duration,
)
from pipeline.engrave_prep import (
    enforce_monophonic_vocals,
    prepare_score_and_sync_map,
    split_grand_staff,
)
from pipeline.export import export_midi
from pipeline.quantize import (
    beat_to_time,
    build_beat_grid,
    infer_bpm_and_meter,
    quantize_events_to_parts,
    time_to_beat,
)
from pipeline.separate import (
    AudioSeparatorEngine,
    _demucs_params_for_device,
    _should_use_autocast,
    run_separation,
    standardize_audio,
)


def _write_test_wav(path: Path, duration_sec: float = 2.0, sr: int = 44100, amplitude: float = 0.25) -> Path:
    n_samples = int(duration_sec * sr)
    frames = bytearray()
    for i in range(n_samples):
        val = int(amplitude * 32767 * math.sin(2.0 * math.pi * 440.0 * (i / sr)))
        frames += struct.pack("<hh", val, val)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    return path


def _make_30s_fixture(job_id: str = "fixture-30s") -> tuple[RawEvents, BeatGrid]:
    """Generate a realistic 30-second musical fixture at 120 BPM (60 beats, 15 measures in 4/4)."""
    beats_sec = [round(0.4 + 0.5 * i, 4) for i in range(60)]
    downbeats_sec = [beats_sec[i] for i in range(0, 60, 4)]
    beat_grid = build_beat_grid(beats_sec, downbeats_sec)

    # C major / A minor progression across 15 bars
    chord_roots = [48, 57, 53, 55]  # C3, A3, F3, G3
    melody = [64, 67, 69, 67, 65, 64, 62, 60]
    vocals: list[NoteEvent] = []
    bass: list[NoteEvent] = []
    other: list[NoteEvent] = []

    for bar in range(15):
        bar_start = beats_sec[bar * 4]
        root = chord_roots[bar % len(chord_roots)]
        # Bass quarter/half notes (below C4)
        bass.append(NoteEvent(pitch_midi=root - 12, start_sec=bar_start, end_sec=bar_start + 0.95, amplitude=0.82))
        bass.append(NoteEvent(pitch_midi=root - 5, start_sec=bar_start + 1.0, end_sec=bar_start + 1.95, amplitude=0.78))

        # Piano / other chord split across treble (>=60) and bass (<60)
        lh = root
        rh_third = root + 16
        rh_fifth = root + 19
        other.append(NoteEvent(pitch_midi=lh, start_sec=bar_start, end_sec=bar_start + 1.9, amplitude=0.65))
        other.append(NoteEvent(pitch_midi=rh_third, start_sec=bar_start, end_sec=bar_start + 1.9, amplitude=0.62))
        other.append(NoteEvent(pitch_midi=rh_fifth, start_sec=bar_start, end_sec=bar_start + 1.9, amplitude=0.60))

        # Vocals with deliberate overlap + one low-velocity ghost note to test filters
        for step in range(4):
            note_start = bar_start + step * 0.5
            pitch = melody[(bar + step) % len(melody)]
            # Overlap by 0.1s intentionally to verify monophonic truncation
            vocals.append(NoteEvent(pitch_midi=pitch, start_sec=note_start, end_sec=note_start + 0.6, amplitude=0.8))
        # Ghost note (velocity 0.12) & ultra-short note (30ms)
        vocals.append(NoteEvent(pitch_midi=72, start_sec=bar_start + 0.2, end_sec=bar_start + 0.35, amplitude=0.12))
        vocals.append(NoteEvent(pitch_midi=74, start_sec=bar_start + 0.7, end_sec=bar_start + 0.73, amplitude=0.7))

    raw_events = RawEvents(job_id=job_id, stems={"vocals": vocals, "bass": bass, "other": other})
    return raw_events, beat_grid


def test_time_to_beat_interpolation_and_extrapolation():
    beats = [0.42, 0.93, 1.44, 1.95]  # ~0.51s per beat
    assert math.isclose(time_to_beat(0.42, beats), 0.0, abs_tol=1e-6)
    assert math.isclose(time_to_beat(0.93, beats), 1.0, abs_tol=1e-6)
    assert math.isclose(time_to_beat(0.675, beats), 0.5, abs_tol=1e-4)
    # Extrapolation before first beat
    assert time_to_beat(0.165, beats) < 0.0
    # Extrapolation after last beat
    assert math.isclose(time_to_beat(2.46, beats), 4.0, abs_tol=1e-4)
    # Round-trip inverse
    for b in (0.0, 0.5, 1.25, 2.75, 4.5):
        assert math.isclose(time_to_beat(beat_to_time(b, beats), beats), b, abs_tol=1e-5)


def test_infer_bpm_and_meter_3_4():
    beats = [0.5 * i for i in range(18)]
    downbeats = [beats[i] for i in range(0, 18, 3)]
    bpm, meter = infer_bpm_and_meter(beats, downbeats)
    assert math.isclose(bpm, 120.0, abs_tol=0.5)
    assert meter == "3/4"


def test_monophonic_vocal_cleanup_truncates_overlaps():
    from music21 import note, stream

    part = stream.Part(id="vocals")
    n1 = note.Note(64, quarterLength=2.0)
    n2 = note.Note(67, quarterLength=1.0)
    part.insert(0.0, n1)
    part.insert(1.0, n2)

    cleaned = enforce_monophonic_vocals(part)
    notes = list(cleaned.recurse().notes)
    assert len(notes) == 2
    assert math.isclose(float(notes[0].offset), 0.0, abs_tol=1e-6)
    assert math.isclose(float(notes[0].quarterLength), 1.0, abs_tol=1e-6)
    assert math.isclose(float(notes[1].offset), 1.0, abs_tol=1e-6)


def test_grand_staff_split_at_split_point():
    from music21 import note, stream

    other = stream.Part(id="other")
    other.insert(0.0, note.Note(48, quarterLength=1.0))  # C3 < 60
    other.insert(0.0, note.Note(60, quarterLength=1.0))  # C4 >= 60
    other.insert(0.0, note.Note(67, quarterLength=1.0))  # G4 >= 60

    rh, lh = split_grand_staff(other, split_point_midi=60)
    assert isinstance(rh, stream.PartStaff)
    assert isinstance(lh, stream.PartStaff)
    rh_pitches = [p.midi for el in rh.recurse().notes for p in (el.pitches if el.isChord else [el.pitch])]
    lh_pitches = [p.midi for el in lh.recurse().notes for p in (el.pitches if el.isChord else [el.pitch])]
    assert rh_pitches == [60, 67]
    assert lh_pitches == [48]


def test_end_to_end_stages_3_to_5_and_benchmark(tmp_path: Path):
    from music21 import layout, meter, stream

    raw_events, beat_grid = _make_30s_fixture()
    raw_events.save(tmp_path / "raw_events.json")
    beat_grid.save(tmp_path / "beat_grid.json")

    settings_obj = PipelineSettings(
        stems=["vocals", "bass", "other"],
        quantize_grid="1/16_triplets",
        min_velocity=0.25,
        min_duration_ms=50.0,
        split_point_midi=60,
    )
    parts = quantize_events_to_parts(
        raw_events=raw_events,
        beat_grid=beat_grid,
        active_stems=settings_obj.stems,
        quantize_grid=settings_obj.quantize_grid,
        min_velocity=settings_obj.min_velocity,
        min_duration_ms=settings_obj.min_duration_ms,
    )
    result = prepare_score_and_sync_map(
        quantized_parts=parts,
        beat_grid=beat_grid,
        job_dir=tmp_path,
        split_point_midi=settings_obj.split_point_midi,
        title="30s Test Song",
    )
    midi_path = export_midi(result.score, tmp_path / "score.mid")

    # Verify MusicXML, MIDI, sync_map exist and are non-empty.
    assert result.musicxml_path.is_file() and result.musicxml_path.stat().st_size > 100
    assert midi_path.is_file() and midi_path.stat().st_size > 50
    assert result.sync_map_path.is_file()

    # Verify Measure 1 TimeSignature guardrail across all parts & braced Grand Staff.
    score = result.score
    assert any(
        isinstance(sg, layout.StaffGroup) and sg.symbol == "brace"
        for sg in score.getElementsByClass(layout.StaffGroup)
    )
    for part in score.parts:
        m1 = part.measure(1)
        assert m1 is not None
        assert len(list(m1.getElementsByClass(meter.TimeSignature))) >= 1

    # Verify sync_map monotonically maps measure/beat -> time_sec
    sync_data = json.loads(result.sync_map_path.read_text(encoding="utf-8"))
    assert sync_data["time_signature"] == "4/4"
    times = [pt["time_sec"] for pt in sync_data["points"]]
    assert len(times) == result.total_measures * 4
    assert all(t2 >= t1 for t1, t2 in zip(times, times[1:]))

    # Verify benchmark acceptance criteria (<5% jitter, <0.25 tie ratio, no dropouts)
    report = evaluate_musicxml(
        result.musicxml_path, expected_active_stems=["vocals", "bass", "other"]
    )
    assert report["checks"]["rhythmic_jitter"], f"Jitter failed: {report}"
    assert report["checks"]["tie_ratio"], f"Tie ratio failed: {report}"
    assert report["checks"]["no_dropout"], f"Dropout failed: {report}"
    assert report["passed"] is True

    # Verify fast cached reprocess runs cleanly and quickly (<2s target on CPU).
    t0 = time.perf_counter()
    reproc = run_reprocess(
        job_dir=tmp_path,
        settings=PipelineSettings(
            stems=["vocals", "bass", "other"],
            quantize_grid="1/8",
            min_velocity=0.5,
            min_duration_ms=80.0,
            split_point_midi=64,
        ),
        title="30s Test Song",
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0  # generous CI ceiling; typically <1s
    assert Path(reproc["musicxml"]).is_file()


def test_input_validation_silence_and_corrupt_and_duration(tmp_path: Path):
    silent = _write_test_wav(tmp_path / "silent.wav", duration_sec=1.0, amplitude=0.0)
    with pytest.raises(ValueError, match="silent"):
        check_audio_not_silent(silent)

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"NOT_A_REAL_WAV_HEADER")
    with pytest.raises(ValueError):
        probe_audio_duration(corrupt)

    short_ok = _write_test_wav(tmp_path / "ok.wav", duration_sec=1.0, amplitude=0.2)
    std_dur = standardize_audio(short_ok, tmp_path / "std.wav", max_duration_sec=300.0)
    assert math.isclose(std_dur, 1.0, abs_tol=0.05)

    with pytest.raises(ValueError, match="exceeds"):
        standardize_audio(short_ok, tmp_path / "std2.wav", max_duration_sec=0.5)


def test_stage1_autocast_and_demucs_params_tuning(tmp_path: Path, monkeypatch):
    import sys
    import types

    assert _should_use_autocast(False, 0) is False
    assert _should_use_autocast(True, 5) is False  # Maxwell (e.g. GTX 980 / sm_52)
    assert _should_use_autocast(True, 6) is False  # Pascal
    assert _should_use_autocast(True, 7) is True  # Volta/Turing+

    cpu_params = _demucs_params_for_device(False)
    assert cpu_params["shifts"] == 0
    assert cpu_params["overlap"] == 0.1
    gpu_params = _demucs_params_for_device(True)
    assert gpu_params["shifts"] == 1
    assert gpu_params["overlap"] == 0.25

    # Verify AudioSeparatorEngine passes use_autocast=False and CPU params when CUDA is absent.
    captured: dict[str, object] = {}

    class FakeSeparator:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.output_dir = kwargs["output_dir"]

        def load_model(self, model_filename):
            captured["model_filename"] = model_filename

        def separate(self, input_path):
            out_dir = Path(self.output_dir)
            paths = []
            for stem in ("vocals", "bass", "other", "drums"):
                p = out_dir / f"track_({stem}).wav"
                p.write_bytes(b"RIFF")
                paths.append(str(p))
            return paths

    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FakeSeparator
    fake_pkg = types.ModuleType("audio_separator")
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)
    monkeypatch.setattr("pipeline.separate.ensure_ffmpeg_on_path", lambda: "ffmpeg")
    monkeypatch.setattr("pipeline.separate._cuda_info", lambda: (False, 0))

    src = _write_test_wav(tmp_path / "in.wav", duration_sec=0.5, amplitude=0.2)
    stems = AudioSeparatorEngine().separate(src, tmp_path / "stems", chunk_duration_sec=90)
    assert captured["use_autocast"] is False
    assert captured["demucs_params"] == cpu_params
    assert set(stems.keys()) == {"vocals", "bass", "other", "drums"}


def test_run_separation_skip_separation_fast_path(tmp_path: Path):
    src = _write_test_wav(tmp_path / "solo.wav", duration_sec=0.5, amplitude=0.2)
    progress: list[float] = []

    class FailSeparator:
        def separate(self, **_kwargs):
            raise AssertionError("Separator must not run when skip_separation=True")

    res = run_separation(
        input_audio_path=src,
        job_dir=tmp_path / "job",
        separator=FailSeparator(),
        progress_callback=progress.append,
        skip_separation=True,
    )
    assert res.input_std_path.is_file()
    assert list(res.stem_paths.keys()) == ["other"]
    assert res.stem_paths["other"].is_file()
    assert res.stem_paths["other"].stat().st_size == res.input_std_path.stat().st_size
    assert progress == [1.0]


def test_api_upload_validation_and_reprocess_and_export(tmp_path: Path):
    init_db()
    client = TestClient(app)

    # Capabilities endpoint works
    caps = client.get("/api/v1/capabilities")
    assert caps.status_code == 200
    assert "full_pipeline_ready" in caps.json()

    # Unsupported extension rejected with 400
    bad = client.post(
        "/api/v1/jobs",
        files={"file": ("song.ogg", io.BytesIO(b"fake"), "audio/ogg")},
    )
    assert bad.status_code == 400

    # Create a seeded cached job to exercise GET, SSE, reprocess, artifacts, export
    job_id = "test-api-job-001"
    job_dir = settings.artifacts_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    raw_events, beat_grid = _make_30s_fixture(job_id)
    raw_events.save(job_dir / "raw_events.json")
    beat_grid.save(job_dir / "beat_grid.json")
    source_path = _write_test_wav(job_dir / "source_api_song.wav", duration_sec=1.0, amplitude=0.2)

    with SessionLocal() as db:
        existing = db.get(Job, job_id)
        if existing:
            db.delete(existing)
            db.commit()
        db.add(
            Job(
                id=job_id,
                status=JobStatus.READY.value,
                progress_pct=100,
                source_audio_uri=str(source_path),
                duration_sec=30.0,
                settings_json=PipelineSettings().to_dict(),
                artifacts_json={"raw_events": "raw_events.json", "beat_grid": "beat_grid.json"},
            )
        )
        db.commit()

    # Reprocess via API
    reproc = client.post(
        f"/api/v1/jobs/{job_id}/reprocess",
        json={
            "quantize_grid": "1/16",
            "min_velocity": 0.3,
            "min_duration_ms": 50,
            "split_point_midi": 60,
        },
    )
    assert reproc.status_code == 200, reproc.text
    body = reproc.json()
    assert body["status"] == "READY"
    assert body["artifacts"]["musicxml"] is not None
    assert body["artifacts"]["sync_map"] is not None
    assert body["artifacts"]["midi"] is not None

    # Export MusicXML & MIDI
    xml_resp = client.get(f"/api/v1/jobs/{job_id}/export/musicxml")
    assert xml_resp.status_code == 200
    assert "attachment" in xml_resp.headers.get("content-disposition", "").lower()

    midi_resp = client.get(f"/api/v1/jobs/{job_id}/export/midi")
    assert midi_resp.status_code == 200
    assert midi_resp.content[:4] == b"MThd"

    # SSE endpoint emits READY immediately and closes
    sse_resp = client.get(f"/api/v1/jobs/{job_id}/events")
    assert sse_resp.status_code == 200
    assert "READY" in sse_resp.text

    # Path traversal blocked
    trav = client.get(f"/api/v1/jobs/{job_id}/artifacts/../../config.py")
    assert trav.status_code in (400, 404)

    # Rename song rejects blank titles and updates title + export filename
    bad_rename = client.patch(f"/api/v1/jobs/{job_id}", json={"title": "   "})
    assert bad_rename.status_code == 422

    rename_resp = client.patch(f"/api/v1/jobs/{job_id}", json={"title": "My Renamed Demo"})
    assert rename_resp.status_code == 200
    assert rename_resp.json()["title"] == "My Renamed Demo"

    from urllib.parse import unquote

    renamed_xml = client.get(f"/api/v1/jobs/{job_id}/export/musicxml")
    assert renamed_xml.status_code == 200
    assert "My Renamed Demo.musicxml" in unquote(renamed_xml.headers.get("content-disposition", ""))

    # Delete song removes DB record and artifact directory
    del_resp = client.delete(f"/api/v1/jobs/{job_id}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True, "id": job_id}
    assert not job_dir.exists()
    assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404
    assert client.delete(f"/api/v1/jobs/{job_id}").status_code == 404


def test_stem_energy_gate_skips_silent_bleed_stems(tmp_path: Path):
    from pipeline.common import filter_active_stems_by_energy
    from pipeline.transcribe import run_transcription

    loud_other = _write_test_wav(tmp_path / "other.wav", duration_sec=0.5, amplitude=0.25)
    bleed_bass = _write_test_wav(tmp_path / "bass.wav", duration_sec=0.5, amplitude=0.004)  # ~1.6%
    silent_voc = _write_test_wav(tmp_path / "vocals.wav", duration_sec=0.5, amplitude=0.0002)

    stem_paths = {"vocals": silent_voc, "bass": bleed_bass, "other": loud_other}
    kept, silent = filter_active_stems_by_energy(stem_paths, ["vocals", "bass", "other"])
    assert kept == ["other"]
    assert set(silent) == {"vocals", "bass"}

    called: list[str] = []

    class RecordingTranscriber:
        def transcribe_stem(self, wav_path, **_kwargs):
            called.append(Path(wav_path).stem)
            return [NoteEvent(pitch_midi=62, start_sec=0.1, end_sec=0.4, amplitude=0.7)]

    raw = run_transcription(
        job_id="gate-test",
        stem_paths=stem_paths,
        job_dir=tmp_path / "out",
        active_stems=["vocals", "bass", "other"],
        save_raw_midi=False,
        transcriber=RecordingTranscriber(),
    )
    assert called == ["other"]
    assert raw.stems["vocals"] == []
    assert raw.stems["bass"] == []
    assert len(raw.stems["other"]) == 1


def test_polyphonic_grand_staff_has_no_overflow_or_bad_tuplets_or_spurious_naturals(tmp_path: Path):
    # Mimics Gymnopedie No. 1: sustained bass G2 dotted half + beat-2 chord with mismatched releases
    # + mixed triplet/16th timing jitter across several measures in 3/4.
    beats_sec = [round(0.5 + 0.88 * i, 4) for i in range(18)]
    downbeats_sec = beats_sec[::3]
    beat_grid = build_beat_grid(beats_sec, downbeats_sec)

    other: list[NoteEvent] = []
    for bar in range(5):
        t0 = beats_sec[bar * 3]
        # Bass pedal sustained across full bar
        other.append(NoteEvent(pitch_midi=43 if bar % 2 == 0 else 38, start_sec=t0, end_sec=t0 + 2.55, amplitude=0.7))
        # Beat-2 chord with intentionally different release lengths (was overflowing 3/4!)
        other.append(NoteEvent(pitch_midi=59, start_sec=t0 + 0.89, end_sec=t0 + 2.50, amplitude=0.65))
        other.append(NoteEvent(pitch_midi=62, start_sec=t0 + 0.90, end_sec=t0 + 2.52, amplitude=0.60))
        other.append(NoteEvent(pitch_midi=66, start_sec=t0 + 0.87, end_sec=t0 + 1.62, amplitude=0.50))
        # Subtle off-beat note that previously mixed 1/4 and 1/3 divisors
        if bar == 2:
            other.append(NoteEvent(pitch_midi=78, start_sec=t0 + 1.18, end_sec=t0 + 2.40, amplitude=0.62))

    raw = RawEvents(job_id="poly-test", stems={"vocals": [], "bass": [], "other": other})
    parts = quantize_events_to_parts(raw, beat_grid, ["other"], "1/16_triplets", 0.25, 50.0)
    res = prepare_score_and_sync_map(parts, beat_grid, tmp_path, split_point_midi=60, title="Poly Test")

    report = evaluate_musicxml(res.musicxml_path, expected_active_stems=["other"])
    assert report["checks"]["measure_integrity"], report
    assert report["checks"]["clean_tuplets"], report
    assert report["checks"]["visible_rests"], report
    assert report["checks"]["clean_accidentals"], report
    assert report["checks"]["no_dropout"], report
    assert report["passed"] is True
    # Only the Piano grand staff should be emitted (no empty Vocals / Bass staves).
    assert len(report["parts"]) == 2


def test_regularize_beat_grid_fills_gap_and_tail_and_drops_spikes():
    from pipeline.quantize import regularize_beat_grid

    # Regular 0.88s beats (~68 BPM in 3/4) with:
    # - a 6-second internal gap (between 10.56 and 16.56)
    # - a spurious 0.08s double-trigger spike near the tail
    # - a 4-second overhang past the final beat (target_end_sec=25.0)
    beats = [round(0.88 * i, 4) for i in range(13)]  # 0.00 .. 10.56
    beats.extend([16.56, 17.44, 18.32, 19.20, 20.08, 20.16])  # 6s gap + 0.08s spike
    downbeats = [beats[0], beats[3], beats[6], beats[9]]

    repaired, rep_dbs = regularize_beat_grid(
        beats_sec=beats,
        downbeats_sec=downbeats,
        target_end_sec=25.0,
        beats_per_bar=3,
    )
    import numpy as np

    ibis = np.diff(np.asarray(repaired, dtype=np.float64))
    assert float(ibis.min()) >= 0.44, f"Spike was not removed: min IBI={ibis.min()}"
    assert float(ibis.max()) <= 1.65 * 0.88, f"Internal gap remained: max IBI={ibis.max()}"
    assert repaired[-1] >= 25.0, f"Tail did not cover target_end_sec: last={repaired[-1]}"
    assert len(rep_dbs) >= 8
    # Phase stays cleanly 3 beats per bar across the repaired grid.
    db_indices = [repaired.index(d) for d in rep_dbs]
    assert all((b - a) == 3 for a, b in zip(db_indices, db_indices[1:]))


def test_pre_beat_rumble_dropped_instead_of_clamped():
    beat_grid = build_beat_grid(
        [round(2.22 + 0.88 * i, 4) for i in range(12)],
        [round(2.22 + 0.88 * i, 4) for i in range(0, 12, 3)],
    )
    raw = RawEvents(
        job_id="prebeat-test",
        stems={
            "vocals": [],
            "bass": [],
            "other": [
                # Isolated sub-bass pedal thump at 0.23s (F1 = MIDI 29, -2.26 beats)
                NoteEvent(pitch_midi=29, start_sec=0.23, end_sec=1.64, amplitude=0.44),
                # Real m.1 beat-1 attack arriving 10ms early (-0.01 beats) -> must snap to 0.0
                NoteEvent(pitch_midi=43, start_sec=2.21, end_sec=4.54, amplitude=0.71),
                NoteEvent(pitch_midi=59, start_sec=3.07, end_sec=4.51, amplitude=0.65),
            ],
        },
    )
    parts = quantize_events_to_parts(raw, beat_grid, ["other"], "1/8", 0.25, 50.0)
    pitches = [int(n.pitch.midi) for n in parts["other"].recurse().notes]
    assert 29 not in pitches, "Isolated pre-beat F1 rumble should be dropped"
    assert 43 in pitches and 59 in pitches
    g2 = [n for n in parts["other"].recurse().notes if int(n.pitch.midi) == 43][0]
    assert math.isclose(float(g2.offset), 0.0, abs_tol=1e-6)


def test_chord_cohesion_keeps_accompaniment_chord_unified():
    from music21 import note, stream

    other = stream.Part(id="other")
    # m.1: G2 bass pedal (3q) + beat-2 chord [B3(59), D4(62), F#4(66)] (2q)
    other.insert(0.0, note.Note(43, quarterLength=3.0))
    for p in (59, 62, 66):
        other.insert(1.0, note.Note(p, quarterLength=2.0))
    # m.2: D2 bass pedal (3q) + beat-2 chord [A3(57), C#4(61), F#4(66)] (2q)
    other.insert(3.0, note.Note(38, quarterLength=3.0))
    for p in (57, 61, 66):
        other.insert(4.0, note.Note(p, quarterLength=2.0))

    rh, lh = split_grand_staff(other, split_point_midi=60)
    rh_m1 = sorted(p.midi for el in rh.recurse().notes if float(el.offset) == 1.0 for p in (el.pitches if el.isChord else [el.pitch]))
    rh_m2 = sorted(p.midi for el in rh.recurse().notes if float(el.offset) == 4.0 for p in (el.pitches if el.isChord else [el.pitch]))
    lh_all = sorted(p.midi for el in lh.recurse().notes for p in (el.pitches if el.isChord else [el.pitch]))
    assert rh_m1 == [59, 62, 66]
    assert rh_m2 == [57, 61, 66]
    assert lh_all == [38, 43]


def test_key_override_d_major_and_candidates(tmp_path: Path):
    import xml.etree.ElementTree as ET

    beats_sec = [round(0.5 + 0.88 * i, 4) for i in range(12)]
    beat_grid = build_beat_grid(beats_sec, beats_sec[::3])
    other: list[NoteEvent] = []
    for bar in range(4):
        t0 = beats_sec[bar * 3]
        if bar % 2 == 0:
            other.append(NoteEvent(pitch_midi=43, start_sec=t0, end_sec=t0 + 2.5, amplitude=0.72))
            for p in (59, 62, 66):
                other.append(NoteEvent(pitch_midi=p, start_sec=t0 + 0.88, end_sec=t0 + 2.5, amplitude=0.62))
        else:
            other.append(NoteEvent(pitch_midi=38, start_sec=t0, end_sec=t0 + 2.5, amplitude=0.72))
            for p in (57, 61, 66):
                other.append(NoteEvent(pitch_midi=p, start_sec=t0 + 0.88, end_sec=t0 + 2.5, amplitude=0.62))
    raw = RawEvents(job_id="key-test", stems={"vocals": [], "bass": [], "other": other})
    parts = quantize_events_to_parts(raw, beat_grid, ["other"], "1/8", 0.25, 50.0)
    res = prepare_score_and_sync_map(
        parts, beat_grid, tmp_path, split_point_midi=60, title="Key Test", key_override="D major"
    )
    assert res.detected_key == "D major"
    assert len(res.key_candidates) >= 1

    root = ET.parse(str(res.musicxml_path)).getroot()
    fifths = [el.text for el in root.findall(".//key/fifths")]
    assert fifths and all(f == "2" for f in fifths)
    # In D major, C# and F# belong to the key signature and need no sharp accidentals.
    sharps = [el.text for el in root.findall(".//note/accidental") if el.text == "sharp"]
    assert sharps == []


def test_reproc_default_gymnopedie_passes_strict_benchmark(tmp_path: Path):
    import shutil

    artifacts_root = Path(__file__).resolve().parent.parent / "artifacts"
    candidate_ids = (
        "21a19262-e236-41ed-b978-24dce724e741",
        "3e2d9eb3-ac8c-4f5f-bb62-696b6faca802",
    )
    src_job = next(
        (
            artifacts_root / jid
            for jid in candidate_ids
            if (artifacts_root / jid / "raw_events.json").is_file()
            and (artifacts_root / jid / "beat_grid.json").is_file()
        ),
        None,
    )
    if src_job is None:
        pytest.skip("Cached Gymnopedie No. 1 artifacts not present locally.")

    shutil.copy2(src_job / "raw_events.json", tmp_path / "raw_events.json")
    shutil.copy2(src_job / "beat_grid.json", tmp_path / "beat_grid.json")
    if (src_job / "stems").is_dir():
        shutil.copytree(src_job / "stems", tmp_path / "stems")

    summary = run_reprocess(
        job_dir=tmp_path,
        settings=PipelineSettings(
            stems=["vocals", "bass", "other"],
            quantize_grid="1/16_triplets",
            min_velocity=0.25,
            min_duration_ms=50.0,
            split_point_midi=60,
        ),
        title="Gymnopedie Default Regression",
    )
    assert summary["silent_stems"] == ["vocals", "bass"]
    report = evaluate_musicxml(Path(summary["musicxml"]), expected_active_stems=["other"])
    assert report["passed"] is True, report
    assert report["xml_audit"]["spurious_natural_count"] == 0


def test_two_voice_rests_have_display_step_and_integer_tempo(tmp_path: Path):
    import xml.etree.ElementTree as ET
    from music21 import note
    from pipeline.engrave_prep import position_two_voice_rests

    beats_sec = [round(0.5 + 0.88 * i, 4) for i in range(9)]  # 68.18 BPM -> rounds to 68
    beat_grid = build_beat_grid(beats_sec, beats_sec[::3])
    other = [
        NoteEvent(pitch_midi=43, start_sec=0.5, end_sec=3.0, amplitude=0.72),
        NoteEvent(pitch_midi=55, start_sec=0.52, end_sec=0.90, amplitude=0.36),  # G3 overtone
        NoteEvent(pitch_midi=59, start_sec=1.38, end_sec=3.0, amplitude=0.65),
        NoteEvent(pitch_midi=62, start_sec=1.38, end_sec=3.0, amplitude=0.60),
        NoteEvent(pitch_midi=66, start_sec=1.38, end_sec=3.0, amplitude=0.55),
        NoteEvent(pitch_midi=78, start_sec=1.38, end_sec=2.1, amplitude=0.58),
        NoteEvent(pitch_midi=81, start_sec=2.26, end_sec=3.0, amplitude=0.58),
    ]
    raw = RawEvents(job_id="rest-pos-test", stems={"vocals": [], "bass": [], "other": other})
    parts = quantize_events_to_parts(raw, beat_grid, ["other"], "1/8", 0.25, 50.0)
    res = prepare_score_and_sync_map(parts, beat_grid, tmp_path, split_point_midi=60, title="Rest Test")

    # Verify integer tempo mark (68, not 68.2) while sync_map preserves exact float.
    root = ET.parse(str(res.musicxml_path)).getroot()
    per_min = root.findtext(".//metronome/per-minute")
    assert per_min == "68", f"Expected integer metronome mark '68', got {per_min!r}"
    sync_data = json.loads(res.sync_map_path.read_text(encoding="utf-8"))
    assert math.isclose(sync_data["bpm"], 68.18, abs_tol=0.05)

    # Verify 2-voice rests emit <display-step> and <display-octave> with stepShift in [-4, 4].
    display_rests = [
        r for r in root.findall(".//note/rest")
        if r.find("display-step") is not None and r.find("display-octave") is not None
    ]
    assert len(display_rests) > 0, "Expected explicit <display-step>/<display-octave> on 2-voice rests"
    for part in res.score.parts:
        position_two_voice_rests(part)
        for r in part.recurse().getElementsByClass(note.Rest):
            assert -4 <= (r.stepShift or 0) <= 4


def test_bass_overtone_and_barline_anticipation_cleanup():
    from fractions import Fraction
    from pipeline.quantize import absorb_barline_anticipations, filter_bass_octave_overtones

    raw_evs = [
        # Bass G2 + quiet short G3 2nd-harmonic ghost -> G3 must be dropped
        NoteEvent(pitch_midi=43, start_sec=2.21, end_sec=4.54, amplitude=0.71),
        NoteEvent(pitch_midi=55, start_sec=2.23, end_sec=2.61, amplitude=0.36),
        # Intentional upper-register piano octave (C5 + C6) -> both must stay
        NoteEvent(pitch_midi=72, start_sec=5.00, end_sec=6.50, amplitude=0.70),
        NoteEvent(pitch_midi=84, start_sec=5.01, end_sec=5.30, amplitude=0.35),
    ]
    kept_pitches = [e.pitch_midi for e in filter_bass_octave_overtones(raw_evs)]
    assert 55 not in kept_pitches
    assert 43 in kept_pitches and 72 in kept_pitches and 84 in kept_pitches

    beat_evs = [
        # Early D2 anticipation crossing barline 3.0 -> must snap to 3.0
        {"start_q": Fraction(11, 4), "end_q": Fraction(6, 1), "pitch_midi": 38, "amplitude": 0.68},
        # Short melodic 16th pickup ending cleanly at barline 3.0 (no downbeat match) -> must stay
        {"start_q": Fraction(11, 4), "end_q": Fraction(3, 1), "pitch_midi": 74, "amplitude": 0.60},
    ]
    absorbed = absorb_barline_anticipations(beat_evs, bar_len_q=3.0)
    d2 = [e for e in absorbed if e["pitch_midi"] == 38][0]
    d5 = [e for e in absorbed if e["pitch_midi"] == 74][0]
    assert d2["start_q"] == Fraction(3, 1)
    assert d5["start_q"] == Fraction(11, 4)


def test_select_initial_preset_ballad_and_standard():
    from app.worker import select_initial_preset

    # Slow sparse solo piano (Gymnopedie-like: ~1.1 attacks/sec, 100% other)
    ballad_events = {
        "vocals": [],
        "bass": [],
        "other": [
            {"pitch_midi": 43, "start_sec": i * 0.9, "end_sec": i * 0.9 + 2.0, "amplitude": 0.65}
            for i in range(40)
        ],
    }
    p_ballad = select_initial_preset(ballad_events, detected_bpm=68.2, duration_sec=40.0)
    assert p_ballad["preset"] == "ballad_solo_piano"
    assert p_ballad["quantize_grid"] == "1/8"
    assert p_ballad["min_velocity"] == 0.35
    assert p_ballad["min_duration_ms"] == 120.0

    # Dense multi-stem pop track -> Standard (1/16, 0.25, 60ms)
    pop_events = {
        "vocals": [{"pitch_midi": 64, "start_sec": i * 0.2, "end_sec": i * 0.2 + 0.18, "amplitude": 0.7} for i in range(60)],
        "bass": [{"pitch_midi": 40, "start_sec": i * 0.5, "end_sec": i * 0.5 + 0.4, "amplitude": 0.7} for i in range(24)],
        "other": [{"pitch_midi": 60, "start_sec": i * 0.25, "end_sec": i * 0.25 + 0.2, "amplitude": 0.6} for i in range(48)],
    }
    p_pop = select_initial_preset(pop_events, detected_bpm=120.0, duration_sec=12.0)
    assert p_pop["preset"] == "standard"
    assert p_pop["quantize_grid"] == "1/16"
    assert p_pop["min_velocity"] == 0.25
    assert p_pop["min_duration_ms"] == 60.0
