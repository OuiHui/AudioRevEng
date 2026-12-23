"""Stage 3 tests: beat_this tracking wrapper, fallback grids, triplets, fragment merging, pickups."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import pytest

from pipeline.common import NoteEvent, RawEvents
from pipeline.quantize import (
    BeatThisTracker,
    _choose_beat_divisor,
    _merge_attack_split_fragments,
    build_beat_grid,
    quantize_events_to_parts,
    run_beat_tracking,
)


def test_build_beat_grid_fallback_120_bpm_when_fewer_than_two_beats():
    grid = build_beat_grid(beats_sec=[0.5], downbeats_sec=[], fallback_duration_sec=6.0)
    assert math.isclose(grid.bpm, 120.0, abs_tol=0.1)
    assert grid.time_signature == "4/4"
    assert len(grid.beats_sec) >= 12
    assert grid.downbeats_sec[0] == 0.0


def test_run_beat_tracking_persists_beat_grid_json(tmp_path: Path):
    class FakeTracker:
        def track(self, full_mix_wav_path: Path):
            assert full_mix_wav_path.name == "input_std.wav"
            beats = [0.4 + 0.5 * i for i in range(16)]
            downbeats = beats[::4]
            return beats, downbeats

    dummy_mix = tmp_path / "input_std.wav"
    dummy_mix.write_bytes(b"RIFF")

    grid = run_beat_tracking(
        full_mix_wav_path=dummy_mix,
        job_dir=tmp_path,
        fallback_duration_sec=8.0,
        beat_tracker=FakeTracker(),
    )
    saved = json.loads((tmp_path / "beat_grid.json").read_text(encoding="utf-8"))
    assert math.isclose(grid.bpm, 120.0, abs_tol=0.5)
    assert saved["time_signature"] == "4/4"
    assert len(saved["beats_sec"]) >= 16


def test_choose_beat_divisor_picks_triplet_only_for_true_thirds():
    # Onsets at 0, 1/3, 2/3 -> clearly triplet
    assert _choose_beat_divisor([0.0, 0.33, 0.67], (4, 3)) == 3
    # Onsets near 0, 0.25, 0.5, 0.75 -> binary 16th grid
    assert _choose_beat_divisor([0.0, 0.26, 0.51, 0.74], (4, 3)) == 4
    # Single divisor option always returns itself
    assert _choose_beat_divisor([0.33], (2,)) == 2


def test_merge_attack_split_fragments_collapses_micro_gaps():
    events = [
        # Two fragments of C4 separated by 25ms gap (short first fragment 120ms) -> merge
        NoteEvent(pitch_midi=60, start_sec=1.00, end_sec=1.12, amplitude=0.65),
        NoteEvent(pitch_midi=60, start_sec=1.145, end_sec=1.60, amplitude=0.80),
        # Distinct repeated C4 separated by 200ms -> keep separate
        NoteEvent(pitch_midi=60, start_sec=1.80, end_sec=2.30, amplitude=0.75),
    ]
    merged = _merge_attack_split_fragments(events)
    assert len(merged) == 2
    assert math.isclose(merged[0].start_sec, 1.00, abs_tol=1e-6)
    assert math.isclose(merged[0].end_sec, 1.60, abs_tol=1e-6)
    assert math.isclose(merged[0].amplitude, 0.80, abs_tol=1e-6)
    assert math.isclose(merged[1].start_sec, 1.80, abs_tol=1e-6)


def test_pickup_cluster_is_preserved_and_shifted_to_non_negative_offsets():
    # Beat 1 starts at 2.0s (120 BPM = 0.5s/beat). Two pickup notes occur at 1.0s & 1.5s (-2 and -1 beats).
    beats = [2.0 + 0.5 * i for i in range(12)]
    beat_grid = build_beat_grid(beats, beats[::4])

    raw = RawEvents(
        job_id="pickup-test",
        stems={
            "vocals": [
                NoteEvent(pitch_midi=64, start_sec=1.0, end_sec=1.45, amplitude=0.75),
                NoteEvent(pitch_midi=67, start_sec=1.5, end_sec=1.95, amplitude=0.75),
                NoteEvent(pitch_midi=72, start_sec=2.0, end_sec=2.90, amplitude=0.85),
            ],
            "bass": [],
            "other": [],
        },
    )
    parts = quantize_events_to_parts(raw, beat_grid, ["vocals"], "1/16", 0.25, 50.0)
    notes = list(parts["vocals"].recurse().notes)
    assert [int(n.pitch.midi) for n in notes] == [64, 67, 72]
    assert all(float(n.offset) >= 0.0 for n in notes)
    assert float(notes[2].offset) > float(notes[0].offset)


def test_beat_this_tracker_mocked_and_missing_dep_error(tmp_path: Path, monkeypatch):
    class FakeFile2Beats:
        def __init__(self, checkpoint_path, device, dbn):
            self.device = device

        def __call__(self, path):
            return [0.5, 1.0, 1.5, 2.0], [0.5]

    fake_bt_inf = types.ModuleType("beat_this.inference")
    fake_bt_inf.File2Beats = FakeFile2Beats
    fake_bt_pkg = types.ModuleType("beat_this")
    fake_bt_pkg.inference = fake_bt_inf
    monkeypatch.setitem(sys.modules, "beat_this", fake_bt_pkg)
    monkeypatch.setitem(sys.modules, "beat_this.inference", fake_bt_inf)

    beats, dbs = BeatThisTracker(device="cpu").track(tmp_path / "mix.wav")
    assert beats == [0.5, 1.0, 1.5, 2.0]
    assert dbs == [0.5]

    real_import = __import__

    def fail_beat_this(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("beat_this"):
            raise ImportError("No module named 'beat_this'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fail_beat_this)
    with pytest.raises(RuntimeError, match="beat-this"):
        BeatThisTracker(device="cpu").track(tmp_path / "mix.wav")
