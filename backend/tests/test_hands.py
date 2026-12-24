"""Tests for Viterbi DP piano hand splitting, pedal-overlap trimming, solo bypass, and bar-level grid gating."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from pipeline.common import NoteEvent, RawEvents
from pipeline.engrave_prep import _trim_pedal_overlaps, split_grand_staff
from pipeline.hands import assign_piano_hands
from pipeline.quantize import build_beat_grid, quantize_events_to_parts
from pipeline.separate import detect_solo_instrument_bypass
from tests.conftest import write_test_wav


def test_wintry_intro_keeps_b3_d4_in_lh_and_wakes_rh_for_melody():
    from music21 import note, stream  # type: ignore

    part = stream.Part(id="other")
    # m.1: E3 (pedal overlapping beat 2) -> [G3, B3] -> [G3, B3]
    part.insert(0.0, note.Note(52, quarterLength=1.5))
    for off in (1.0, 2.0):
        part.insert(off, note.Note(55, quarterLength=1.0))
        part.insert(off, note.Note(59, quarterLength=1.0))
    # m.2: G3 (pedal overlapping beat 2) -> [B3, D4] -> [B3, D4]
    part.insert(3.0, note.Note(55, quarterLength=1.5))
    for off in (4.0, 5.0):
        part.insert(off, note.Note(59, quarterLength=1.0))
        part.insert(off, note.Note(62, quarterLength=1.0))
    # m.3: Melody enters cleanly at B4(71) -> D5(74) over LH E3 -> [G3, B3]
    part.insert(6.0, note.Note(52, quarterLength=1.0))
    part.insert(7.0, note.Note(55, quarterLength=1.0))
    part.insert(7.0, note.Note(59, quarterLength=1.0))
    part.insert(7.0, note.Note(71, quarterLength=1.0))
    part.insert(8.0, note.Note(74, quarterLength=1.0))

    rh, lh = split_grand_staff(part, split_point_midi=60)
    rh_early = [el for el in rh.recurse().notes if float(el.offset) < 6.0]
    lh_early = [el for el in lh.recurse().notes if float(el.offset) < 6.0]
    assert rh_early == [], f"Expected RH silent in m.1-2, got {rh_early}"
    assert len(lh_early) >= 6

    rh_late = sorted(
        int(p.midi)
        for el in rh.recurse().notes
        if float(el.offset) >= 6.0
        for p in (el.pitches if el.isChord else [el.pitch])
    )
    assert rh_late == [71, 74]


def test_assign_piano_hands_routes_wide_pedal_chord_to_rh():
    # G2 (43) sustained 3q + beat-2 chord [B3(59), D4(62), F#4(66)]
    raw_notes = [
        (Fraction(0), Fraction(3), 43, 90),
        (Fraction(1), Fraction(2), 59, 80),
        (Fraction(1), Fraction(2), 62, 80),
        (Fraction(1), Fraction(2), 66, 80),
    ]
    assigned = assign_piano_hands(raw_notes, split_point_midi=60)
    assert assigned[(Fraction(0), 43)] is False
    assert assigned[(Fraction(1), 59)] is True
    assert assigned[(Fraction(1), 62)] is True
    assert assigned[(Fraction(1), 66)] is True


def test_trim_pedal_overlaps_trims_short_tail_and_snaps_full_bar_pedal():
    bar_ql = Fraction(3, 1)
    # Short 0.5q tail bleeding into beat 2 -> trimmed to 1.0q
    evs_short = [
        {"start": Fraction(0), "end": Fraction(3, 2), "pitches": [52], "vel": 90, "tie": None},
        {"start": Fraction(1), "end": Fraction(2), "pitches": [55, 59], "vel": 80, "tie": None},
    ]
    out_short = _trim_pedal_overlaps(evs_short, bar_ql)
    assert out_short[0]["end"] == Fraction(1)
    assert out_short[1]["start"] == Fraction(1)

    # Full-bar beat-1 pedal (2.5q in 3/4) under upper chord at beat 2 -> snapped cleanly to 3.0q
    evs_pedal = [
        {"start": Fraction(0), "end": Fraction(5, 2), "pitches": [43], "vel": 90, "tie": None},
        {"start": Fraction(1), "end": Fraction(3), "pitches": [59, 62, 66], "vel": 80, "tie": None},
    ]
    out_pedal = _trim_pedal_overlaps(evs_pedal, bar_ql)
    assert out_pedal[0]["end"] == Fraction(3)


def test_detect_solo_instrument_bypass_distinguishes_solo_vs_band(tmp_path: Path):
    in_wav = write_test_wav(tmp_path / "input_std.wav", duration_sec=0.5, amplitude=0.2)
    other_solo = write_test_wav(tmp_path / "other_solo.wav", duration_sec=0.5, amplitude=0.185)
    voc_silent = write_test_wav(tmp_path / "voc_silent.wav", duration_sec=0.5, amplitude=0.0002)
    drums_silent = write_test_wav(tmp_path / "drums_silent.wav", duration_sec=0.5, amplitude=0.0005)
    assert detect_solo_instrument_bypass(
        in_wav,
        {"other": other_solo, "vocals": voc_silent, "drums": drums_silent},
    ) is True

    voc_loud = write_test_wav(tmp_path / "voc_loud.wav", duration_sec=0.5, amplitude=0.05)
    assert detect_solo_instrument_bypass(
        in_wav,
        {"other": other_solo, "vocals": voc_loud, "drums": drums_silent},
    ) is False


def test_per_bar_mdl_grid_gates_isolated_sixteenth_glitch():
    beats = [0.0 + 0.5 * i for i in range(12)]  # 120 BPM, 2 bars of 4/4+
    bg = build_beat_grid(beats, beats[::4])
    events = [
        # Bar 1: single isolated jittery onset at 0.25q -> should stay snapped to 1/8 grid!
        NoteEvent(60, 0.0, 0.45, 0.8),
        NoteEvent(62, 0.13, 0.45, 0.7),  # ~0.26 beat (only 1 odd-16th onset in bar 1)
        NoteEvent(64, 0.5, 0.95, 0.8),
        # Bar 2: genuine 16th-note phrasing (multiple distinct odd-16th onsets) -> unlocks 1/16!
        NoteEvent(67, 2.0, 2.11, 0.8),
        NoteEvent(69, 2.125, 2.24, 0.8),  # 0.25 beat
        NoteEvent(71, 2.25, 2.36, 0.8),
        NoteEvent(72, 2.375, 2.49, 0.8),  # 0.75 beat
    ]
    raw = RawEvents(job_id="mdl-test", stems={"vocals": [], "bass": [], "other": events})
    parts = quantize_events_to_parts(raw, bg, ["other"], "1/16", 0.25, 50.0)
    bar1_offs = [float(n.offset) for n in parts["other"].recurse().notes if float(n.offset) < 4.0]
    bar2_offs = [float(n.offset) for n in parts["other"].recurse().notes if float(n.offset) >= 4.0]

    assert all(abs((o * 2.0) - round(o * 2.0)) < 1e-6 for o in bar1_offs), bar1_offs
    assert any(abs((o * 2.0) - round(o * 2.0)) > 0.1 for o in bar2_offs), bar2_offs
