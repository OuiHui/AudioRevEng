"""Unit tests for symbolic meter & downbeat-phase refinement (`pipeline.meter`)."""

from __future__ import annotations

import pytest

from pipeline.common import BeatGrid, NoteEvent, RawEvents
from pipeline.meter import (
    estimate_meter_and_phase,
    parse_time_signature_override,
    refine_beat_grid_meter,
)
from pipeline.quantize import build_beat_grid, quantize_events_to_parts


def _make_waltz_events(beats_sec: list[float], bars: int = 16, phase: int = 0) -> list[NoteEvent]:
    """Synthesize a 3/4 waltz (bass on beat 1, repeated dyad on beats 2 & 3) shifting harmony each bar."""
    chords = [
        (52, (55, 59)),  # Em
        (55, (59, 62)),  # G
        (48, (55, 60)),  # C
        (50, (57, 62)),  # D
    ]
    events: list[NoteEvent] = []
    for bar in range(bars):
        bass, (c1, c2) = chords[bar % len(chords)]
        base = phase + bar * 3
        if base + 2 >= len(beats_sec):
            break
        events.append(NoteEvent(bass, beats_sec[base], beats_sec[base] + 0.45, 0.8))
        for b in (base + 1, base + 2):
            events.append(NoteEvent(c1, beats_sec[b], beats_sec[b] + 0.45, 0.65))
            events.append(NoteEvent(c2, beats_sec[b], beats_sec[b] + 0.45, 0.65))
    return events


def _make_four_four_events(beats_sec: list[float], bars: int = 16) -> list[NoteEvent]:
    """Synthesize a 4/4 progression (bass root on beat 1, upper chords on beats 2-4)."""
    chords = [
        (48, (60, 64)),  # C
        (43, (59, 62)),  # G
        (45, (60, 64)),  # Am
        (41, (60, 65)),  # F
    ]
    events: list[NoteEvent] = []
    for bar in range(bars):
        bass, (c1, c2) = chords[bar % len(chords)]
        base = bar * 4
        if base + 3 >= len(beats_sec):
            break
        events.append(NoteEvent(bass, beats_sec[base], beats_sec[base] + 0.45, 0.85))
        for b in (base + 1, base + 2, base + 3):
            events.append(NoteEvent(c1, beats_sec[b], beats_sec[b] + 0.45, 0.6))
            events.append(NoteEvent(c2, beats_sec[b], beats_sec[b] + 0.45, 0.6))
    return events


def test_parse_time_signature_override():
    assert parse_time_signature_override("3/4") == ("3/4", 3)
    assert parse_time_signature_override(" 6 / 8 ") == ("6/8", 6)
    with pytest.raises(ValueError, match="Invalid"):
        parse_time_signature_override("9/16")
    with pytest.raises(ValueError, match="Unsupported"):
        parse_time_signature_override("3/2")


def test_waltz_mislabeled_as_four_four_is_corrected_to_three_four():
    beats = [0.25 + 0.5 * i for i in range(60)]
    bg = build_beat_grid(beats, beats[::4])
    assert bg.time_signature == "4/4"

    evs = _make_waltz_events(beats, bars=18, phase=0)
    refined, est = refine_beat_grid_meter(bg, evs)
    assert refined.time_signature == "3/4"
    assert est.source == "symbolic"
    assert est.overridden is True
    assert est.phase == 0
    assert est.scores["3/4"] > est.scores["4/4"]
    assert est.scores["3/4"] > est.scores["6/8"]
    assert len(refined.downbeats_sec) == 20


def test_waltz_with_bass_octave_ghosts_still_detects_three_four():
    beats = [0.25 + 0.5 * i for i in range(60)]
    bg = build_beat_grid(beats, beats[::4])
    evs = _make_waltz_events(beats, bars=18, phase=0)
    # Inject low-amplitude octave ghosts on beats 2 & 3 (just like basic-pitch on Wintry).
    for bar in range(18):
        for off in (1, 2):
            idx = bar * 3 + off
            if idx < len(beats):
                evs.append(NoteEvent(40, beats[idx] + 0.05, beats[idx] + 0.14, 0.31))

    refined, est = refine_beat_grid_meter(bg, evs)
    assert refined.time_signature == "3/4"
    assert est.source == "symbolic"
    assert est.phase == 0


def test_four_four_progression_stays_four_four():
    beats = [0.25 + 0.5 * i for i in range(72)]
    bg = build_beat_grid(beats, beats[::4])
    evs = _make_four_four_events(beats, bars=16)

    refined, est = refine_beat_grid_meter(bg, evs)
    assert refined.time_signature == "4/4"
    assert est.source == "beat_this"
    assert est.overridden is False
    assert est.scores["4/4"] > est.scores["3/4"]


def test_manual_override_and_phase_shift_alignment():
    beats = [0.5 + 0.5 * i for i in range(48)]
    bg = build_beat_grid(beats, beats[::4])
    # Genuine pickup beat at index 0; first waltz downbeat lands at index 1.
    evs = [NoteEvent(67, beats[0], beats[0] + 0.4, 0.6)] + _make_waltz_events(beats, bars=14, phase=1)

    refined, est = refine_beat_grid_meter(bg, evs, time_signature_override="3/4")
    assert refined.time_signature == "3/4"
    assert est.source == "override"
    assert est.phase == 1

    # Shifting by (3 - 1) % 3 = 2 places pickup beat on m.1 beat 3 and first waltz bar on m.2 beat 1.
    raw = RawEvents(job_id="phase-shift-test", stems={"vocals": [], "bass": [], "other": evs})
    parts = quantize_events_to_parts(
        raw_events=raw,
        beat_grid=refined,
        active_stems=["other"],
        quantize_grid="1/8",
        min_velocity=0.25,
        min_duration_ms=50.0,
        beat_phase_shift=(3 - est.phase) % 3,
    )
    notes = list(parts["other"].recurse().notes)
    assert float(notes[0].offset) == 2.0  # Pickup G4 on beat 3 of m.1
    assert int(notes[1].pitch.midi) == 52 and float(notes[1].offset) == 3.0  # E3 downbeat on m.2 beat 1


def test_short_track_preserves_existing_meter():
    beats = [0.5 + 0.5 * i for i in range(6)]
    evs = [NoteEvent(60, t, t + 0.4, 0.8) for t in beats]
    est = estimate_meter_and_phase(beats, evs, current_time_signature="4/4")
    assert est.time_signature == "4/4"
    assert est.source == "beat_this"
    assert est.overridden is False
