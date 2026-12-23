"""Stage 4 tests: enharmonic spelling in flat keys, key overrides, sync_map meters, empty fallback."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from pipeline.common import NoteEvent, RawEvents
from pipeline.engrave_prep import (
    _apply_enharmonic_spelling,
    build_sync_map,
    parse_key_override,
    prepare_score_and_sync_map,
)
from pipeline.quantize import build_beat_grid, quantize_events_to_parts


def test_parse_key_override_valid_and_invalid():
    k_obj, label = parse_key_override("Bb minor")
    assert label == "Bb minor"
    assert k_obj.sharps == -5

    k_maj, label_maj = parse_key_override("f# maj")
    assert label_maj == "F# major"
    assert k_maj.sharps == 6

    with pytest.raises(ValueError, match="Invalid key_override"):
        parse_key_override("H superlocrian")


def test_apply_enharmonic_spelling_prefers_flats_in_bb_major():
    from music21 import key, note, stream  # type: ignore

    p = stream.Part(id="vocals")
    # MIDI 70 (A#4 / Bb4) and 63 (D#4 / Eb4) written explicitly with sharp spellings
    n1 = note.Note("A#4", quarterLength=1.0)
    n2 = note.Note("D#4", quarterLength=1.0)
    p.insert(0.0, n1)
    p.insert(1.0, n2)

    _apply_enharmonic_spelling(p, key.Key("B-", "major"))
    spelled = [el.nameWithOctave for el in p.recurse().notes]
    assert spelled == ["B-4", "E-4"]


def test_build_sync_map_for_3_4_and_6_8_meters():
    beats_3_4 = [0.5 * i for i in range(9)]  # 3 bars of 3/4
    grid_3_4 = build_beat_grid(beats_3_4, beats_3_4[::3])
    smap_3_4 = build_sync_map(grid_3_4, total_measures=2)
    assert smap_3_4.time_signature == "3/4"
    assert len(smap_3_4.points) == 6
    assert [(pt.measure, pt.beat) for pt in smap_3_4.points] == [
        (1, 1.0),
        (1, 2.0),
        (1, 3.0),
        (2, 1.0),
        (2, 2.0),
        (2, 3.0),
    ]

    beats_6_8 = [0.5 * i for i in range(12)]
    grid_6_8 = build_beat_grid(beats_6_8, beats_6_8[::6])
    smap_6_8 = build_sync_map(grid_6_8, total_measures=2)
    assert smap_6_8.time_signature == "6/8"
    assert len(smap_6_8.points) == 6  # 3 quarter-note beats per 6/8 bar * 2 measures


def test_empty_stems_fallback_emits_valid_grand_staff_musicxml(tmp_path: Path):
    beats = [0.5 * i for i in range(8)]
    beat_grid = build_beat_grid(beats, beats[::4])
    raw = RawEvents(job_id="empty-test", stems={"vocals": [], "bass": [], "other": []})

    parts = quantize_events_to_parts(raw, beat_grid, ["vocals", "bass", "other"], "1/16", 0.25, 50.0)
    res = prepare_score_and_sync_map(parts, beat_grid, tmp_path, split_point_midi=60, title="Empty Song")

    assert res.musicxml_path.is_file()
    assert res.sync_map_path.is_file()
    assert res.total_measures >= 1
    assert len(list(res.score.parts)) == 2  # Braced Piano grand staff fallback

    root = ET.parse(str(res.musicxml_path)).getroot()
    rests = root.findall(".//note/rest")
    assert len(rests) >= 2
    sync_data = json.loads(res.sync_map_path.read_text(encoding="utf-8"))
    assert len(sync_data["points"]) == res.total_measures * 4
