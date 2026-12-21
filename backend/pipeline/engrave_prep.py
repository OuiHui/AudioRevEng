"""Stage 4: Key analysis, clef/grand-staff splitting, notation hygiene, MusicXML & sync_map.json."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .common import DEFAULT_SPLIT_POINT_MIDI, BeatGrid, SyncMap, SyncPoint
from .quantize import beat_to_time

logger = logging.getLogger(__name__)


@dataclass
class EngravePrepResult:
    musicxml_path: Path
    sync_map_path: Path
    detected_key: str
    time_signature: str
    bpm: float
    total_measures: int
    score: object


def _collapse_same_offset_chords(raw_part):
    """Group simultaneous notes with distinct pitches into chords to keep notation readable."""
    from music21 import chord, note, stream  # type: ignore

    by_offset_and_dur: dict[tuple[float, float], list] = {}
    for elem in raw_part.recurse().notes:
        off = round(float(elem.offset), 4)
        dur = round(float(elem.quarterLength), 4)
        if dur <= 0:
            continue
        by_offset_and_dur.setdefault((off, dur), []).append(elem)

    grouped = stream.Part(id=raw_part.id)
    grouped.partName = raw_part.partName
    for (off, dur), elems in sorted(by_offset_and_dur.items()):
        seen_pitches: dict[int, int] = {}
        for el in elems:
            vel = int(el.volume.velocity) if el.volume and el.volume.velocity is not None else 90
            midi_val = int(el.pitch.midi)
            if midi_val not in seen_pitches or vel > seen_pitches[midi_val]:
                seen_pitches[midi_val] = vel
        pitches = sorted(seen_pitches.keys())
        max_vel = max(seen_pitches.values())
        if len(pitches) == 1:
            n = note.Note(pitches[0])
            n.quarterLength = _safe_ql(dur)
            n.volume.velocity = max_vel
            grouped.insert(_safe_ql(off), n)
        else:
            c = chord.Chord(pitches)
            c.quarterLength = _safe_ql(dur)
            c.volume.velocity = max_vel
            grouped.insert(_safe_ql(off), c)
    return grouped


def _safe_ql(value: float) -> float:
    """Convert rounded floats back to exact simple fractions when close (supports triplets)."""
    frac = Fraction(value).limit_denominator(24)
    return float(frac)


def enforce_monophonic_vocals(vocal_part):
    """Sort vocal notes by offset; keep highest-velocity note on ties; truncate overlaps."""
    from music21 import note, stream  # type: ignore

    items: list[tuple[float, float, int, int]] = []
    for elem in vocal_part.recurse().notes:
        off = max(0.0, float(elem.offset))
        dur = float(elem.quarterLength)
        if dur <= 0:
            continue
        if elem.isChord:
            top = max(elem.notes, key=lambda n: (n.pitch.midi, n.volume.velocity or 0))
            pitch_midi = int(top.pitch.midi)
            vel = int(top.volume.velocity) if top.volume and top.volume.velocity is not None else 90
        else:
            pitch_midi = int(elem.pitch.midi)
            vel = int(elem.volume.velocity) if elem.volume and elem.volume.velocity is not None else 90
        items.append((off, dur, pitch_midi, vel))

    items.sort(key=lambda item: (item[0], -item[3], -item[2]))

    # Keep only the winning note when multiple start at practically the same offset.
    deduped: list[tuple[float, float, int, int]] = []
    for item in items:
        if deduped and abs(item[0] - deduped[-1][0]) < 1e-3:
            continue
        deduped.append(item)

    mono = stream.Part(id=vocal_part.id or "vocals")
    mono.partName = "Vocals"
    for idx, (off, dur, pitch_midi, vel) in enumerate(deduped):
        end_off = off + dur
        if idx + 1 < len(deduped):
            next_off = deduped[idx + 1][0]
            if end_off > next_off:
                dur = next_off - off
        if dur <= 1e-4:
            continue
        n = note.Note(pitch_midi)
        n.quarterLength = _safe_ql(dur)
        n.volume.velocity = vel
        mono.insert(_safe_ql(off), n)
    return mono


def split_grand_staff(other_part, split_point_midi: int = DEFAULT_SPLIT_POINT_MIDI):
    """Split `other` into Treble (>= split_point_midi) and Bass (< split_point_midi) PartStaff objects."""
    from music21 import note, stream  # type: ignore

    treble = stream.PartStaff(id="other_treble")
    treble.partName = "Other"
    bass = stream.PartStaff(id="other_bass")
    bass.partName = "Other"

    for elem in other_part.recurse().notes:
        off = _safe_ql(max(0.0, float(elem.offset)))
        dur = _safe_ql(float(elem.quarterLength))
        if dur <= 0:
            continue
        vel = int(elem.volume.velocity) if elem.volume and elem.volume.velocity is not None else 90
        pitches = [p.midi for p in elem.pitches] if elem.isChord else [int(elem.pitch.midi)]
        for pitch_midi in pitches:
            n = note.Note(pitch_midi)
            n.quarterLength = dur
            n.volume.velocity = vel
            if pitch_midi >= split_point_midi:
                treble.insert(off, n)
            else:
                bass.insert(off, n)

    treble = _collapse_same_offset_chords_as_partstaff(treble)
    bass = _collapse_same_offset_chords_as_partstaff(bass)
    return treble, bass


def _collapse_same_offset_chords_as_partstaff(part_staff):
    """Group simultaneous notes into chords while preserving PartStaff type."""
    from music21 import chord, note, stream  # type: ignore

    by_offset_and_dur: dict[tuple[float, float], list] = {}
    for elem in part_staff.recurse().notes:
        off = round(float(elem.offset), 4)
        dur = round(float(elem.quarterLength), 4)
        if dur <= 0:
            continue
        by_offset_and_dur.setdefault((off, dur), []).append(elem)

    grouped = stream.PartStaff(id=part_staff.id)
    grouped.partName = part_staff.partName
    for (off, dur), elems in sorted(by_offset_and_dur.items()):
        seen_pitches: dict[int, int] = {}
        for el in elems:
            vel = int(el.volume.velocity) if el.volume and el.volume.velocity is not None else 90
            midi_val = int(el.pitch.midi)
            if midi_val not in seen_pitches or vel > seen_pitches[midi_val]:
                seen_pitches[midi_val] = vel
        pitches = sorted(seen_pitches.keys())
        max_vel = max(seen_pitches.values())
        if len(pitches) == 1:
            n = note.Note(pitches[0])
            n.quarterLength = _safe_ql(dur)
            n.volume.velocity = max_vel
            grouped.insert(_safe_ql(off), n)
        else:
            c = chord.Chord(pitches)
            c.quarterLength = _safe_ql(dur)
            c.volume.velocity = max_vel
            grouped.insert(_safe_ql(off), c)
    return grouped


def _detect_global_key(parts: list):
    """Estimate key signature across all pitched parts, defaulting to C major if too sparse."""
    from music21 import key, stream  # type: ignore

    analysis_score = stream.Score()
    note_count = 0
    for part in parts:
        note_count += sum(1 for _ in part.recurse().notes)
        analysis_score.insert(0.0, part)

    if note_count < 3:
        k = key.Key("C")
        return k, "C major"

    try:
        estimated = analysis_score.analyze("key")
        if estimated is None:
            raise ValueError("music21 returned None for key analysis")
        label = f"{estimated.tonic.name.replace('-', 'b')} {estimated.mode}"
        return estimated, label
    except Exception as exc:
        logger.warning("Key analysis failed (%s); falling back to C major", exc)
        k = key.Key("C")
        return k, "C major"


def _apply_enharmonic_spelling(part, detected_key) -> None:
    """Respell notes consistently with the detected key signature (flat keys -> flats, etc.)."""
    from music21 import pitch  # type: ignore

    prefer_flats = detected_key.sharps < 0
    for elem in part.recurse().notes:
        pitches = elem.pitches if elem.isChord else (elem.pitch,)
        for p in pitches:
            if p.accidental is None or p.accidental.alter == 0:
                continue
            if prefer_flats and p.accidental.alter > 0:
                alt = p.getEnharmonic()
                if alt.accidental is not None and alt.accidental.alter <= 0:
                    p.step = alt.step
                    p.accidental = alt.accidental
                    p.octave = alt.octave
            elif not prefer_flats and p.accidental.alter < 0:
                alt = p.getEnharmonic()
                if alt.accidental is not None and alt.accidental.alter >= 0:
                    p.step = alt.step
                    p.accidental = alt.accidental
                    p.octave = alt.octave
    _ = pitch


def _format_part(
    raw_part,
    clef_obj,
    key_obj,
    time_sig_str: str,
    bpm: float,
    total_ql: float,
    include_tempo: bool = False,
    inst_obj=None,
):
    """Apply CRITICAL music21 guardrails in exact order:
    1. Explicitly insert TimeSignature, KeySignature, Clef at Measure 1.
    2. Run makeMeasures() -> makeTies() -> makeBeams() -> makeAccidentals().
    """
    from music21 import key, meter, note, stream, tempo  # type: ignore

    ts = meter.TimeSignature(time_sig_str)
    ks = key.KeySignature(key_obj.sharps)
    bar_ql = float(ts.barDuration.quarterLength)
    target_ql = max(bar_ql, math.ceil(total_ql / bar_ql) * bar_ql)

    working = stream.PartStaff(id=raw_part.id) if isinstance(raw_part, stream.PartStaff) else stream.Part(id=raw_part.id)
    working.partName = raw_part.partName

    if inst_obj is not None:
        working.insert(0.0, inst_obj)
    working.insert(0.0, clef_obj)
    working.insert(0.0, ts)
    working.insert(0.0, ks)
    if include_tempo:
        working.insert(0.0, tempo.MetronomeMark(number=round(float(bpm), 1)))

    for elem in raw_part.recurse().notes:
        working.insert(float(elem.offset), elem)

    # Pad to consistent final measure length so barlines align across every staff.
    current_end = float(working.highestTime)
    if current_end < target_ql - 1e-4:
        gap = target_ql - current_end
        rest = note.Rest(quarterLength=gap)
        working.insert(current_end, rest)

    # Step 1: makeMeasures()
    measured = working.makeMeasures(inPlace=False)
    if isinstance(raw_part, stream.PartStaff) and not isinstance(measured, stream.PartStaff):
        converted = stream.PartStaff(id=raw_part.id)
        converted.partName = raw_part.partName
        for m in measured:
            converted.append(m)
        measured = converted
    measured.id = raw_part.id
    measured.partName = raw_part.partName

    # Explicitly guarantee Clef, KeySignature, and TimeSignature live inside Measure 1.
    measures = list(measured.getElementsByClass(stream.Measure))
    if not measures:
        m1 = stream.Measure(number=1)
        m1.insert(0.0, note.Rest(quarterLength=bar_ql))
        measured.insert(0.0, m1)
        measures = [m1]

    m1 = measures[0]
    if not m1.getElementsByClass(meter.TimeSignature):
        m1.insert(0.0, meter.TimeSignature(time_sig_str))
    if not m1.getElementsByClass(key.KeySignature):
        m1.insert(0.0, key.KeySignature(key_obj.sharps))
    if not m1.getElementsByClass(type(clef_obj)):
        m1.insert(0.0, clef_obj)
    if include_tempo and not m1.getElementsByClass(tempo.MetronomeMark):
        m1.insert(0.0, tempo.MetronomeMark(number=round(float(bpm), 1)))

    # Ensure trailing measures match target count cleanly.
    expected_measures = max(1, int(round(target_ql / bar_ql)))
    while len(measured.getElementsByClass(stream.Measure)) < expected_measures:
        next_num = len(measured.getElementsByClass(stream.Measure)) + 1
        m_pad = stream.Measure(number=next_num)
        m_pad.insert(0.0, note.Rest(quarterLength=bar_ql))
        measured.append(m_pad)

    # Step 2: makeTies()
    measured.makeTies(inPlace=True)

    # Step 3: makeBeams() (defensive per-measure fallback for irregular tuplets)
    try:
        measured.makeBeams(inPlace=True)
    except Exception as exc:
        logger.warning("Full-part makeBeams failed on '%s' (%s); applying per-measure", raw_part.id, exc)
        for m in measured.getElementsByClass(stream.Measure):
            try:
                m.makeBeams(inPlace=True)
            except Exception:
                continue

    # Step 4: makeAccidentals()
    measured.makeAccidentals(inPlace=True)

    return measured


def build_sync_map(
    beat_grid: BeatGrid,
    total_measures: int,
) -> SyncMap:
    """Create sync_map.json mapping `{measure, beat}` -> `audio_time_sec` using `beat_grid`."""
    from music21 import meter  # type: ignore

    ts = meter.TimeSignature(beat_grid.time_signature)
    bar_ql = float(ts.barDuration.quarterLength)
    # Emit one sync point per quarter-note beat inside each measure (e.g. 1..4 for 4/4, 1..3 for 3/4).
    beats_per_measure = max(1, int(round(bar_ql)))
    points: list[SyncPoint] = []
    for m_idx in range(total_measures):
        for b_idx in range(beats_per_measure):
            global_beat = m_idx * bar_ql + b_idx
            t_sec = beat_to_time(global_beat, beat_grid.beats_sec)
            points.append(
                SyncPoint(
                    measure=m_idx + 1,
                    beat=float(b_idx + 1),
                    time_sec=max(0.0, t_sec),
                )
            )
    return SyncMap(
        bpm=beat_grid.bpm,
        time_signature=beat_grid.time_signature,
        points=points,
    )


def prepare_score_and_sync_map(
    quantized_parts: dict[str, object],
    beat_grid: BeatGrid,
    job_dir: str | Path,
    split_point_midi: int = DEFAULT_SPLIT_POINT_MIDI,
    title: str = "Song-to-Notes Transcription",
) -> EngravePrepResult:
    """Execute Stage 4: build structured MusicXML score and sync_map.json."""
    from music21 import clef, instrument, layout, metadata, meter, stream  # type: ignore

    out_dir = Path(job_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocals_raw = quantized_parts.get("vocals") or stream.Part(id="vocals")
    bass_raw = quantized_parts.get("bass") or stream.Part(id="bass")
    other_raw = quantized_parts.get("other") or stream.Part(id="other")

    vocals_clean = enforce_monophonic_vocals(vocals_raw)
    bass_clean = _collapse_same_offset_chords(bass_raw)
    other_treble_raw, other_bass_raw = split_grand_staff(
        other_raw, split_point_midi=split_point_midi
    )

    non_empty_parts = [
        p
        for p in (vocals_clean, other_treble_raw, other_bass_raw, bass_clean)
        if sum(1 for _ in p.recurse().notes) > 0
    ]
    detected_key, key_label = _detect_global_key(non_empty_parts)

    for raw_p in (vocals_clean, other_treble_raw, other_bass_raw, bass_clean):
        _apply_enharmonic_spelling(raw_p, detected_key)

    ts = meter.TimeSignature(beat_grid.time_signature)
    bar_ql = float(ts.barDuration.quarterLength)
    max_note_end = max(
        (float(p.highestTime) for p in (vocals_clean, other_treble_raw, other_bass_raw, bass_clean)),
        default=bar_ql,
    )
    beat_grid_ql = float(max(len(beat_grid.beats_sec) - 1, 0))
    total_ql = max(bar_ql, max_note_end, min(beat_grid_ql, max_note_end + bar_ql))

    vocals_part = _format_part(
        raw_part=vocals_clean,
        clef_obj=clef.TrebleClef(),
        key_obj=detected_key,
        time_sig_str=beat_grid.time_signature,
        bpm=beat_grid.bpm,
        total_ql=total_ql,
        include_tempo=True,
        inst_obj=instrument.Vocalist(),
    )
    other_treble_part = _format_part(
        raw_part=other_treble_raw,
        clef_obj=clef.TrebleClef(),
        key_obj=detected_key,
        time_sig_str=beat_grid.time_signature,
        bpm=beat_grid.bpm,
        total_ql=total_ql,
        include_tempo=False,
        inst_obj=instrument.Piano(),
    )
    other_bass_part = _format_part(
        raw_part=other_bass_raw,
        clef_obj=clef.BassClef(),
        key_obj=detected_key,
        time_sig_str=beat_grid.time_signature,
        bpm=beat_grid.bpm,
        total_ql=total_ql,
        include_tempo=False,
        inst_obj=instrument.Piano(),
    )
    bass_part = _format_part(
        raw_part=bass_clean,
        clef_obj=clef.BassClef(),
        key_obj=detected_key,
        time_sig_str=beat_grid.time_signature,
        bpm=beat_grid.bpm,
        total_ql=total_ql,
        include_tempo=False,
        inst_obj=instrument.ElectricBass(),
    )

    score = stream.Score()
    score.metadata = metadata.Metadata()
    score.metadata.title = title
    score.metadata.composer = "Song-to-Notes MVP"

    score.insert(0.0, vocals_part)
    score.insert(0.0, other_treble_part)
    score.insert(0.0, other_bass_part)
    score.insert(0.0, bass_part)

    # Group `other` treble and bass staves into a braced piano Grand Staff.
    grand_staff_group = layout.StaffGroup(
        [other_treble_part, other_bass_part],
        name="Other",
        abbreviation="Pno.",
        symbol="brace",
        barTogether=True,
    )
    score.insert(0.0, grand_staff_group)

    musicxml_path = out_dir / "score.musicxml"
    score.write("musicxml", fp=str(musicxml_path))

    total_measures = max(
        len(list(p.getElementsByClass(stream.Measure)))
        for p in (vocals_part, other_treble_part, other_bass_part, bass_part)
    )
    sync_map = build_sync_map(beat_grid=beat_grid, total_measures=total_measures)
    sync_map_path = sync_map.save(out_dir / "sync_map.json")

    return EngravePrepResult(
        musicxml_path=musicxml_path,
        sync_map_path=sync_map_path,
        detected_key=key_label,
        time_signature=beat_grid.time_signature,
        bpm=beat_grid.bpm,
        total_measures=total_measures,
        score=score,
    )
