"""Stage 4: Key analysis, clef/grand-staff splitting, notation hygiene, MusicXML & sync_map.json."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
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
    key_candidates: list[str] = field(default_factory=list)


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


def split_grand_staff(
    other_part,
    split_point_midi: int = DEFAULT_SPLIT_POINT_MIDI,
    chord_cohesion: bool = True,
    hysteresis_semitones: int = 4,
    max_chord_span: int = 12,
):
    """Split `other` into Treble and Bass PartStaff objects with chord-cohesion hysteresis.

    Notes strictly beyond `split_point_midi ± hysteresis_semitones` go directly to their
    natural hand. Boundary notes (e.g. B3=59 or A3=57 inside a right-hand accompaniment
    chord `[B3, D4, F#4]` or `[A3, C#4, F#4]` over a sustained bass pedal) stay unified
    with their cohesive chord (`span <= max_chord_span`) instead of slicing across staves.
    """
    from music21 import note, stream  # type: ignore

    raw_notes: list[tuple[Fraction, Fraction, int, int]] = []
    for elem in other_part.recurse().notes:
        off = _to_exact_ql(max(0.0, float(elem.offset)))
        dur = _to_exact_ql(float(elem.quarterLength))
        if dur <= 0:
            continue
        vel = int(elem.volume.velocity) if elem.volume and elem.volume.velocity is not None else 90
        pitches = [int(p.midi) for p in elem.pitches] if elem.isChord else [int(elem.pitch.midi)]
        for pitch_midi in pitches:
            raw_notes.append((off, dur, pitch_midi, vel))

    by_offset: dict[Fraction, list[tuple[Fraction, int, int]]] = {}
    for off, dur, pitch_midi, vel in raw_notes:
        by_offset.setdefault(off, []).append((dur, pitch_midi, vel))

    treble = stream.PartStaff(id="other_treble")
    treble.partName = "Other"
    bass = stream.PartStaff(id="other_bass")
    bass.partName = "Other"

    # Track the furthest end offset of firmly-LH sustained notes (< split - hysteresis).
    lh_sustain_end = Fraction(0)
    low_edge = split_point_midi - hysteresis_semitones
    high_edge = split_point_midi + hysteresis_semitones

    for off in sorted(by_offset.keys()):
        items = by_offset[off]
        lh_bass_active = lh_sustain_end > off

        assignments: dict[int, bool] = {}  # pitch_midi -> True for treble, False for bass
        all_pitches = sorted({p for _d, p, _v in items})
        boundary = [p for p in all_pitches if low_edge <= p <= high_edge]

        for p in all_pitches:
            assignments[p] = p >= split_point_midi

        if chord_cohesion and boundary and len(all_pitches) >= 2:
            # Build the tightest cohesive chord containing the boundary pitches without
            # dragging in distant bass pedals or high melody lines.
            cohort = list(boundary)
            for p in sorted(all_pitches):
                if p in cohort:
                    continue
                if p < low_edge:
                    continue  # Never drag genuine bass notes (< low_edge) upward.
                new_span = max(cohort + [p]) - min(cohort + [p])
                if new_span <= max_chord_span:
                    cohort.append(p)

            if len(cohort) >= 2 and (max(cohort) - min(cohort)) <= max_chord_span:
                cohort_sorted = sorted(cohort)
                mid = len(cohort_sorted) // 2
                if len(cohort_sorted) % 2 == 1:
                    median_pitch = float(cohort_sorted[mid])
                else:
                    median_pitch = 0.5 * (cohort_sorted[mid - 1] + cohort_sorted[mid])

                # Keep cohesive boundary chord together on its median hand, or move to RH
                # if a sustained LH bass pedal is already ringing underneath.
                if lh_bass_active and max(cohort_sorted) >= split_point_midi:
                    send_treble = True
                elif median_pitch >= split_point_midi:
                    send_treble = True
                else:
                    send_treble = False
                for p in boundary:
                    assignments[p] = send_treble

        for dur, pitch_midi, vel in items:
            n = note.Note(pitch_midi)
            n.quarterLength = dur
            n.volume.velocity = vel
            if assignments[pitch_midi]:
                treble.insert(off, n)
            else:
                bass.insert(off, n)
                if pitch_midi < low_edge:
                    end_off = off + dur
                    if end_off > lh_sustain_end:
                        lh_sustain_end = end_off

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


_KEY_OVERRIDE_RE = re.compile(r"^\s*([A-Ga-g])([#b\-]?)\s*(?:(major|minor|maj|min))?\s*$", re.IGNORECASE)


def _format_key_label(key_obj) -> str:
    tonic = key_obj.tonic.name.replace("-", "b")
    return f"{tonic} {key_obj.mode}"


def parse_key_override(key_str: str):
    """Parse a user key override like `'D major'`, `'B minor'`, or `'Bb major'`."""
    from music21 import key  # type: ignore

    match = _KEY_OVERRIDE_RE.match(key_str or "")
    if not match:
        raise ValueError(
            f"Invalid key_override '{key_str}'. Expected format like 'D major' or 'B minor'."
        )
    step = match.group(1).upper()
    acc = match.group(2).replace("b", "-")
    raw_mode = (match.group(3) or "major").lower()
    mode = "minor" if raw_mode in ("minor", "min") else "major"
    tonic = f"{step}{acc}"
    k = key.Key(tonic, mode)
    return k, _format_key_label(k)


def _detect_global_key(parts: list, key_override: str | None = None):
    """Estimate key signature (returning top 3 candidates), honoring `key_override` if set."""
    from music21 import key, stream  # type: ignore

    analysis_score = stream.Score()
    note_count = 0
    for part in parts:
        note_count += sum(1 for _ in part.recurse().notes)
        analysis_score.insert(0.0, part)

    candidates: list[str] = []
    if note_count >= 3:
        try:
            estimated = analysis_score.analyze("key")
            if estimated is None:
                raise ValueError("music21 returned None for key analysis")
            primary_label = _format_key_label(estimated)
            candidates.append(primary_label)
            for alt in getattr(estimated, "alternateInterpretations", []) or []:
                alt_label = _format_key_label(alt)
                if alt_label not in candidates:
                    candidates.append(alt_label)
                if len(candidates) >= 3:
                    break
            detected_obj, detected_label = estimated, primary_label
        except Exception as exc:
            logger.warning("Key analysis failed (%s); falling back to C major", exc)
            detected_obj = key.Key("C")
            detected_label = "C major"
            candidates = ["C major"]
    else:
        detected_obj = key.Key("C")
        detected_label = "C major"
        candidates = ["C major"]

    if key_override and key_override.strip():
        override_obj, override_label = parse_key_override(key_override)
        return override_obj, override_label, candidates
    return detected_obj, detected_label, candidates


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


_CLEAN_NOTE_DURS: tuple[Fraction, ...] = (
    Fraction(4, 1),
    Fraction(3, 1),
    Fraction(2, 1),
    Fraction(3, 2),
    Fraction(1, 1),
    Fraction(3, 4),
    Fraction(2, 3),
    Fraction(1, 2),
    Fraction(1, 3),
    Fraction(1, 4),
)
_CLEAN_NOTE_DUR_SET: set[Fraction] = set(_CLEAN_NOTE_DURS)
_MAX_VOICES_PER_STAFF = 2


def _to_exact_ql(value) -> Fraction:
    """Convert a music21 offset/quarterLength (float or Fraction) to an exact Fraction."""
    if isinstance(value, Fraction):
        return value
    return Fraction(float(value)).limit_denominator(12)


def _split_to_clean_durations(
    local_start: Fraction,
    local_end: Fraction,
    outer_tie: str | None,
) -> list[tuple[Fraction, Fraction, str | None]]:
    """Split a measure-local span `[local_start, local_end)` into standard notehead durations.

    Avoids non-standard durations (e.g. `5/3`, `5/4`, `7/4`, `11/4`) that cause music21
    to invent bogus tuplets such as `6:5`, `5:4`, or `12:7`.
    """
    total = local_end - local_start
    if total <= 0:
        return []
    if total in _CLEAN_NOTE_DUR_SET:
        return [(local_start, local_end, outer_tie)]

    # Split a triplet-offset note crossing an integer beat so thirds stay within one beat.
    pieces: list[tuple[Fraction, Fraction]] = []
    cur = local_start
    while cur < local_end:
        rem = local_end - cur
        if rem in _CLEAN_NOTE_DUR_SET:
            pieces.append((cur, local_end))
            break
        if cur.denominator == 3:
            next_beat = Fraction(cur.numerator // 3 + 1, 1)
            if next_beat < local_end:
                step = next_beat - cur
                pieces.append((cur, next_beat))
                cur = next_beat
                continue
        # Otherwise pick the largest clean duration <= remaining with matching grid feel.
        use_thirds = (cur.denominator == 3 or rem.denominator == 3)
        chosen: Fraction | None = None
        for cand in _CLEAN_NOTE_DURS:
            if cand > rem:
                continue
            if not use_thirds and cand.denominator == 3:
                continue
            chosen = cand
            break
        if chosen is None:
            # Final fallback: take largest <= rem or remainder itself if < 1/4.
            for cand in _CLEAN_NOTE_DURS:
                if cand <= rem:
                    chosen = cand
                    break
            if chosen is None:
                pieces.append((cur, local_end))
                break
        pieces.append((cur, cur + chosen))
        cur += chosen

    if len(pieces) == 1:
        return [(pieces[0][0], pieces[0][1], outer_tie)]

    out: list[tuple[Fraction, Fraction, str | None]] = []
    had_start = outer_tie in ("stop", "continue")
    needs_end = outer_tie in ("start", "continue")
    for idx, (s, e) in enumerate(pieces):
        is_first = idx == 0
        is_last = idx == len(pieces) - 1
        t_left = had_start if is_first else True
        t_right = needs_end if is_last else True
        if t_left and t_right:
            t_type = "continue"
        elif t_right:
            t_type = "start"
        elif t_left:
            t_type = "stop"
        else:
            t_type = None
        out.append((s, e, t_type))
    return out


def _collapse_measure_chords(
    segments: list[tuple[Fraction, Fraction, int, int, str | None]],
    bar_ql: Fraction,
) -> list[dict]:
    """Group simultaneous notes in one measure into chord attacks.

    Notes sharing `(local_start, tie_group)` merge into one chord so slight basic-pitch
    duration differences on a struck piano chord do not fracture into extra voices or
    overflow the measure. `tie_type` continuity is strictly preserved per pitch.
    """
    # Step 1: deduplicate identical `(start, pitch)` keeping the longest / loudest note.
    dedup: dict[tuple[Fraction, int], tuple[Fraction, int, str | None]] = {}
    for s, e, pitch_midi, vel, t_type in segments:
        if e <= s:
            continue
        key = (s, pitch_midi)
        prev = dedup.get(key)
        if prev is None or (e - s, vel) > (prev[0] - s, prev[1]):
            dedup[key] = (e, vel, t_type)

    # Step 2: group by `(local_start, is_continuation)` so tied carry-overs stay separate
    # from fresh attacks, and pick the dominant duration for same-onset fresh chord tones.
    groups: dict[tuple[Fraction, bool], list[tuple[Fraction, int, int, str | None]]] = {}
    for (s, pitch_midi), (e, vel, t_type) in sorted(dedup.items()):
        is_cont = t_type in ("stop", "continue")
        groups.setdefault((s, is_cont), []).append((e, pitch_midi, vel, t_type))

    events: list[dict] = []
    for (s, _is_cont), items in sorted(groups.items()):
        # Group further by exact `(end, tie_type)` if any pitch has an outgoing/incoming tie;
        # otherwise merge all simultaneous untied chord tones using their max duration.
        if any(t_type is not None for _e, _p, _v, t_type in items):
            by_end_tie: dict[tuple[Fraction, str | None], list[tuple[int, int]]] = {}
            for e, pitch_midi, vel, t_type in items:
                by_end_tie.setdefault((e, t_type), []).append((pitch_midi, vel))
            for (e, t_type), pv in sorted(
                by_end_tie.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
            ):
                pitches = sorted({p for p, _v in pv})
                max_vel = max(v for _p, v in pv)
                events.append(
                    {
                        "start": s,
                        "end": min(bar_ql, e),
                        "pitches": pitches,
                        "vel": max_vel,
                        "tie": t_type,
                    }
                )
        else:
            pitches = sorted({p for _e, p, _v, _t in items})
            max_vel = max(v for _e, _p, v, _t in items)
            max_end = min(bar_ql, max(e for e, _p, _v, _t in items))
            events.append(
                {
                    "start": s,
                    "end": max_end,
                    "pitches": pitches,
                    "vel": max_vel,
                    "tie": None,
                }
            )

    events.sort(key=lambda ev: (ev["start"], -(ev["end"] - ev["start"]), -max(ev["pitches"])))
    return events


def _pack_measure_voices(
    events: list[dict],
    bar_ql: Fraction,
    max_voices: int = _MAX_VOICES_PER_STAFF,
) -> list[list[dict]]:
    """Pack measure events into at most `max_voices` strictly non-overlapping voices.

    When a second voice is needed (e.g. dotted-half bass pedal under a beat-2 chord),
    the longer/lower line stays unbroken in Voice 2 and the upper moving line sits in
    Voice 1. Rare 3rd-voice overlaps are truncated cleanly so no measure ever overflows.
    """
    if not events:
        return []

    voices: list[list[dict]] = []
    for ev in events:
        s: Fraction = ev["start"]
        placed = False

        # Try fitting into an existing voice whose last event ends at or before `s`.
        for v_idx, v_evs in enumerate(voices):
            if v_evs[-1]["end"] <= s:
                v_evs.append(dict(ev))
                placed = True
                break
        if placed:
            continue

        # Open a new voice up to max_voices.
        if len(voices) < max_voices:
            voices.append([dict(ev)])
            continue

        # Both voices are occupied at `s`: merge into the voice whose note started at `s`
        # or truncate the earliest/shortest note ending past `s` to keep duration == bar_ql.
        same_start_idx = next(
            (idx for idx, v_evs in enumerate(voices) if v_evs[-1]["start"] == s),
            None,
        )
        if same_start_idx is not None:
            target = voices[same_start_idx][-1]
            target["pitches"] = sorted(set(target["pitches"]) | set(ev["pitches"]))
            target["vel"] = max(target["vel"], ev["vel"])
            if target["tie"] == ev["tie"]:
                target["end"] = max(target["end"], ev["end"])
            continue

        # Truncate whichever active tail has the smaller duration (preserving long pedals).
        victim_idx = min(
            range(len(voices)),
            key=lambda idx: (voices[idx][-1]["end"] - voices[idx][-1]["start"], -idx),
        )
        victim = voices[victim_idx][-1]
        if victim["start"] < s:
            victim["end"] = s
            if victim["tie"] == "start":
                victim["tie"] = None
            elif victim["tie"] == "continue":
                victim["tie"] = "stop"
            voices[victim_idx].append(dict(ev))
        else:
            # Same start edge fallback: merge pitches.
            victim["pitches"] = sorted(set(victim["pitches"]) | set(ev["pitches"]))
            victim["vel"] = max(victim["vel"], ev["vel"])

    # Sort voices so Voice 1 holds the higher average pitch (stems up) and Voice 2 the lower (stems down).
    if len(voices) > 1:
        def avg_pitch(v_evs: list[dict]) -> float:
            vals = [p for e in v_evs for p in e["pitches"]]
            return sum(vals) / len(vals) if vals else 0.0

        voices.sort(key=avg_pitch, reverse=True)

    return voices


def _append_event_or_rest(container, start: Fraction, end: Fraction, ev: dict | None, stem_dir: str | None) -> None:
    """Append clean-duration Note/Chord or visible Rest segments spanning `[start, end)`."""
    from music21 import chord, note, tie  # type: ignore

    tie_val = ev["tie"] if ev is not None else None
    pieces = _split_to_clean_durations(start, end, tie_val)
    for seg_s, seg_e, seg_tie in pieces:
        dur = seg_e - seg_s
        if dur <= 0:
            continue
        if ev is None:
            r = note.Rest(quarterLength=dur)
            r.style.hideObjectOnPrint = False
            container.insert(seg_s, r)
            continue

        pitches = ev["pitches"]
        if len(pitches) == 1:
            elem = note.Note(pitches[0])
        else:
            elem = chord.Chord(pitches)
        elem.quarterLength = dur
        elem.volume.velocity = ev["vel"]
        if seg_tie is not None:
            elem.tie = tie.Tie(seg_tie)
        if stem_dir is not None:
            elem.stemDirection = stem_dir
        container.insert(seg_s, elem)


def position_two_voice_rests(part) -> None:
    """Set `Rest.stepShift` on 2-voice measures so MusicXML emits `<display-step>/<display-octave>`.

    Prevents OSMD from pushing opposing-voice rests far above/below the 5-line staff.
    `music21`'s XML exporter only writes `<display-step>/<display-octave>` when `stepShift != 0`.
    """
    from music21 import chord, note, stream  # type: ignore

    for m in part.getElementsByClass(stream.Measure):
        voices = list(m.voices)
        if len(voices) < 2:
            continue

        for v_idx, voice in enumerate(voices):
            default_shift = 2 if v_idx == 0 else -2  # Treble: D5/G4; Bass: F3/B2
            other_voice = voices[1 - v_idx]
            for r in voice.getElementsByClass(note.Rest):
                shift = default_shift
                overlapping = other_voice.getElementsByOffset(
                    float(r.offset),
                    float(r.offset + r.quarterLength),
                    includeEndBoundary=False,
                    mustBeginInSpan=False,
                    classList=(note.Note, chord.Chord),
                )
                if overlapping:
                    shift = 3 if v_idx == 0 else -3
                r.stepShift = max(-4, min(4, shift))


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
    """Build strictly valid measures with <=2 non-overlapping voices, visible rests, and clean accidentals.

    Guarantees:
    1. Every voice in every measure sums to exactly `bar_ql` (zero measure overflows in MusicXML).
    2. Measure 1 explicitly contains TimeSignature, KeySignature, and Clef (plus Tempo on Part 1).
    3. Rests are explicitly visible (`hideObjectOnPrint = False`).
    4. Spurious natural accidentals injected by `note.Note(midi)` are cleared via `overrideStatus=True`.
    """
    from music21 import key, meter, note, stream, tempo  # type: ignore

    ts = meter.TimeSignature(time_sig_str)
    bar_ql = _to_exact_ql(ts.barDuration.quarterLength)
    total_ql_exact = max(bar_ql, _to_exact_ql(total_ql))
    num_measures = max(1, int(math.ceil(float(total_ql_exact / bar_ql))))

    # Slice every raw note across measure boundaries into exact rational segments.
    by_measure: list[list[tuple[Fraction, Fraction, int, int, str | None]]] = [
        [] for _ in range(num_measures)
    ]
    for elem in raw_part.recurse().notes:
        abs_start = _to_exact_ql(max(0.0, float(elem.offset)))
        dur = _to_exact_ql(float(elem.quarterLength))
        if dur <= 0:
            continue
        abs_end = abs_start + dur
        vel = int(elem.volume.velocity) if elem.volume and elem.volume.velocity is not None else 90
        pitches = [int(p.midi) for p in elem.pitches] if elem.isChord else [int(elem.pitch.midi)]

        first_m = int(abs_start // bar_ql)
        last_m = int((abs_end - Fraction(1, 1000)) // bar_ql)
        if first_m >= num_measures:
            continue
        last_m = min(last_m, num_measures - 1)

        span_count = last_m - first_m + 1
        for m_idx in range(first_m, last_m + 1):
            m_start = bar_ql * m_idx
            m_end = m_start + bar_ql
            seg_s = max(abs_start, m_start) - m_start
            seg_e = min(abs_end, m_end) - m_start
            if seg_e <= seg_s:
                continue
            if span_count == 1:
                t_type = None
            elif m_idx == first_m:
                t_type = "start"
            elif m_idx == last_m:
                t_type = "stop"
            else:
                t_type = "continue"
            for pitch_midi in pitches:
                by_measure[m_idx].append((seg_s, seg_e, pitch_midi, vel, t_type))

    measured = stream.PartStaff(id=raw_part.id) if isinstance(raw_part, stream.PartStaff) else stream.Part(id=raw_part.id)
    measured.partName = raw_part.partName
    if inst_obj is not None:
        measured.insert(0.0, inst_obj)

    for m_idx in range(num_measures):
        m = stream.Measure(number=m_idx + 1)
        if m_idx == 0:
            m.insert(0.0, clef_obj)
            m.insert(0.0, meter.TimeSignature(time_sig_str))
            m.insert(0.0, key.KeySignature(key_obj.sharps))
            if include_tempo:
                m.insert(0.0, tempo.MetronomeMark(number=int(round(float(bpm)))))

        chord_events = _collapse_measure_chords(by_measure[m_idx], bar_ql)
        voices_data = _pack_measure_voices(chord_events, bar_ql, max_voices=_MAX_VOICES_PER_STAFF)

        if not voices_data:
            whole_rest = note.Rest(quarterLength=bar_ql)
            whole_rest.style.hideObjectOnPrint = False
            m.insert(0.0, whole_rest)
        elif len(voices_data) == 1:
            cursor = Fraction(0)
            for ev in voices_data[0]:
                if ev["start"] > cursor:
                    _append_event_or_rest(m, cursor, ev["start"], None, None)
                _append_event_or_rest(m, ev["start"], ev["end"], ev, None)
                cursor = ev["end"]
            if cursor < bar_ql:
                _append_event_or_rest(m, cursor, bar_ql, None, None)
        else:
            for v_idx, v_evs in enumerate(voices_data):
                voice = stream.Voice(id=str(v_idx + 1))
                stem_dir = "up" if v_idx == 0 else "down"
                cursor = Fraction(0)
                for ev in v_evs:
                    if ev["start"] > cursor:
                        _append_event_or_rest(voice, cursor, ev["start"], None, None)
                    _append_event_or_rest(voice, ev["start"], ev["end"], ev, stem_dir)
                    cursor = ev["end"]
                if cursor < bar_ql:
                    _append_event_or_rest(voice, cursor, bar_ql, None, None)
                m.insert(0.0, voice)

        measured.append(m)

    # Respell enharmonics for the detected key before computing accidental display flags.
    _apply_enharmonic_spelling(measured, key_obj)

    # Clear explicit `Accidental('natural')` objects created by `note.Note(midi)` before
    # calling `makeAccidentals`; in music21 v10.x leaving them causes every diatonic note
    # from measure 2 onward to render a spurious natural sign.
    for el in measured.recurse().notes:
        pitches = el.pitches if el.isChord else (el.pitch,)
        for p in pitches:
            if p.accidental is not None and p.accidental.alter == 0:
                p.accidental = None

    # Compute beaming per voice (clean non-overlapping streams never break beam pairing).
    for m in measured.getElementsByClass(stream.Measure):
        voices = list(m.getElementsByClass(stream.Voice))
        targets = voices if voices else [m]
        for tgt in targets:
            try:
                tgt.makeBeams(inPlace=True)
            except Exception as exc:
                logger.debug("makeBeams skipped on '%s' m.%s: %s", raw_part.id, m.number, exc)

    # Recompute accidentals cleanly without redundant in-measure or cross-octave repeats.
    measured.makeAccidentals(
        inPlace=True,
        overrideStatus=True,
        cautionaryNotImmediateRepeat=False,
        cautionaryPitchClass=False,
    )

    # Lightweight per-(measure, voice) dedup pass: hide repeated accidental signs that match
    # the active alteration in the same voice unless cancelling a chromatic clash from another voice.
    _SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
    _FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
    key_alters: dict[str, int] = {s: 0 for s in ("C", "D", "E", "F", "G", "A", "B")}
    if key_obj.sharps > 0:
        for step in _SHARP_ORDER[: min(key_obj.sharps, 7)]:
            key_alters[step] = 1
    elif key_obj.sharps < 0:
        for step in _FLAT_ORDER[: min(-key_obj.sharps, 7)]:
            key_alters[step] = -1

    for m in measured.getElementsByClass(stream.Measure):
        voices = list(m.getElementsByClass(stream.Voice))
        targets = voices if voices else [m]
        # Track all alterations seen across other voices at each (step, octave) in this measure.
        all_voice_alters: dict[tuple[str, int], set[int]] = {}
        for tgt in targets:
            for el in tgt.notes:
                for p in (el.pitches if el.isChord else (el.pitch,)):
                    alt = int(round(p.alter))
                    all_voice_alters.setdefault((p.step, p.octave), set()).add(alt)

        for tgt in targets:
            active_alters: dict[tuple[str, int], int] = {}
            for el in tgt.notes:
                for p in (el.pitches if el.isChord else (el.pitch,)):
                    state_key = (p.step, p.octave)
                    alt = int(round(p.alter))
                    prior = active_alters.get(state_key, key_alters.get(p.step, 0))
                    cross_voice_clash = len(all_voice_alters.get(state_key, set())) > 1
                    if p.accidental is not None and p.accidental.displayStatus:
                        if alt == prior and not cross_voice_clash:
                            p.accidental.displayStatus = False
                    active_alters[state_key] = alt

    # Set explicit rest vertical offsets (`stepShift`) on 2-voice measures before XML export.
    position_two_voice_rests(measured)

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
    key_override: str | None = None,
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
    detected_key, key_label, key_candidates = _detect_global_key(
        non_empty_parts, key_override=key_override
    )

    has_vocals = sum(1 for _ in vocals_clean.recurse().notes) > 0
    has_bass = sum(1 for _ in bass_clean.recurse().notes) > 0
    has_other = (
        sum(1 for _ in other_treble_raw.recurse().notes) > 0
        or sum(1 for _ in other_bass_raw.recurse().notes) > 0
    )
    # Keep at least the Piano grand staff if every input stem is empty.
    if not (has_vocals or has_bass or has_other):
        has_other = True

    ts = meter.TimeSignature(beat_grid.time_signature)
    bar_ql = float(ts.barDuration.quarterLength)
    max_note_end = max(
        (float(p.highestTime) for p in non_empty_parts),
        default=bar_ql,
    )
    # Stop right after the last measure containing actual notes (no trailing empty rest bars).
    total_ql = max(bar_ql, max_note_end)

    is_solo_piano = has_other and not has_vocals and not has_bass
    other_label = "Piano" if is_solo_piano else "Other"
    if is_solo_piano:
        other_treble_raw.partName = other_label
        other_bass_raw.partName = other_label

    formatted_parts = []
    grand_staff_pair = None
    tempo_assigned = False

    if has_vocals:
        vocals_part = _format_part(
            raw_part=vocals_clean,
            clef_obj=clef.TrebleClef(),
            key_obj=detected_key,
            time_sig_str=beat_grid.time_signature,
            bpm=beat_grid.bpm,
            total_ql=total_ql,
            include_tempo=not tempo_assigned,
            inst_obj=instrument.Vocalist(),
        )
        formatted_parts.append(vocals_part)
        tempo_assigned = True

    if has_other:
        other_treble_part = _format_part(
            raw_part=other_treble_raw,
            clef_obj=clef.TrebleClef(),
            key_obj=detected_key,
            time_sig_str=beat_grid.time_signature,
            bpm=beat_grid.bpm,
            total_ql=total_ql,
            include_tempo=not tempo_assigned,
            inst_obj=instrument.Piano(),
        )
        tempo_assigned = True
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
        formatted_parts.extend([other_treble_part, other_bass_part])
        grand_staff_pair = (other_treble_part, other_bass_part)

    if has_bass:
        bass_part = _format_part(
            raw_part=bass_clean,
            clef_obj=clef.BassClef(),
            key_obj=detected_key,
            time_sig_str=beat_grid.time_signature,
            bpm=beat_grid.bpm,
            total_ql=total_ql,
            include_tempo=not tempo_assigned,
            inst_obj=instrument.ElectricBass(),
        )
        formatted_parts.append(bass_part)
        tempo_assigned = True

    score = stream.Score()
    score.metadata = metadata.Metadata()
    score.metadata.title = title
    score.metadata.composer = "Song-to-Notes MVP"

    for p in formatted_parts:
        score.insert(0.0, p)

    # Group `other` treble and bass staves into a braced piano Grand Staff.
    if grand_staff_pair is not None:
        grand_staff_group = layout.StaffGroup(
            list(grand_staff_pair),
            name=other_label,
            abbreviation="Pno.",
            symbol="brace",
            barTogether=True,
        )
        score.insert(0.0, grand_staff_group)

    musicxml_path = out_dir / "score.musicxml"
    score.write("musicxml", fp=str(musicxml_path))

    total_measures = max(
        len(list(p.getElementsByClass(stream.Measure)))
        for p in formatted_parts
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
        key_candidates=key_candidates,
    )
