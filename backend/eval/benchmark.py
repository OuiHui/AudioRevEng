"""Readability benchmark for generated MusicXML scores.

Metrics (Section 8 of MVP spec):
- Rhythmic Jitter Rate: % of notes/chords with duration < 0.25 quarter-lengths (target < 5%).
- Tie Ratio: tied noteheads / total noteheads (target < 0.25).
- Empty Measure / Dropout Check: confirms active stems do not silently drop out.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

JITTER_THRESHOLD_QL = 0.25
TARGET_MAX_JITTER_RATE = 0.05
TARGET_MAX_TIE_RATIO = 0.25
TARGET_MAX_HIDDEN_REST_RATIO = 0.10

# Key-signature altered pitch steps ordered by circle of fifths.
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")


def _key_alter_map(fifths: int) -> dict[str, int]:
    alters = {s: 0 for s in ("C", "D", "E", "F", "G", "A", "B")}
    if fifths > 0:
        for step in _SHARP_ORDER[: min(fifths, 7)]:
            alters[step] = 1
    elif fifths < 0:
        for step in _FLAT_ORDER[: min(-fifths, 7)]:
            alters[step] = -1
    return alters


def _audit_raw_musicxml(musicxml_path: Path) -> dict[str, Any]:
    """Audit raw MusicXML for structural bugs hidden by music21's parser."""
    tree = ET.parse(str(musicxml_path))
    root = tree.getroot()

    total_measures = 0
    measure_overflow_count = 0
    invalid_tuplet_count = 0
    total_rests = 0
    hidden_rests = 0
    total_natural_accidentals = 0
    spurious_natural_count = 0

    for part in root.findall("part"):
        divisions = 1
        beats = 4
        beat_type = 4
        fifths = 0
        prev_measure_altered_steps: dict[tuple[str, str], int] = {}

        for measure in part.findall("measure"):
            total_measures += 1
            attrs = measure.find("attributes")
            if attrs is not None:
                div_el = attrs.find("divisions")
                if div_el is not None and div_el.text:
                    divisions = max(1, int(div_el.text))
                time_el = attrs.find("time")
                if time_el is not None:
                    b_el = time_el.find("beats")
                    bt_el = time_el.find("beat-type")
                    if b_el is not None and b_el.text and bt_el is not None and bt_el.text:
                        beats = int(b_el.text)
                        beat_type = int(bt_el.text)
                key_el = attrs.find("key")
                if key_el is not None:
                    f_el = key_el.find("fifths")
                    if f_el is not None and f_el.text:
                        fifths = int(f_el.text)

            expected_bar_divs = int(round(divisions * beats * (4.0 / beat_type)))
            key_alters = _key_alter_map(fifths)
            # Track active alteration per (staff, voice, step, octave) within the measure.
            measure_alters: dict[tuple[str, str, str, str], int] = {}
            cur_measure_altered_steps: dict[tuple[str, str], int] = {}

            cursor = 0
            max_cursor = 0
            for child in measure:
                tag = child.tag
                if tag == "note":
                    is_chord = child.find("chord") is not None
                    dur_el = child.find("duration")
                    dur = int(dur_el.text) if dur_el is not None and dur_el.text else 0
                    if not is_chord:
                        cursor += dur
                        if cursor > max_cursor:
                            max_cursor = cursor

                    if child.find("rest") is not None:
                        total_rests += 1
                        if child.attrib.get("print-object") == "no":
                            hidden_rests += 1

                    tm = child.find("time-modification")
                    if tm is not None:
                        act_el = tm.find("actual-notes")
                        norm_el = tm.find("normal-notes")
                        if act_el is not None and norm_el is not None:
                            pair = (int(act_el.text or 0), int(norm_el.text or 0))
                            if pair != (3, 2):
                                invalid_tuplet_count += 1

                    pitch_el = child.find("pitch")
                    if pitch_el is not None:
                        step = (pitch_el.findtext("step") or "").strip()
                        octave = (pitch_el.findtext("octave") or "").strip()
                        alter = int(round(float(pitch_el.findtext("alter") or 0)))
                        staff = (child.findtext("staff") or "1").strip()
                        voice = (child.findtext("voice") or "1").strip()
                        state_key = (staff, voice, step, octave)
                        prior_alter = measure_alters.get(state_key, key_alters.get(step, 0))
                        was_courtesy = prev_measure_altered_steps.get((step, octave), 0) != 0

                        acc_el = child.find("accidental")
                        if acc_el is not None and (acc_el.text or "").strip() == "natural":
                            total_natural_accidentals += 1
                            if prior_alter == 0 and not was_courtesy:
                                spurious_natural_count += 1

                        measure_alters[state_key] = alter
                        if alter != key_alters.get(step, 0):
                            cur_measure_altered_steps[(step, octave)] = alter
                elif tag == "backup":
                    dur_el = child.find("duration")
                    cursor -= int(dur_el.text) if dur_el is not None and dur_el.text else 0
                elif tag == "forward":
                    dur_el = child.find("duration")
                    cursor += int(dur_el.text) if dur_el is not None and dur_el.text else 0
                    if cursor > max_cursor:
                        max_cursor = cursor

            prev_measure_altered_steps = cur_measure_altered_steps
            # Allow 2 divisions tolerance for integer rounding of triplets.
            if max_cursor > expected_bar_divs + 2:
                measure_overflow_count += 1

    hidden_rest_ratio = (hidden_rests / total_rests) if total_rests > 0 else 0.0
    return {
        "xml_total_measures": total_measures,
        "measure_overflow_count": measure_overflow_count,
        "invalid_tuplet_count": invalid_tuplet_count,
        "total_rests": total_rests,
        "hidden_rests": hidden_rests,
        "hidden_rest_ratio": round(hidden_rest_ratio, 5),
        "total_natural_accidentals": total_natural_accidentals,
        "spurious_natural_count": spurious_natural_count,
    }


def evaluate_musicxml(
    musicxml_path: str | Path,
    expected_active_stems: list[str] | None = None,
) -> dict[str, Any]:
    """Parse `score.musicxml` via music21 and compute readability metrics."""
    from music21 import converter, stream  # type: ignore

    path = Path(musicxml_path)
    if not path.is_file():
        raise FileNotFoundError(f"MusicXML file not found: {path}")

    score = converter.parse(str(path))
    total_events = 0
    jitter_events = 0
    sixteenth_events = 0
    total_noteheads = 0
    tied_noteheads = 0
    part_reports: list[dict[str, Any]] = []

    for part in score.parts:
        measures = list(part.getElementsByClass(stream.Measure))
        part_notes = 0
        part_jitter = 0
        part_noteheads = 0
        part_tied = 0
        empty_measures = 0

        for m in measures:
            elems = list(m.recurse().notes)
            if not elems:
                empty_measures += 1
            for elem in elems:
                ql = float(elem.quarterLength)
                part_notes += 1
                total_events += 1
                if ql < JITTER_THRESHOLD_QL - 1e-6:
                    part_jitter += 1
                    jitter_events += 1
                elif abs(ql - JITTER_THRESHOLD_QL) <= 1e-4:
                    sixteenth_events += 1

                head_count = len(elem.pitches) if elem.isChord else 1
                part_noteheads += head_count
                total_noteheads += head_count

                tie = getattr(elem, "tie", None)
                if tie is not None and tie.type in ("start", "continue", "stop"):
                    part_tied += head_count
                    tied_noteheads += head_count

        part_reports.append(
            {
                "id": part.id,
                "name": part.partName or str(part.id),
                "measures": len(measures),
                "empty_measures": empty_measures,
                "note_events": part_notes,
                "jitter_events": part_jitter,
                "noteheads": part_noteheads,
                "tied_noteheads": part_tied,
            }
        )

    jitter_rate = (jitter_events / total_events) if total_events > 0 else 0.0
    sixteenth_pct = (sixteenth_events / total_events * 100.0) if total_events > 0 else 0.0
    tie_ratio = (tied_noteheads / total_noteheads) if total_noteheads > 0 else 0.0
    xml_audit = _audit_raw_musicxml(path)

    dropouts: list[str] = []
    if expected_active_stems:
        for stem in expected_active_stems:
            target = stem.lower()
            aliases = (target, "piano") if target == "other" else (target,)
            matching = [
                p
                for p in part_reports
                if any(a in str(p["id"]).lower() or a in str(p["name"]).lower() for a in aliases)
            ]
            if not matching or sum(p["note_events"] for p in matching) == 0:
                dropouts.append(stem)

    passed_jitter = jitter_rate < TARGET_MAX_JITTER_RATE
    passed_tie = tie_ratio < TARGET_MAX_TIE_RATIO
    passed_dropout = len(dropouts) == 0 and total_events > 0
    passed_measure_integrity = xml_audit["measure_overflow_count"] == 0
    passed_tuplets = xml_audit["invalid_tuplet_count"] == 0
    passed_visible_rests = xml_audit["hidden_rest_ratio"] < TARGET_MAX_HIDDEN_REST_RATIO
    passed_accidentals = xml_audit["spurious_natural_count"] == 0

    checks = {
        "rhythmic_jitter": passed_jitter,
        "tie_ratio": passed_tie,
        "no_dropout": passed_dropout,
        "measure_integrity": passed_measure_integrity,
        "clean_tuplets": passed_tuplets,
        "visible_rests": passed_visible_rests,
        "clean_accidentals": passed_accidentals,
    }

    return {
        "file": str(path),
        "total_events": total_events,
        "total_noteheads": total_noteheads,
        "jitter_events": jitter_events,
        "rhythmic_jitter_rate": round(jitter_rate, 5),
        "rhythmic_jitter_pct": round(jitter_rate * 100.0, 2),
        "sixteenth_note_pct": round(sixteenth_pct, 2),
        "tie_ratio": round(tie_ratio, 5),
        "dropouts": dropouts,
        "xml_audit": xml_audit,
        "targets": {
            "max_jitter_rate": TARGET_MAX_JITTER_RATE,
            "max_tie_ratio": TARGET_MAX_TIE_RATIO,
            "max_hidden_rest_ratio": TARGET_MAX_HIDDEN_REST_RATIO,
            "max_measure_overflows": 0,
            "max_invalid_tuplets": 0,
            "max_spurious_naturals": 0,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "parts": part_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Song-to-Notes MusicXML readability")
    parser.add_argument("musicxml", help="Path to score.musicxml")
    parser.add_argument(
        "--expect-stems",
        default="",
        help="Comma-separated stems expected to contain notes (e.g. vocals,bass,other)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any acceptance target fails",
    )
    args = parser.parse_args(argv)

    expected = [s.strip() for s in args.expect_stems.split(",") if s.strip()] or None
    report = evaluate_musicxml(args.musicxml, expected_active_stems=expected)
    print(json.dumps(report, indent=2))
    if args.strict and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
