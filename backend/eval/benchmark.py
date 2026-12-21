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
from pathlib import Path
from typing import Any

JITTER_THRESHOLD_QL = 0.25
TARGET_MAX_JITTER_RATE = 0.05
TARGET_MAX_TIE_RATIO = 0.25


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
    tie_ratio = (tied_noteheads / total_noteheads) if total_noteheads > 0 else 0.0

    dropouts: list[str] = []
    if expected_active_stems:
        for stem in expected_active_stems:
            matching = [
                p
                for p in part_reports
                if stem.lower() in str(p["id"]).lower() or stem.lower() in str(p["name"]).lower()
            ]
            if not matching or sum(p["note_events"] for p in matching) == 0:
                dropouts.append(stem)

    passed_jitter = jitter_rate < TARGET_MAX_JITTER_RATE
    passed_tie = tie_ratio < TARGET_MAX_TIE_RATIO
    passed_dropout = len(dropouts) == 0 and total_events > 0

    return {
        "file": str(path),
        "total_events": total_events,
        "total_noteheads": total_noteheads,
        "jitter_events": jitter_events,
        "rhythmic_jitter_rate": round(jitter_rate, 5),
        "rhythmic_jitter_pct": round(jitter_rate * 100.0, 2),
        "tie_ratio": round(tie_ratio, 5),
        "dropouts": dropouts,
        "targets": {
            "max_jitter_rate": TARGET_MAX_JITTER_RATE,
            "max_tie_ratio": TARGET_MAX_TIE_RATIO,
        },
        "checks": {
            "rhythmic_jitter": passed_jitter,
            "tie_ratio": passed_tie,
            "no_dropout": passed_dropout,
        },
        "passed": passed_jitter and passed_tie and passed_dropout,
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
