"""Stage-by-stage musical accuracy evaluator using `mir_eval`.

Complements `eval.benchmark` (engraving hygiene) by measuring actual musical accuracy:
- Stage 1/2: `raw_events.json` vs reference MIDI (Onset F1, Onset+Pitch F1, Onset+Offset+Pitch F1)
  plus raw-mix vs separated-stem ablation to quantify the Demucs separation tax.
- Stage 3: `beat_grid.json` vs reference beats (`mir_eval.beat`) and time-signature match.
- Stage 4: `score.musicxml` vs reference MusicXML (voice-count ratio, subdivision histogram,
  and staff/hand assignment accuracy).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.common import BeatGrid, NoteEvent, RawEvents
from pipeline.quantize import time_to_beat


def _load_midi_notes(midi_path: str | Path) -> list[NoteEvent]:
    """Load pitched note events (excluding drum channel) from a reference MIDI file."""
    import pretty_midi  # type: ignore

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    events: list[NoteEvent] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if n.end <= n.start:
                continue
            events.append(
                NoteEvent(
                    pitch_midi=int(n.pitch),
                    start_sec=float(n.start),
                    end_sec=float(n.end),
                    amplitude=max(0.0, min(1.0, float(n.velocity) / 127.0)),
                )
            )
    events.sort(key=lambda e: (e.start_sec, e.pitch_midi))
    return events


def _events_to_mir_eval_arrays(events: list[NoteEvent]) -> tuple[np.ndarray, np.ndarray]:
    if not events:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    intervals = np.asarray(
        [[float(e.start_sec), max(float(e.start_sec) + 1e-4, float(e.end_sec))] for e in events],
        dtype=np.float64,
    )
    pitches_hz = np.asarray(
        [440.0 * (2.0 ** ((int(e.pitch_midi) - 69) / 12.0)) for e in events],
        dtype=np.float64,
    )
    return intervals, pitches_hz


def _safe_float(value: Any) -> float:
    val = float(value)
    return 0.0 if not math.isfinite(val) else round(val, 4)


def evaluate_transcription(
    est_events: list[NoteEvent],
    ref_events: list[NoteEvent],
    onset_tolerance: float = 0.05,
    offset_ratio: float = 0.2,
    offset_min_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Score note events against reference notes via `mir_eval.transcription`."""
    import mir_eval  # type: ignore

    ref_int, ref_pitch = _events_to_mir_eval_arrays(ref_events)
    est_int, est_pitch = _events_to_mir_eval_arrays(est_events)

    if ref_int.shape[0] == 0 or est_int.shape[0] == 0:
        return {
            "ref_notes": int(ref_int.shape[0]),
            "est_notes": int(est_int.shape[0]),
            "onset_precision": 0.0,
            "onset_recall": 0.0,
            "onset_f1": 0.0,
            "onset_pitch_precision": 0.0,
            "onset_pitch_recall": 0.0,
            "onset_pitch_f1": 0.0,
            "onset_offset_pitch_precision": 0.0,
            "onset_offset_pitch_recall": 0.0,
            "onset_offset_pitch_f1": 0.0,
        }

    # Onset-only matching (ignore pitch & offset).
    on_p, on_r, on_f1 = mir_eval.onset.f_measure(
        ref_int[:, 0], est_int[:, 0], window=onset_tolerance
    )
    # Onset + pitch (ignore offset).
    op_p, op_r, op_f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_int,
        ref_pitch,
        est_int,
        est_pitch,
        onset_tolerance=onset_tolerance,
        offset_ratio=None,
    )
    # Full onset + offset + pitch.
    oop_p, oop_r, oop_f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_int,
        ref_pitch,
        est_int,
        est_pitch,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
    )
    return {
        "ref_notes": int(ref_int.shape[0]),
        "est_notes": int(est_int.shape[0]),
        "onset_precision": _safe_float(on_p),
        "onset_recall": _safe_float(on_r),
        "onset_f1": _safe_float(on_f1),
        "onset_pitch_precision": _safe_float(op_p),
        "onset_pitch_recall": _safe_float(op_r),
        "onset_pitch_f1": _safe_float(op_f1),
        "onset_offset_pitch_precision": _safe_float(oop_p),
        "onset_offset_pitch_recall": _safe_float(oop_r),
        "onset_offset_pitch_f1": _safe_float(oop_f1),
    }


def evaluate_beats_and_meter(
    est_beat_grid: BeatGrid,
    ref_beats_sec: list[float],
    ref_time_signature: str | None = None,
) -> dict[str, Any]:
    """Score tracked beats against reference beat times via `mir_eval.beat`."""
    import mir_eval  # type: ignore

    ref_arr = np.asarray(sorted(float(b) for b in ref_beats_sec), dtype=np.float64)
    est_arr = np.asarray(sorted(float(b) for b in est_beat_grid.beats_sec), dtype=np.float64)
    if ref_arr.size < 2 or est_arr.size < 2:
        return {
            "ref_beats": int(ref_arr.size),
            "est_beats": int(est_arr.size),
            "beat_f_measure": 0.0,
            "beat_cmlt": 0.0,
            "beat_amlt": 0.0,
            "est_time_signature": est_beat_grid.time_signature,
            "ref_time_signature": ref_time_signature,
            "meter_match": (est_beat_grid.time_signature == ref_time_signature) if ref_time_signature else None,
        }

    scores = mir_eval.beat.evaluate(ref_arr, est_arr)
    return {
        "ref_beats": int(ref_arr.size),
        "est_beats": int(est_arr.size),
        "beat_f_measure": _safe_float(scores.get("F-measure", 0.0)),
        "beat_cmlt": _safe_float(scores.get("Correct Metric Level Total", 0.0)),
        "beat_amlt": _safe_float(scores.get("Any Metric Level Total", 0.0)),
        "est_time_signature": est_beat_grid.time_signature,
        "ref_time_signature": ref_time_signature,
        "meter_match": (est_beat_grid.time_signature == ref_time_signature) if ref_time_signature else None,
    }


def _extract_midi_beats_and_meter(midi_path: str | Path) -> tuple[list[float], str | None]:
    import pretty_midi  # type: ignore

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    beats = [float(b) for b in pm.get_beats()]
    ts_changes = pm.time_signature_changes
    ref_ts = f"{ts_changes[0].numerator}/{ts_changes[0].denominator}" if ts_changes else None
    return beats, ref_ts


def _subdivision_bucket(ql: float) -> str:
    if ql >= 3.5:
        return "whole"
    if ql >= 1.75:
        return "half"
    if ql >= 0.875:
        return "quarter"
    if ql >= 0.4375:
        return "eighth"
    if ql >= 0.21875:
        return "sixteenth"
    return "sub_sixteenth"


def _summarize_musicxml_structure(musicxml_path: str | Path) -> dict[str, Any]:
    from music21 import converter, meter, stream  # type: ignore

    sc = converter.parse(str(musicxml_path))
    parts = list(sc.parts)
    hist = {k: 0 for k in ("whole", "half", "quarter", "eighth", "sixteenth", "sub_sixteenth")}
    total_events = 0
    rest_sixteenths = 0
    total_rests = 0
    time_sig = None

    # Staff note map: (rounded_offset_half_beat, pitch_midi) -> staff_idx (0=RH/top, 1=LH/bottom)
    staff_notes: dict[tuple[float, int], int] = {}
    lh_voice_counts: list[int] = []

    for p_idx, part in enumerate(parts):
        measures = list(part.getElementsByClass(stream.Measure))
        if time_sig is None:
            for m in measures:
                ts_objs = list(m.getElementsByClass(meter.TimeSignature))
                if ts_objs:
                    time_sig = ts_objs[0].ratioString
                    break
        is_lh = (len(parts) >= 2 and p_idx == 1)
        for m in measures:
            voices = list(m.voices)
            if is_lh:
                lh_voice_counts.append(max(1, len(voices)) if list(m.recurse().notes) else 0)
            m_off = float(m.offset)
            for el in m.recurse().notesAndRests:
                ql = float(el.quarterLength)
                if ql <= 0:
                    continue
                if el.isRest:
                    total_rests += 1
                    if ql <= 0.26:
                        rest_sixteenths += 1
                    continue
                total_events += 1
                hist[_subdivision_bucket(ql)] += 1
                if p_idx in (0, 1):
                    abs_off = round((m_off + float(el.offset)) * 2.0) / 2.0
                    pitches = [int(p.midi) for p in el.pitches] if el.isChord else [int(el.pitch.midi)]
                    for pm in pitches:
                        staff_notes.setdefault((abs_off, pm), p_idx)

    hist_pct = {
        k: round((v / total_events) * 100.0, 2) if total_events > 0 else 0.0
        for k, v in hist.items()
    }
    active_lh = [c for c in lh_voice_counts if c > 0]
    avg_lh_voices = round(sum(active_lh) / len(active_lh), 3) if active_lh else 0.0
    lh_2voice_pct = (
        round(sum(1 for c in active_lh if c >= 2) / len(active_lh) * 100.0, 2)
        if active_lh
        else 0.0
    )
    return {
        "time_signature": time_sig,
        "parts": len(parts),
        "total_events": total_events,
        "total_rests": total_rests,
        "sixteenth_rest_pct": round(rest_sixteenths / total_rests * 100.0, 2) if total_rests else 0.0,
        "subdivision_pct": hist_pct,
        "avg_lh_voices": avg_lh_voices,
        "lh_2voice_bar_pct": lh_2voice_pct,
        "staff_notes": staff_notes,
    }


def evaluate_score_vs_reference(
    est_musicxml_path: str | Path,
    ref_musicxml_path: str | Path,
) -> dict[str, Any]:
    """Compare symbolic readability and hand assignment between generated and reference MusicXML."""
    est = _summarize_musicxml_structure(est_musicxml_path)
    ref = _summarize_musicxml_structure(ref_musicxml_path)

    est_map: dict[tuple[float, int], int] = est.pop("staff_notes")
    ref_map: dict[tuple[float, int], int] = ref.pop("staff_notes")

    matched = 0
    same_hand = 0
    for key, ref_staff in ref_map.items():
        if key in est_map:
            matched += 1
            if est_map[key] == ref_staff:
                same_hand += 1

    hand_acc = round(same_hand / matched, 4) if matched > 0 else None
    voice_ratio = (
        round(est["avg_lh_voices"] / ref["avg_lh_voices"], 3)
        if ref["avg_lh_voices"] > 0
        else None
    )
    return {
        "est": est,
        "ref": ref,
        "lh_voice_count_ratio": voice_ratio,
        "sixteenth_note_delta_pct": round(
            est["subdivision_pct"]["sixteenth"] - ref["subdivision_pct"]["sixteenth"], 2
        ),
        "hand_matched_notes": matched,
        "hand_assignment_accuracy": hand_acc,
    }


def summarize_raw_events(
    events: list[NoteEvent],
    beat_grid: BeatGrid | None = None,
) -> dict[str, Any]:
    """Reference-free diagnostic summary for raw transcription events."""
    if not events:
        return {"count": 0}
    pitches = [int(e.pitch_midi) for e in events]
    durs_ms = [(e.end_sec - e.start_sec) * 1000.0 for e in events]
    amps = [float(e.amplitude) for e in events]

    # Count candidate sub-octave ghosts (lower note 12 semitones below a louder simultaneous note).
    ordered = sorted(events, key=lambda e: (e.start_sec, e.pitch_midi))
    sub_octave_suspects = 0
    for lo in ordered:
        if lo.pitch_midi > 52:
            continue
        for hi in ordered:
            if abs(hi.start_sec - lo.start_sec) > 0.06:
                continue
            if hi.pitch_midi == lo.pitch_midi + 12 and hi.amplitude > lo.amplitude:
                sub_octave_suspects += 1
                break

    summary: dict[str, Any] = {
        "count": len(events),
        "pitch_min": min(pitches),
        "pitch_max": max(pitches),
        "notes_ge_g5": sum(1 for p in pitches if p >= 79),
        "notes_lt_c3": sum(1 for p in pitches if p < 48),
        "sub_octave_suspects": sub_octave_suspects,
        "median_dur_ms": round(float(np.median(durs_ms)), 1),
        "median_amp": round(float(np.median(amps)), 3),
    }
    if beat_grid is not None and len(beat_grid.beats_sec) >= 2:
        fracs = np.asarray(
            [time_to_beat(e.start_sec, beat_grid.beats_sec) % 1.0 for e in events],
            dtype=np.float64,
        )
        on_q = int(np.sum((fracs < 0.125) | (fracs >= 0.875)))
        on_8 = int(np.sum((fracs >= 0.375) & (fracs < 0.625)))
        on_16 = len(events) - on_q - on_8
        summary["onset_alignment_pct"] = {
            "quarter": round(on_q / len(events) * 100.0, 1),
            "eighth": round(on_8 / len(events) * 100.0, 1),
            "odd_sixteenth": round(on_16 / len(events) * 100.0, 1),
        }
    return summary


def ablate_separation(
    raw_mix_wav: str | Path,
    separated_other_wav: str | Path,
    ref_midi_path: str | Path | None = None,
    transcriber=None,
    beat_grid: BeatGrid | None = None,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    minimum_note_length_ms: float = 50.0,
) -> dict[str, Any]:
    """Compare transcribing `input_std.wav` directly vs Demucs `stems/other.wav`."""
    from pipeline.transcribe import BasicPitchOnnxTranscriber

    engine = transcriber or BasicPitchOnnxTranscriber()
    mix_events = engine.transcribe_stem(
        Path(raw_mix_wav),
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length_ms=minimum_note_length_ms,
    )
    sep_events = engine.transcribe_stem(
        Path(separated_other_wav),
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length_ms=minimum_note_length_ms,
    )

    result: dict[str, Any] = {
        "raw_mix": summarize_raw_events(mix_events, beat_grid=beat_grid),
        "separated_other": summarize_raw_events(sep_events, beat_grid=beat_grid),
    }
    if ref_midi_path:
        ref_events = _load_midi_notes(ref_midi_path)
        mix_eval = evaluate_transcription(mix_events, ref_events)
        sep_eval = evaluate_transcription(sep_events, ref_events)
        result["raw_mix_eval"] = mix_eval
        result["separated_other_eval"] = sep_eval
        result["delta_onset_pitch_f1"] = round(
            mix_eval["onset_pitch_f1"] - sep_eval["onset_pitch_f1"], 4
        )
        result["delta_onset_offset_pitch_f1"] = round(
            mix_eval["onset_offset_pitch_f1"] - sep_eval["onset_offset_pitch_f1"], 4
        )
    else:
        # Also report agreement between the two transcriptions directly via mir_eval.
        result["mix_vs_sep_agreement"] = evaluate_transcription(sep_events, mix_events)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage-by-stage musical accuracy evaluation using mir_eval"
    )
    parser.add_argument("--raw-events", help="Path to raw_events.json")
    parser.add_argument("--stem", default="other", help="Stem name inside raw_events.json (or 'all')")
    parser.add_argument("--beat-grid", help="Path to beat_grid.json")
    parser.add_argument("--score", help="Path to generated score.musicxml")
    parser.add_argument("--ref-midi", help="Path to ground-truth MIDI file")
    parser.add_argument("--ref-musicxml", help="Path to ground-truth MusicXML file")
    parser.add_argument(
        "--ablate-wavs",
        nargs=2,
        metavar=("RAW_MIX_WAV", "OTHER_WAV"),
        help="Compare transcribing input_std.wav directly vs stems/other.wav",
    )
    args = parser.parse_args(argv)

    report: dict[str, Any] = {}
    beat_grid = BeatGrid.load(args.beat_grid) if args.beat_grid else None

    if args.raw_events:
        raw = RawEvents.load(args.raw_events)
        if args.stem == "all":
            evs = [e for stem_evs in raw.stems.values() for e in stem_evs]
        else:
            evs = list(raw.stems.get(args.stem, []))
        report["raw_events_summary"] = summarize_raw_events(evs, beat_grid=beat_grid)
        if args.ref_midi:
            report["transcription_eval"] = evaluate_transcription(evs, _load_midi_notes(args.ref_midi))

    if beat_grid is not None and args.ref_midi:
        ref_beats, ref_ts = _extract_midi_beats_and_meter(args.ref_midi)
        report["beat_meter_eval"] = evaluate_beats_and_meter(beat_grid, ref_beats, ref_ts)

    if args.score and args.ref_musicxml:
        report["symbolic_eval"] = evaluate_score_vs_reference(args.score, args.ref_musicxml)

    if args.ablate_wavs:
        report["separation_ablation"] = ablate_separation(
            raw_mix_wav=args.ablate_wavs[0],
            separated_other_wav=args.ablate_wavs[1],
            ref_midi_path=args.ref_midi,
            beat_grid=beat_grid,
        )

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
