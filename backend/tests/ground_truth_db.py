"""Deterministic SQLite corpus of simple MP3 + MIDI ground-truth pairs for supervised testing."""

from __future__ import annotations

import json
import math
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from eval.benchmark import evaluate_musicxml
from pipeline.common import BeatGrid, NoteEvent, RawEvents, find_ffmpeg
from pipeline.quantize import build_beat_grid

SAMPLE_RATE = 44100


@dataclass
class GroundTruthSample:
    id: str
    name: str
    bpm: float
    time_signature: str
    key_signature: str
    split_point_midi: int
    quantize_grid: str
    duration_sec: float
    expected_stems: list[str]
    mp3_path: Path
    midi_path: Path
    notes_by_stem: dict[str, list[NoteEvent]]


def _midi_to_hz(pitch_midi: int) -> float:
    return 440.0 * (2.0 ** ((pitch_midi - 69) / 12.0))


def _synthesize_notes_to_mp3(
    notes_by_stem: dict[str, list[NoteEvent]],
    duration_sec: float,
    mp3_path: Path,
) -> Path:
    """Render deterministic stereo MP3 from ground-truth NoteEvents using harmonic synthesis."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to synthesize deterministic MP3 corpus fixtures.")

    n_samples = int(math.ceil(duration_sec * SAMPLE_RATE))
    mono = np.zeros(n_samples, dtype=np.float64)

    for stem_notes in notes_by_stem.values():
        for ev in stem_notes:
            start_idx = max(0, int(round(ev.start_sec * SAMPLE_RATE)))
            end_idx = min(n_samples, int(round(ev.end_sec * SAMPLE_RATE)))
            if end_idx <= start_idx:
                continue
            length = end_idx - start_idx
            t = np.arange(length, dtype=np.float64) / SAMPLE_RATE
            f0 = _midi_to_hz(ev.pitch_midi)
            # Clean harmonic timbre (fundamental + 2nd + 3rd harmonic) for pitched AMT clarity.
            wave_seg = (
                0.70 * np.sin(2.0 * np.pi * f0 * t)
                + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
                + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
            )
            env = np.ones(length, dtype=np.float64)
            attack = min(int(0.015 * SAMPLE_RATE), max(1, length // 4))
            release = min(int(0.030 * SAMPLE_RATE), max(1, length // 4))
            env[:attack] = np.linspace(0.0, 1.0, attack)
            env[-release:] = np.linspace(1.0, 0.0, release)
            mono[start_idx:end_idx] += ev.amplitude * 0.35 * wave_seg * env

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 0.9:
        mono = mono * (0.85 / peak)

    stereo = np.stack([mono, mono], axis=1).astype(np.float32)
    wav_tmp = mp3_path.with_suffix(".corpus.wav")
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_tmp), stereo, SAMPLE_RATE, subtype="PCM_16")

    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(wav_tmp),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(mp3_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    wav_tmp.unlink(missing_ok=True)
    if proc.returncode != 0 or not mp3_path.is_file():
        raise RuntimeError(f"ffmpeg MP3 encoding failed: {proc.stderr}")
    return mp3_path


def _write_ground_truth_midi(
    sample_id: str,
    bpm: float,
    time_signature: str,
    key_signature: str,
    notes_by_stem: dict[str, list[NoteEvent]],
    midi_path: Path,
) -> Path:
    """Write ground-truth multi-part MIDI file via music21 aligned to Beat 1 (first note onset)."""
    from music21 import key, meter, note, stream, tempo  # type: ignore

    sec_per_beat = 60.0 / bpm
    first_onset = min(
        (ev.start_sec for evs in notes_by_stem.values() for ev in evs),
        default=0.0,
    )
    score = stream.Score(id=sample_id)
    for stem, evs in notes_by_stem.items():
        if not evs:
            continue
        part = stream.Part(id=stem)
        part.partName = stem.capitalize()
        part.insert(0.0, tempo.MetronomeMark(number=bpm))
        part.insert(0.0, meter.TimeSignature(time_signature))
        tonic, mode = key_signature.split()
        part.insert(0.0, key.Key(tonic.replace("b", "-"), mode))
        for ev in evs:
            n = note.Note(ev.pitch_midi)
            n.quarterLength = max(0.25, round((ev.end_sec - ev.start_sec) / sec_per_beat * 12.0) / 12.0)
            n.volume.velocity = int(max(1, min(127, round(ev.amplitude * 127))))
            offset_q = max(0.0, round((ev.start_sec - first_onset) / sec_per_beat * 12.0) / 12.0)
            part.insert(offset_q, n)
        score.insert(0.0, part)

    midi_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("midi", fp=str(midi_path))
    return midi_path


def _default_corpus_specs() -> list[dict[str, Any]]:
    """Define 4 deterministic simple musical ground-truth samples."""
    # 1. C major scale melody (120 BPM, 4/4, vocals)
    c_scale_pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    c_scale_notes = [
        NoteEvent(
            pitch_midi=p,
            start_sec=0.5 + i * 0.5,
            end_sec=0.5 + i * 0.5 + 0.45,
            amplitude=0.80,
        )
        for i, p in enumerate(c_scale_pitches)
    ]

    # 2. Bb major melody + bass (100 BPM -> 0.6s/beat, 4/4, flat key spelling test)
    bb_beat = 0.6
    bb_melody_pitches = [70, 72, 74, 75, 77, 75, 74, 70]  # Bb4 C5 D5 Eb5 F5 Eb5 D5 Bb4
    bb_vocals = [
        NoteEvent(
            pitch_midi=p,
            start_sec=0.4 + i * bb_beat,
            end_sec=0.4 + i * bb_beat + 0.55,
            amplitude=0.78,
        )
        for i, p in enumerate(bb_melody_pitches)
    ]
    bb_bass = [
        NoteEvent(pitch_midi=46, start_sec=0.4, end_sec=0.4 + 3.8 * bb_beat, amplitude=0.82),  # Bb2
        NoteEvent(pitch_midi=41, start_sec=0.4 + 4 * bb_beat, end_sec=0.4 + 7.8 * bb_beat, amplitude=0.82),  # F2
    ]

    # 3. 3/4 D major piano waltz (90 BPM -> 0.6667s/beat, other grand staff)
    waltz_beat = 60.0 / 90.0
    waltz_notes: list[NoteEvent] = []
    for bar, bass_p, chord_ps in [
        (0, 50, (62, 66, 69)),  # D3 + D4 F#4 A4
        (1, 45, (61, 64, 69)),  # A2 + C#4 E4 A4
        (2, 47, (59, 62, 66)),  # B2 + B3 D4 F#4
        (3, 50, (62, 66, 69)),  # D3 + D4 F#4 A4
    ]:
        t0 = 0.4 + bar * 3 * waltz_beat
        waltz_notes.append(
            NoteEvent(pitch_midi=bass_p, start_sec=t0, end_sec=t0 + 2.8 * waltz_beat, amplitude=0.78)
        )
        for beat_idx in (1, 2):
            cs = t0 + beat_idx * waltz_beat
            for cp in chord_ps:
                waltz_notes.append(
                    NoteEvent(pitch_midi=cp, start_sec=cs, end_sec=cs + 0.85 * waltz_beat, amplitude=0.68)
                )

    # 4. Triplet study in A minor (110 BPM, 4/4, 8th-note triplets)
    trip_beat = 60.0 / 110.0
    trip_pitches = [69, 72, 76, 76, 74, 72, 71, 69, 67, 69, 72, 69]
    trip_notes = [
        NoteEvent(
            pitch_midi=p,
            start_sec=0.4 + i * (trip_beat / 3.0),
            end_sec=0.4 + i * (trip_beat / 3.0) + (trip_beat / 3.0) * 0.88,
            amplitude=0.76,
        )
        for i, p in enumerate(trip_pitches)
    ]

    return [
        {
            "id": "c_major_scale_4_4",
            "name": "C Major Scale Melody",
            "bpm": 120.0,
            "time_signature": "4/4",
            "key_signature": "C major",
            "split_point_midi": 60,
            "quantize_grid": "1/16",
            "duration_sec": 5.0,
            "expected_stems": ["vocals"],
            "notes_by_stem": {"vocals": c_scale_notes},
        },
        {
            "id": "bb_major_duo_4_4",
            "name": "Bb Major Duo",
            "bpm": 100.0,
            "time_signature": "4/4",
            "key_signature": "Bb major",
            "split_point_midi": 60,
            "quantize_grid": "1/16",
            "duration_sec": 5.6,
            "expected_stems": ["vocals", "bass"],
            "notes_by_stem": {"vocals": bb_vocals, "bass": bb_bass},
        },
        {
            "id": "d_major_waltz_3_4",
            "name": "D Major Waltz",
            "bpm": 90.0,
            "time_signature": "3/4",
            "key_signature": "D major",
            "split_point_midi": 60,
            "quantize_grid": "1/8",
            "duration_sec": 8.8,
            "expected_stems": ["other"],
            "notes_by_stem": {"other": waltz_notes},
        },
        {
            "id": "triplet_study_4_4",
            "name": "A Minor Triplet Study",
            "bpm": 110.0,
            "time_signature": "4/4",
            "key_signature": "A minor",
            "split_point_midi": 60,
            "quantize_grid": "1/16_triplets",
            "duration_sec": 3.2,
            "expected_stems": ["other"],
            "notes_by_stem": {"other": trip_notes},
        },
    ]


def build_ground_truth_corpus(corpus_dir: Path) -> Path:
    """Create deterministic SQLite ground-truth database + paired MP3/MIDI files."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    db_path = corpus_dir / "ground_truth.db"
    if db_path.is_file():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE samples (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                bpm REAL NOT NULL,
                time_signature TEXT NOT NULL,
                key_signature TEXT NOT NULL,
                split_point_midi INTEGER NOT NULL,
                quantize_grid TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                mp3_path TEXT NOT NULL,
                midi_path TEXT NOT NULL,
                expected_stems_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE ground_truth_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_id TEXT NOT NULL,
                stem TEXT NOT NULL,
                pitch_midi INTEGER NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                amplitude REAL NOT NULL,
                FOREIGN KEY (sample_id) REFERENCES samples(id)
            )
            """
        )

        for spec in _default_corpus_specs():
            sid = spec["id"]
            mp3_path = corpus_dir / f"{sid}.mp3"
            midi_path = corpus_dir / f"{sid}.mid"
            _synthesize_notes_to_mp3(spec["notes_by_stem"], spec["duration_sec"], mp3_path)
            _write_ground_truth_midi(
                sample_id=sid,
                bpm=spec["bpm"],
                time_signature=spec["time_signature"],
                key_signature=spec["key_signature"],
                notes_by_stem=spec["notes_by_stem"],
                midi_path=midi_path,
            )

            conn.execute(
                """
                INSERT INTO samples (
                    id, name, bpm, time_signature, key_signature, split_point_midi,
                    quantize_grid, duration_sec, mp3_path, midi_path, expected_stems_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    spec["name"],
                    spec["bpm"],
                    spec["time_signature"],
                    spec["key_signature"],
                    spec["split_point_midi"],
                    spec["quantize_grid"],
                    spec["duration_sec"],
                    str(mp3_path),
                    str(midi_path),
                    json.dumps(spec["expected_stems"]),
                ),
            )
            for stem, evs in spec["notes_by_stem"].items():
                for ev in evs:
                    conn.execute(
                        """
                        INSERT INTO ground_truth_notes (
                            sample_id, stem, pitch_midi, start_sec, end_sec, amplitude
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (sid, stem, ev.pitch_midi, ev.start_sec, ev.end_sec, ev.amplitude),
                    )
        conn.commit()
    finally:
        conn.close()
    return db_path


def load_corpus_samples(db_path: Path) -> list[GroundTruthSample]:
    """Load all ground-truth MP3/MIDI samples and expected notes from SQLite."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM samples ORDER BY id").fetchall()
        samples: list[GroundTruthSample] = []
        for row in rows:
            note_rows = conn.execute(
                "SELECT stem, pitch_midi, start_sec, end_sec, amplitude "
                "FROM ground_truth_notes WHERE sample_id = ? ORDER BY start_sec, pitch_midi",
                (row["id"],),
            ).fetchall()
            notes_by_stem: dict[str, list[NoteEvent]] = {"vocals": [], "bass": [], "other": []}
            for nr in note_rows:
                notes_by_stem.setdefault(nr["stem"], []).append(
                    NoteEvent(
                        pitch_midi=int(nr["pitch_midi"]),
                        start_sec=float(nr["start_sec"]),
                        end_sec=float(nr["end_sec"]),
                        amplitude=float(nr["amplitude"]),
                    )
                )
            samples.append(
                GroundTruthSample(
                    id=str(row["id"]),
                    name=str(row["name"]),
                    bpm=float(row["bpm"]),
                    time_signature=str(row["time_signature"]),
                    key_signature=str(row["key_signature"]),
                    split_point_midi=int(row["split_point_midi"]),
                    quantize_grid=str(row["quantize_grid"]),
                    duration_sec=float(row["duration_sec"]),
                    expected_stems=list(json.loads(row["expected_stems_json"])),
                    mp3_path=Path(row["mp3_path"]),
                    midi_path=Path(row["midi_path"]),
                    notes_by_stem=notes_by_stem,
                )
            )
        return samples
    finally:
        conn.close()


def sample_to_raw_events_and_beat_grid(sample: GroundTruthSample) -> tuple[RawEvents, BeatGrid]:
    """Convert a ground-truth sample into deterministic RawEvents and BeatGrid."""
    raw = RawEvents(job_id=sample.id, stems=sample.notes_by_stem)
    sec_per_beat = 60.0 / sample.bpm
    first_onset = min(
        (ev.start_sec for evs in sample.notes_by_stem.values() for ev in evs),
        default=0.4,
    )
    beats_per_bar = int(sample.time_signature.split("/")[0])
    num_beats = max(8, int(math.ceil((sample.duration_sec - first_onset) / sec_per_beat)) + 2)
    beats_sec = [round(first_onset + i * sec_per_beat, 6) for i in range(num_beats)]
    downbeats_sec = beats_sec[::beats_per_bar]
    beat_grid = build_beat_grid(beats_sec, downbeats_sec, fallback_duration_sec=sample.duration_sec)
    return raw, beat_grid


def extract_midi_pitch_onsets(midi_path: Path) -> list[tuple[int, float]]:
    """Parse a MIDI file into sorted `(pitch_midi, offset_quarter_length)` pairs (ignoring tie continuations)."""
    from music21 import converter  # type: ignore

    score = converter.parse(str(midi_path))
    pairs: list[tuple[int, float]] = []
    for part in score.parts:
        clean_part = part.stripTies(inPlace=False)
        for el in clean_part.flatten().notes:
            tie_obj = getattr(el, "tie", None)
            if tie_obj is not None and tie_obj.type in ("continue", "stop"):
                continue
            off_q = float(el.offset)
            pitches = [int(p.midi) for p in el.pitches] if el.isChord else [int(el.pitch.midi)]
            for p in pitches:
                pairs.append((p, off_q))
    pairs.sort(key=lambda item: (item[1], item[0]))
    return pairs


def evaluate_against_ground_truth(
    sample: GroundTruthSample,
    predicted_musicxml_path: Path,
    predicted_midi_path: Path,
    detected_bpm: float,
    detected_time_sig: str,
    onset_tol_q: float = 0.5,
) -> dict[str, Any]:
    """Score predicted MIDI & MusicXML against a ground-truth sample (supervised eval)."""
    gt_pairs = extract_midi_pitch_onsets(sample.midi_path)
    pred_pairs = extract_midi_pitch_onsets(predicted_midi_path)

    # Greedy 1-to-1 matching by exact MIDI pitch and onset proximity in quarter-notes.
    used_pred: set[int] = set()
    matched = 0
    for gt_pitch, gt_off in gt_pairs:
        best_idx = None
        best_dist = onset_tol_q + 1e-6
        for idx, (pred_pitch, pred_off) in enumerate(pred_pairs):
            if idx in used_pred or pred_pitch != gt_pitch:
                continue
            dist = abs(pred_off - gt_off)
            if dist <= onset_tol_q and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx is not None:
            used_pred.add(best_idx)
            matched += 1

    precision = matched / len(pred_pairs) if pred_pairs else 0.0
    recall = matched / len(gt_pairs) if gt_pairs else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    benchmark = evaluate_musicxml(
        predicted_musicxml_path,
        expected_active_stems=sample.expected_stems,
    )
    return {
        "sample_id": sample.id,
        "gt_note_count": len(gt_pairs),
        "pred_note_count": len(pred_pairs),
        "matched_notes": matched,
        "pitch_precision": round(precision, 4),
        "pitch_recall": round(recall, 4),
        "pitch_f1": round(f1, 4),
        "bpm_error": round(abs(detected_bpm - sample.bpm), 3),
        "time_signature_match": detected_time_sig == sample.time_signature,
        "benchmark_passed": benchmark["passed"],
        "benchmark": benchmark,
    }
