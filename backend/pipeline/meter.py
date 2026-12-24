"""Symbolic meter and downbeat-phase refiner using beat-synchronous note features.

Audio-only beat trackers routinely confuse 3/4 and 4/4 on solo piano without drums.
This module scores candidate meters from `(beats_sec, NoteEvent[])` using:
1. Beat-synchronous chroma-change novelty (robust to bass octave ghosts).
2. Amplitude-gated local bass-register dips (strong anchor on waltz / oom-pah patterns).
3. Beat onset-energy accentuation (gentle tie-breaker).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .common import BeatGrid, NoteEvent

logger = logging.getLogger(__name__)

CANDIDATE_METERS: tuple[tuple[str, int], ...] = (
    ("2/4", 2),
    ("3/4", 3),
    ("4/4", 4),
    ("6/8", 6),
)

SUPPORTED_OVERRIDE_METERS: tuple[str, ...] = ("2/4", "3/4", "4/4", "5/4", "6/8", "7/4")

_TS_RE = re.compile(r"^\s*([2-7])\s*/\s*([248])\s*$")


@dataclass
class MeterEstimate:
    time_signature: str
    beats_per_bar: int
    phase: int
    confidence: float
    source: Literal["override", "symbolic", "beat_this"]
    scores: dict[str, float] = field(default_factory=dict)
    overridden: bool = False


def parse_time_signature_override(ts_str: str) -> tuple[str, int]:
    """Validate and normalize a manual time signature override (e.g. `'3/4'`, `'4/4'`, `'6/8'`)."""
    match = _TS_RE.match(ts_str or "")
    if not match:
        raise ValueError(
            f"Invalid time_signature_override '{ts_str}'. "
            f"Expected one of: {', '.join(SUPPORTED_OVERRIDE_METERS)}."
        )
    num = int(match.group(1))
    den = int(match.group(2))
    normalized = f"{num}/{den}"
    if normalized not in SUPPORTED_OVERRIDE_METERS:
        raise ValueError(
            f"Unsupported time_signature_override '{normalized}'. "
            f"Expected one of: {', '.join(SUPPORTED_OVERRIDE_METERS)}."
        )
    return normalized, num


def _beats_per_bar(time_signature: str) -> int:
    try:
        num = int(time_signature.split("/")[0])
        if 2 <= num <= 12:
            return num
    except Exception:
        pass
    return 4


def _time_to_beat_idx(t_sec: float, beats: np.ndarray) -> int:
    n = beats.size
    if n < 2:
        return 0
    if t_sec < beats[0]:
        ibi0 = max(float(beats[1] - beats[0]), 1e-4)
        return int(round((t_sec - beats[0]) / ibi0))
    if t_sec > beats[-1]:
        ibi_last = max(float(beats[-1] - beats[-2]), 1e-4)
        return int(round((n - 1) + (t_sec - beats[-1]) / ibi_last))
    indices = np.arange(n, dtype=np.float64)
    return int(round(float(np.interp(t_sec, beats, indices))))


def _autocorr(signal: np.ndarray, lag: int) -> float:
    if lag <= 0 or signal.size <= lag + 2:
        return 0.0
    centered = signal - float(np.mean(signal))
    denom = float(np.dot(centered, centered))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(centered[:-lag], centered[lag:]) / denom)


def _normalize_feature(arr: np.ndarray) -> np.ndarray:
    peak = float(np.max(arr)) if arr.size else 0.0
    if peak <= 1e-9:
        return np.zeros_like(arr)
    return arr / peak


def _build_beat_features(
    beats_sec: list[float],
    events: list[NoteEvent],
    min_amp: float = 0.40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute beat-synchronous `(chroma_novelty, bass_dip, onset_energy, mapped_note_count)`."""
    beats = np.asarray(beats_sec, dtype=np.float64)
    n_beats = beats.size
    pc = np.zeros((n_beats, 12), dtype=np.float64)
    onset_energy = np.zeros(n_beats, dtype=np.float64)
    min_pitch = np.full(n_beats, 128.0, dtype=np.float64)

    # Gate low-amplitude sustain/octave ghosts first; fall back to all events if too sparse.
    filtered = [ev for ev in events if ev.amplitude >= min_amp]
    if len(filtered) < 12:
        filtered = list(events)

    mapped = 0
    for ev in filtered:
        b = _time_to_beat_idx(ev.start_sec, beats)
        if 0 <= b < n_beats:
            pc[b, int(ev.pitch_midi) % 12] += float(ev.amplitude)
            onset_energy[b] += float(ev.amplitude)
            if ev.pitch_midi < min_pitch[b]:
                min_pitch[b] = float(ev.pitch_midi)
            mapped += 1

    chroma_nov = np.zeros(n_beats, dtype=np.float64)
    for i in range(1, n_beats):
        prev_v = pc[i - 1]
        cur_v = pc[i]
        prev_norm = float(np.linalg.norm(prev_v))
        cur_norm = float(np.linalg.norm(cur_v))
        if prev_norm > 0.0 and cur_norm > 0.0:
            chroma_nov[i] = 1.0 - float(np.dot(cur_v, prev_v) / (prev_norm * cur_norm))
        elif cur_norm > 0.0:
            chroma_nov[i] = 1.0

    bass_dip = np.zeros(n_beats, dtype=np.float64)
    for i in range(n_beats):
        left = min_pitch[i - 1] if i > 0 else 128.0
        right = min_pitch[i + 1] if i + 1 < n_beats else 128.0
        if min_pitch[i] < 60.0 and min_pitch[i] < min(left, right):
            bass_dip[i] = 1.0

    return chroma_nov, bass_dip, _normalize_feature(onset_energy), mapped


def _phase_strengths(
    chroma_nov: np.ndarray,
    bass_dip: np.ndarray,
    onset_energy: np.ndarray,
    k: int,
) -> list[float]:
    combined = 0.55 * chroma_nov + 0.35 * bass_dip + 0.10 * onset_energy
    strengths: list[float] = []
    for p in range(k):
        slice_vals = combined[p::k]
        strengths.append(float(np.mean(slice_vals)) if slice_vals.size else 0.0)
    return strengths


def _best_phase_for_bar_length(
    chroma_nov: np.ndarray,
    bass_dip: np.ndarray,
    onset_energy: np.ndarray,
    k: int,
) -> tuple[int, float]:
    """Return `(best_phase, normalized_contrast)` for bar length `k`."""
    strengths = _phase_strengths(chroma_nov, bass_dip, onset_energy, k)
    best_p = int(np.argmax(strengths))
    mean_s = float(np.mean(strengths))
    contrast = max(0.0, strengths[best_p] - mean_s)
    # Normalize contrast gently so values live on roughly [0, 1].
    return best_p, min(1.0, contrast / 0.35)


def estimate_meter_and_phase(
    beats_sec: list[float],
    events: list[NoteEvent],
    current_time_signature: str = "4/4",
    min_amp: float = 0.40,
    min_beats: int = 12,
    min_notes: int = 12,
    min_override_margin: float = 0.12,
) -> MeterEstimate:
    """Estimate meter (`2/4`, `3/4`, `4/4`, `6/8`) and downbeat phase from symbolic notes.

    Keeps `current_time_signature` unless an alternative meter beats it by at least
    `min_override_margin`.
    """
    current_k = _beats_per_bar(current_time_signature)
    if len(beats_sec) < min_beats or len(events) < min_notes:
        return MeterEstimate(
            time_signature=current_time_signature,
            beats_per_bar=current_k,
            phase=0,
            confidence=0.0,
            source="beat_this",
            scores={},
            overridden=False,
        )

    chroma_nov, bass_dip, onset_energy, mapped = _build_beat_features(
        beats_sec=beats_sec,
        events=events,
        min_amp=min_amp,
    )
    if mapped < min_notes:
        return MeterEstimate(
            time_signature=current_time_signature,
            beats_per_bar=current_k,
            phase=0,
            confidence=0.0,
            source="beat_this",
            scores={},
            overridden=False,
        )

    scores: dict[str, float] = {}
    phases: dict[str, int] = {}
    contrasts: dict[str, float] = {}
    ac_chroma_map: dict[int, float] = {}
    ac_bass_map: dict[int, float] = {}
    ac_energy_map: dict[int, float] = {}

    for lag in (2, 3, 4, 6, 8):
        ac_chroma_map[lag] = _autocorr(chroma_nov, lag)
        ac_bass_map[lag] = _autocorr(bass_dip, lag)
        ac_energy_map[lag] = _autocorr(onset_energy, lag)

    for meter_str, k in CANDIDATE_METERS:
        # Harmonic-pair autocorrelation: prefer fundamental bar length `k` over multiples.
        ac_c = ac_chroma_map[k]
        ac_b = ac_bass_map[k]
        ac_e = ac_energy_map[k]
        ac_combo = 0.55 * ac_c + 0.35 * ac_b + 0.10 * ac_e

        best_p, contrast = _best_phase_for_bar_length(chroma_nov, bass_dip, onset_energy, k)
        # Prevent double-bar multiples (6/8 vs 3/4, 4/4 vs 2/4) from winning purely via periodicity
        # when both half-bar phases are equally accented.
        if k == 6:
            p6 = _phase_strengths(chroma_nov, bass_dip, onset_energy, 6)
            half_asym = abs(p6[best_p] - p6[(best_p + 3) % 6])
            if half_asym < 0.08:
                ac_combo -= 0.18
        elif k == 4:
            p4 = _phase_strengths(chroma_nov, bass_dip, onset_energy, 4)
            half_asym = abs(p4[best_p] - p4[(best_p + 2) % 4])
            # Only penalize 4/4 strongly when lag-2 clearly dominates lag-4.
            if ac_chroma_map[2] > ac_chroma_map[4] + 0.15 and half_asym < 0.06:
                ac_combo -= 0.15
        elif k == 2:
            # Slight tie-break preference toward 4/4 over 2/4 when 4-beat periodicity is comparable.
            if ac_chroma_map[4] >= ac_chroma_map[2] - 0.05:
                ac_combo -= 0.08

        score = 0.55 * ac_combo + 0.45 * contrast
        scores[meter_str] = round(float(score), 4)
        phases[meter_str] = best_p
        contrasts[meter_str] = contrast

    best_meter = max(scores.keys(), key=lambda m: scores[m])
    best_score = scores[best_meter]
    current_score = scores.get(current_time_signature, -1.0)
    margin = best_score - current_score
    confidence = round(max(0.0, min(1.0, margin / 0.35)) if best_meter != current_time_signature else max(0.0, min(1.0, contrasts.get(best_meter, 0.0))), 4)

    if best_meter != current_time_signature and margin >= min_override_margin:
        best_k = _beats_per_bar(best_meter)
        return MeterEstimate(
            time_signature=best_meter,
            beats_per_bar=best_k,
            phase=phases[best_meter],
            confidence=confidence,
            source="symbolic",
            scores=scores,
            overridden=True,
        )

    return MeterEstimate(
        time_signature=current_time_signature,
        beats_per_bar=current_k,
        phase=phases.get(current_time_signature, 0),
        confidence=confidence,
        source="beat_this",
        scores=scores,
        overridden=False,
    )


def _rebuild_downbeats(beats_sec: list[float], phase: int, beats_per_bar: int) -> list[float]:
    k = max(2, int(beats_per_bar))
    p = max(0, int(phase) % k)
    return [round(float(t), 6) for idx, t in enumerate(beats_sec) if idx >= p and (idx - p) % k == 0]


def refine_beat_grid_meter(
    beat_grid: BeatGrid,
    events: list[NoteEvent],
    time_signature_override: str | None = None,
    min_amp: float = 0.40,
    min_override_margin: float = 0.12,
) -> tuple[BeatGrid, MeterEstimate]:
    """Apply manual `time_signature_override` or symbolic meter refinement to `beat_grid`.

    Always returns a new `BeatGrid` without mutating the input object.
    """
    beats = list(beat_grid.beats_sec)

    if time_signature_override and time_signature_override.strip():
        norm_ts, k = parse_time_signature_override(time_signature_override)
        if len(beats) >= 2 * k and len(events) >= 4:
            chroma_nov, bass_dip, onset_energy, mapped = _build_beat_features(
                beats_sec=beats,
                events=events,
                min_amp=min_amp,
            )
            if mapped >= 4:
                best_p, contrast = _best_phase_for_bar_length(
                    chroma_nov, bass_dip, onset_energy, k
                )
            else:
                best_p, contrast = 0, 0.0
        else:
            best_p, contrast = 0, 0.0

        rebuilt_dbs = _rebuild_downbeats(beats, phase=best_p, beats_per_bar=k)
        # Keep beat 0 anchored as barline if phase > 0 shifted the first barline by >= 1 beat:
        # shift beats_sec left by dropping leading pickup? No — preserve exact audio timestamps!
        # Let's keep all beats and align downbeats to `best_p` (consumers can read downbeats_sec).
        est = MeterEstimate(
            time_signature=norm_ts,
            beats_per_bar=k,
            phase=best_p,
            confidence=round(contrast, 4),
            source="override",
            scores={},
            overridden=True,
        )
        return (
            BeatGrid(
                bpm=beat_grid.bpm,
                time_signature=norm_ts,
                beats_sec=beats,
                downbeats_sec=rebuilt_dbs,
            ),
            est,
        )

    est = estimate_meter_and_phase(
        beats_sec=beats,
        events=events,
        current_time_signature=beat_grid.time_signature,
        min_amp=min_amp,
        min_override_margin=min_override_margin,
    )
    if est.source == "symbolic":
        logger.info(
            "Symbolic meter refiner overrode beat_this %s -> %s (phase=%d, margin-conf=%.2f, scores=%s)",
            beat_grid.time_signature,
            est.time_signature,
            est.phase,
            est.confidence,
            est.scores,
        )
        rebuilt_dbs = _rebuild_downbeats(beats, phase=est.phase, beats_per_bar=est.beats_per_bar)
        return (
            BeatGrid(
                bpm=beat_grid.bpm,
                time_signature=est.time_signature,
                beats_sec=beats,
                downbeats_sec=rebuilt_dbs,
            ),
            est,
        )

    return (
        BeatGrid(
            bpm=beat_grid.bpm,
            time_signature=beat_grid.time_signature,
            beats_sec=beats,
            downbeats_sec=list(beat_grid.downbeats_sec),
        ),
        est,
    )
