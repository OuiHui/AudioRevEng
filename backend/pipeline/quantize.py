"""Stage 3: Full-mix beat/downbeat tracking (beat_this), time-to-beat warping, and quantization."""

from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from .common import (
    DEFAULT_MIN_DURATION_MS,
    DEFAULT_MIN_VELOCITY,
    DEFAULT_QUANTIZE_GRID,
    PITCHED_STEMS,
    BeatGrid,
    NoteEvent,
    RawEvents,
    quantize_grid_min_ql,
    quantize_grid_to_divisors,
)

logger = logging.getLogger(__name__)


class BeatTracker(Protocol):
    """Modular interface for Stage 3 beat/downbeat tracking."""

    def track(self, full_mix_wav_path: Path) -> tuple[list[float], list[float]]: ...


class BeatThisTracker:
    """CPJKU beat_this tracker running on the standardized full mix."""

    def __init__(self, checkpoint_path: str = "final0", device: str | None = None) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = device

    def track(self, full_mix_wav_path: Path) -> tuple[list[float], list[float]]:
        try:
            import torch  # type: ignore
            from beat_this.inference import File2Beats  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency 'beat-this' (or 'torch'). Install backend[ml] "
                "or run inside Dockerfile.worker."
            ) from exc

        device = self.device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Running beat_this (%s) on device=%s", self.checkpoint_path, device)
        tracker = File2Beats(
            checkpoint_path=self.checkpoint_path,
            device=device,
            dbn=False,
        )
        beats, downbeats = tracker(str(full_mix_wav_path))
        return [float(b) for b in beats], [float(d) for d in downbeats]


def infer_bpm_and_meter(
    beats_sec: list[float],
    downbeats_sec: list[float],
) -> tuple[float, str]:
    """Derive median BPM and meter string from beat & downbeat timestamps."""
    clean_beats = sorted(float(b) for b in beats_sec)
    if len(clean_beats) < 2:
        return 120.0, "4/4"

    ibis = np.diff(np.asarray(clean_beats, dtype=np.float64))
    positive_ibis = ibis[ibis > 1e-3]
    if positive_ibis.size == 0:
        return 120.0, "4/4"
    median_ibi = float(np.median(positive_ibis))
    bpm = max(30.0, min(300.0, 60.0 / median_ibi))

    clean_downbeats = sorted(float(d) for d in downbeats_sec)
    if len(clean_downbeats) < 2:
        return round(bpm, 2), "4/4"

    tol = min(0.08, 0.25 * median_ibi)
    counts: list[int] = []
    for d0, d1 in zip(clean_downbeats[:-1], clean_downbeats[1:]):
        if d1 <= d0:
            continue
        count = sum(1 for b in clean_beats if (d0 - tol) <= b < (d1 - tol))
        if 2 <= count <= 12:
            counts.append(count)

    if not counts:
        return round(bpm, 2), "4/4"

    # Prefer the median, breaking ties with the mode.
    median_count = int(round(float(np.median(counts))))
    if median_count not in (2, 3, 4, 5, 6, 7):
        median_count = Counter(counts).most_common(1)[0][0]

    meter_map = {
        2: "2/4",
        3: "3/4",
        4: "4/4",
        5: "5/4",
        6: "6/8",
        7: "7/4",
    }
    return round(bpm, 2), meter_map.get(median_count, "4/4")


def build_beat_grid(
    beats_sec: list[float],
    downbeats_sec: list[float],
    fallback_duration_sec: float = 0.0,
) -> BeatGrid:
    """Validate and construct a BeatGrid, synthesizing a uniform 120 BPM grid if tracking returns <2 beats."""
    clean_beats = sorted(float(b) for b in beats_sec if math.isfinite(b) and b >= 0.0)
    clean_downbeats = sorted(float(d) for d in downbeats_sec if math.isfinite(d) and d >= 0.0)

    if len(clean_beats) < 2:
        duration = max(fallback_duration_sec, 4.0)
        step = 0.5  # 120 BPM fallback
        count = max(4, int(math.ceil(duration / step)))
        clean_beats = [round(i * step, 6) for i in range(count)]
        clean_downbeats = clean_beats[::4]

    bpm, time_sig = infer_bpm_and_meter(clean_beats, clean_downbeats)
    if not clean_downbeats:
        beats_per_bar = int(time_sig.split("/")[0])
        clean_downbeats = clean_beats[::beats_per_bar]

    return BeatGrid(
        bpm=bpm,
        time_signature=time_sig,
        beats_sec=clean_beats,
        downbeats_sec=clean_downbeats,
    )


def time_to_beat(t_sec: float, beats_sec: list[float]) -> float:
    """Piecewise-linearly map seconds to continuous quarter-note beats (0-indexed at beats_sec[0]).

    Linearly extrapolates before the first beat and after the last beat using the local IBI.
    """
    if len(beats_sec) < 2:
        return max(0.0, t_sec * 2.0)  # 120 BPM fallback

    beats = np.asarray(beats_sec, dtype=np.float64)
    n = len(beats)
    if t_sec < beats[0]:
        ibi0 = max(beats[1] - beats[0], 1e-4)
        return float((t_sec - beats[0]) / ibi0)
    if t_sec > beats[-1]:
        ibi_last = max(beats[-1] - beats[-2], 1e-4)
        return float((n - 1) + (t_sec - beats[-1]) / ibi_last)

    indices = np.arange(n, dtype=np.float64)
    return float(np.interp(t_sec, beats, indices))


def beat_to_time(beat_offset: float, beats_sec: list[float]) -> float:
    """Inverse of time_to_beat: map continuous quarter-note beat offset to audio time in seconds."""
    if len(beats_sec) < 2:
        return max(0.0, beat_offset * 0.5)

    beats = np.asarray(beats_sec, dtype=np.float64)
    n = len(beats)
    if beat_offset < 0.0:
        ibi0 = max(beats[1] - beats[0], 1e-4)
        return float(max(0.0, beats[0] + beat_offset * ibi0))
    if beat_offset > (n - 1):
        ibi_last = max(beats[-1] - beats[-2], 1e-4)
        return float(beats[-1] + (beat_offset - (n - 1)) * ibi_last)

    indices = np.arange(n, dtype=np.float64)
    return float(np.interp(beat_offset, indices, beats))


def filter_note_events(
    events: list[NoteEvent],
    min_velocity: float = DEFAULT_MIN_VELOCITY,
    min_duration_ms: float = DEFAULT_MIN_DURATION_MS,
) -> list[NoteEvent]:
    """Filter ghost notes by amplitude and minimum duration in milliseconds."""
    out: list[NoteEvent] = []
    for ev in events:
        dur_ms = (ev.end_sec - ev.start_sec) * 1000.0
        if ev.amplitude >= min_velocity and dur_ms >= min_duration_ms and ev.end_sec > ev.start_sec:
            if 0 <= ev.pitch_midi <= 127:
                out.append(ev)
    out.sort(key=lambda e: (e.start_sec, e.pitch_midi))
    return out


def _merge_attack_split_fragments(
    events: list[NoteEvent],
    max_gap_sec: float = 0.05,
    max_fragment_ms: float = 180.0,
) -> list[NoteEvent]:
    """Merge consecutive same-pitch fragments caused by basic-pitch onset splitting."""
    by_pitch: dict[int, list[NoteEvent]] = {}
    for ev in events:
        by_pitch.setdefault(ev.pitch_midi, []).append(ev)

    merged: list[NoteEvent] = []
    for pitch_midi, pitch_evs in by_pitch.items():
        pitch_evs.sort(key=lambda e: (e.start_sec, e.end_sec))
        current = pitch_evs[0]
        for nxt in pitch_evs[1:]:
            gap = nxt.start_sec - current.end_sec
            cur_ms = (current.end_sec - current.start_sec) * 1000.0
            nxt_ms = (nxt.end_sec - nxt.start_sec) * 1000.0
            if gap <= 0.0 or (gap <= max_gap_sec and min(cur_ms, nxt_ms) <= max_fragment_ms):
                current = NoteEvent(
                    pitch_midi=pitch_midi,
                    start_sec=current.start_sec,
                    end_sec=max(current.end_sec, nxt.end_sec),
                    amplitude=max(current.amplitude, nxt.amplitude),
                )
            else:
                merged.append(current)
                current = nxt
        merged.append(current)

    merged.sort(key=lambda e: (e.start_sec, e.pitch_midi))
    return merged


def _choose_beat_divisor(
    local_onsets: list[float],
    divisors: tuple[int, ...],
) -> int:
    """Choose a single consistent subdivision divisor for one integer beat `[b, b+1)`.

    When both binary (e.g. 4) and triplet (3) divisors are enabled, pick triplet only
    when onsets genuinely land closer to `1/3` or `2/3` than to the binary grid.
    """
    if len(divisors) == 1:
        return divisors[0]

    binary_div = 4 if 4 in divisors else max(d for d in divisors if d != 3)
    if 3 not in divisors or not local_onsets:
        return binary_div

    def grid_err(val: float, div: int) -> float:
        return abs(val - round(val * div) / float(div))

    # Ignore onsets near beat boundaries (0 or 1), which belong equally to both grids.
    interior = [x for x in local_onsets if 0.12 <= x <= 0.88]
    if not interior:
        return binary_div

    err_bin = sum(grid_err(x, binary_div) for x in interior)
    err_tri = sum(grid_err(x, 3) for x in interior)
    # Require a clear win for triplets so slight humanization never spawns needless tuplets.
    if err_tri < err_bin * 0.7 and any(abs(x - 0.5) > 0.08 for x in interior):
        return 3
    return binary_div


def _quantize_beat_value(value: float, div: int):
    """Snap a beat timestamp to an exact Fraction multiple of `1/div`."""
    from fractions import Fraction

    return Fraction(int(round(value * div)), div)


def _quantize_stem_to_part(
    stem_name: str,
    events: list[NoteEvent],
    beat_grid: BeatGrid,
    quantize_grid: str,
    min_velocity: float,
    min_duration_ms: float,
):
    """Warp filtered NoteEvents into beats and quantize on a beat-local consistent grid.

    Every beat uses exactly one subdivision divisor (never mixing 1/4 and 1/3 endpoints
    on the same note), eliminating bogus `6:5`, `5:4`, `12:7`, `32:29` tuplets.
    """
    from fractions import Fraction
    from music21 import note, stream  # type: ignore

    divisors = quantize_grid_to_divisors(quantize_grid)
    min_ql = quantize_grid_min_ql(quantize_grid)
    min_ql_frac = Fraction(min_ql).limit_denominator(12)
    filtered = filter_note_events(events, min_velocity=min_velocity, min_duration_ms=min_duration_ms)
    filtered = _merge_attack_split_fragments(filtered)

    part = stream.Part(id=stem_name)
    part.partName = stem_name.capitalize()

    if not filtered:
        return part

    # First pass: warp all events into continuous quarter-note beats.
    warped: list[tuple[float, float, int, int]] = []
    onsets_by_beat: dict[int, list[float]] = {}
    for ev in filtered:
        start_b = max(0.0, time_to_beat(ev.start_sec, beat_grid.beats_sec))
        end_b = max(start_b + 1e-3, time_to_beat(ev.end_sec, beat_grid.beats_sec))
        velocity = int(max(1, min(127, round(ev.amplitude * 127))))
        warped.append((start_b, end_b, int(ev.pitch_midi), velocity))
        beat_idx = int(math.floor(start_b))
        onsets_by_beat.setdefault(beat_idx, []).append(start_b - beat_idx)

    # Second pass: select one divisor per beat (binary vs triplet) for clean rhythms.
    beat_divisor: dict[int, int] = {
        b_idx: _choose_beat_divisor(locs, divisors)
        for b_idx, locs in onsets_by_beat.items()
    }
    fallback_div = divisors[0]

    # Third pass: snap starts and ends coherently without mixing triplet and binary grids.
    dedup: dict[tuple[Fraction, int], tuple[Fraction, int]] = {}
    for start_b, end_b, pitch_midi, velocity in warped:
        s_beat = int(math.floor(start_b))
        s_div = beat_divisor.get(s_beat, fallback_div)
        q_start = _quantize_beat_value(start_b, s_div)
        if q_start < 0:
            q_start = Fraction(0)

        e_beat = int(math.floor(end_b))
        start_is_triplet = (q_start.denominator == 3)
        if start_is_triplet:
            # Keep triplet-onset notes on thirds within the beat, or land cleanly on an integer beat.
            if e_beat == int(math.floor(float(q_start))):
                q_end = _quantize_beat_value(end_b, 3)
            else:
                q_end = Fraction(int(round(end_b)), 1)
                if q_end <= q_start:
                    q_end = q_start + Fraction(1, 3)
        else:
            raw_dur_b = end_b - float(q_start)
            e_div = beat_divisor.get(e_beat, fallback_div)
            if e_div == 3 and e_beat > int(math.floor(float(q_start))):
                # Avoid a binary-start -> triplet-end mixed duration (e.g. 7/12 or 5/12).
                q_end = Fraction(int(round(end_b)), 1)
            elif raw_dur_b >= 0.85 and q_start.denominator in (1, 2):
                # Snap noisy sustained-note releases to half-beats (avoids 3.75q = 3+0.75 ties).
                q_end = _quantize_beat_value(end_b, 2)
            elif e_div == 3:
                q_end = _quantize_beat_value(end_b, fallback_div)
            else:
                q_end = _quantize_beat_value(end_b, e_div)

        min_step = Fraction(1, 3) if start_is_triplet else max(Fraction(1, s_div), min_ql_frac)
        if q_end - q_start < min_step:
            q_end = q_start + min_step

        q_dur = q_end - q_start
        # Final safety clamp: never emit sub-grid fragments shorter than 0.25q.
        if q_dur < Fraction(1, 4):
            q_dur = Fraction(1, 3) if start_is_triplet else Fraction(1, 4)

        key = (q_start, pitch_midi)
        prev = dedup.get(key)
        if prev is None or (q_dur, velocity) > prev:
            dedup[key] = (q_dur, velocity)

    for (off, pitch_midi), (ql, velocity) in sorted(dedup.items()):
        n = note.Note(pitch_midi)
        n.quarterLength = ql
        n.volume.velocity = velocity
        part.insert(off, n)

    return part


def _snap_to_divisors(value: float, divisors: tuple[int, ...]) -> float:
    """Snap a float quarter-length value to the closest fraction among the active divisors."""
    from fractions import Fraction

    best_val = value
    best_err = float("inf")
    for div in divisors:
        candidate = round(value * div) / float(div)
        err = abs(value - candidate)
        if err < best_err:
            best_err = err
            best_val = candidate
    for div in divisors:
        candidate = round(value * div) / float(div)
        if abs(candidate - best_val) < 1e-9:
            return float(Fraction(round(value * div), div))
    return best_val


def run_beat_tracking(
    full_mix_wav_path: str | Path,
    job_dir: str | Path,
    fallback_duration_sec: float = 0.0,
    beat_tracker: BeatTracker | None = None,
) -> BeatGrid:
    """Execute `beat_this` on the full mix and save `beat_grid.json`."""
    out_dir = Path(job_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = beat_tracker or BeatThisTracker()
    beats_sec, downbeats_sec = engine.track(Path(full_mix_wav_path))
    beat_grid = build_beat_grid(
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        fallback_duration_sec=fallback_duration_sec,
    )
    beat_grid.save(out_dir / "beat_grid.json")
    return beat_grid


def quantize_events_to_parts(
    raw_events: RawEvents,
    beat_grid: BeatGrid,
    active_stems: list[str] | tuple[str, ...] = PITCHED_STEMS,
    quantize_grid: str = DEFAULT_QUANTIZE_GRID,
    min_velocity: float = DEFAULT_MIN_VELOCITY,
    min_duration_ms: float = DEFAULT_MIN_DURATION_MS,
) -> dict[str, object]:
    """Warp and quantize cached `raw_events` against `beat_grid` into music21 Parts."""
    parts: dict[str, object] = {}
    for stem in PITCHED_STEMS:
        events = raw_events.stems.get(stem, []) if stem in active_stems else []
        parts[stem] = _quantize_stem_to_part(
            stem_name=stem,
            events=events,
            beat_grid=beat_grid,
            quantize_grid=quantize_grid,
            min_velocity=min_velocity,
            min_duration_ms=min_duration_ms,
        )
    return parts
