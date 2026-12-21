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


def _quantize_stem_to_part(
    stem_name: str,
    events: list[NoteEvent],
    beat_grid: BeatGrid,
    quantize_grid: str,
    min_velocity: float,
    min_duration_ms: float,
):
    """Warp filtered NoteEvents into beats and quantize via music21."""
    from music21 import note, stream  # type: ignore

    divisors = quantize_grid_to_divisors(quantize_grid)
    min_ql = quantize_grid_min_ql(quantize_grid)
    filtered = filter_note_events(events, min_velocity=min_velocity, min_duration_ms=min_duration_ms)

    part = stream.Part(id=stem_name)
    part.partName = stem_name.capitalize()

    if not filtered:
        return part

    for ev in filtered:
        start_b = max(0.0, time_to_beat(ev.start_sec, beat_grid.beats_sec))
        end_b = max(start_b + 1e-3, time_to_beat(ev.end_sec, beat_grid.beats_sec))
        dur_b = max(0.05, end_b - start_b)

        m21_note = note.Note(ev.pitch_midi)
        m21_note.quarterLength = dur_b
        m21_note.volume.velocity = int(max(1, min(127, round(ev.amplitude * 127))))
        part.insert(start_b, m21_note)

    # Run music21 quantization strictly on offsets & durations.
    part.quantize(
        quarterLengthDivisors=divisors,
        processOffsets=True,
        processDurations=True,
        inPlace=True,
    )

    # Cleanup post-quantization: suppress zero-length grace artifacts, sub-grid jitter, and duplicates.
    cleaned = stream.Part(id=stem_name)
    cleaned.partName = stem_name.capitalize()
    dedup: dict[tuple[float, int], tuple[float, int]] = {}

    for elem in part.recurse().notes:
        offset = max(0.0, float(elem.offset))
        # Snap offset cleanly to the nearest grid step to avoid float noise (e.g. 0.3333333).
        snapped_offset = _snap_to_divisors(offset, divisors)
        raw_ql = float(elem.quarterLength)
        snapped_ql = _snap_to_divisors(max(raw_ql, min_ql), divisors)
        if snapped_ql < min_ql:
            snapped_ql = min_ql
        pitch_midi = int(elem.pitch.midi)
        velocity = int(elem.volume.velocity) if elem.volume and elem.volume.velocity is not None else 90

        key = (round(snapped_offset, 4), pitch_midi)
        prev = dedup.get(key)
        if prev is None or (snapped_ql, velocity) > prev:
            dedup[key] = (snapped_ql, velocity)

    for (off, pitch_midi), (ql, velocity) in sorted(dedup.items()):
        n = note.Note(pitch_midi)
        n.quarterLength = ql
        n.volume.velocity = velocity
        cleaned.insert(off, n)

    return cleaned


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
    # Return exact rational floats that music21 recognizes cleanly (e.g. 1/3, 2/3, 0.25)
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
