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


def regularize_beat_grid(
    beats_sec: list[float],
    downbeats_sec: list[float],
    target_end_sec: float = 0.0,
    beats_per_bar: int = 4,
    gap_factor: float = 1.65,
) -> tuple[list[float], list[float]]:
    """Repair dropped beats, double-triggers, and short tails in a tracked beat grid.

    - Removes spurious sub-half-beat double triggers (e.g. `0.08s` or `0.32s` spikes).
    - Linearly subdivides internal gaps wider than `gap_factor * local_ibi`.
    - Extrapolates tail beats out to `target_end_sec` using the median tail IBI.
    - Rebuilds phase-aligned downbeats across the repaired beat sequence.
    """
    clean_beats = sorted(float(b) for b in beats_sec if math.isfinite(b) and b >= 0.0)
    if len(clean_beats) < 3:
        return clean_beats, sorted(float(d) for d in downbeats_sec if math.isfinite(d) and d >= 0.0)

    raw_ibis = np.diff(np.asarray(clean_beats, dtype=np.float64))
    pos_ibis = raw_ibis[raw_ibis > 1e-3]
    if pos_ibis.size == 0:
        return clean_beats, sorted(float(d) for d in downbeats_sec if math.isfinite(d) and d >= 0.0)

    global_ibi = float(np.median(pos_ibis))
    if global_ibi <= 1e-3:
        return clean_beats, sorted(float(d) for d in downbeats_sec if math.isfinite(d) and d >= 0.0)

    # 0. Drop spurious sub-half-beat double triggers (e.g. tail 0.08s / 0.32s glitches).
    deduped = [clean_beats[0]]
    for t in clean_beats[1:]:
        if (t - deduped[-1]) >= 0.5 * global_ibi:
            deduped.append(t)

    if len(deduped) < 3:
        return deduped, sorted(float(d) for d in downbeats_sec if math.isfinite(d) and d >= 0.0)

    ibis = np.diff(np.asarray(deduped, dtype=np.float64))
    valid_ibis = ibis[(ibis > 0.5 * global_ibi) & (ibis < 1.5 * global_ibi)]
    fallback_ibi = float(np.median(valid_ibis)) if valid_ibis.size else global_ibi

    clean_downbeats = sorted(float(d) for d in downbeats_sec if math.isfinite(d) and d >= 0.0)
    bar_beats = max(2, int(beats_per_bar))
    db_tol = 0.25 * global_ibi

    def _is_downbeat(t: float) -> bool:
        return any(abs(t - d) <= db_tol for d in clean_downbeats)

    # 1. Fill internal gaps using local median IBI, preserving known downbeat phase across fermatas.
    repaired = [deduped[0]]
    for i in range(1, len(deduped)):
        dt = deduped[i] - deduped[i - 1]
        window = ibis[max(0, i - 8) : min(len(ibis), i + 8)]
        good = window[(window > 0.5 * global_ibi) & (window < 1.5 * global_ibi)]
        local_ibi = float(np.median(good)) if good.size else fallback_ibi

        if dt > gap_factor * local_ibi:
            raw_steps = dt / local_ibi
            if _is_downbeat(deduped[i - 1]) and _is_downbeat(deduped[i]):
                # Snap downbeat-to-downbeat gaps (e.g. fermatas) to whole bars so post-gap phase stays locked.
                n_bars = max(1, int(round(raw_steps / bar_beats)))
                n_steps = n_bars * bar_beats
            else:
                n_steps = max(2, int(round(raw_steps)))
            for s in range(1, n_steps):
                repaired.append(deduped[i - 1] + dt * (s / n_steps))
        repaired.append(deduped[i])

    # 2. Extrapolate tail beyond last beat to cover final notes.
    tail_ibis = np.diff(np.asarray(repaired[-9:], dtype=np.float64))
    tail_good = tail_ibis[(tail_ibis > 0.5 * global_ibi) & (tail_ibis < 1.5 * global_ibi)]
    tail_ibi = float(np.median(tail_good)) if tail_good.size else fallback_ibi

    if math.isfinite(target_end_sec) and target_end_sec > repaired[-1]:
        max_extra = 200
        added = 0
        while repaired[-1] < target_end_sec and added < max_extra:
            repaired.append(repaired[-1] + tail_ibi)
            added += 1

    # 3. Rebuild phase-aligned downbeats consistently when gaps/tail crossed barlines.
    if clean_downbeats:
        repaired_arr = np.asarray(repaired, dtype=np.float64)
        anchor_idx = int(np.argmin(np.abs(repaired_arr - clean_downbeats[0]))) % bar_beats
    else:
        anchor_idx = 0

    repaired_downbeats = [
        round(t, 6)
        for idx, t in enumerate(repaired)
        if idx >= anchor_idx and (idx - anchor_idx) % bar_beats == 0
    ]
    return [round(t, 6) for t in repaired], repaired_downbeats


def regularize_beat_grid_obj(beat_grid: BeatGrid, target_end_sec: float = 0.0) -> BeatGrid:
    """Return a repaired copy of `beat_grid` covering at least `target_end_sec`."""
    try:
        beats_per_bar = int(beat_grid.time_signature.split("/")[0])
    except Exception:
        beats_per_bar = 4
    # In compound meters like 6/8 beat_this outputs dotted-quarter or eighth beats;
    # keep the inferred beat count intact unless it's clearly outside 2..7.
    if beats_per_bar < 2 or beats_per_bar > 7:
        beats_per_bar = 4

    repaired_beats, repaired_downbeats = regularize_beat_grid(
        beats_sec=beat_grid.beats_sec,
        downbeats_sec=beat_grid.downbeats_sec,
        target_end_sec=target_end_sec,
        beats_per_bar=beats_per_bar,
    )
    bpm, time_sig = infer_bpm_and_meter(repaired_beats, repaired_downbeats)
    return BeatGrid(
        bpm=bpm,
        time_signature=time_sig if time_sig else beat_grid.time_signature,
        beats_sec=repaired_beats,
        downbeats_sec=repaired_downbeats,
    )


def build_beat_grid(
    beats_sec: list[float],
    downbeats_sec: list[float],
    fallback_duration_sec: float = 0.0,
) -> BeatGrid:
    """Validate, regularize, and construct a BeatGrid (120 BPM fallback if <2 beats)."""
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

    try:
        beats_per_bar = int(time_sig.split("/")[0])
    except Exception:
        beats_per_bar = 4

    repaired_beats, repaired_downbeats = regularize_beat_grid(
        beats_sec=clean_beats,
        downbeats_sec=clean_downbeats,
        target_end_sec=fallback_duration_sec,
        beats_per_bar=beats_per_bar,
    )
    bpm, time_sig = infer_bpm_and_meter(repaired_beats, repaired_downbeats)
    return BeatGrid(
        bpm=bpm,
        time_signature=time_sig,
        beats_sec=repaired_beats,
        downbeats_sec=repaired_downbeats,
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
            # Only merge overlapping or micro-gapped same-pitch fragments when at least one
            # piece is a short attack-split artifact (<= max_fragment_ms). Back-to-back
            # repeated notes under sustain pedal (e.g. waltz quarter chords) stay distinct.
            if (gap <= 0.0 or gap <= max_gap_sec) and min(cur_ms, nxt_ms) <= max_fragment_ms:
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


def filter_bass_octave_overtones(
    events: list[NoteEvent],
    onset_window_sec: float = 0.06,
    max_fundamental_midi: int = 55,
    amp_ratio: float = 0.6,
    dur_ratio: float = 0.35,
) -> list[NoteEvent]:
    """Drop short, quiet 2nd-harmonic octave ghosts triggered just after bass fundamentals.

    Must run in raw seconds before quantization and chord-duration collapse so a faint
    ~0.4s `G3` overtone cannot inherit a sustained `G2`'s `3.0q` dotted-half duration.
    """
    if len(events) < 2:
        return events

    ordered = sorted(events, key=lambda e: (e.start_sec, e.pitch_midi))
    keep: list[NoteEvent] = []
    for hi in ordered:
        hi_dur = hi.end_sec - hi.start_sec
        is_ghost = False
        for lo in ordered:
            if lo.pitch_midi > max_fundamental_midi:
                continue
            if hi.pitch_midi != lo.pitch_midi + 12:
                continue
            if abs(hi.start_sec - lo.start_sec) > onset_window_sec:
                continue
            lo_dur = lo.end_sec - lo.start_sec
            if lo_dur <= 0 or lo.amplitude <= 0:
                continue
            if hi.amplitude < amp_ratio * lo.amplitude and hi_dur < dur_ratio * lo_dur:
                is_ghost = True
                break
        if not is_ghost:
            keep.append(hi)
    return keep


def absorb_barline_anticipations(
    events: list[dict],
    bar_len_q: float,
    max_anticipation_q: float = 0.25,
    min_sustain_q: float = 1.0,
) -> list[dict]:
    """Snap tiny `<= max_anticipation_q` early barline attacks onto the next downbeat and dedupe.

    Eliminates early bass/chord ties across barlines (which otherwise spawn a rest-heavy
    second voice) without erasing genuine fast melodic pickups ending at the barline.
    """
    if not events or bar_len_q <= 0:
        return events

    from fractions import Fraction

    bar_len_f = Fraction(bar_len_q).limit_denominator(12)
    max_ant_f = Fraction(max_anticipation_q).limit_denominator(12)
    min_sus_f = Fraction(min_sustain_q).limit_denominator(12)

    by_bar_pitch: dict[tuple[int, int], list[dict]] = {}
    for ev in events:
        if ev["start_q"] % bar_len_f == 0:
            bar_idx = int(ev["start_q"] // bar_len_f)
            by_bar_pitch.setdefault((bar_idx, ev["pitch_midi"]), []).append(ev)

    cleaned: list[dict] = []
    for ev in events:
        next_bar_idx = int(ev["start_q"] // bar_len_f) + 1
        next_bar_q = bar_len_f * next_bar_idx
        gap_to_bar = next_bar_q - ev["start_q"]
        dur_q = ev["end_q"] - ev["start_q"]

        crosses_and_sustains = ev["end_q"] > next_bar_q + Fraction(1, 4) and dur_q >= min_sus_f
        matches_downbeat = (next_bar_idx, ev["pitch_midi"]) in by_bar_pitch

        if 0 < gap_to_bar <= max_ant_f and (crosses_and_sustains or matches_downbeat):
            if matches_downbeat:
                target = by_bar_pitch[(next_bar_idx, ev["pitch_midi"])][0]
                target["end_q"] = max(target["end_q"], ev["end_q"])
                target["amplitude"] = max(target["amplitude"], ev["amplitude"])
                continue
            ev = {**ev, "start_q": next_bar_q}
        cleaned.append(ev)
    return cleaned


def _bar_len_from_time_signature(time_signature: str) -> float:
    """Return quarter-note bar length for a time signature string (default 4.0)."""
    try:
        num_s, den_s = time_signature.split("/")
        return max(1.0, float(int(num_s) * (4.0 / int(den_s))))
    except Exception:
        return 4.0


def _quantize_stem_to_part(
    stem_name: str,
    events: list[NoteEvent],
    beat_grid: BeatGrid,
    quantize_grid: str,
    min_velocity: float,
    min_duration_ms: float,
    beat_phase_shift: int = 0,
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
    filtered = filter_bass_octave_overtones(filtered)

    part = stream.Part(id=stem_name)
    part.partName = stem_name.capitalize()

    if not filtered:
        return part

    # First pass: warp all events into continuous quarter-note beats, dropping isolated
    # pre-beat rumble/thumps (e.g. pedal noise at 0.23s) instead of clamping to m.1 beat 1.
    pre_beat_candidates = [
        ev
        for ev in filtered
        if time_to_beat(ev.start_sec, beat_grid.beats_sec) < -0.25
    ]
    # Keep pre-beat notes only when they form a genuine pickup cluster above sub-bass register.
    pickup_cluster = [
        ev
        for ev in pre_beat_candidates
        if ev.pitch_midi >= 36 and ev.amplitude >= max(min_velocity, 0.45)
    ]
    allow_pickup = len(pickup_cluster) >= 2
    pickup_shift_beats = float(max(0, beat_phase_shift))
    if allow_pickup:
        earliest = min(time_to_beat(ev.start_sec, beat_grid.beats_sec) for ev in pickup_cluster)
        pickup_shift_beats = max(pickup_shift_beats, math.ceil(-earliest))

    warped: list[tuple[float, float, int, int]] = []
    onsets_by_beat: dict[int, list[float]] = {}
    for ev in filtered:
        raw_start_b = time_to_beat(ev.start_sec, beat_grid.beats_sec)
        raw_end_b = time_to_beat(ev.end_sec, beat_grid.beats_sec)

        if raw_start_b < -0.25:
            if not allow_pickup or ev.pitch_midi < 36 or ev.amplitude < max(min_velocity, 0.45):
                continue
            start_b = max(0.0, raw_start_b + pickup_shift_beats)
            end_b = max(start_b + 1e-3, raw_end_b + pickup_shift_beats)
        elif raw_start_b < 0.0:
            # Slightly early human attack on beat 1 -> snap cleanly to 0.0.
            start_b = pickup_shift_beats
            end_b = max(start_b + 1e-3, raw_end_b + pickup_shift_beats)
        else:
            start_b = raw_start_b + pickup_shift_beats
            end_b = max(start_b + 1e-3, raw_end_b + pickup_shift_beats)

        velocity = int(max(1, min(127, round(ev.amplitude * 127))))
        warped.append((start_b, end_b, int(ev.pitch_midi), velocity))
        beat_idx = int(math.floor(start_b))
        onsets_by_beat.setdefault(beat_idx, []).append(start_b - beat_idx)

    if not warped:
        return part

    # Second pass: per-measure MDL grid gating (only unlock 1/16 in measures with >= 2 genuine
    # odd-16th onsets) + per-beat binary-vs-triplet selection.
    bar_len_q = _bar_len_from_time_signature(beat_grid.time_signature)
    measure_has_sixteenths: dict[int, bool] = {}
    if 4 in divisors and bar_len_q > 0:
        odd16_by_measure: dict[int, list[float]] = {}
        for start_b, _end_b, _pitch, vel in warped:
            if (vel / 127.0) < max(min_velocity, 0.30):
                continue
            m_idx = int(math.floor(start_b / bar_len_q))
            frac = start_b - math.floor(start_b)
            if (0.15 <= frac <= 0.35) or (0.65 <= frac <= 0.85):
                # Store rounded onset position so simultaneous chord notes count once.
                bucket = round(start_b * 4.0) / 4.0
                odd16_by_measure.setdefault(m_idx, [])
                if all(abs(bucket - prev) > 0.1 for prev in odd16_by_measure[m_idx]):
                    odd16_by_measure[m_idx].append(bucket)
        for m_idx, buckets in odd16_by_measure.items():
            measure_has_sixteenths[m_idx] = len(buckets) >= 2

    beat_divisor: dict[int, int] = {}
    for b_idx, locs in onsets_by_beat.items():
        if 4 in divisors and bar_len_q > 0:
            m_idx = int(math.floor(b_idx / bar_len_q))
            if measure_has_sixteenths.get(m_idx, False):
                local_divs = divisors
            else:
                local_divs = tuple(2 if d == 4 else d for d in divisors)
        else:
            local_divs = divisors
        beat_divisor[b_idx] = _choose_beat_divisor(locs, local_divs)
    fallback_div = 2 if (4 in divisors and not any(measure_has_sixteenths.values())) else divisors[0]

    # Third pass: snap starts and ends coherently without mixing triplet and binary grids.
    dedup: dict[tuple[Fraction, int], tuple[Fraction, int]] = {}
    for start_b, end_b, pitch_midi, velocity in warped:
        s_beat = int(math.floor(start_b))
        s_div = beat_divisor.get(s_beat, 2 if (4 in divisors and not measure_has_sixteenths.get(int(math.floor(s_beat / bar_len_q)), False)) else fallback_div)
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
            e_m_idx = int(math.floor(e_beat / bar_len_q)) if bar_len_q > 0 else 0
            e_default_div = 4 if (4 in divisors and measure_has_sixteenths.get(e_m_idx, False)) else min(2, fallback_div)
            e_div = beat_divisor.get(e_beat, e_default_div)
            if e_div == 3 and e_beat > int(math.floor(float(q_start))):
                # Avoid a binary-start -> triplet-end mixed duration (e.g. 7/12 or 5/12).
                q_end = Fraction(int(round(end_b)), 1)
            elif raw_dur_b >= 0.75 and q_start.denominator in (1, 2):
                # Snap noisy sustained-note releases to half-beats (avoids dotted-8th + 16th clutter).
                q_end = _quantize_beat_value(end_b, 2)
            elif e_div == 3:
                q_end = _quantize_beat_value(end_b, e_default_div)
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

    # Absorb tiny <=0.25q early barline anticipations onto the next downbeat before building streams.
    beat_events = [
        {
            "start_q": off,
            "end_q": off + ql,
            "pitch_midi": pitch_midi,
            "amplitude": velocity / 127.0,
        }
        for (off, pitch_midi), (ql, velocity) in sorted(dedup.items())
    ]
    beat_events = absorb_barline_anticipations(beat_events, bar_len_q=bar_len_q)

    final_dedup: dict[tuple[Fraction, int], tuple[Fraction, int]] = {}
    for bev in beat_events:
        off = bev["start_q"]
        ql = bev["end_q"] - off
        if ql <= 0:
            continue
        pitch_midi = int(bev["pitch_midi"])
        velocity = int(max(1, min(127, round(bev["amplitude"] * 127))))
        key = (off, pitch_midi)
        prev = final_dedup.get(key)
        if prev is None or (ql, velocity) > prev:
            final_dedup[key] = (ql, velocity)

    for (off, pitch_midi), (ql, velocity) in sorted(final_dedup.items()):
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
    beat_phase_shift: int = 0,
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
            beat_phase_shift=beat_phase_shift,
        )
    return parts
