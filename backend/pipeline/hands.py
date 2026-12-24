"""Viterbi / dynamic-programming ergonomic piano hand splitter.

Replaces the greedy local `lh_bass_active` rule with a global minimum-cost path across
consecutive onset clusters, balancing:
- Comfortable hand span (`<= 12` semitones hard knee, `<= 10` soft preference)
- Natural register relative to `split_point_midi`
- Chord cohesion (avoid splitting compact chords across staves)
- Hand continuity (penalize large sudden jumps)
- Staff-activation inertia (keep mid-range waltz chords in LH when RH is silent)
- Simultaneous / sustained bass pedal span (route wide upper chords to RH)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class _DPState:
    split_idx: int
    cost: float
    lh_center: float | None
    lh_last_off: Fraction | None
    rh_center: float | None
    rh_last_off: Fraction | None
    prev_state_idx: int


def _span_penalty(pitches: list[int]) -> float:
    if len(pitches) < 2:
        return 0.0
    span = pitches[-1] - pitches[0]
    if span > 12:
        return 100.0 + 12.0 * (span - 12)
    if span > 10:
        return 4.0 * (span - 10)
    return 0.0


def _mean_pitch(pitches: list[int]) -> float:
    return sum(pitches) / float(len(pitches))


def _median_pitch(pitches: list[int]) -> float:
    n = len(pitches)
    mid = n // 2
    if n % 2 == 1:
        return float(pitches[mid])
    return 0.5 * (pitches[mid - 1] + pitches[mid])


def _register_cost(p: int, is_rh: bool, split_point_midi: int) -> float:
    if is_rh:
        if p < split_point_midi:
            cost = 1.6 * ((split_point_midi - p) ** 1.15)
            # Strong anchor for genuinely low bass notes.
            if p <= split_point_midi - 5:
                cost += 2.0 * ((split_point_midi - 4) - p)
            return cost
        return 0.0
    # LH
    if p > split_point_midi:
        cost = 1.6 * ((p - split_point_midi) ** 1.15)
        # Strong anchor for genuinely high treble notes.
        if p >= split_point_midi + 5:
            cost += 2.0 * (p - (split_point_midi + 4))
        return cost
    return 0.0


def _jump_penalty(
    new_center: float,
    prev_center: float | None,
    dt_beats: float,
) -> float:
    if prev_center is None:
        return 0.0
    dist = abs(new_center - prev_center)
    cost = 0.25 * max(0.0, dist - 5.0)
    if dt_beats <= 2.0 and dist > 12.0:
        cost += 0.8 * (dist - 12.0)
    return cost


def _active_bass_pedal(
    sustained_lh: list[tuple[Fraction, int]],
    off: Fraction,
    low_edge: int,
) -> int | None:
    """Return lowest pitch among firmly-LH notes (`< low_edge`) still ringing at `off`."""
    active = [p for end_off, p in sustained_lh if end_off > off and p < low_edge]
    return min(active) if active else None


def assign_piano_hands(
    note_events: list[tuple[Fraction, Fraction, int, int]],
    split_point_midi: int = 60,
    chord_cohesion: bool = True,
    hysteresis_semitones: int = 4,
    max_chord_span: int = 12,
    rh_idle_reset_beats: float = 8.0,
) -> dict[tuple[Fraction, int], bool]:
    """Assign each `(offset, pitch_midi)` to RH (`True`) or LH (`False`) via Viterbi DP.

    `note_events` contains `(offset, duration, pitch_midi, velocity)`.
    """
    if not note_events:
        return {}

    by_offset: dict[Fraction, list[tuple[Fraction, int]]] = {}
    for off, dur, pitch_midi, _vel in note_events:
        by_offset.setdefault(off, []).append((dur, pitch_midi))

    ordered_offsets = sorted(by_offset.keys())
    low_edge = split_point_midi - hysteresis_semitones
    high_edge = split_point_midi + hysteresis_semitones

    # Track sustained firmly-LH notes to detect wide right-hand chords over ringing bass pedals.
    sustained_lh: list[tuple[Fraction, int]] = []
    layers: list[tuple[list[int], list[_DPState]]] = []

    for off in ordered_offsets:
        items = by_offset[off]
        pitches = sorted({p for _d, p in items})
        m = len(pitches)
        bass_pedal = _active_bass_pedal(sustained_lh, off, low_edge)
        total_span = pitches[-1] - pitches[0] if m >= 2 else 0
        med_pitch = _median_pitch(pitches)
        reset_gap = Fraction(int(round(rh_idle_reset_beats)), 1)

        cur_layer: list[_DPState] = []
        for s in range(m + 1):
            lh = pitches[:s]
            rh = pitches[s:]

            # Emission cost for this split point.
            emit = _span_penalty(lh) + _span_penalty(rh)
            for p in lh:
                emit += _register_cost(p, is_rh=False, split_point_midi=split_point_midi)
            for p in rh:
                emit += _register_cost(p, is_rh=True, split_point_midi=split_point_midi)

            # Cohesion: avoid splitting a compact single chord across two staves.
            if chord_cohesion and lh and rh and total_span <= min(10, max_chord_span):
                emit += 6.0

            # Avoid putting a compact mid-range chord into RH when it easily reaches from an
            # active LH bass pedal (e.g. Wintry E3/G3 -> [B3, D4], span 7 <= 12).
            if rh and not lh:
                if max(rh) <= high_edge + 1:
                    emit += 2.0
                if bass_pedal is not None:
                    pedal_span = max(rh) - bass_pedal
                    if pedal_span > max_chord_span and med_pitch >= split_point_midi:
                        # Wide upper chord over a ringing bass pedal (e.g. G2 + [B3, D4, F#4]).
                        emit -= 16.0
            elif lh and not rh and bass_pedal is not None:
                pedal_span = max(lh) - bass_pedal
                if pedal_span > max_chord_span and med_pitch >= split_point_midi:
                    emit += 16.0

            # Also handle simultaneous wide split with a genuine bass note:
            # discourage putting a low-boundary note with a distant bass if it belongs to RH.
            if lh and rh and bass_pedal is None and lh[-1] >= low_edge and rh[0] <= high_edge:
                if chord_cohesion and (rh[-1] - lh[0]) <= max_chord_span:
                    emit += 3.5

            lh_center = _mean_pitch(lh) if lh else None
            rh_center = _mean_pitch(rh) if rh else None

            if not layers:
                # First onset: gentle inertia against starting an isolated RH staff for low chords.
                init_cost = emit
                if rh and not lh and max(rh) <= high_edge + 1:
                    init_cost += 12.0
                cur_layer.append(
                    _DPState(
                        split_idx=s,
                        cost=init_cost,
                        lh_center=lh_center,
                        lh_last_off=off if lh else None,
                        rh_center=rh_center,
                        rh_last_off=off if rh else None,
                        prev_state_idx=-1,
                    )
                )
                continue

            _prev_pitches, prev_layer = layers[-1]
            best_cost = float("inf")
            best_prev_idx = 0
            best_lh_c = lh_center
            best_lh_off = off if lh else None
            best_rh_c = rh_center
            best_rh_off = off if rh else None

            for p_idx, p_state in enumerate(prev_layer):
                trans = 0.0

                # Expire stale RH anchor after long silent gaps so empty-RH inertia returns.
                prev_rh_c = p_state.rh_center
                prev_rh_off = p_state.rh_last_off
                if prev_rh_off is not None and (off - prev_rh_off) > reset_gap:
                    prev_rh_c = None
                    prev_rh_off = None

                if lh:
                    dt_lh = float(off - p_state.lh_last_off) if p_state.lh_last_off is not None else 999.0
                    trans += _jump_penalty(lh_center, p_state.lh_center, dt_lh)
                if rh:
                    if prev_rh_c is None and max(rh) <= high_edge + 1:
                        # Waking a silent treble staff purely for mid-low accompaniment chords
                        # (like [B3, D4] in Wintry m.1-16) is strongly discouraged unless a wide
                        # bass pedal forces it (already rewarded above).
                        trans += 14.0
                    dt_rh = float(off - prev_rh_off) if prev_rh_off is not None else 999.0
                    trans += _jump_penalty(rh_center, prev_rh_c, dt_rh)

                # Prevent hand crossing across consecutive close onsets.
                if lh and p_state.rh_center is not None and prev_rh_off is not None:
                    if float(off - prev_rh_off) <= 1.0 and lh[-1] > prev_rh_c + 7.0:
                        trans += 8.0
                if rh and p_state.lh_center is not None and p_state.lh_last_off is not None:
                    if float(off - p_state.lh_last_off) <= 1.0 and rh[0] < p_state.lh_center - 7.0:
                        trans += 8.0

                total = p_state.cost + trans + emit
                if total < best_cost:
                    best_cost = total
                    best_prev_idx = p_idx
                    best_lh_c = lh_center if lh else p_state.lh_center
                    best_lh_off = off if lh else p_state.lh_last_off
                    best_rh_c = rh_center if rh else prev_rh_c
                    best_rh_off = off if rh else prev_rh_off

            cur_layer.append(
                _DPState(
                    split_idx=s,
                    cost=best_cost,
                    lh_center=best_lh_c,
                    lh_last_off=best_lh_off,
                    rh_center=best_rh_c,
                    rh_last_off=best_rh_off,
                    prev_state_idx=best_prev_idx,
                )
            )

        layers.append((pitches, cur_layer))
        # Record sustained firmly-LH notes starting at this onset.
        for dur, p in items:
            if p < low_edge:
                sustained_lh.append((off + dur, p))
        # Prune expired sustains.
        sustained_lh = [(end_off, p) for end_off, p in sustained_lh if end_off > off]

    # Backtrack optimal path.
    assignments: dict[tuple[Fraction, int], bool] = {}
    state_idx = min(range(len(layers[-1][1])), key=lambda i: layers[-1][1][i].cost)
    for t in range(len(layers) - 1, -1, -1):
        pitches, layer = layers[t]
        state = layer[state_idx]
        off = ordered_offsets[t]
        s = state.split_idx
        for i, p in enumerate(pitches):
            assignments[(off, p)] = i >= s
        state_idx = state.prev_state_idx

    return assignments
