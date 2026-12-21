import type { SyncMap } from '../api/client';

export interface ScorePosition {
  measure: number; // 1-indexed
  beat: number; // 1-indexed continuous beat within the measure
  totalBeats: number; // 0-indexed continuous beat offset from start of score
}

/**
 * Parse numerator (beats per measure in quarter notes approximation) from time signature string.
 */
export function parseBeatsPerMeasure(timeSignature: string): number {
  const [numStr, denStr] = timeSignature.split('/');
  const num = Number.parseInt(numStr || '4', 10);
  const den = Number.parseInt(denStr || '4', 10);
  if (!Number.isFinite(num) || !Number.isFinite(den) || den <= 0) return 4;
  return (num * 4) / den;
}

/**
 * Convert playback `timeSec` to continuous `{ measure, beat, totalBeats }` via binary search
 * and piecewise linear interpolation against `sync_map.json`.
 */
export function timeToScorePosition(timeSec: number, syncMap: SyncMap | null): ScorePosition {
  if (!syncMap || syncMap.points.length === 0) {
    return { measure: 1, beat: 1, totalBeats: 0 };
  }

  const pts = syncMap.points;
  const beatsPerBar = parseBeatsPerMeasure(syncMap.time_signature);
  const pointToTotal = (idx: number) => (pts[idx].measure - 1) * beatsPerBar + (pts[idx].beat - 1);

  if (timeSec <= pts[0].time_sec) {
    return {
      measure: pts[0].measure,
      beat: pts[0].beat,
      totalBeats: pointToTotal(0),
    };
  }

  const lastIdx = pts.length - 1;
  if (timeSec >= pts[lastIdx].time_sec) {
    return {
      measure: pts[lastIdx].measure,
      beat: pts[lastIdx].beat,
      totalBeats: pointToTotal(lastIdx),
    };
  }

  // Binary search for largest index with pts[lo].time_sec <= timeSec
  let lo = 0;
  let hi = lastIdx;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid].time_sec <= timeSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const p0 = pts[lo];
  const p1 = pts[hi];
  const span = Math.max(1e-6, p1.time_sec - p0.time_sec);
  const alpha = Math.max(0, Math.min(1, (timeSec - p0.time_sec) / span));

  const t0 = pointToTotal(lo);
  const t1 = pointToTotal(hi);
  const totalBeats = t0 + alpha * (t1 - t0);
  const measure = Math.floor(totalBeats / beatsPerBar) + 1;
  const beat = (totalBeats % beatsPerBar) + 1;

  return { measure, beat, totalBeats };
}

/**
 * Format seconds as MM:SS for the transport clock.
 */
export function formatTimecode(sec: number): string {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(safe / 60);
  const rem = Math.floor(safe % 60);
  return `${String(mins).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

/**
 * Map MIDI note number (e.g. 60) to scientific pitch name (e.g. "C4").
 */
const PITCH_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
export function midiToNoteName(midi: number): string {
  const note = PITCH_NAMES[((midi % 12) + 12) % 12];
  const octave = Math.floor(midi / 12) - 1;
  return `${note}${octave}`;
}
