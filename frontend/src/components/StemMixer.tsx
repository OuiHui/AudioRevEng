import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Loader2, Pause, Play, RotateCcw, Volume2, VolumeX } from 'lucide-react';
import { resolveApiUrl, type StemName, type SyncMap } from '../api/client';
import { formatTimecode, timeToScorePosition } from '../utils/sync';

const STEM_META: { id: StemName; label: string; accent: string }[] = [
  { id: 'vocals', label: 'Vocals', accent: 'bg-sky-400' },
  { id: 'bass', label: 'Bass', accent: 'bg-emerald-400' },
  { id: 'other', label: 'Other', accent: 'bg-amber-accent' },
  { id: 'drums', label: 'Drums', accent: 'bg-rose-400' },
];

interface StemState {
  volume: number;
  muted: boolean;
  solo: boolean;
}

const DEFAULT_MIX: Record<StemName, StemState> = {
  vocals: { volume: 1, muted: false, solo: false },
  bass: { volume: 1, muted: false, solo: false },
  other: { volume: 1, muted: false, solo: false },
  drums: { volume: 0.9, muted: false, solo: false },
};

interface StemMixerProps {
  stems: Partial<Record<StemName, string>>;
  syncMap: SyncMap | null;
  fallbackDurationSec: number | null;
  onSyncTime: (timeSec: number) => void;
  onResetCursor: () => void;
}

export const StemMixer: React.FC<StemMixerProps> = ({
  stems,
  syncMap,
  fallbackDurationSec,
  onSyncTime,
  onResetCursor,
}) => {
  const audioCtxRef = useRef<AudioContext | null>(null);
  const buffersRef = useRef<Partial<Record<StemName, AudioBuffer>>>({});
  const gainsRef = useRef<Partial<Record<StemName, GainNode>>>({});
  const sourcesRef = useRef<AudioBufferSourceNode[]>([]);
  const rafRef = useRef<number | null>(null);

  const startedAtCtxTimeRef = useRef<number>(0);
  const offsetSecRef = useRef<number>(0);
  const playingRef = useRef<boolean>(false);

  const [isLoadingStems, setIsLoadingStems] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loadedStemNames, setLoadedStemNames] = useState<StemName[]>([]);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [mix, setMix] = useState<Record<StemName, StemState>>(DEFAULT_MIX);

  const availableEntries = useMemo(
    () => STEM_META.filter((m) => Boolean(stems[m.id])),
    [stems]
  );

  // Compute effective gain per stem respecting Mute / Solo rules.
  const applyGains = useCallback((nextMix: Record<StemName, StemState>) => {
    const anySolo = STEM_META.some((s) => nextMix[s.id].solo);
    for (const { id } of STEM_META) {
      const node = gainsRef.current[id];
      if (!node) continue;
      const st = nextMix[id];
      const audible = anySolo ? st.solo && !st.muted : !st.muted;
      node.gain.value = audible ? st.volume : 0;
    }
  }, []);

  const stopSources = useCallback(() => {
    for (const src of sourcesRef.current) {
      try {
        src.stop();
      } catch {
        // Already stopped
      }
      src.disconnect();
    }
    sourcesRef.current = [];
  }, []);

  const stopLoop = useCallback(() => {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  // Load & decode stem WAV files into AudioBuffers whenever stem URLs change.
  useEffect(() => {
    let cancelled = false;
    stopSources();
    stopLoop();
    playingRef.current = false;
    setIsPlaying(false);
    setCurrentTime(0);
    offsetSecRef.current = 0;
    buffersRef.current = {};
    gainsRef.current = {};
    setLoadError(null);

    if (availableEntries.length === 0) {
      setLoadedStemNames([]);
      const syncEnd =
        syncMap && syncMap.points.length > 0
          ? syncMap.points[syncMap.points.length - 1].time_sec
          : fallbackDurationSec || 0;
      setDuration(syncEnd);
      return;
    }

    const loadAll = async () => {
      setIsLoadingStems(true);
      try {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
          audioCtxRef.current = new AudioCtx();
        }
        const ctx = audioCtxRef.current;

        const decoded: StemName[] = [];
        let maxDur = 0;
        await Promise.all(
          availableEntries.map(async ({ id }) => {
            const url = stems[id];
            if (!url) return;
            const res = await fetch(resolveApiUrl(url));
            if (!res.ok) throw new Error(`Failed to fetch stem '${id}'`);
            const buf = await res.arrayBuffer();
            const audioBuf = await ctx.decodeAudioData(buf);
            if (cancelled) return;
            buffersRef.current[id] = audioBuf;
            const gain = ctx.createGain();
            gain.connect(ctx.destination);
            gainsRef.current[id] = gain;
            decoded.push(id);
            if (audioBuf.duration > maxDur) maxDur = audioBuf.duration;
          })
        );

        if (cancelled) return;
        setLoadedStemNames(decoded);
        setDuration(maxDur || fallbackDurationSec || 0);
        applyGains(mix);
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (!cancelled) setIsLoadingStems(false);
      }
    };

    void loadAll();

    return () => {
      cancelled = true;
      stopSources();
      stopLoop();
    };
    // Intentionally keyed on stem URL list so mixer fader changes never re-decode WAVs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [availableEntries.map((e) => `${e.id}:${stems[e.id]}`).join('|')]);

  // Keep GainNodes synchronized when mix state updates.
  useEffect(() => {
    applyGains(mix);
  }, [mix, applyGains]);

  // Close AudioContext cleanly on unmount.
  useEffect(() => {
    return () => {
      stopSources();
      stopLoop();
      if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
        void audioCtxRef.current.close();
      }
    };
  }, [stopLoop, stopSources]);

  const startPlaybackAt = useCallback(
    async (startOffsetSec: number) => {
      const hasAudio = loadedStemNames.length > 0 && audioCtxRef.current;
      const maxDur = duration || 30;
      const clampedOffset = Math.max(0, Math.min(startOffsetSec, maxDur));

      stopSources();
      stopLoop();
      offsetSecRef.current = clampedOffset;

      let startWallTime = performance.now() / 1000;
      if (hasAudio && audioCtxRef.current) {
        const ctx = audioCtxRef.current;
        if (ctx.state === 'suspended') {
          await ctx.resume();
        }
        // Start all AudioBufferSourceNodes at the exact same AudioContext.currentTime.
        const syncStartTime = ctx.currentTime + 0.03;
        startedAtCtxTimeRef.current = syncStartTime;
        const created: AudioBufferSourceNode[] = [];
        for (const id of loadedStemNames) {
          const buffer = buffersRef.current[id];
          const gain = gainsRef.current[id];
          if (!buffer || !gain) continue;
          const src = ctx.createBufferSource();
          src.buffer = buffer;
          src.connect(gain);
          if (clampedOffset < buffer.duration) {
            src.start(syncStartTime, clampedOffset);
            created.push(src);
          }
        }
        sourcesRef.current = created;
      } else {
        // Silent cursor-only preview fallback when stems are absent.
        startedAtCtxTimeRef.current = startWallTime;
      }

      playingRef.current = true;
      setIsPlaying(true);

      const tick = () => {
        if (!playingRef.current) return;
        const elapsed =
          hasAudio && audioCtxRef.current
            ? audioCtxRef.current.currentTime - startedAtCtxTimeRef.current
            : performance.now() / 1000 - startedAtCtxTimeRef.current;
        const playhead = Math.max(0, offsetSecRef.current + elapsed);

        if (playhead >= maxDur) {
          stopSources();
          playingRef.current = false;
          setIsPlaying(false);
          offsetSecRef.current = 0;
          setCurrentTime(0);
          onResetCursor();
          return;
        }

        setCurrentTime(playhead);
        onSyncTime(playhead);
        rafRef.current = window.requestAnimationFrame(tick);
      };

      rafRef.current = window.requestAnimationFrame(tick);
    },
    [duration, loadedStemNames, onResetCursor, onSyncTime, stopLoop, stopSources]
  );

  const pausePlayback = useCallback(() => {
    if (!playingRef.current) return;
    const ctx = audioCtxRef.current;
    const hasAudio = loadedStemNames.length > 0 && ctx;
    const elapsed =
      hasAudio && ctx
        ? ctx.currentTime - startedAtCtxTimeRef.current
        : performance.now() / 1000 - startedAtCtxTimeRef.current;
    offsetSecRef.current = Math.max(0, Math.min(duration || 30, offsetSecRef.current + elapsed));
    setCurrentTime(offsetSecRef.current);
    stopSources();
    stopLoop();
    playingRef.current = false;
    setIsPlaying(false);
  }, [duration, loadedStemNames, stopLoop, stopSources]);

  const togglePlay = useCallback(() => {
    if (isPlaying) {
      pausePlayback();
    } else {
      void startPlaybackAt(offsetSecRef.current);
    }
  }, [isPlaying, pausePlayback, startPlaybackAt]);

  const handleSeek = (nextSec: number) => {
    const clamped = Math.max(0, Math.min(nextSec, duration || 30));
    offsetSecRef.current = clamped;
    setCurrentTime(clamped);
    onSyncTime(clamped);
    if (isPlaying) {
      void startPlaybackAt(clamped);
    }
  };

  // Spacebar play/pause shortcut when focus isn't inside an input/button.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') return;
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [togglePlay]);

  const pos = timeToScorePosition(currentTime, syncMap);

  return (
    <footer className="border-t border-studio-border bg-studio-surface px-4 py-3">
      <div className="mx-auto flex max-w-[1600px] flex-col gap-3 lg:flex-row lg:items-center lg:gap-6">
        {/* Transport Controls */}
        <div className="flex flex-1 flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => handleSeek(0)}
            className="flex h-9 w-9 items-center justify-center rounded-full border border-studio-border bg-studio-bg text-studio-muted transition hover:border-amber-accent/60 hover:text-studio-text"
            title="Restart"
            aria-label="Restart playback"
          >
            <RotateCcw className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={togglePlay}
            disabled={isLoadingStems}
            className="flex h-10 w-10 items-center justify-center rounded-full bg-amber-accent text-studio-bg shadow-md transition hover:bg-amber-soft disabled:opacity-50"
            title={isPlaying ? 'Pause (Space)' : 'Play (Space)'}
            aria-label={isPlaying ? 'Pause' : 'Play'}
          >
            {isLoadingStems ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : isPlaying ? (
              <Pause className="h-4 w-4 fill-current" />
            ) : (
              <Play className="ml-0.5 h-4 w-4 fill-current" />
            )}
          </button>

          <div className="flex min-w-[200px] flex-1 flex-col gap-1">
            <input
              type="range"
              min={0}
              max={Math.max(1, duration)}
              step={0.05}
              value={Math.min(currentTime, Math.max(1, duration))}
              onChange={(e) => handleSeek(Number(e.target.value))}
              className="studio-slider w-full"
              aria-label="Playback scrubber"
            />
            <div className="flex items-center justify-between font-mono text-[11px] text-studio-muted">
              <span>
                {formatTimecode(currentTime)} / {formatTimecode(duration)}
              </span>
              <span className="text-amber-soft/90">
                M{pos.measure} · B{Math.floor(pos.beat)}
              </span>
            </div>
          </div>
        </div>

        {/* 4-Stem Web Audio Mixer */}
        <div className="flex flex-wrap items-center gap-2 lg:flex-nowrap">
          {loadError ? (
            <span className="text-xs text-red-400">Audio error: {loadError}</span>
          ) : loadedStemNames.length === 0 ? (
            <span className="rounded-lg border border-studio-border bg-studio-bg px-3 py-1.5 font-mono text-[11px] text-studio-muted">
              Cursor-sync preview (no stem WAVs loaded)
            </span>
          ) : (
            STEM_META.map(({ id, label, accent }) => {
              const present = loadedStemNames.includes(id);
              const st = mix[id];
              return (
                <div
                  key={id}
                  className={[
                    'flex w-[142px] flex-col gap-1.5 rounded-xl border border-studio-border bg-studio-bg/90 px-2.5 py-2',
                    present ? '' : 'opacity-40',
                  ].join(' ')}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="flex items-center gap-1.5 text-[11px] font-medium text-studio-text">
                      <span className={`h-2 w-2 rounded-full ${accent}`} />
                      {label}
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        disabled={!present}
                        onClick={() =>
                          setMix((prev) => ({
                            ...prev,
                            [id]: { ...prev[id], muted: !prev[id].muted },
                          }))
                        }
                        className={[
                          'rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold transition',
                          st.muted
                            ? 'bg-red-500/25 text-red-300'
                            : 'bg-studio-elevated text-studio-muted hover:text-studio-text',
                        ].join(' ')}
                        title={`Mute ${label}`}
                      >
                        M
                      </button>
                      <button
                        type="button"
                        disabled={!present}
                        onClick={() =>
                          setMix((prev) => ({
                            ...prev,
                            [id]: { ...prev[id], solo: !prev[id].solo },
                          }))
                        }
                        className={[
                          'rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold transition',
                          st.solo
                            ? 'bg-amber-accent text-studio-bg'
                            : 'bg-studio-elevated text-studio-muted hover:text-studio-text',
                        ].join(' ')}
                        title={`Solo ${label}`}
                      >
                        S
                      </button>
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {st.muted || st.volume === 0 ? (
                      <VolumeX className="h-3 w-3 shrink-0 text-studio-muted" />
                    ) : (
                      <Volume2 className="h-3 w-3 shrink-0 text-studio-muted" />
                    )}
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      disabled={!present}
                      value={st.volume}
                      onChange={(e) =>
                        setMix((prev) => ({
                          ...prev,
                          [id]: { ...prev[id], volume: Number(e.target.value), muted: false },
                        }))
                      }
                      className="studio-slider w-full"
                      aria-label={`${label} volume`}
                    />
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </footer>
  );
};
