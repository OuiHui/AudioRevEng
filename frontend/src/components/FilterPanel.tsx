import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  Download,
  FileCode2,
  FileMusic,
  FileText,
  Loader2,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type {
  ExportFormat,
  JobRecord,
  PitchedStem,
  QuantizeGrid,
  ReprocessParams,
} from '../api/client';
import { midiToNoteName } from '../utils/sync';

interface FilterPanelProps {
  job: JobRecord;
  musescoreAvailable: boolean;
  isReprocessing: boolean;
  onApply: (params: ReprocessParams) => Promise<void>;
  onExport: (fmt: ExportFormat) => Promise<void>;
  onPrintPdf: () => void;
}

const GRID_OPTIONS: { value: QuantizeGrid; label: string }[] = [
  { value: '1/8', label: '1/8' },
  { value: '1/16', label: '1/16' },
  { value: '1/16_triplets', label: '1/16 + Triplets' },
];

const STEM_LABELS: { id: PitchedStem; label: string }[] = [
  { id: 'vocals', label: 'Vocals' },
  { id: 'other', label: 'Other' },
  { id: 'bass', label: 'Bass' },
];

export const FilterPanel: React.FC<FilterPanelProps> = ({
  job,
  musescoreAvailable,
  isReprocessing,
  onApply,
  onExport,
  onPrintPdf,
}) => {
  const [grid, setGrid] = useState<QuantizeGrid>(job.settings.quantize_grid || '1/16_triplets');
  const [minVelocity, setMinVelocity] = useState<number>(job.settings.min_velocity ?? 0.25);
  const [minDurationMs, setMinDurationMs] = useState<number>(
    Math.min(150, Math.max(30, job.settings.min_duration_ms ?? 50))
  );
  const [splitMidi, setSplitMidi] = useState<number>(
    Math.min(72, Math.max(48, job.settings.split_point_midi ?? 60))
  );
  const [stems, setStems] = useState<PitchedStem[]>(
    job.settings.stems?.length ? job.settings.stems : ['vocals', 'bass', 'other']
  );
  const [exportingFmt, setExportingFmt] = useState<ExportFormat | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  useEffect(() => {
    setGrid(job.settings.quantize_grid || '1/16_triplets');
    setMinVelocity(job.settings.min_velocity ?? 0.25);
    setMinDurationMs(Math.min(150, Math.max(30, job.settings.min_duration_ms ?? 50)));
    setSplitMidi(Math.min(72, Math.max(48, job.settings.split_point_midi ?? 60)));
    setStems(job.settings.stems?.length ? job.settings.stems : ['vocals', 'bass', 'other']);
  }, [job.id, job.settings]);

  const toggleStem = (stem: PitchedStem) => {
    setStems((prev) => {
      if (prev.includes(stem)) {
        return prev.length > 1 ? prev.filter((s) => s !== stem) : prev;
      }
      return [...prev, stem];
    });
  };

  const handleApply = async () => {
    setExportError(null);
    await onApply({
      quantize_grid: grid,
      min_velocity: minVelocity,
      min_duration_ms: minDurationMs,
      split_point_midi: splitMidi,
      stems,
    });
  };

  const handleExport = async (fmt: ExportFormat) => {
    setExportError(null);
    setExportingFmt(fmt);
    try {
      await onExport(fmt);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingFmt(null);
    }
  };

  return (
    <aside className="flex w-full shrink-0 flex-col gap-5 border-t border-studio-border bg-studio-surface p-4 lg:w-80 lg:border-l lg:border-t-0 lg:overflow-y-auto">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-amber-accent" />
          <h2 className="text-sm font-semibold text-studio-text">Score Engraving &amp; Filters</h2>
        </div>
        {job.reprocess_elapsed_ms !== null && (
          <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
            {Math.round(job.reprocess_elapsed_ms)} ms
          </span>
        )}
      </div>

      {/* Rhythm Grid */}
      <div className="space-y-2">
        <label className="block font-mono text-[11px] uppercase tracking-[0.16em] text-studio-muted">
          Rhythm Grid
        </label>
        <div className="grid grid-cols-3 gap-1 rounded-xl border border-studio-border bg-studio-bg p-1">
          {GRID_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              onClick={() => setGrid(opt.value)}
              className={[
                'rounded-lg px-2 py-1.5 text-[11px] font-medium transition',
                grid === opt.value
                  ? 'bg-amber-accent text-studio-bg shadow-sm'
                  : 'text-studio-muted hover:text-studio-text',
              ].join(' ')}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Ghost-Note Velocity */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="text-studio-muted">Ghost-Note Velocity</span>
          <span className="font-mono text-studio-text">{minVelocity.toFixed(2)}</span>
        </div>
        <input
          type="range"
          min={0.1}
          max={0.9}
          step={0.05}
          value={minVelocity}
          onChange={(e) => setMinVelocity(Number(e.target.value))}
          className="studio-slider w-full"
        />
        <p className="text-[11px] text-studio-muted/80">
          Drop faint note detections below this normalized amplitude.
        </p>
      </div>

      {/* Min Note Duration */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="text-studio-muted">Min Note Duration</span>
          <span className="font-mono text-studio-text">{minDurationMs} ms</span>
        </div>
        <input
          type="range"
          min={30}
          max={150}
          step={5}
          value={minDurationMs}
          onChange={(e) => setMinDurationMs(Number(e.target.value))}
          className="studio-slider w-full"
        />
      </div>

      {/* Piano Split Point */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="text-studio-muted">Grand Staff Split Point</span>
          <span className="font-mono text-amber-soft">
            {midiToNoteName(splitMidi)} (MIDI {splitMidi})
          </span>
        </div>
        <input
          type="range"
          min={48}
          max={72}
          step={1}
          value={splitMidi}
          onChange={(e) => setSplitMidi(Number(e.target.value))}
          className="studio-slider w-full"
        />
        <div className="flex justify-between font-mono text-[10px] text-studio-muted/70">
          <span>C3</span>
          <span>C4</span>
          <span>C5</span>
        </div>
      </div>

      {/* Visible/Transcribed Stems */}
      <div className="space-y-2">
        <span className="block font-mono text-[11px] uppercase tracking-[0.16em] text-studio-muted">
          Included Stems
        </span>
        <div className="flex gap-1.5">
          {STEM_LABELS.map((s) => {
            const active = stems.includes(s.id);
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => toggleStem(s.id)}
                className={[
                  'flex-1 rounded-lg border px-2 py-1.5 text-xs font-medium transition',
                  active
                    ? 'border-amber-accent/60 bg-amber-accent/15 text-amber-soft'
                    : 'border-studio-border bg-studio-bg text-studio-muted hover:text-studio-text',
                ].join(' ')}
              >
                {s.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Apply Button */}
      <button
        type="button"
        onClick={() => void handleApply()}
        disabled={isReprocessing || !job.artifacts.raw_events}
        className="flex w-full items-center justify-center gap-2 rounded-xl bg-amber-accent px-4 py-2.5 text-sm font-semibold text-studio-bg shadow-md transition hover:bg-amber-soft disabled:cursor-not-allowed disabled:opacity-50"
      >
        {isReprocessing ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            Re-engraving…
          </>
        ) : (
          <>
            <Sparkles className="h-4 w-4" />
            Apply
          </>
        )}
      </button>

      <div className="border-t border-studio-border pt-4">
        <div className="mb-2.5 flex items-center justify-between">
          <span className="font-mono text-[11px] uppercase tracking-[0.16em] text-studio-muted">
            Exports
          </span>
          <Download className="h-3.5 w-3.5 text-studio-muted" />
        </div>

        <div className="flex flex-col gap-2">
          <button
            type="button"
            disabled={exportingFmt !== null || !job.artifacts.musicxml}
            onClick={() => void handleExport('musicxml')}
            className="flex items-center justify-between rounded-xl border border-studio-border bg-studio-bg px-3.5 py-2.5 text-xs font-medium text-studio-text transition hover:border-amber-accent/60 disabled:opacity-45"
          >
            <span className="flex items-center gap-2">
              <FileCode2 className="h-4 w-4 text-sky-400" />
              MusicXML Score
            </span>
            <span className="font-mono text-[11px] text-studio-muted">
              {exportingFmt === 'musicxml' ? '…' : '.musicxml'}
            </span>
          </button>

          <button
            type="button"
            disabled={exportingFmt !== null || !job.artifacts.midi}
            onClick={() => void handleExport('midi')}
            className="flex items-center justify-between rounded-xl border border-studio-border bg-studio-bg px-3.5 py-2.5 text-xs font-medium text-studio-text transition hover:border-amber-accent/60 disabled:opacity-45"
          >
            <span className="flex items-center gap-2">
              <FileMusic className="h-4 w-4 text-emerald-400" />
              Quantized MIDI
            </span>
            <span className="font-mono text-[11px] text-studio-muted">
              {exportingFmt === 'midi' ? '…' : '.mid'}
            </span>
          </button>

          <button
            type="button"
            disabled={exportingFmt !== null || !job.artifacts.musicxml}
            onClick={() => {
              setExportError(null);
              if (musescoreAvailable) {
                void handleExport('pdf');
              } else {
                onPrintPdf();
              }
            }}
            className="flex items-center justify-between rounded-xl border border-studio-border bg-studio-bg px-3.5 py-2.5 text-xs font-medium text-studio-text transition hover:border-amber-accent/60 disabled:opacity-45"
          >
            <span className="flex items-center gap-2">
              <FileText className="h-4 w-4 text-amber-accent" />
              {musescoreAvailable ? 'Engraved PDF' : 'Print / Save PDF'}
            </span>
            <span className="font-mono text-[11px] text-studio-muted">
              {exportingFmt === 'pdf' ? 'Rendering…' : '.pdf'}
            </span>
          </button>
        </div>

        {!musescoreAvailable && (
          <p className="mt-2.5 text-[11px] leading-relaxed text-studio-muted">
            Using browser vector PDF print (MuseScore 4 CLI not detected). For native CLI
            engraving on Windows, run{' '}
            <code className="rounded bg-studio-bg px-1 py-0.5 font-mono text-[10px] text-studio-text">
              winget install --id MuseScore.MuseScore
            </code>
            .
          </p>
        )}

        {exportError && (
          <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-500/40 bg-red-500/10 p-2.5 text-xs text-red-200">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-400" />
            <span>{exportError}</span>
          </div>
        )}
      </div>
    </aside>
  );
};
