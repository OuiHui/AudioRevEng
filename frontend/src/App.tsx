import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Music,
  Plus,
  X,
  XCircle,
} from 'lucide-react';
import {
  createJob,
  downloadExport,
  fetchCapabilities,
  fetchMusicXml,
  fetchSyncMap,
  getJob,
  listJobs,
  reprocessJob,
  subscribeJobEvents,
  type Capabilities,
  type ExportFormat,
  type JobRecord,
  type JobStatus,
  type PitchedStem,
  type ReprocessParams,
  type SyncMap,
} from './api/client';
import { FilterPanel } from './components/FilterPanel';
import { ScoreViewer, type ScoreViewerHandle } from './components/ScoreViewer';
import { StemMixer } from './components/StemMixer';
import { UploadDropzone } from './components/UploadDropzone';
import { formatTimecode } from './utils/sync';

const PIPELINE_STEPS: { status: JobStatus; label: string; detail: string }[] = [
  { status: 'QUEUED', label: 'Queued', detail: 'Audio validated & saved' },
  { status: 'SEPARATING', label: 'Stage 1 · Separation', detail: 'ffmpeg + htdemucs 4-stem split' },
  { status: 'TRANSCRIBING', label: 'Stage 2 · Transcription', detail: 'basic-pitch ONNX Runtime' },
  { status: 'QUANTIZING', label: 'Stage 3 · Beat Alignment', detail: 'beat_this + time-to-beat warp' },
  { status: 'ENGRAVING', label: 'Stage 4–5 · Engraving', detail: 'music21 → MusicXML & MIDI' },
];

const STATUS_RANK: Record<JobStatus, number> = {
  QUEUED: 0,
  SEPARATING: 1,
  TRANSCRIBING: 2,
  QUANTIZING: 3,
  ENGRAVING: 4,
  READY: 5,
  FAILED: -1,
};

function App() {
  const scoreRef = useRef<ScoreViewerHandle | null>(null);
  const unsubscribeRef = useRef<(() => void) | null>(null);

  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [showCapBanner, setShowCapBanner] = useState(true);
  const [recentJobs, setRecentJobs] = useState<JobRecord[]>([]);
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [xmlText, setXmlText] = useState<string | null>(null);
  const [syncMap, setSyncMap] = useState<SyncMap | null>(null);

  const [isUploading, setIsUploading] = useState(false);
  const [isLoadingScore, setIsLoadingScore] = useState(false);
  const [isReprocessing, setIsReprocessing] = useState(false);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const refreshRecentJobs = useCallback(async () => {
    try {
      const jobs = await listJobs(12);
      setRecentJobs(jobs);
    } catch {
      // Backend might be restarting
    }
  }, []);

  const loadScoreAssets = useCallback(async (job: JobRecord) => {
    if (!job.artifacts.musicxml) {
      setXmlText(null);
      setSyncMap(null);
      return;
    }
    setIsLoadingScore(true);
    try {
      const tag = job.updated_at;
      const [xml, map] = await Promise.all([
        fetchMusicXml(job.artifacts.musicxml, tag),
        job.artifacts.sync_map ? fetchSyncMap(job.artifacts.sync_map, tag) : Promise.resolve(null),
      ]);
      setXmlText(xml);
      setSyncMap(map);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsLoadingScore(false);
    }
  }, []);

  const watchJob = useCallback(
    (jobId: string) => {
      unsubscribeRef.current?.();
      unsubscribeRef.current = subscribeJobEvents(jobId, async (evt) => {
        setActiveJob((prev) =>
          prev && prev.id === jobId
            ? {
                ...prev,
                status: evt.status,
                progress_pct: evt.progress_pct,
                error_message: evt.error_message,
              }
            : prev
        );
        if (evt.status === 'READY' || evt.status === 'FAILED') {
          try {
            const full = await getJob(jobId);
            setActiveJob(full);
            void refreshRecentJobs();
            if (full.status === 'READY') {
              await loadScoreAssets(full);
            }
          } catch (err) {
            setGlobalError(err instanceof Error ? err.message : String(err));
          }
        }
      });
    },
    [loadScoreAssets, refreshRecentJobs]
  );

  // Initial load: capabilities & recent jobs.
  useEffect(() => {
    fetchCapabilities()
      .then(setCapabilities)
      .catch(() => {
        setGlobalError('Could not connect to FastAPI backend on /api/v1.');
      });
    void refreshRecentJobs();

    return () => {
      unsubscribeRef.current?.();
    };
  }, [refreshRecentJobs]);

  const handleUpload = async (file: File, stems: PitchedStem[]) => {
    setGlobalError(null);
    setIsUploading(true);
    try {
      const { job_id } = await createJob(file, stems);
      const job = await getJob(job_id);
      setActiveJob(job);
      setXmlText(null);
      setSyncMap(null);
      void refreshRecentJobs();
      watchJob(job_id);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsUploading(false);
    }
  };

  const handleSelectJob = async (jobId: string) => {
    if (!jobId) {
      unsubscribeRef.current?.();
      setActiveJob(null);
      setXmlText(null);
      setSyncMap(null);
      return;
    }
    setGlobalError(null);
    try {
      const full = await getJob(jobId);
      setActiveJob(full);
      if (full.status === 'READY') {
        await loadScoreAssets(full);
      } else if (full.status !== 'FAILED') {
        setXmlText(null);
        setSyncMap(null);
        watchJob(full.id);
      }
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleReprocess = async (params: ReprocessParams) => {
    if (!activeJob) return;
    setGlobalError(null);
    setIsReprocessing(true);
    try {
      const updated = await reprocessJob(activeJob.id, params);
      setActiveJob(updated);
      await loadScoreAssets(updated);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsReprocessing(false);
    }
  };

  const handleExport = async (fmt: ExportFormat) => {
    if (!activeJob) return;
    const ext = fmt === 'musicxml' ? 'musicxml' : fmt === 'midi' ? 'mid' : 'pdf';
    const base = activeJob.filename.replace(/\.[^.]+$/, '') || activeJob.id;
    await downloadExport(activeJob.export_urls[fmt], `${base}.${ext}`);
  };

  const missingDeps: string[] = [];
  if (capabilities && !capabilities.full_pipeline_ready) {
    if (!capabilities.audio_separator_available) missingDeps.push('audio-separator');
    if (!capabilities.basic_pitch_available) missingDeps.push('basic-pitch');
    if (!capabilities.onnxruntime_available) missingDeps.push('onnxruntime');
    if (!capabilities.beat_this_available) missingDeps.push('beat-this');
    if (!capabilities.music21_available) missingDeps.push('music21');
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-studio-bg text-studio-text">
      {/* Header */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-studio-border bg-studio-surface px-4">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={() => void handleSelectJob('')}
            className="flex items-center gap-2.5 text-left transition hover:opacity-85"
          >
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-amber-accent text-studio-bg">
              <Music className="h-4 w-4" />
            </span>
            <span className="font-display text-2xl leading-none tracking-tight text-studio-text">
              Song-to-Notes
            </span>
          </button>

          {activeJob && (
            <div className="hidden min-w-0 items-center gap-2 border-l border-studio-border pl-3 md:flex">
              <span className="max-w-[240px] truncate text-sm font-medium text-studio-text">
                {activeJob.filename}
              </span>
              {activeJob.detected_bpm && (
                <span className="rounded-md bg-studio-elevated px-2 py-0.5 font-mono text-[11px] text-amber-soft">
                  {Math.round(activeJob.detected_bpm)} BPM
                </span>
              )}
              {activeJob.detected_key && (
                <span className="rounded-md bg-studio-elevated px-2 py-0.5 font-mono text-[11px] text-studio-text">
                  {activeJob.detected_key}
                </span>
              )}
              {activeJob.time_signature && (
                <span className="rounded-md bg-studio-elevated px-2 py-0.5 font-mono text-[11px] text-studio-muted">
                  {activeJob.time_signature}
                </span>
              )}
              {activeJob.duration_sec !== null && (
                <span className="font-mono text-[11px] text-studio-muted">
                  {formatTimecode(activeJob.duration_sec)}
                </span>
              )}
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          {recentJobs.length > 0 && (
            <select
              value={activeJob?.id || ''}
              onChange={(e) => void handleSelectJob(e.target.value)}
              className="hidden max-w-[210px] truncate rounded-lg border border-studio-border bg-studio-bg px-2.5 py-1.5 text-xs text-studio-text outline-none focus:border-amber-accent sm:block"
              aria-label="Recent transcriptions"
            >
              <option value="">Recent jobs ({recentJobs.length})</option>
              {recentJobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.filename} · {j.status}
                </option>
              ))}
            </select>
          )}
          {activeJob && (
            <button
              type="button"
              onClick={() => void handleSelectJob('')}
              className="flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-elevated px-3 py-1.5 text-xs font-medium text-studio-text transition hover:border-amber-accent/60"
            >
              <Plus className="h-3.5 w-3.5" />
              New Song
            </button>
          )}
        </div>
      </header>

      {/* Capability Notice (honest feedback if ML worker deps aren't installed locally) */}
      {capabilities && !capabilities.full_pipeline_ready && showCapBanner && (
        <div className="flex items-center justify-between gap-3 border-b border-amber-accent/30 bg-amber-accent/10 px-4 py-2 text-xs text-amber-soft">
          <div className="flex min-w-0 items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-accent" />
            <span className="truncate">
              Local mode: missing ML packages ({missingDeps.join(', ')}). Stages 3–5 reprocess,
              OSMD rendering, MIDI export, and playback work locally; install{' '}
              <code className="rounded bg-studio-bg/60 px-1 py-0.5 font-mono text-[11px]">
                backend[ml]
              </code>{' '}
              or run Docker worker for full audio-to-score inference.
            </span>
          </div>
          <button
            type="button"
            onClick={() => setShowCapBanner(false)}
            className="rounded p-0.5 text-amber-soft/80 hover:text-amber-soft"
            aria-label="Dismiss notice"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Global Error Toast */}
      {globalError && (
        <div className="flex items-center justify-between gap-3 border-b border-red-500/40 bg-red-500/15 px-4 py-2 text-xs text-red-200">
          <span className="flex items-center gap-2">
            <XCircle className="h-4 w-4 shrink-0 text-red-400" />
            {globalError}
          </span>
          <button
            type="button"
            onClick={() => setGlobalError(null)}
            className="rounded p-0.5 text-red-200/70 hover:text-red-100"
            aria-label="Dismiss error"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Main Content */}
      {!activeJob ? (
        <main className="flex flex-1 items-start justify-center overflow-y-auto">
          <UploadDropzone isUploading={isUploading} onUpload={handleUpload} />
        </main>
      ) : activeJob.status === 'READY' ? (
        <div className="flex min-h-0 flex-1 flex-col">
          <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
            <ScoreViewer
              ref={scoreRef}
              xmlText={xmlText}
              syncMap={syncMap}
              isLoading={isLoadingScore}
            />
            <FilterPanel
              job={activeJob}
              musescoreAvailable={Boolean(capabilities?.musescore_available)}
              isReprocessing={isReprocessing}
              onApply={handleReprocess}
              onExport={handleExport}
            />
          </div>
          <StemMixer
            stems={activeJob.artifacts.stems}
            syncMap={syncMap}
            fallbackDurationSec={activeJob.duration_sec}
            onSyncTime={(t) => scoreRef.current?.syncToTime(t)}
            onResetCursor={() => scoreRef.current?.resetCursor()}
          />
        </div>
      ) : (
        <main className="flex flex-1 items-center justify-center overflow-y-auto px-4 py-12">
          <div className="w-full max-w-xl rounded-2xl border border-studio-border bg-studio-surface p-6 shadow-xl">
            <div className="mb-5 flex items-center justify-between gap-3">
              <div className="min-w-0">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-amber-soft">
                  {activeJob.status === 'FAILED' ? 'Pipeline Failed' : 'Transcribing Track'}
                </p>
                <h2 className="mt-1 truncate text-lg font-semibold text-studio-text">
                  {activeJob.filename}
                </h2>
              </div>
              <span className="font-mono text-2xl font-medium text-amber-accent">
                {activeJob.progress_pct}%
              </span>
            </div>

            <div className="mb-6 h-2 w-full overflow-hidden rounded-full bg-studio-bg">
              <div
                className={[
                  'h-full rounded-full transition-all duration-300',
                  activeJob.status === 'FAILED' ? 'bg-red-500' : 'bg-amber-accent',
                ].join(' ')}
                style={{ width: `${Math.max(4, activeJob.progress_pct)}%` }}
              />
            </div>

            <ol className="space-y-2.5">
              {PIPELINE_STEPS.map((step) => {
                const currentRank = STATUS_RANK[activeJob.status];
                const stepRank = STATUS_RANK[step.status];
                const isDone = activeJob.status !== 'FAILED' && currentRank > stepRank;
                const isActive = activeJob.status === step.status;
                return (
                  <li
                    key={step.status}
                    className={[
                      'flex items-center gap-3 rounded-xl border px-3.5 py-2.5 text-sm',
                      isActive
                        ? 'border-amber-accent/60 bg-amber-accent/10 text-studio-text'
                        : isDone
                          ? 'border-emerald-500/30 bg-emerald-500/5 text-studio-text'
                          : 'border-studio-border/60 bg-studio-bg/50 text-studio-muted',
                    ].join(' ')}
                  >
                    {isDone ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                    ) : isActive ? (
                      <Loader2 className="h-4 w-4 shrink-0 animate-spin text-amber-accent" />
                    ) : (
                      <span className="h-4 w-4 shrink-0 rounded-full border border-studio-border" />
                    )}
                    <div className="min-w-0">
                      <p className="font-medium leading-tight">{step.label}</p>
                      <p className="text-[11px] text-studio-muted">{step.detail}</p>
                    </div>
                  </li>
                );
              })}
            </ol>

            {activeJob.status === 'FAILED' && (
              <div className="mt-5 space-y-3">
                <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-3.5 text-xs leading-relaxed text-red-200">
                  {activeJob.error_message || 'An unexpected error occurred during processing.'}
                </div>
                <button
                  type="button"
                  onClick={() => void handleSelectJob('')}
                  className="w-full rounded-xl border border-studio-border bg-studio-elevated py-2.5 text-sm font-medium text-studio-text transition hover:border-amber-accent/60"
                >
                  Back to Upload
                </button>
              </div>
            )}
          </div>
        </main>
      )}
    </div>
  );
}

export default App;
