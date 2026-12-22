import React, { useState } from 'react';
import {
  Check,
  CheckCircle2,
  Loader2,
  Music2,
  Pencil,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import type { JobRecord } from '../api/client';
import { formatTimecode } from '../utils/sync';

interface SongLibraryProps {
  jobs: JobRecord[];
  activeJobId?: string | null;
  variant?: 'panel' | 'popover';
  onSelect: (jobId: string) => void;
  onRename: (jobId: string, newTitle: string) => Promise<void>;
  onDelete: (jobId: string) => Promise<void>;
}

export const SongLibrary: React.FC<SongLibraryProps> = ({
  jobs,
  activeJobId,
  variant = 'panel',
  onSelect,
  onRename,
  onDelete,
}) => {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  if (jobs.length === 0) {
    if (variant === 'popover') {
      return (
        <div className="px-4 py-6 text-center text-xs text-studio-muted">
          No songs yet. Upload a track to get started.
        </div>
      );
    }
    return null;
  }

  const startEdit = (job: JobRecord) => {
    setConfirmDeleteId(null);
    setEditingId(job.id);
    setDraftTitle(job.title || job.filename);
  };

  const cancelEdit = () => {
    setEditingId(null);
    setDraftTitle('');
  };

  const commitRename = async (jobId: string) => {
    const trimmed = draftTitle.trim();
    if (!trimmed) {
      cancelEdit();
      return;
    }
    setBusyId(jobId);
    try {
      await onRename(jobId, trimmed);
      setEditingId(null);
      setDraftTitle('');
    } finally {
      setBusyId(null);
    }
  };

  const commitDelete = async (jobId: string) => {
    setBusyId(jobId);
    try {
      await onDelete(jobId);
      setConfirmDeleteId(null);
    } finally {
      setBusyId(null);
    }
  };

  const renderStatus = (job: JobRecord) => {
    if (job.status === 'READY') {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
          <CheckCircle2 className="h-3 w-3" />
          Ready
        </span>
      );
    }
    if (job.status === 'FAILED') {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-red-500/15 px-2 py-0.5 font-mono text-[10px] text-red-300">
          <XCircle className="h-3 w-3" />
          Failed
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-accent/15 px-2 py-0.5 font-mono text-[10px] text-amber-soft">
        <Loader2 className="h-3 w-3 animate-spin" />
        {job.progress_pct}%
      </span>
    );
  };

  const list = (
    <ul className={variant === 'popover' ? 'max-h-80 divide-y divide-studio-border/60 overflow-y-auto' : 'space-y-2'}>
      {jobs.map((job) => {
        const isActive = job.id === activeJobId;
        const isEditing = editingId === job.id;
        const isConfirming = confirmDeleteId === job.id;
        const isBusy = busyId === job.id;
        const displayTitle = job.title || job.filename;

        return (
          <li
            key={job.id}
            className={[
              'group flex items-center justify-between gap-2 transition-colors',
              variant === 'popover'
                ? `px-3 py-2.5 ${isActive ? 'bg-amber-accent/10' : 'hover:bg-studio-elevated/70'}`
                : `rounded-xl border px-3.5 py-2.5 ${
                    isActive
                      ? 'border-amber-accent/60 bg-amber-accent/10'
                      : 'border-studio-border bg-studio-bg/60 hover:border-studio-muted/50 hover:bg-studio-elevated/50'
                  }`,
            ].join(' ')}
          >
            {isEditing ? (
              <div className="flex min-w-0 flex-1 items-center gap-1.5">
                <input
                  type="text"
                  value={draftTitle}
                  onChange={(e) => setDraftTitle(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      void commitRename(job.id);
                    } else if (e.key === 'Escape') {
                      cancelEdit();
                    }
                  }}
                  autoFocus
                  maxLength={120}
                  aria-label="Song title"
                  className="min-w-0 flex-1 rounded-lg border border-amber-accent/70 bg-studio-bg px-2.5 py-1 text-sm text-studio-text outline-none"
                />
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void commitRename(job.id)}
                  className="rounded-lg bg-amber-accent p-1.5 text-studio-bg transition hover:bg-amber-soft disabled:opacity-50"
                  title="Save name"
                  aria-label="Save name"
                >
                  {isBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={cancelEdit}
                  className="rounded-lg border border-studio-border p-1.5 text-studio-muted transition hover:text-studio-text"
                  title="Cancel"
                  aria-label="Cancel rename"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() => onSelect(job.id)}
                  className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
                >
                  <Music2
                    className={[
                      'h-4 w-4 shrink-0',
                      isActive ? 'text-amber-accent' : 'text-studio-muted group-hover:text-amber-soft',
                    ].join(' ')}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-sm font-medium text-studio-text">
                        {displayTitle}
                      </span>
                      {renderStatus(job)}
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[10px] text-studio-muted">
                      {job.duration_sec !== null && <span>{formatTimecode(job.duration_sec)}</span>}
                      {job.detected_bpm ? <span>{Math.round(job.detected_bpm)} BPM</span> : null}
                      {job.detected_key && <span>{job.detected_key}</span>}
                    </div>
                  </div>
                </button>

                <div className="flex shrink-0 items-center gap-1">
                  {isConfirming ? (
                    <>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => void commitDelete(job.id)}
                        className="rounded-lg bg-red-500/90 px-2 py-1 text-[11px] font-medium text-white transition hover:bg-red-500 disabled:opacity-50"
                      >
                        {isBusy ? 'Removing…' : 'Delete'}
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => setConfirmDeleteId(null)}
                        className="rounded-lg border border-studio-border px-2 py-1 text-[11px] text-studio-muted transition hover:text-studio-text"
                      >
                        Cancel
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() => startEdit(job)}
                        className="rounded-lg p-1.5 text-studio-muted transition hover:bg-studio-bg hover:text-studio-text"
                        title="Rename song"
                        aria-label={`Rename ${displayTitle}`}
                      >
                        <Pencil className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingId(null);
                          setConfirmDeleteId(job.id);
                        }}
                        className="rounded-lg p-1.5 text-studio-muted transition hover:bg-red-500/15 hover:text-red-300"
                        title="Delete song"
                        aria-label={`Delete ${displayTitle}`}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </>
                  )}
                </div>
              </>
            )}
          </li>
        );
      })}
    </ul>
  );

  if (variant === 'popover') {
    return list;
  }

  return (
    <section className="mx-auto w-full max-w-3xl px-4 pb-12">
      <div className="rounded-2xl border border-studio-border bg-studio-surface p-4">
        <div className="mb-3 flex items-center justify-between">
          <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-studio-muted">
            Your Songs ({jobs.length})
          </span>
          <span className="text-xs text-studio-muted">Click to open · Rename or remove anytime</span>
        </div>
        {list}
      </div>
    </section>
  );
};
