import React, { useCallback, useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, FileAudio, UploadCloud } from 'lucide-react';
import type { PitchedStem } from '../api/client';

const ACCEPTED_EXTENSIONS = ['.wav', '.mp3', '.flac'];
const MAX_DURATION_SEC = 300; // 5 minutes MVP cap

interface UploadDropzoneProps {
  disabled?: boolean;
  isUploading: boolean;
  onUpload: (file: File, stems: PitchedStem[], skipSeparation: boolean) => Promise<void>;
}

const STEM_OPTIONS: { id: PitchedStem; label: string; hint: string }[] = [
  { id: 'vocals', label: 'Vocals', hint: 'Treble clef · Monophonic cleanup' },
  { id: 'other', label: 'Other / Keys & Guitar', hint: 'Braced Grand Staff (C4 split)' },
  { id: 'bass', label: 'Bass', hint: 'Bass clef' },
];

async function probeClientDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const audio = document.createElement('audio');
    const url = URL.createObjectURL(file);
    const cleanup = () => {
      URL.revokeObjectURL(url);
      audio.removeAttribute('src');
      audio.load();
    };
    const timer = window.setTimeout(() => {
      cleanup();
      resolve(null);
    }, 5000);
    audio.preload = 'metadata';
    audio.onloadedmetadata = () => {
      window.clearTimeout(timer);
      const dur = Number.isFinite(audio.duration) ? audio.duration : null;
      cleanup();
      resolve(dur);
    };
    audio.onerror = () => {
      window.clearTimeout(timer);
      cleanup();
      resolve(null);
    };
    audio.src = url;
  });
}

export const UploadDropzone: React.FC<UploadDropzoneProps> = ({
  disabled,
  isUploading,
  onUpload,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [selectedStems, setSelectedStems] = useState<PitchedStem[]>([
    'vocals',
    'bass',
    'other',
  ]);
  const [skipSeparation, setSkipSeparation] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  const toggleStem = (stem: PitchedStem) => {
    setSelectedStems((prev) => {
      if (prev.includes(stem)) {
        return prev.length > 1 ? prev.filter((s) => s !== stem) : prev;
      }
      return [...prev, stem];
    });
  };

  const handleFile = useCallback(
    async (file: File | undefined) => {
      if (!file || disabled || isUploading) return;
      setValidationError(null);

      const lower = file.name.toLowerCase();
      if (!ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
        setValidationError(`Unsupported format. Upload a ${ACCEPTED_EXTENSIONS.join(', ')} file.`);
        return;
      }

      const duration = await probeClientDuration(file);
      if (duration !== null && duration > MAX_DURATION_SEC) {
        setValidationError(
          `Audio is ${Math.round(duration)}s long. MVP maximum duration is 5 minutes (300s).`
        );
        return;
      }

      await onUpload(file, skipSeparation ? ['other'] : selectedStems, skipSeparation);
    },
    [disabled, isUploading, onUpload, selectedStems, skipSeparation]
  );

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-6 px-4 py-12">
      <div className="space-y-3 text-center">
        <p className="font-mono text-xs uppercase tracking-[0.22em] text-amber-soft/90">
          Automatic Music Transcription
        </p>
        <h1 className="font-display text-5xl tracking-tight text-studio-text sm:text-6xl">
          Turn any recording into readable sheet music.
        </h1>
        <p className="mx-auto max-w-xl text-sm leading-relaxed text-studio-muted">
          Upload a stereo track up to 5 minutes. Song-to-Notes separates stems, transcribes
          pitched notes via basic-pitch ONNX, aligns beats, and engraves synced MusicXML,
          MIDI, and PDF.
        </p>
      </div>

      <div
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void handleFile(e.dataTransfer.files?.[0]);
        }}
        className={[
          'group relative flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-8 py-14 text-center transition-all',
          dragging
            ? 'border-amber-accent bg-amber-accent/10 shadow-[0_0_0_4px_rgba(232,163,61,0.12)]'
            : 'border-studio-border bg-studio-surface hover:border-amber-accent/60 hover:bg-studio-elevated/80',
          isUploading || disabled ? 'pointer-events-none opacity-60' : '',
        ].join(' ')}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac"
          className="hidden"
          onChange={(e) => {
            void handleFile(e.target.files?.[0]);
            e.target.value = '';
          }}
        />
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-studio-border bg-studio-bg text-amber-accent transition-transform group-hover:scale-105">
          {isUploading ? (
            <FileAudio className="h-6 w-6 animate-pulse" />
          ) : (
            <UploadCloud className="h-6 w-6" />
          )}
        </div>
        <p className="text-base font-medium text-studio-text">
          {isUploading ? 'Uploading and validating audio…' : 'Drop a song here, or click to browse'}
        </p>
        <p className="mt-1.5 font-mono text-xs text-studio-muted">
          .WAV · .MP3 · .FLAC · STEREO · MAX 5:00
        </p>
      </div>

      {validationError && (
        <div className="flex items-start gap-2.5 rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
          <span>{validationError}</span>
        </div>
      )}

      <div className="rounded-2xl border border-studio-border bg-studio-surface p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-studio-muted">
            Stems to Transcribe
          </span>
          <label className="flex cursor-pointer items-center gap-2 text-xs text-studio-text">
            <input
              type="checkbox"
              checked={skipSeparation}
              onChange={(e) => setSkipSeparation(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-studio-border bg-studio-bg accent-amber-accent"
            />
            <span>Skip separation (solo / isolated track)</span>
          </label>
        </div>
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
          {STEM_OPTIONS.map((opt) => {
            const checked = skipSeparation ? opt.id === 'other' : selectedStems.includes(opt.id);
            return (
              <button
                key={opt.id}
                type="button"
                disabled={skipSeparation}
                onClick={() => toggleStem(opt.id)}
                className={[
                  'flex items-start gap-2.5 rounded-xl border p-3 text-left transition-colors',
                  checked
                    ? 'border-amber-accent/60 bg-amber-accent/10 text-studio-text'
                    : 'border-studio-border bg-studio-bg/60 text-studio-muted hover:border-studio-muted/50',
                  skipSeparation ? 'cursor-not-allowed opacity-70' : '',
                ].join(' ')}
              >
                <CheckCircle2
                  className={[
                    'mt-0.5 h-4 w-4 shrink-0',
                    checked ? 'text-amber-accent' : 'text-studio-border',
                  ].join(' ')}
                />
                <span className="min-w-0">
                  <span className="block text-sm font-medium leading-tight">{opt.label}</span>
                  <span className="mt-0.5 block text-[11px] text-studio-muted">{opt.hint}</span>
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2 text-center font-mono text-[11px] text-studio-muted sm:grid-cols-5">
        {['1. htdemucs', '2. basic-pitch', '3. beat_this', '4. music21', '5. OSMD / MIDI'].map(
          (stage) => (
            <div
              key={stage}
              className="rounded-lg border border-studio-border/80 bg-studio-surface/60 px-2 py-2"
            >
              {stage}
            </div>
          )
        )}
      </div>
    </div>
  );
};
