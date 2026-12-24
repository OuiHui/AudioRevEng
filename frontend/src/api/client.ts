export type JobStatus =
  | 'QUEUED'
  | 'SEPARATING'
  | 'TRANSCRIBING'
  | 'QUANTIZING'
  | 'ENGRAVING'
  | 'READY'
  | 'FAILED';

export type QuantizeGrid = '1/8' | '1/16' | '1/16_triplets';
export type PitchedStem = 'vocals' | 'bass' | 'other';
export type StemName = 'vocals' | 'bass' | 'other' | 'drums';
export type ExportFormat = 'musicxml' | 'midi' | 'pdf';

export interface JobSettings {
  stems: PitchedStem[];
  quantize_grid: QuantizeGrid;
  min_velocity: number;
  min_duration_ms: number;
  split_point_midi: number;
  key_override?: string | null;
  time_signature_override?: string | null;
  preset?: string | null;
  skip_separation?: boolean;
}

export interface JobArtifacts {
  stems: Partial<Record<StemName, string>>;
  raw_events: string | null;
  beat_grid: string | null;
  musicxml: string | null;
  sync_map: string | null;
  midi: string | null;
  pdf: string | null;
}

export interface JobRecord {
  id: string;
  title: string;
  status: JobStatus;
  progress_pct: number;
  error_message: string | null;
  filename: string;
  duration_sec: number | null;
  detected_bpm: number | null;
  detected_key: string | null;
  key_candidates?: string[];
  time_signature: string | null;
  settings: JobSettings;
  artifacts: JobArtifacts;
  export_urls: Record<ExportFormat, string>;
  reprocess_elapsed_ms: number | null;
  created_at: string;
  updated_at: string;
}

export interface JobEventPayload {
  status: JobStatus;
  progress_pct: number;
  error_message: string | null;
}

export interface SyncPoint {
  measure: number;
  beat: number;
  time_sec: number;
}

export interface SyncMap {
  bpm: number;
  time_signature: string;
  points: SyncPoint[];
}

export interface ReprocessParams {
  quantize_grid: QuantizeGrid;
  min_velocity: number;
  min_duration_ms: number;
  split_point_midi: number;
  stems?: PitchedStem[];
  key_override?: string | null;
  time_signature_override?: string | null;
}

export interface Capabilities {
  task_backend: string;
  storage_backend: string;
  database_dialect: string;
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  musescore_available: boolean;
  audio_separator_available: boolean;
  basic_pitch_available: boolean;
  onnxruntime_available: boolean;
  beat_this_available: boolean;
  music21_available: boolean;
  full_pipeline_ready: boolean;
}

const API_ORIGIN = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');
const API_BASE = `${API_ORIGIN}/api/v1`;

export function resolveApiUrl(url: string): string {
  if (!API_ORIGIN || /^https?:\/\//i.test(url)) return url;
  return `${API_ORIGIN}${url.startsWith('/') ? '' : '/'}${url}`;
}

async function readErrorMessage(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { detail?: string; error?: string };
    return data.detail || data.error || `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

export async function fetchCapabilities(): Promise<Capabilities> {
  const res = await fetch(`${API_BASE}/capabilities`);
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return (await res.json()) as Capabilities;
}

export async function listJobs(limit = 15): Promise<JobRecord[]> {
  const res = await fetch(`${API_BASE}/jobs?limit=${limit}`);
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return (await res.json()) as JobRecord[];
}

export async function createJob(
  file: File,
  stems: PitchedStem[],
  skipSeparation = false
): Promise<{ job_id: string; status: JobStatus }> {
  const form = new FormData();
  form.append('file', file);
  form.append('stems', JSON.stringify(skipSeparation ? ['other'] : stems));
  form.append('skip_separation', String(skipSeparation));

  const res = await fetch(`${API_BASE}/jobs`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return (await res.json()) as { job_id: string; status: JobStatus };
}

export async function getJob(jobId: string): Promise<JobRecord> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`, {
    cache: 'no-store',
  });
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return (await res.json()) as JobRecord;
}

export async function renameJob(jobId: string, title: string): Promise<JobRecord> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return (await res.json()) as JobRecord;
}

export async function deleteJob(jobId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(await readErrorMessage(res));
}

export function subscribeJobEvents(
  jobId: string,
  onEvent: (event: JobEventPayload) => void,
  onError?: (err: Event) => void
): () => void {
  const source = new EventSource(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/events`);
  source.onmessage = (msg) => {
    try {
      const payload = JSON.parse(msg.data) as JobEventPayload;
      onEvent(payload);
      if (payload.status === 'READY' || payload.status === 'FAILED') {
        source.close();
      }
    } catch {
      // Ignore malformed keepalive chunks.
    }
  };
  source.onerror = (err) => {
    if (onError) onError(err);
    source.close();
  };
  return () => source.close();
}

export async function reprocessJob(jobId: string, params: ReprocessParams): Promise<JobRecord> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/reprocess`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return (await res.json()) as JobRecord;
}

export async function fetchMusicXml(url: string, versionTag: string): Promise<string> {
  const fullUrl = resolveApiUrl(url);
  const sep = fullUrl.includes('?') ? '&' : '?';
  const res = await fetch(`${fullUrl}${sep}v=${encodeURIComponent(versionTag)}`, {
    cache: 'no-store',
  });
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return await res.text();
}

export async function fetchSyncMap(url: string, versionTag: string): Promise<SyncMap> {
  const fullUrl = resolveApiUrl(url);
  const sep = fullUrl.includes('?') ? '&' : '?';
  const res = await fetch(`${fullUrl}${sep}v=${encodeURIComponent(versionTag)}`, {
    cache: 'no-store',
  });
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return (await res.json()) as SyncMap;
}

export async function downloadExport(url: string, fallbackFilename: string): Promise<void> {
  const res = await fetch(resolveApiUrl(url), { cache: 'no-store' });
  if (!res.ok) throw new Error(await readErrorMessage(res));

  const disposition = res.headers.get('content-disposition') || '';
  const match = disposition.match(/filename="?([^";]+)"?/i);
  const filename = match ? match[1] : fallbackFilename;

  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}
