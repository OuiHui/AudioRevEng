# Song-to-Notes: MVP Engineering Specification (Agent Blueprint)

> **Purpose:** This document is the single source of truth for AI coding agents and engineers building the **Song-to-Notes** MVP—an Automatic Music Transcription (AMT) web application that converts stereo song audio into readable, synchronized sheet music (MusicXML, MIDI, PDF).

---

## 1. Project Overview & Strict MVP Scope

The system implements a **5-stage modular pipeline** backed by an asynchronous job queue, paired with an interactive web viewer.

### In-Scope (MVP v1)
- **Input:** Stereo audio file upload (`.wav`, `.mp3`, `.flac`, max duration 5 minutes).
- **Stage 1 (Separation):** Single-pass 4-stem separation (`vocals`, `bass`, `other`, `drums`) via `audio-separator` (`htdemucs`).
- **Stage 2 (Transcription):** Polyphonic audio-to-note transcription via `basic-pitch` (ONNX Runtime) on pitched stems (`vocals`, `bass`, `other`).
- **Stage 3 (Temporal Alignment):** Full-mix beat/downbeat tracking via `beat_this`, followed by time-to-beat warping and metric quantization.
- **Stage 4 (Musicological Structuring):** Key signature estimation, enharmonic spelling, clef/grand-staff splitting, measure/beam/tie generation, and audio-to-score sync map generation via `music21`.
- **Stage 5 (Engraving & Export):** Headless PDF rendering via MuseScore 4 CLI, cleaned MIDI export, and interactive browser rendering via **OpenSheetMusicDisplay (OSMD) 3.0** synced to a **Web Audio API** stem mixer.
- **Fast Re-Processing:** Caching Stage 2 outputs (`raw_events.json`) and Stage 3 beat grids (`beat_grid.json`) so users can tweak quantization grid or ghost-note filters and regenerate sheet music in $< 2\text{ s}$ on CPU without re-running GPU inference.

### Out-of-Scope (Do NOT Implement in MVP)
- Unpitched drum notation / Automatic Drum Transcription (ADT) (defer to V2; keep `drums.wav` for audio playback only).
- Multi-model separation ensembles (BS-RoFormer / SCNet Large / Dereverb) or end-to-end vocal models (T3MS) (defer to V2; keep Stage 1 & 2 interfaces modular for drop-in swaps).
- WYSIWYG note-dragging editor, YouTube URL ingestion, live mic recording, or user authentication.

---

## 2. System Architecture & Tech Stack

### Stack
- **Backend API:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0.
- **Task Queue & Broker:** Celery + Redis.
- **Database:** PostgreSQL (SQLite acceptable for local dev).
- **Storage:** Local filesystem (`./artifacts/{job_id}/`) abstracted behind a `StorageBackend` interface for S3/R2 compatibility.
- **ML / Audio Dependencies:** `ffmpeg`, `audio-separator` (`htdemucs`), `basic-pitch` (with `onnxruntime`—**do not install TensorFlow** to avoid CUDA/PyTorch conflicts), `beat_this` (PyTorch), `music21`, `numpy`, `scipy`.
- **PDF Engraving:** MuseScore 4 CLI (`mscore` / `musescore4`) run under `xvfb-run` on headless Linux.
- **Frontend:** React 18+, TypeScript, Vite, Tailwind CSS, `opensheetmusicdisplay` (v3.0+), Web Audio API.

### Data Flow
```text
[ React + Vite + OSMD 3.0 + Web Audio API ]
       │  POST /api/v1/jobs               ▲  SSE /events + GET /jobs/{id}
       ▼                                  │  (MusicXML, sync_map.json, stems)
[ FastAPI Server ] ◄──────────────────────┘
   │  Save audio        │  Enqueue job_id
   ▼                    ▼
[ Object Storage ]   [ Redis ]
   ▲                    │
   │  Read/Write        ▼
   │  artifacts      [ Celery GPU Worker ]
   │                    ├── Stage 1: separate.py   (ffmpeg + audio-separator)
   │                    ├── Stage 2: transcribe.py (basic-pitch ONNX)
   │                    ├── Stage 3: quantize.py   (beat_this + time warp)
   │                    ├── Stage 4: engrave_prep.py (music21 -> MusicXML + sync_map)
   │                    └── Stage 5: export.py     (MuseScore CLI -> PDF + MIDI)
   ▼
[ PostgreSQL / SQLite ]
```

---

## 3. Repository Directory Structure

Agents must adhere to the following folder layout:

```text
song-to-notes/
├── PROJECT_SPEC.md               # This file
├── docker-compose.yml            # api, worker, redis, postgres
├── backend/
│   ├── pyproject.toml            # Python dependencies
│   ├── Dockerfile.api
│   ├── Dockerfile.worker         # CUDA Python + ffmpeg + musescore + xvfb
│   ├── app/
│   │   ├── main.py               # FastAPI app, REST routes, SSE endpoint
│   │   ├── config.py             # Env vars & pipeline defaults
│   │   ├── db.py                 # SQLAlchemy engine & session
│   │   ├── models.py             # DB models & Pydantic schemas
│   │   ├── storage.py            # Local / S3 artifact storage abstraction
│   │   └── worker.py             # Celery tasks (full_pipeline, reprocess_score)
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── separate.py           # Stage 1
│   │   ├── transcribe.py         # Stage 2
│   │   ├── quantize.py           # Stage 3
│   │   ├── engrave_prep.py       # Stage 4
│   │   ├── export.py             # Stage 5
│   │   └── cli.py                # Standalone headless CLI runner for testing
│   ├── eval/
│   │   └── benchmark.py          # Readability metrics (Rhythmic Jitter, tie ratio)
│   └── tests/
│       └── test_pipeline.py
└── frontend/
    ├── package.json
    ├── vite.config.ts
    └── src/
        ├── api/client.ts         # Typed API & SSE client
        ├── components/
        │   ├── UploadDropzone.tsx
        │   ├── ScoreViewer.tsx   # OSMD 3.0 wrapper + cursor API
        │   ├── StemMixer.tsx     # Web Audio API multi-stem player + sync loop
        │   └── FilterPanel.tsx   # Reprocess controls & export buttons
        └── App.tsx
```

---

## 4. Pipeline Stage Specifications & Guardrails

All artifacts for a job are written to `artifacts/{job_id}/`.

### Stage 1: Ingestion & Source Separation (`pipeline/separate.py`)
- **Input:** Raw uploaded audio file.
- **Preprocessing:** Convert to standardized **44.1 kHz, 32-bit float, stereo WAV** (`input_std.wav`) via `ffmpeg`.
- **Separation:** Run `audio-separator` with model `htdemucs` to produce:
  - `stems/vocals.wav`
  - `stems/bass.wav`
  - `stems/other.wav`
  - `stems/drums.wav`
- **VRAM Guardrail:** Configure `chunk_duration` (e.g., `60`–`120` seconds) to prevent GPU OOM on 5-minute tracks.

### Stage 2: Polyphonic Transcription (`pipeline/transcribe.py`)
- **Input:** `stems/vocals.wav`, `stems/bass.wav`, `stems/other.wav` (skip `drums.wav`).
- **Engine:** Spotify `basic-pitch` using **ONNX Runtime** backend.
- **Default Noise Gates:**
  - `onset_threshold = 0.5`
  - `frame_threshold = 0.3`
  - `minimum_note_length_ms = 50.0` (drop notes $< 50\text{ ms}$ to suppress rhythmic jitter).
- **Output:** `raw_events.json` (see Section 5 for schema) + optional raw `.mid` per stem.

### Stage 3: Beat Tracking & Metric Quantization (`pipeline/quantize.py`)
- **Input:** `input_std.wav` (full mix) and `raw_events.json`.
- **Beat Grid:** Run `beat_this` on `input_std.wav` (not isolated stems) to extract `beats_sec` and `downbeats_sec`. Save to `beat_grid.json`.
- **Time-to-Beat Warping:**
  - For each note in `raw_events.json`, filter by `amplitude >= min_velocity` and `(end_sec - start_sec) * 1000 >= min_duration_ms`.
  - Linearly interpolate `start_sec` and `end_sec` against `beats_sec` to convert seconds into continuous **quarter-note beats (`QuarterLength`)**. Extrapolate linearly before the first beat or after the last beat using the local inter-beat interval.
- **Quantization:** Build a `music21.stream.Part` per stem and call `.quantize(quarterLengthDivisors=divisors, processOffsets=True, processDurations=True)`. Default `divisors = (4, 3)` (16th notes and 8th-note triplets).

### Stage 4: Musicological Structuring (`pipeline/engrave_prep.py`)
- **Global Key:** Combine pitched parts and run `score.analyze('key')`. Insert the resulting `music21.key.KeySignature` at offset `0.0` of every part.
- **Part Formatting:**
  - `vocals`: Single `TrebleClef` part. **Monophonic cleanup:** sort notes by offset; if note $i$ overlaps note $i+1$, truncate note $i$'s duration to `offset(i+1) - offset(i)`.
  - `bass`: Single `BassClef` part.
  - `other`: Split into a **Grand Staff** using two `music21.stream.PartStaff` objects (`TrebleClef` for MIDI $\ge$ `split_point_midi`, `BassClef` for MIDI $<$ `split_point_midi`, default `60` / C4) grouped via `music21.layout.StaffGroup(..., symbol='brace')`.
- **CRITICAL `music21` Guardrails:**
  1. Explicitly insert the `music21.meter.TimeSignature` (default `'4/4'`, or inferred from median beats per downbeat) into **Measure 1 of every `Part` / `PartStaff`** so MusicXML renders it reliably.
  2. Run notation hygiene in order on each part: `makeMeasures()` $\rightarrow$ `makeTies()` $\rightarrow$ `makeBeams()` $\rightarrow$ `makeAccidentals()`.
- **Outputs:**
  - `score.musicxml`
  - `sync_map.json` (maps `{measure, beat_offset}` to `audio_time_sec` using `beat_grid.json`).

### Stage 5: Engraving & Export (`pipeline/export.py`)
- **Cleaned MIDI:** Export quantized score via `score.write('midi', fp=...)` $\rightarrow$ `score.mid`.
- **PDF Rendering:** Run headless MuseScore 4 CLI:
  ```bash
  xvfb-run -a mscore -o artifacts/{job_id}/score.pdf artifacts/{job_id}/score.musicxml
  ```
  *(Trigger lazily on first PDF export request or at the end of the worker job.)*

---

## 5. Data Contracts & Schemas

### `raw_events.json` (Stage 2 Output)
```json
{
  "job_id": "uuid-string",
  "stems": {
    "vocals": [
      {
        "pitch_midi": 64,
        "start_sec": 1.245,
        "end_sec": 1.890,
        "amplitude": 0.78
      }
    ],
    "bass": [],
    "other": []
  }
}
```

### `beat_grid.json` (Stage 3 Output)
```json
{
  "bpm": 118.4,
  "time_signature": "4/4",
  "beats_sec": [0.42, 0.93, 1.44, 1.95],
  "downbeats_sec": [0.42, 2.46]
}
```

### `sync_map.json` (Stage 4 Output)
```json
{
  "bpm": 118.4,
  "time_signature": "4/4",
  "points": [
    { "measure": 1, "beat": 1.0, "time_sec": 0.42 },
    { "measure": 1, "beat": 2.0, "time_sec": 0.93 }
  ]
}
```

### Database Schema (`jobs` table)
| Column | Type | Notes |
| :--- | :--- | :--- |
| `id` | `UUID` (PK) | Job identifier |
| `status` | `VARCHAR` | `QUEUED`, `SEPARATING`, `TRANSCRIBING`, `QUANTIZING`, `ENGRAVING`, `READY`, `FAILED` |
| `progress_pct` | `INTEGER` | `0` to `100` |
| `error_message` | `TEXT` (nullable) | Populated on `FAILED` |
| `source_audio_uri` | `TEXT` | Path/URI to original upload |
| `duration_sec` | `FLOAT` | Audio duration |
| `detected_bpm` | `FLOAT` | From `beat_grid.json` |
| `detected_key` | `VARCHAR` | e.g., `"C major"` |
| `time_signature` | `VARCHAR` | e.g., `"4/4"` |
| `settings_json` | `JSONB` | `{stems, quantize_grid, min_velocity, min_duration_ms, split_point_midi}` |
| `artifacts_json` | `JSONB` | URIs for `stems`, `raw_events`, `beat_grid`, `musicxml`, `sync_map`, `midi`, `pdf` |
| `created_at` / `updated_at` | `TIMESTAMPTZ` | Audit timestamps |

---

## 6. REST API Contract (FastAPI)

| Method & Endpoint | Request | Response / Behavior |
| :--- | :--- | :--- |
| `POST /api/v1/jobs` | `multipart/form-data`: `file`, `stems` (optional JSON list) | Validates format & $\le 5\text{ min}$ duration. Saves file, creates `QUEUED` job, enqueues Celery `full_pipeline`. Returns `{job_id, status}`. |
| `GET /api/v1/jobs/{id}/events` | — | **SSE (`text/event-stream`)** pushing `{status, progress_pct, error_message}` until `READY` or `FAILED`. |
| `GET /api/v1/jobs/{id}` | — | Returns full job metadata + URLs for `score.musicxml`, `sync_map.json`, and stem `.wav` files. |
| `POST /api/v1/jobs/{id}/reprocess` | JSON: `{quantize_grid, min_velocity, min_duration_ms, split_point_midi}` | Loads cached `raw_events.json` & `beat_grid.json`, re-runs Stages 3–4 synchronously (or fast queue), overwrites `score.musicxml`, `sync_map.json`, `score.mid`, invalidates cached `score.pdf`. Returns updated job JSON. |
| `GET /api/v1/jobs/{id}/export/{fmt}` | `fmt` $\in$ `musicxml`, `midi`, `pdf` | Streams file with `Content-Disposition: attachment`. Generates PDF via MuseScore CLI lazily if missing. |

---

## 7. Frontend Specifications (`frontend/`)

1. **`ScoreViewer.tsx` (OSMD 3.0):**
   - Initialize `OpenSheetMusicDisplay` with `autoResize: true`, `followCursor: true`.
   - Load `score.musicxml` via `osmd.load(xmlText)` then `osmd.render()`.
   - **Memory Guardrail:** Always call `osmd.clear()` / dispose cleanly inside the React `useEffect` cleanup function on unmount or reload.
2. **`StemMixer.tsx` (Web Audio API + Sync Loop):**
   - Fetch and decode `vocals.wav`, `bass.wav`, `other.wav`, `drums.wav` into `AudioBuffer`s.
   - Route each stem through its own `GainNode` for individual **Mute / Solo / Volume** controls.
   - Start all `AudioBufferSourceNode`s at the exact same `AudioContext.currentTime` offset.
   - Run a `requestAnimationFrame` loop that maps current playback `time_sec` through `sync_map.json` to advance `osmd.cursor` in lockstep with the audio.
3. **`FilterPanel.tsx`:**
   - Controls: Rhythm Grid (`1/8`, `1/16`, `1/16 + Triplets`), Ghost-Note Velocity Threshold (`0.1`–`0.9`), Min Note Duration (`30ms`–`150ms`), Piano Split Point (`C3`–`C5`).
   - Clicking **Apply** calls `POST /api/v1/jobs/{id}/reprocess` and reloads the updated MusicXML into `ScoreViewer`.
   - Export buttons for `.musicxml`, `.mid`, and `.pdf`.

---

## 8. Evaluation & Acceptance Criteria (`backend/eval/benchmark.py`)

Implement a benchmark script that parses any generated `score.musicxml` via `music21` and outputs:
- **Rhythmic Jitter Rate:** Percentage of notes with duration $< 0.25$ quarter-lengths (i.e., shorter than a 16th note, such as 32nd/64th-note artifacts). **Target:** $< 5\%$.
- **Tie Ratio:** Ratio of tied noteheads to total noteheads (detects messy barline-crossing rhythms). **Target:** $< 0.25$.
- **Empty Measure / Dropout Check:** Confirms active stems do not silently drop out due to quantization bugs.

---

## 9. Recommended Agent Execution Order

Build and verify in this exact order—do not move to the next milestone until the current one passes tests:

1. **Milestone 1 (Headless Pipeline):** Implement `backend/pipeline/` (`separate.py` $\rightarrow$ `export.py`) and `cli.py`. Test end-to-end on a 30-second audio clip. Verify `score.musicxml` opens cleanly and passes `eval/benchmark.py`.
2. **Milestone 2 (Backend & Queue):** Implement `backend/app/` (FastAPI, SQLAlchemy, Celery, Redis, SSE) and `docker-compose.yml`. Verify `POST /jobs`, `GET /events`, and fast `POST /reprocess`.
3. **Milestone 3 (Frontend Viewer):** Implement `frontend/` with `UploadDropzone`, `ScoreViewer` (OSMD 3.0), `StemMixer` (Web Audio API), and `FilterPanel`. Verify cursor sync against `sync_map.json`.
4. **Milestone 4 (PDF Export & Hardening):** Verify headless `xvfb-run mscore` PDF generation inside `Dockerfile.worker`, add input validation (corrupt audio, silence, $> 5\text{ min}$), and run full integration tests.