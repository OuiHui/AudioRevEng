# Song-to-Notes MVP

Automatic Music Transcription (AMT) web app built from [song_to_notes_mvp_specification.md](./song_to_notes_mvp_specification.md). Converts stereo `.wav`, `.mp3`, or `.flac` audio (≤ 5 min) into separated stems, quantized MIDI, MusicXML, engraved PDF, and interactive browser sheet music via **OpenSheetMusicDisplay 3.0** + a **Web Audio API** 4-stem mixer.

## Architecture
- **Backend (`backend/`):** FastAPI + SQLAlchemy 2.0 (PostgreSQL or SQLite) + Celery/Redis (with `TASK_BACKEND=local` thread runner for local dev) + 5-stage modular pipeline:
  1. `pipeline/separate.py` — `ffmpeg` standardization (44.1 kHz / 32-bit float / stereo) + `audio-separator` (`htdemucs`, `chunk_duration=90`)
  2. `pipeline/transcribe.py` — Spotify `basic-pitch` strictly using **ONNX Runtime** (no TensorFlow)
  3. `pipeline/quantize.py` — CPJKU `beat_this` on full mix + piecewise-linear time-to-beat warping + `music21` quantization
  4. `pipeline/engrave_prep.py` — Key analysis, monophonic vocal cleanup, braced piano Grand Staff (`PartStaff` + `StaffGroup`), `TimeSignature` in Measure 1, `makeMeasures` → `makeTies` → `makeBeams` → `makeAccidentals`, `score.musicxml` + `sync_map.json`
  5. `pipeline/export.py` — Cleaned MIDI (`score.mid`) + lazy headless MuseScore 4 PDF rendering (`xvfb-run -a mscore`)
- **Evaluation (`backend/eval/benchmark.py`):** Measures Rhythmic Jitter Rate (`< 5%`), Tie Ratio (`< 0.25`), and active-stem dropout checks.
- **Frontend (`frontend/`):** React 18 + TypeScript + Vite + Tailwind CSS + **OSMD 3.0** + Web Audio API mixer.

## Quick Start (Full Docker Stack with Celery, Redis, Postgres & Worker)
```bash
docker compose up --build
```
Then run the frontend dev server:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

*(For NVIDIA GPU acceleration in Docker, uncomment the `deploy.resources.reservations.devices` section in `docker-compose.yml`.)*

## Local Dev Mode (No Docker / Redis / Postgres Required)
### Backend
```bash
cd backend
pip install -e ".[dev]"
# Optional: full ML transcription stack (uses ONNX Runtime, never TensorFlow):
pip install -e ".[ml]"
uvicorn app.main:app --reload --port 8000
```
### Headless Pipeline CLI & Benchmark
```bash
cd backend
# Full run (requires backend[ml] + ffmpeg):
python -m pipeline.cli --input song.wav --out ./artifacts/demo

# Fast CPU re-engrave from cached raw_events.json & beat_grid.json:
python -m pipeline.cli --reprocess --out ./artifacts/demo --grid 1/16 --min-velocity 0.3

# Readability benchmark:
python -m eval.benchmark ./artifacts/demo/score.musicxml --expect-stems vocals,bass,other --strict
```
### Tests
```bash
cd backend
pytest -v
```
