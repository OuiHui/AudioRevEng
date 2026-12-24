"""Standalone headless CLI runner for testing the Song-to-Notes pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from pathlib import Path

from .common import (
    DEFAULT_MIN_DURATION_MS,
    DEFAULT_MIN_VELOCITY,
    DEFAULT_QUANTIZE_GRID,
    DEFAULT_SPLIT_POINT_MIDI,
    PITCHED_STEMS,
    BeatGrid,
    PipelineSettings,
    RawEvents,
    filter_active_stems_by_energy,
)
from .engrave_prep import prepare_score_and_sync_map
from .export import export_midi, export_pdf
from .meter import refine_beat_grid_meter
from .quantize import quantize_events_to_parts, regularize_beat_grid_obj, run_beat_tracking
from .separate import run_separation
from .transcribe import run_transcription


def run_reprocess(
    job_dir: str | Path,
    settings: PipelineSettings,
    title: str = "Song-to-Notes Transcription",
    generate_pdf: bool = False,
) -> dict[str, object]:
    """Fast CPU-only re-run of Stages 3 (quantize) -> 4 (engrave_prep) -> 5 (MIDI)."""
    t0 = time.perf_counter()
    out_dir = Path(job_dir)
    raw_events = RawEvents.load(out_dir / "raw_events.json")
    beat_grid = BeatGrid.load(out_dir / "beat_grid.json")

    stems_dir = out_dir / "stems"
    stem_paths = {
        stem: stems_dir / f"{stem}.wav"
        for stem in PITCHED_STEMS
        if (stems_dir / f"{stem}.wav").is_file()
    }
    active_stems, silent_stems = filter_active_stems_by_energy(
        stem_paths=stem_paths,
        active_stems=settings.stems,
    )
    if silent_stems:
        logging.getLogger(__name__).info(
            "Suppressing near-silent/bleed stems during reprocess: %s (keeping %s)",
            silent_stems,
            active_stems,
        )

    active_events = [
        ev
        for stem in active_stems
        for ev in raw_events.stems.get(stem, [])
        if ev.amplitude >= settings.min_velocity
        and (ev.end_sec - ev.start_sec) * 1000.0 >= settings.min_duration_ms
    ]
    max_event_end = max((ev.end_sec for ev in active_events), default=0.0)
    beat_grid = regularize_beat_grid_obj(beat_grid, target_end_sec=max_event_end)
    beat_grid, meter_estimate = refine_beat_grid_meter(
        beat_grid=beat_grid,
        events=active_events,
        time_signature_override=settings.time_signature_override,
    )
    beat_phase_shift = (
        (meter_estimate.beats_per_bar - meter_estimate.phase) % meter_estimate.beats_per_bar
        if meter_estimate.source in ("symbolic", "override") and meter_estimate.phase > 0
        else 0
    )

    quantized_parts = quantize_events_to_parts(
        raw_events=raw_events,
        beat_grid=beat_grid,
        active_stems=active_stems,
        quantize_grid=settings.quantize_grid,
        min_velocity=settings.min_velocity,
        min_duration_ms=settings.min_duration_ms,
        beat_phase_shift=beat_phase_shift,
    )
    engrave_result = prepare_score_and_sync_map(
        quantized_parts=quantized_parts,
        beat_grid=beat_grid,
        job_dir=out_dir,
        split_point_midi=settings.split_point_midi,
        title=title,
        key_override=settings.key_override,
        beat_phase_shift=beat_phase_shift,
    )
    midi_path = export_midi(engrave_result.score, out_dir / "score.mid")

    # Invalidate cached PDF whenever score parameters change.
    pdf_path = out_dir / "score.pdf"
    if pdf_path.exists():
        pdf_path.unlink()
    rendered_pdf: str | None = None
    if generate_pdf:
        rendered_pdf = str(export_pdf(engrave_result.musicxml_path, pdf_path))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "elapsed_ms": elapsed_ms,
        "detected_bpm": engrave_result.bpm,
        "detected_key": engrave_result.detected_key,
        "key_candidates": engrave_result.key_candidates,
        "key_override": settings.key_override,
        "time_signature": engrave_result.time_signature,
        "time_signature_override": settings.time_signature_override,
        "meter_source": meter_estimate.source,
        "meter_confidence": meter_estimate.confidence,
        "meter_phase": meter_estimate.phase,
        "meter_scores": meter_estimate.scores,
        "total_measures": engrave_result.total_measures,
        "active_stems": active_stems,
        "silent_stems": silent_stems,
        "musicxml": str(engrave_result.musicxml_path),
        "sync_map": str(engrave_result.sync_map_path),
        "midi": str(midi_path),
        "pdf": rendered_pdf,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Song-to-Notes 5-stage headless transcription pipeline CLI"
    )
    parser.add_argument("--input", "-i", help="Input audio file (.wav, .mp3, .flac)")
    parser.add_argument("--out", "-o", required=True, help="Output artifact directory")
    parser.add_argument("--job-id", default=str(uuid.uuid4()), help="Job identifier")
    parser.add_argument("--title", default=None, help="Score title metadata")
    parser.add_argument(
        "--stems",
        default=",".join(PITCHED_STEMS),
        help="Comma-separated pitched stems to transcribe (vocals,bass,other)",
    )
    parser.add_argument(
        "--grid",
        default=DEFAULT_QUANTIZE_GRID,
        choices=["1/8", "1/16", "1/16_triplets"],
        help="Quantization grid",
    )
    parser.add_argument("--min-velocity", type=float, default=DEFAULT_MIN_VELOCITY)
    parser.add_argument("--min-duration-ms", type=float, default=DEFAULT_MIN_DURATION_MS)
    parser.add_argument("--split-point-midi", type=int, default=DEFAULT_SPLIT_POINT_MIDI)
    parser.add_argument("--key", default=None, help="Manual key override (e.g. 'D major', 'B minor')")
    parser.add_argument(
        "--time-signature",
        default=None,
        help="Manual time signature override (e.g. '3/4', '4/4', '6/8')",
    )
    parser.add_argument("--chunk-duration", type=int, default=90)
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="Skip Stage 1 htdemucs separation for solo-instrument or pre-isolated tracks",
    )
    parser.add_argument(
        "--transcriber",
        default="auto",
        choices=["auto", "basic_pitch", "transkun", "bytedance"],
        help="Stage 2 transcription backend ('auto' prefers dedicated piano AMT on solo piano)",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Skip Stages 1-2 & beat tracking; regenerate from cached raw_events.json & beat_grid.json",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Attempt headless MuseScore 4 PDF rendering",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stems = [s.strip() for s in args.stems.split(",") if s.strip() in PITCHED_STEMS]
    if args.skip_separation:
        stems = ["other"]
    settings = PipelineSettings(
        stems=stems or list(PITCHED_STEMS),
        quantize_grid=args.grid,
        min_velocity=args.min_velocity,
        min_duration_ms=args.min_duration_ms,
        split_point_midi=args.split_point_midi,
        key_override=args.key,
        time_signature_override=args.time_signature,
        chunk_duration_sec=args.chunk_duration,
        skip_separation=args.skip_separation,
        transcription_backend=args.transcriber,
    )

    if args.reprocess:
        title = args.title or out_dir.name
        summary = run_reprocess(
            job_dir=out_dir,
            settings=settings,
            title=title,
            generate_pdf=args.pdf,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if not args.input:
        parser.error("--input is required unless --reprocess is set.")

    input_path = Path(args.input)
    title = args.title or input_path.stem.replace("_", " ").replace("-", " ").title()

    sep = run_separation(
        input_audio_path=input_path,
        job_dir=out_dir,
        chunk_duration_sec=settings.chunk_duration_sec,
        skip_separation=settings.skip_separation,
    )
    run_transcription(
        job_id=args.job_id,
        stem_paths=sep.stem_paths,
        job_dir=out_dir,
        active_stems=settings.stems,
        onset_threshold=settings.onset_threshold,
        frame_threshold=settings.frame_threshold,
        minimum_note_length_ms=settings.min_duration_ms,
        transcription_backend=settings.transcription_backend,
        is_solo_piano=settings.skip_separation,
    )
    run_beat_tracking(
        full_mix_wav_path=sep.input_std_path,
        job_dir=out_dir,
        fallback_duration_sec=sep.duration_sec,
    )
    summary = run_reprocess(
        job_dir=out_dir,
        settings=settings,
        title=title,
        generate_pdf=args.pdf,
    )
    summary["duration_sec"] = round(sep.duration_sec, 3)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
