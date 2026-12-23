"""Supervised deterministic tests against the SQLite MP3 + MIDI ground-truth corpus."""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.common import PipelineSettings
from pipeline.engrave_prep import prepare_score_and_sync_map
from pipeline.export import export_midi
from pipeline.quantize import build_beat_grid, quantize_events_to_parts
from pipeline.separate import standardize_audio
from pipeline.transcribe import BasicPitchOnnxTranscriber, run_transcription
from tests.ground_truth_db import (
    build_ground_truth_corpus,
    evaluate_against_ground_truth,
    load_corpus_samples,
    sample_to_raw_events_and_beat_grid,
)


def test_supervised_corpus_mp3_and_midi_stages_1_3_4_5(tmp_path: Path):
    """Run every corpus MP3/MIDI pair through Stage 1 (MP3 decode) and Stages 3-5 deterministically."""
    corpus_dir = tmp_path / "corpus"
    db_path = build_ground_truth_corpus(corpus_dir)
    samples = load_corpus_samples(db_path)
    assert len(samples) == 4

    for sample in samples:
        assert sample.mp3_path.is_file()
        assert sample.midi_path.is_file()

        job_dir = tmp_path / "jobs" / sample.id
        job_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Real ffmpeg standardization of the corpus .mp3
        std_wav = job_dir / "input_std.wav"
        std_dur = standardize_audio(sample.mp3_path, std_wav)
        assert std_wav.is_file()
        assert std_dur >= sample.duration_sec - 0.25

        # Stages 3-5: Deterministic quantization + engraving + MIDI export against ground truth
        raw_events, beat_grid = sample_to_raw_events_and_beat_grid(sample)
        settings_obj = PipelineSettings(
            stems=sample.expected_stems,
            quantize_grid=sample.quantize_grid,
            min_velocity=0.25,
            min_duration_ms=50.0,
            split_point_midi=sample.split_point_midi,
            key_override=sample.key_signature,
        )
        parts = quantize_events_to_parts(
            raw_events=raw_events,
            beat_grid=beat_grid,
            active_stems=settings_obj.stems,
            quantize_grid=settings_obj.quantize_grid,
            min_velocity=settings_obj.min_velocity,
            min_duration_ms=settings_obj.min_duration_ms,
        )
        engrave_res = prepare_score_and_sync_map(
            quantized_parts=parts,
            beat_grid=beat_grid,
            job_dir=job_dir,
            split_point_midi=settings_obj.split_point_midi,
            title=sample.name,
            key_override=settings_obj.key_override,
        )
        pred_midi = export_midi(engrave_res.score, job_dir / "score.mid")

        metrics = evaluate_against_ground_truth(
            sample=sample,
            predicted_musicxml_path=engrave_res.musicxml_path,
            predicted_midi_path=pred_midi,
            detected_bpm=engrave_res.bpm,
            detected_time_sig=engrave_res.time_signature,
        )
        assert metrics["benchmark_passed"] is True, f"{sample.id} failed benchmark: {metrics}"
        assert metrics["time_signature_match"] is True, f"{sample.id} meter mismatch: {metrics}"
        assert metrics["bpm_error"] <= 1.0, f"{sample.id} BPM error too high: {metrics}"
        assert metrics["pitch_f1"] >= 0.90, f"{sample.id} pitch F1 too low: {metrics}"


def test_supervised_onnx_transcription_on_corpus_mp3(tmp_path: Path):
    """Supervised end-to-end check using real basic-pitch ONNX on a corpus MP3 + MIDI ground truth."""
    pytest.importorskip("basic_pitch")
    pytest.importorskip("onnxruntime")

    corpus_dir = tmp_path / "corpus"
    db_path = build_ground_truth_corpus(corpus_dir)
    sample = next(s for s in load_corpus_samples(db_path) if s.id == "c_major_scale_4_4")

    job_dir = tmp_path / "jobs" / "onnx_c_major"
    std_wav = job_dir / "input_std.wav"
    standardize_audio(sample.mp3_path, std_wav)

    # Stage 2: real ONNX basic-pitch transcription on standardized audio from MP3
    raw_events = run_transcription(
        job_id=sample.id,
        stem_paths={"vocals": std_wav},
        job_dir=job_dir,
        active_stems=["vocals"],
        onset_threshold=0.4,
        frame_threshold=0.25,
        minimum_note_length_ms=50.0,
        transcriber=BasicPitchOnnxTranscriber(),
    )
    assert len(raw_events.stems["vocals"]) >= 6

    # Stage 3-5 with known 120 BPM grid
    _, beat_grid = sample_to_raw_events_and_beat_grid(sample)
    parts = quantize_events_to_parts(
        raw_events=raw_events,
        beat_grid=beat_grid,
        active_stems=["vocals"],
        quantize_grid="1/16",
        min_velocity=0.2,
        min_duration_ms=50.0,
    )
    engrave_res = prepare_score_and_sync_map(
        quantized_parts=parts,
        beat_grid=beat_grid,
        job_dir=job_dir,
        title=sample.name,
    )
    pred_midi = export_midi(engrave_res.score, job_dir / "score.mid")

    metrics = evaluate_against_ground_truth(
        sample=sample,
        predicted_musicxml_path=engrave_res.musicxml_path,
        predicted_midi_path=pred_midi,
        detected_bpm=engrave_res.bpm,
        detected_time_sig=engrave_res.time_signature,
        onset_tol_q=1.0,
    )
    assert metrics["benchmark_passed"] is True, metrics
    assert metrics["pitch_recall"] >= 0.75, metrics
    assert metrics["pitch_f1"] >= 0.75, metrics
