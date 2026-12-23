"""Stage 5 tests: PDF/MIDI export, benchmark failure modes, and headless CLI."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from eval.benchmark import evaluate_musicxml
from pipeline.cli import main as cli_main
from pipeline.common import NoteEvent, RawEvents
from pipeline.engrave_prep import prepare_score_and_sync_map
from pipeline.export import export_pdf
from pipeline.quantize import build_beat_grid, quantize_events_to_parts
from tests.conftest import write_test_wav


def test_export_pdf_missing_xml_and_missing_musescore(tmp_path: Path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="MusicXML file not found"):
        export_pdf(tmp_path / "missing.musicxml", tmp_path / "out.pdf")

    xml_path = tmp_path / "score.musicxml"
    xml_path.write_text("<score-partwise version='3.1'></score-partwise>", encoding="utf-8")

    monkeypatch.setattr("pipeline.export.find_musescore", lambda: None)
    with pytest.raises(RuntimeError, match="MuseScore 4 CLI"):
        export_pdf(xml_path, tmp_path / "out.pdf")


def test_export_pdf_xvfb_wrapping_and_failure_handling(tmp_path: Path, monkeypatch):
    xml_path = tmp_path / "score.musicxml"
    xml_path.write_text("<score-partwise version='3.1'></score-partwise>", encoding="utf-8")
    pdf_path = tmp_path / "score.pdf"

    captured: dict[str, object] = {}

    def fake_run_ok(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs["env"])
        Path(cmd[-2]).write_bytes(b"%PDF-1.4\n%EOF\n")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("pipeline.export.find_musescore", lambda: "/usr/bin/mscore")
    monkeypatch.setattr("pipeline.export.sys.platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr("pipeline.export.shutil.which", lambda name: "/usr/bin/xvfb-run" if name == "xvfb-run" else None)
    monkeypatch.setattr("pipeline.export.subprocess.run", fake_run_ok)

    out = export_pdf(xml_path, pdf_path)
    assert out == pdf_path
    assert pdf_path.is_file()
    assert captured["cmd"][:3] == ["/usr/bin/xvfb-run", "-a", "/usr/bin/mscore"]
    assert captured["env"]["QT_QPA_PLATFORM"] == "offscreen"

    def fake_run_fail(cmd, **kwargs):
        return types.SimpleNamespace(returncode=1, stdout="", stderr="render crash")

    monkeypatch.setattr("pipeline.export.subprocess.run", fake_run_fail)
    with pytest.raises(RuntimeError, match="MuseScore PDF export failed.*render crash"):
        export_pdf(xml_path, tmp_path / "bad.pdf")


def test_benchmark_detects_jitter_tie_dropout_overflow_tuplet_hidden_rest_and_spurious_natural(tmp_path: Path):
    # Craft a raw MusicXML file violating every benchmark check to verify detection.
    bad_xml = tmp_path / "bad.musicxml"
    bad_xml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Vocals</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>8</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <!-- 1/32 note (duration=1 when divisions=8 -> 0.125 QL < 0.25) + spurious natural + tie -->
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>1</duration>
        <type>32nd</type>
        <accidental>natural</accidental>
        <tie type="start"/>
        <notations><tied type="start"/></notations>
      </note>
      <!-- Bogus 5:4 tuplet + tie stop + overflow past 32 divisions -->
      <note>
        <pitch><step>D</step><octave>4</octave></pitch>
        <duration>36</duration>
        <type>whole</type>
        <time-modification><actual-notes>5</actual-notes><normal-notes>4</normal-notes></time-modification>
        <tie type="stop"/>
        <notations><tied type="stop"/></notations>
      </note>
      <!-- Hidden rest -->
      <note print-object="no">
        <rest/>
        <duration>8</duration>
        <type>quarter</type>
      </note>
    </measure>
  </part>
</score-partwise>
""",
        encoding="utf-8",
    )

    report = evaluate_musicxml(bad_xml, expected_active_stems=["vocals", "bass"])
    assert report["passed"] is False
    assert report["checks"]["rhythmic_jitter"] is False
    assert report["checks"]["tie_ratio"] is False
    assert report["checks"]["no_dropout"] is False
    assert "bass" in report["dropouts"]
    assert report["checks"]["measure_integrity"] is False
    assert report["checks"]["clean_tuplets"] is False
    assert report["checks"]["visible_rests"] is False
    assert report["checks"]["clean_accidentals"] is False


def test_cli_main_full_run_and_reprocess(tmp_path: Path, monkeypatch, capsys):
    src_wav = write_test_wav(tmp_path / "demo.wav", duration_sec=2.0, amplitude=0.25)
    out_dir = tmp_path / "job_out"

    # Missing --input without --reprocess triggers argparse SystemExit
    with pytest.raises(SystemExit):
        cli_main(["--out", str(out_dir)])

    # Mock Stage 2 basic-pitch & Stage 3 beat_this for fast deterministic CLI integration test
    def fake_run_transcription(job_id, stem_paths, job_dir, **kwargs):
        raw = RawEvents(
            job_id=job_id,
            stems={
                "vocals": [],
                "bass": [],
                "other": [
                    NoteEvent(pitch_midi=60, start_sec=0.5, end_sec=0.95, amplitude=0.8),
                    NoteEvent(pitch_midi=64, start_sec=1.0, end_sec=1.45, amplitude=0.8),
                    NoteEvent(pitch_midi=67, start_sec=1.5, end_sec=1.95, amplitude=0.8),
                ],
            },
        )
        raw.save(Path(job_dir) / "raw_events.json")
        return raw

    def fake_run_beat_tracking(full_mix_wav_path, job_dir, **kwargs):
        bg = build_beat_grid([0.5, 1.0, 1.5, 2.0], [0.5])
        bg.save(Path(job_dir) / "beat_grid.json")
        return bg

    monkeypatch.setattr("pipeline.cli.run_transcription", fake_run_transcription)
    monkeypatch.setattr("pipeline.cli.run_beat_tracking", fake_run_beat_tracking)

    rc = cli_main([
        "--input", str(src_wav),
        "--out", str(out_dir),
        "--skip-separation",
        "--grid", "1/16",
    ])
    assert rc == 0
    full_summary = json.loads(capsys.readouterr().out)
    assert Path(full_summary["musicxml"]).is_file()
    assert Path(full_summary["midi"]).is_file()
    assert Path(full_summary["sync_map"]).is_file()

    # Now reprocess from cached raw_events.json & beat_grid.json with --key override
    rc2 = cli_main([
        "--reprocess",
        "--out", str(out_dir),
        "--grid", "1/8",
        "--key", "G major",
    ])
    assert rc2 == 0
    reproc_summary = json.loads(capsys.readouterr().out)
    assert reproc_summary["detected_key"] == "G major"
