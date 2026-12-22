"""Stage 5: Cleaned MIDI export and headless MuseScore 4 CLI PDF rendering."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .common import find_musescore

logger = logging.getLogger(__name__)


def export_midi(score, midi_path: str | Path) -> Path:
    """Export quantized music21 Score to cleaned Standard MIDI file (`score.mid`)."""
    out = Path(midi_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    score.write("midi", fp=str(out))
    return out


def export_pdf(
    musicxml_path: str | Path,
    pdf_path: str | Path,
    timeout_sec: int = 120,
) -> Path:
    """Render `score.musicxml` to PDF using headless MuseScore 4 CLI (`xvfb-run -a mscore ...`)."""
    xml_in = Path(musicxml_path)
    pdf_out = Path(pdf_path)
    if not xml_in.is_file():
        raise FileNotFoundError(f"MusicXML file not found for PDF export: {xml_in}")

    mscore_bin = find_musescore()
    if not mscore_bin:
        raise RuntimeError(
            "MuseScore 4 CLI ('mscore' / 'musescore4' / 'MuseScore4.exe') is not installed. "
            "Install MuseScore 4 locally (on Windows: `winget install --id MuseScore.MuseScore`), "
            "use the Docker worker image, or use the browser Print / PDF button."
        )

    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [mscore_bin, "-o", str(pdf_out), str(xml_in)]

    # Wrap with xvfb-run on headless Linux where no X11 DISPLAY is active.
    if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
        xvfb = shutil.which("xvfb-run")
        if xvfb:
            cmd = [xvfb, "-a", *cmd]
        else:
            logger.warning("DISPLAY is unset and xvfb-run is missing; attempting direct mscore call.")

    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")

    logger.info("Rendering PDF via MuseScore: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_sec,
        check=False,
    )
    if result.returncode != 0 or not pdf_out.is_file() or pdf_out.stat().st_size == 0:
        raise RuntimeError(
            f"MuseScore PDF export failed (exit {result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    return pdf_out
