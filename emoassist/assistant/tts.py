"""Text-to-speech with emotion-dependent speaking rate and pitch.

On Windows this uses the built-in SAPI voices through System.Speech, driven by SSML
<prosody rate pitch>, so it works offline with nothing to install. Elsewhere `available` is
False and the browser falls back to the Web Speech API with the same rate and pitch.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from xml.sax.saxutils import escape

SCRIPT = Path(__file__).with_name("tts_sapi.ps1")


class Speaker:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.voice = os.environ.get("EMOASSIST_VOICE", "Microsoft Zira Desktop")
        self.powershell = shutil.which("powershell") if sys.platform == "win32" else None
        self.available = self.powershell is not None

    def synthesize(self, text: str, rate: int, pitch: int) -> Path | None:
        if not self.available or not text:
            return None
        name = uuid.uuid4().hex
        ssml_path = self.out_dir / f"{name}.ssml"
        wav_path = self.out_dir / f"{name}.wav"
        ssml_path.write_text(
            "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>"
            f"<prosody rate='{rate:+d}%' pitch='{pitch:+d}%'>{escape(text)}</prosody></speak>",
            encoding="utf-8",
        )
        try:
            result = subprocess.run(
                [self.powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                 str(SCRIPT), "-Ssml", str(ssml_path), "-Out", str(wav_path), "-Voice", self.voice],
                capture_output=True, text=True, timeout=60,
            )
        finally:
            ssml_path.unlink(missing_ok=True)
        if result.returncode != 0 or not wav_path.exists():
            return None
        return wav_path
