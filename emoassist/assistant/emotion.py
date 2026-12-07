"""Speech emotion recognition (STFCD-RPMU-SER) and the emotion -> response-style policy."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

WEBAPP = Path(__file__).resolve().parents[2] / "webapp"
sys.path.insert(0, str(WEBAPP))  # reuse the deployed SER ensemble and its audio helpers

from inference import AudioError, EmotionRecognizer, _to_wav  # noqa: E402

__all__ = ["AudioError", "EmotionRecognizer", "Style", "STYLES", "NEUTRAL_DELIVERY", "LOW_CONFIDENCE",
           "style_for", "to_wav", "load_recognizer"]

# Below this ensemble probability the emotion is treated as uncertain: the reply is styled and
# voiced neutrally, as the brief requires for low-confidence predictions.
LOW_CONFIDENCE = float(os.environ.get("EMOASSIST_LOW_CONFIDENCE", "0.45"))


@dataclass(frozen=True)
class Style:
    name: str          # shown in the UI, e.g. "compassionate"
    guidance: str      # injected into the emotion-aware prompt
    rate: int          # TTS speaking-rate change, percent
    pitch: int         # TTS pitch change, percent

    def as_dict(self) -> dict:
        return asdict(self)


NEUTRAL_DELIVERY = Style("natural", "Respond in a natural, friendly, helpful tone.", 0, 0)

STYLES: dict[str, Style] = {
    "neutral": NEUTRAL_DELIVERY,
    "calm": Style("relaxed", "Match their relaxed mood: easy-going, unhurried and friendly.", -5, 0),
    "happy": Style("enthusiastic",
                   "Be warm and enthusiastic: share their good mood and show genuine interest.", 12, 15),
    "surprised": Style("engaged",
                       "Be lively and curious: acknowledge the surprise and help them make sense of it.", 8, 12),
    "sad": Style("compassionate",
                 "Be compassionate and gentle: validate their feelings first, then offer support. "
                 "Do not be overly cheerful.", -15, -10),
    "angry": Style("patient",
                   "Be patient and calm: acknowledge the frustration without being defensive, "
                   "keep it short and focus on a constructive next step.", -12, -6),
    "fearful": Style("reassuring",
                     "Be reassuring and steady: acknowledge the worry, keep things simple and "
                     "suggest one manageable step.", -10, -5),
    "disgust": Style("understanding",
                     "Be understanding and non-judgmental: acknowledge what bothered them and stay matter-of-fact.",
                     -5, -4),
}


def style_for(label: str, confidence: float) -> tuple[Style, bool]:
    """Return the response style for a prediction and whether it was low-confidence."""
    if confidence < LOW_CONFIDENCE:
        return NEUTRAL_DELIVERY, True
    return STYLES.get(label, NEUTRAL_DELIVERY), False


def to_wav(source: Path, destination: Path) -> None:
    """Decode any supported upload to 16 kHz mono WAV (ffmpeg fallback for compressed formats)."""
    _to_wav(source, destination)


def load_recognizer() -> EmotionRecognizer:
    return EmotionRecognizer(WEBAPP / "models")
