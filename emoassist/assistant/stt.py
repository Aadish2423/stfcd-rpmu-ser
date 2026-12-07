"""Speech-to-text with OpenAI Whisper (Hugging Face transformers implementation, runs locally)."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import librosa
import torch

SR = 16_000
DEFAULT_MODEL = os.environ.get("EMOASSIST_WHISPER", "openai/whisper-small")


class Transcriber:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor, logging as hf_logging

        hf_logging.set_verbosity_error()
        self.model_name = model_name
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name).eval()
        self._lock = threading.Lock()

    def transcribe(self, wav_path: str | Path) -> str:
        waveform, _ = librosa.load(wav_path, sr=SR, mono=True)
        features = self.processor(waveform, sampling_rate=SR, return_tensors="pt").input_features
        with self._lock, torch.inference_mode():
            ids = self.model.generate(features, language="en", task="transcribe")
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
