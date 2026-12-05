"""Audio loading shared by the final STFCD-RPMU cache builders."""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_audio(path: str | Path, sample_rate: int = 16_000) -> np.ndarray:
    waveform, source_rate = sf.read(path, dtype="float32", always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if source_rate != sample_rate:
        waveform = librosa.resample(
            waveform, orig_sr=source_rate, target_sr=sample_rate
        )
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    return waveform / max(peak, 1e-6)
