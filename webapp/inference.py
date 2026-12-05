"""Audio file -> emotion probabilities with the deployed STFCD-RPMU-SER ensemble.

Preprocessing mirrors the caches the models were trained on (verified against them):
  * WavLM Base+: raw 16 kHz waveform (no peak normalisation), hidden_states[5..9],
    8 temporal segments with rounded linspace boundaries, mean-pooled.
  * 73-D acoustic trajectory, STFCD and RQA: peak-normalised waveform (safe_dyser.audio).
  * Segmental member: 8 utterance-spanning 1.28 s contexts (reflect-padded).
"""

from __future__ import annotations

import importlib.machinery
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repository root: safe_dyser, dynafuse, cache builders

# transformers imports torchaudio when it is installed; on this machine Windows Application
# Control blocks torchaudio's native library, and WavLM does not need it, so hide it.
if "torchaudio" not in sys.modules:
    _stub = types.ModuleType("torchaudio")
    _stub.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
    sys.modules["torchaudio"] = _stub
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # WavLM Base+ is read from the local HF cache

import librosa  # noqa: E402
import build_acoustic_trajectory_cache as trajectory  # noqa: E402
from safe_dyser.audio import load_audio  # noqa: E402
from safe_dyser.features import extract_feature_bank  # noqa: E402
from safe_dyser.model import SafeDySER  # noqa: E402

SR = 16_000
LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
FAMILIES = ("rqa", "fan_chirp")
WAVLM_LAYERS = (5, 6, 7, 8, 9)
SEGMENTS = 8
MIN_SECONDS, MAX_SECONDS = 0.8, 20.0


class AudioError(ValueError):
    """Raised for input the model cannot analyse; the message is shown to the user."""


def _to_wav(source: Path, destination: Path) -> None:
    """Decode any input to a 16 kHz mono 16-bit WAV, using ffmpeg for formats soundfile lacks."""
    try:
        waveform, rate = sf.read(source, dtype="float32", always_2d=False)
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise AudioError("Unsupported audio format. Upload WAV, FLAC or OGG, or install ffmpeg.")
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source), "-ac", "1", "-ar", str(SR),
             "-c:a", "pcm_s16le", str(destination)],
            capture_output=True, timeout=60,
        )
        if result.returncode != 0:
            raise AudioError("Could not decode this audio file.")
        return
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if rate != SR:
        waveform = librosa.resample(waveform, orig_sr=rate, target_sr=SR)
    sf.write(destination, waveform, SR, subtype="PCM_16")


class EmotionRecognizer:
    def __init__(self, model_dir: str | Path = HERE / "models") -> None:
        from transformers import WavLMModel, logging as hf_logging

        hf_logging.set_verbosity_error()
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
        self.members: dict[str, dict] = {}
        for member in ("global", "segmental"):
            bundle = torch.load(Path(model_dir) / f"{member}.pt", map_location="cpu", weights_only=False)
            cfg = bundle["config"]
            model = SafeDySER(
                speech_dim=768, families=list(FAMILIES), model_dim=cfg["model_dim"],
                family_dim=cfg["family_dim"], dropout=cfg["dropout"], mode=cfg["mode"],
                temporal_encoder=cfg["temporal_encoder"], temporal_layers=cfg["temporal_layers"],
                mfcc_dim=bundle["mfcc_dim"], acoustic_encoder=cfg["acoustic_encoder"],
                routing=cfg["routing"], ssl_layer_count=cfg["ssl_layer_count"],
                reliability_aggregation=cfg["reliability_aggregation"],
            )
            model.load_state_dict(bundle["state_dict"])
            model.eval()
            self.members[member] = {"model": model, **bundle}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ features
    def _wavlm_segments(self, wav_path: Path) -> torch.Tensor:
        raw, _ = librosa.load(wav_path, sr=SR, mono=True)
        hidden = self.wavlm(torch.from_numpy(raw).float()[None], output_hidden_states=True).hidden_states
        layers = torch.stack([hidden[index][0] for index in WAVLM_LAYERS])  # [5, T, 768]
        bounds = np.linspace(0, layers.shape[1], SEGMENTS + 1).round().astype(int)
        return torch.stack(
            [layers[:, a:max(b, a + 1)].mean(dim=1) for a, b in zip(bounds[:-1], bounds[1:])], dim=1
        )  # [5, 8, 768]

    @staticmethod
    def _segmental_bank(waveform: np.ndarray, context_seconds: float) -> dict:
        context = max(1024, int(round(context_seconds * SR)))
        pad = context // 2
        padded = np.pad(waveform, (pad, pad), mode="reflect")
        centers = np.linspace(0, max(0, len(waveform) - 1), SEGMENTS).round().astype(int) + pad
        banks = [
            extract_feature_bank(padded[c - context // 2:c - context // 2 + context], SR, FAMILIES)
            for c in centers
        ]
        return {
            name: (np.stack([b[name].values for b in banks]), np.stack([b[name].reliability for b in banks]))
            for name in FAMILIES
        }

    def _member_inputs(self, member: dict, bank: dict) -> tuple[dict, dict, dict]:
        features, reliability, prior = {}, {}, {}
        for name in FAMILIES:
            stats = member["stats"][name]
            values = torch.from_numpy(np.asarray(bank[name][0], np.float32))[None]
            raw_rel = torch.from_numpy(np.asarray(bank[name][1], np.float32))[None]
            features[name] = (values - stats["f_loc"]) / stats["f_scale"]
            reliability[name] = (raw_rel - stats["r_loc"]) / stats["r_scale"]
            prior[name] = raw_rel.clamp(0.0, 1.0)
        return features, reliability, prior

    # ------------------------------------------------------------------ public
    def predict_file(self, path: str | Path) -> dict:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "input.wav"
            _to_wav(Path(path), wav_path)
            info = sf.info(wav_path)
            duration = info.frames / info.samplerate
            if duration < MIN_SECONDS:
                raise AudioError(f"Audio is too short ({duration:.1f} s). Record at least 1 second of speech.")
            if duration > MAX_SECONDS:
                raise AudioError(f"Audio is too long ({duration:.0f} s). Keep clips under {MAX_SECONDS:.0f} s.")
            waveform = load_audio(wav_path, SR)  # peak-normalised, as in the feature caches
            if float(np.sqrt(np.mean(waveform ** 2))) < 1e-3 or not np.isfinite(waveform).all():
                raise AudioError("The recording is silent. Check your microphone and try again.")

            # inference_mode here, not set_grad_enabled at load: grad mode is thread-local and
            # the server calls this from worker threads.
            with self._lock, torch.inference_mode():
                t0 = time.perf_counter()
                speech = self._wavlm_segments(wav_path)[None]                         # [1, 5, 8, 768]
                traj = trajectory.extract(wav_path)[None]                              # [1, T, 73]
                t_ssl = time.perf_counter() - t0
                global_bank = extract_feature_bank(waveform, SR, FAMILIES)
                banks = {
                    "global": {n: (r.values, r.reliability) for n, r in global_bank.items()},
                    "segmental": self._segmental_bank(waveform, self.members["segmental"]["context_seconds"]),
                }
                t_dyn = time.perf_counter() - t0 - t_ssl

                frame_mask = torch.ones(1, SEGMENTS, dtype=torch.bool)
                traj_mask = torch.ones(1, traj.shape[1], dtype=torch.bool)
                member_probs, diagnostics = {}, {}
                for name, member in self.members.items():
                    features, reliability, prior = self._member_inputs(member, banks[name])
                    out = member["model"](speech, features, reliability, frame_mask, traj, traj_mask, prior)
                    member_probs[name] = out.logits.softmax(-1)[0].numpy()
                    diagnostics[name] = {
                        "gates": {k: float(v.float().mean()) for k, v in out.family_gates.items()},
                        "acoustic_route": float(out.mfcc_gate.mean()) if out.mfcc_gate is not None else None,
                    }

        probs = (member_probs["global"] + member_probs["segmental"]) / 2
        order = np.argsort(-probs)
        fc_rel = np.asarray(banks["global"]["fan_chirp"][1])
        return {
            "label": LABELS[order[0]],
            "confidence": float(probs[order[0]]),
            "runner_up": {"label": LABELS[order[1]], "probability": float(probs[order[1]])},
            "probabilities": {LABELS[i]: float(probs[i]) for i in range(len(LABELS))},
            "members": {
                name: {"label": LABELS[int(p.argmax())], "probabilities": {LABELS[i]: float(p[i]) for i in range(8)},
                       **diagnostics[name]}
                for name, p in member_probs.items()
            },
            "members_agree": bool(member_probs["global"].argmax() == member_probs["segmental"].argmax()),
            "signal": {
                "duration_seconds": round(duration, 2),
                "voiced_coverage": float(fc_rel[0]),
                "pitch_track_fit": float(fc_rel[2]),
            },
            "timing_seconds": {
                "wavlm_and_trajectory": round(t_ssl, 2),
                "dynamics_features": round(t_dyn, 2),
                "total": round(time.perf_counter() - started, 2),
            },
        }

    def model_card(self) -> dict:
        return {
            "name": "STFCD-RPMU-SER",
            "labels": LABELS,
            "members": {
                name: {"validation": m["validation"], "best_epoch": m["best_epoch"]}
                for name, m in self.members.items()
            },
        }
