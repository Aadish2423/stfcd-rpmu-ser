"""Build the two frozen WavLM Base+ caches used by run_safe_dyser.py.

* cache/wavlm_top4_frames.pt          labels, speakers, paths and per-frame features
                                       (mean of hidden_states[9..12], peak-normalised input)
* cache/wavlm_segments_layers5_9_v1.pt  [N, 5, 8, 768] layer-resolved segment tokens:
                                       hidden_states[5..9] of the RAW 16 kHz waveform,
                                       8 segments with rounded linspace boundaries,
                                       mean-pooled, stored as fp16

The final model uses only the segment cache's tokens (plus labels from the frame cache).
Spot checks against the original caches: segments within ~0.5%, frames within ~1-5%
relative error.

  python build_wavlm_cache.py --data path/to/ravdess
"""

from __future__ import annotations

import argparse
import importlib.machinery
import sys
import time
import types
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm.auto import tqdm

from dynafuse.protocol import index_ravdess
from run_safe_dyser import manifest_hash
from safe_dyser.audio import load_audio

SR = 16_000
SEGMENT_LAYERS = (5, 6, 7, 8, 9)
FRAME_LAYERS = (9, 10, 11, 12)
SEGMENTS = 8


def load_wavlm(name: str):
    # transformers imports torchaudio when installed although WavLM does not use it;
    # hide it so systems that block its native library can still run this script.
    if "torchaudio" not in sys.modules:
        stub = types.ModuleType("torchaudio")
        stub.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
        sys.modules["torchaudio"] = stub
    from transformers import WavLMModel

    return WavLMModel.from_pretrained(name).eval()


def segment_tokens(hidden: tuple[torch.Tensor, ...]) -> torch.Tensor:
    layers = torch.stack([hidden[index][0] for index in SEGMENT_LAYERS])  # [5, T, 768]
    bounds = np.linspace(0, layers.shape[1], SEGMENTS + 1).round().astype(int)
    return torch.stack(
        [layers[:, a:max(b, a + 1)].mean(dim=1) for a, b in zip(bounds[:-1], bounds[1:])], dim=1
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../ravdess"))
    parser.add_argument("--model", default="microsoft/wavlm-base-plus")
    parser.add_argument("--output-dir", type=Path, default=Path("cache"))
    parser.add_argument("--limit", type=int, default=0, help="Smoke test on the first N files; 0 means all")
    args = parser.parse_args()

    records = index_ravdess(args.data)
    if args.limit:
        records = records[: args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_wavlm(args.model).to(device)
    frames, segments = [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for record in tqdm(records, desc="WavLM"):
            raw, _ = librosa.load(record.path, sr=SR, mono=True)
            hidden = model(torch.from_numpy(raw)[None].to(device), output_hidden_states=True).hidden_states
            segments.append(segment_tokens(hidden).cpu().half())
            normalised = torch.from_numpy(load_audio(record.path, SR)).float()
            hidden = model(normalised[None].to(device), output_hidden_states=True).hidden_states
            frames.append(torch.stack([hidden[i][0] for i in FRAME_LAYERS]).mean(0).cpu().half())

    paths = [str(record.path) for record in records]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": args.model,
        "frames": frames,
        "paths": paths,
        "fine": torch.tensor([r.fine for r in records]),
        "coarse": torch.tensor([r.coarse for r in records]),
        "speaker": torch.tensor([r.speaker for r in records]),
    }, args.output_dir / "wavlm_top4_frames.pt")
    torch.save({
        "segments": torch.stack(segments),
        "metadata": {
            "manifest_hash": manifest_hash(paths), "model": args.model,
            "layers": SEGMENT_LAYERS, "segments": SEGMENTS,
            "seconds": time.perf_counter() - started,
        },
    }, args.output_dir / "wavlm_segments_layers5_9_v1.pt")
    print(f"Saved WavLM caches for {len(records)} files to {args.output_dir}")


if __name__ == "__main__":
    main()
