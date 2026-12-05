"""Train the two deployable STFCD-RPMU-SER members (global + segmental) from the caches.

Uses the exact training loop of run_safe_dyser.py with the README's final configuration.
All 24 actors are used; a stratified 15% inner split drives early stopping only.

  python webapp/train_deploy.py --cache cache --output webapp/models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root
import run_safe_dyser as rsd  # noqa: E402

FAMILIES = ["rqa", "fan_chirp"]
MEMBERS = {"global": "safe_dynamics_stfcd.pt", "segmental": "safe_dynamics_stfcd_segment8.pt"}


def robust_location_scale(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Identical to run_safe_dyser.make_loaders' normalisation."""
    if values.ndim > 2:
        values = values.reshape(-1, values.shape[-1])
    median = values.median(dim=0).values
    q25 = torch.quantile(values, 0.25, dim=0)
    q75 = torch.quantile(values, 0.75, dim=0)
    iqr = q75 - q25
    mad = (values - median).abs().median(dim=0).values * 1.4826
    scale = torch.where(iqr > 1e-5, iqr, mad).clamp_min(1e-5)
    return median, scale


def config(output: Path, protocol: str, epochs: int) -> argparse.Namespace:
    return argparse.Namespace(
        protocol=protocol, mode="safe", families=list(FAMILIES), epochs=epochs,
        no_early_stopping=False, minimum_epochs=20, patience=12, min_delta=1e-3,
        batch_size=24, model_dim=192, family_dim=32, temporal_encoder="conformer",
        temporal_layers=1, acoustic_encoder="cnn", routing="rpmu", route_loss_weight=0.1,
        utility_temperature=0.25, routing_warmup_epochs=5, reliability_aggregation="fixed",
        coarse_loss_weight=0.0, consistency_loss_weight=0.0, dropout=0.2, learning_rate=3e-4,
        min_learning_rate=1e-6, lr_factor=0.5, lr_patience=4, weight_decay=1e-3,
        time_mask_probability=0.5, time_mask_fraction=0.08, family_dropout=0.08,
        save_checkpoints=True, seed=42, output=output, ssl_layer_count=5,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--members", default="global,segmental")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    labels_cache = torch.load(args.cache / "wavlm_top4_frames.pt", map_location="cpu", weights_only=True)
    layers = torch.load(args.cache / "wavlm_segments_layers5_9_v1.pt", map_location="cpu", weights_only=True)
    ssl_cache = {
        "frames": layers["segments"],
        "fine": labels_cache["fine"], "coarse": labels_cache["coarse"],
        "speaker": labels_cache["speaker"], "paths": labels_cache["paths"],
    }
    del labels_cache
    mfcc_cache = torch.load(args.cache / "acoustic_trajectory_frames.pt", map_location="cpu", weights_only=True)
    labels = ssl_cache["fine"].numpy()
    inner = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train, validation = next(inner.split(np.arange(len(labels)), labels))
    split = rsd.Split(train, validation, validation)
    device = torch.device("cpu")

    for member in [m.strip() for m in args.members.split(",") if m.strip()]:
        feature_cache = torch.load(args.cache / MEMBERS[member], map_location="cpu", weights_only=True)
        run = config(args.output, f"deploy-{member}", args.epochs)
        print(f"== training {member} member on {len(train)} utterances "
              f"(validation {len(validation)})", flush=True)
        result = rsd.train_fold(run, ssl_cache, feature_cache, mfcc_cache, split, 0, device)
        checkpoint = args.output / f"deploy-{member}_safe_fold1_seed42.pt"
        stats = {}
        for name in FAMILIES:
            f_loc, f_scale = robust_location_scale(feature_cache["features"][name][train])
            r_loc, r_scale = robust_location_scale(feature_cache["reliability"][name][train])
            stats[name] = {"f_loc": f_loc, "f_scale": f_scale, "r_loc": r_loc, "r_scale": r_scale}
        bundle = {
            "state_dict": torch.load(checkpoint, map_location="cpu", weights_only=True),
            "stats": stats,
            "member": member,
            "segments": int(feature_cache.get("segments", 1)),
            "context_seconds": float(feature_cache.get("context_seconds", 1.28)),
            "config": {k: v for k, v in vars(run).items() if k != "output"},
            "validation": result["metrics"], "best_epoch": result["best_epoch"],
            "mfcc_dim": int(mfcc_cache["feature_dim"]),
        }
        torch.save(bundle, args.output / f"{member}.pt")
        checkpoint.unlink()
        print(f"== {member}: validation {json.dumps(result['metrics'])} best_epoch={result['best_epoch']}",
              flush=True)


if __name__ == "__main__":
    main()
