"""Train SAFE-DySER and its matched ablations on cached RAVDESS features.

Examples:
  python run_safe_dyser.py --protocol stratified5 --mode safe --families fan_chirp
  python run_safe_dyser.py --protocol actor6 --fold 0 --mode acoustic
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import t
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from dynafuse.protocol import index_ravdess, nested_actor_folds
from safe_dyser.features import FAMILY_SPECS
from safe_dyser.model import SafeDySER


LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def manifest_hash(paths: list[str]) -> str:
    digest = hashlib.sha256()
    for item in paths:
        path = Path(item)
        stat = path.stat()
        digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def split_description(split: Split, ssl_cache: dict) -> dict[str, dict[str, object]]:
    speakers = torch.as_tensor(ssl_cache["speaker"]).cpu().numpy()
    labels = torch.as_tensor(ssl_cache["fine"]).cpu().numpy()

    def describe(indices: np.ndarray) -> dict[str, object]:
        return {
            "utterances": int(len(indices)),
            "actors": sorted((np.unique(speakers[indices]) + 1).astype(int).tolist()),
            "class_counts": np.bincount(labels[indices], minlength=8).astype(int).tolist(),
        }

    return {
        "train": describe(split.train),
        "validation": describe(split.validation),
        "test": describe(split.test),
    }


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


class SafeDataset(Dataset):
    def __init__(
        self, ssl_cache, feature_cache, indices, families, statistics,
        augment=False, mfcc_cache=None,
    ):
        self.ssl = ssl_cache
        self.feature_cache = feature_cache
        self.indices = np.asarray(indices)
        self.families = families
        self.statistics = statistics
        self.augment = augment
        self.mfcc_cache = mfcc_cache

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        features, reliability, reliability_prior = {}, {}, {}
        for name in self.families:
            f_mean, f_std, r_mean, r_std = self.statistics[name]
            features[name] = (self.feature_cache["features"][name][index] - f_mean) / f_std
            raw_reliability = self.feature_cache["reliability"][name][index]
            reliability[name] = (raw_reliability - r_mean) / r_std
            # Geometric mean: a family is trustworthy only when all of its
            # extraction-support diagnostics are present.
            clipped = raw_reliability.clamp(0.0, 1.0)
            # Preserve individual physical diagnostics. The model combines
            # them with positive, normalized weights, retaining monotonicity.
            reliability_prior[name] = clipped
        frames = self.ssl["frames"][index].float()
        if self.augment:
            frames = frames + 0.005 * torch.randn_like(frames)
        mfcc = None if self.mfcc_cache is None else self.mfcc_cache["frames"][index].float()
        return (
            frames, mfcc, features, reliability, reliability_prior, self.ssl["fine"][index],
            self.ssl["coarse"][index], torch.tensor(index),
        )


def collate(batch):
    frames, mfcc, features, reliability, reliability_prior, labels, coarse, indices = zip(*batch)
    if frames[0].ndim == 3:
        # Layer-resolved cached WavLM: [layers, temporal segments, dimension].
        if any(frame.shape != frames[0].shape for frame in frames):
            raise ValueError("Layer-resolved SSL cache must use fixed-size segment tensors")
        padded = torch.stack(frames)
        mask = torch.ones(len(frames), frames[0].shape[1], dtype=torch.bool)
    else:
        padded = torch.zeros(len(frames), max(len(row) for row in frames), frames[0].shape[-1])
        mask = torch.zeros(padded.shape[:2], dtype=torch.bool)
        for row, frame in enumerate(frames):
            padded[row, : len(frame)] = frame
            mask[row, : len(frame)] = True
    names = features[0].keys()
    feature_batch = {name: torch.stack([item[name] for item in features]) for name in names}
    reliability_batch = {name: torch.stack([item[name] for item in reliability]) for name in names}
    prior_batch = {name: torch.stack([item[name] for item in reliability_prior]) for name in names}
    if mfcc[0] is None:
        mfcc_padded = None
        mfcc_mask = None
    else:
        mfcc_padded = torch.zeros(
            len(mfcc), max(len(row) for row in mfcc), mfcc[0].shape[-1]
        )
        mfcc_mask = torch.zeros(mfcc_padded.shape[:2], dtype=torch.bool)
        for row, sequence in enumerate(mfcc):
            mfcc_padded[row, : len(sequence)] = sequence
            mfcc_mask[row, : len(sequence)] = True
    return (
        padded, mfcc_padded, feature_batch, reliability_batch, prior_batch, mask, mfcc_mask,
        torch.stack(labels), torch.stack(coarse), torch.stack(indices),
    )


def make_loaders(ssl_cache, feature_cache, split, families, batch_size, mfcc_cache=None):
    def robust_location_scale(values):
        if values.ndim > 2:
            values = values.reshape(-1, values.shape[-1])
        median = values.median(dim=0).values
        q25 = torch.quantile(values, 0.25, dim=0)
        q75 = torch.quantile(values, 0.75, dim=0)
        iqr = q75 - q25
        mad = (values - median).abs().median(dim=0).values * 1.4826
        scale = torch.where(iqr > 1e-5, iqr, mad).clamp_min(1e-5)
        return median, scale

    stats = {}
    for name in families:
        train_f = feature_cache["features"][name][split.train]
        train_r = feature_cache["reliability"][name][split.train]
        f_location, f_scale = robust_location_scale(train_f)
        r_location, r_scale = robust_location_scale(train_r)
        stats[name] = (
            f_location, f_scale,
            r_location, r_scale,
        )
    datasets = {
        "train": SafeDataset(
            ssl_cache, feature_cache, split.train, families, stats, True, mfcc_cache
        ),
        "validation": SafeDataset(
            ssl_cache, feature_cache, split.validation, families, stats, False, mfcc_cache
        ),
        "test": SafeDataset(
            ssl_cache, feature_cache, split.test, families, stats, False, mfcc_cache
        ),
    }
    labels = ssl_cache["fine"][split.train].numpy()
    counts = np.bincount(labels, minlength=8)
    weights = torch.tensor(1.0 / counts[labels], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return {
        "train": DataLoader(datasets["train"], batch_size=batch_size, sampler=sampler, collate_fn=collate),
        "validation": DataLoader(datasets["validation"], batch_size=batch_size, collate_fn=collate),
        "test": DataLoader(datasets["test"], batch_size=batch_size, collate_fn=collate),
    }


def to_device(mapping, device):
    return {name: value.to(device) for name, value in mapping.items()}


def apply_time_mask(frames, mask, probability: float, maximum_fraction: float):
    """Mask one short contiguous region per selected training utterance."""
    if probability <= 0 or maximum_fraction <= 0:
        return frames
    frames = frames.clone()
    for row in range(len(frames)):
        if torch.rand((), device=frames.device) >= probability:
            continue
        valid = int(mask[row].sum())
        maximum = max(1, int(valid * maximum_fraction))
        width = int(torch.randint(1, maximum + 1, (), device=frames.device))
        start = int(torch.randint(0, max(1, valid - width + 1), (), device=frames.device))
        frames[row, start : start + width] = 0
    return frames


def apply_family_dropout(features, reliability, reliability_prior, probability: float):
    """Drop complete feature families during training to discourage shortcuts."""
    if probability <= 0:
        return features, reliability, reliability_prior
    output_features, output_reliability, output_prior = {}, {}, {}
    for name in features:
        mask_shape = (len(features[name]),) + (1,) * (features[name].ndim - 1)
        keep = (torch.rand(mask_shape, device=features[name].device) >= probability).to(
            features[name].dtype
        )
        output_features[name] = features[name] * keep
        output_reliability[name] = reliability[name] * keep
        output_prior[name] = reliability_prior[name] * keep
    return output_features, output_reliability, output_prior


@torch.inference_mode()
def evaluate(model, loader, device, include_rows=False):
    model.eval()
    targets, predictions, rows, gates = [], [], [], {name: [] for name in model.families}
    mfcc_gates = []
    for frames, mfcc, features, reliability, prior, mask, mfcc_mask, labels, _, indices in loader:
        output = model(
            frames.to(device), to_device(features, device), to_device(reliability, device),
            mask.to(device),
            None if mfcc is None else mfcc.to(device),
            None if mfcc_mask is None else mfcc_mask.to(device),
            to_device(prior, device),
        )
        predicted = output.logits.argmax(1).cpu()
        probabilities = output.logits.softmax(1).cpu()
        targets.extend(labels.tolist())
        predictions.extend(predicted.tolist())
        for name, values in output.family_gates.items():
            gates[name].extend(values.squeeze(-1).cpu().tolist())
        if output.mfcc_gate is not None:
            mfcc_gates.extend(output.mfcc_gate.squeeze(-1).cpu().tolist())
        if include_rows:
            rows.extend({
                "index": int(index), "target": int(target), "prediction": int(prediction),
                "probabilities": probability.tolist(),
            } for index, target, prediction, probability in zip(indices, labels, predicted, probabilities))
    metrics = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "uar": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }
    gate_summary = {name: float(np.mean(value)) for name, value in gates.items() if value}
    if mfcc_gates:
        gate_summary["mfcc"] = float(np.mean(mfcc_gates))
    return metrics, rows, gate_summary


def train_fold(args, ssl_cache, feature_cache, mfcc_cache, split, fold_id, device):
    seed_everything(args.seed + fold_id)
    loaders = make_loaders(
        ssl_cache, feature_cache, split, args.families, args.batch_size, mfcc_cache
    )
    model = SafeDySER(
        speech_dim=ssl_cache["frames"][0].shape[-1], families=args.families,
        model_dim=args.model_dim, family_dim=args.family_dim, dropout=args.dropout, mode=args.mode,
        temporal_encoder=args.temporal_encoder,
        temporal_layers=args.temporal_layers,
        mfcc_dim=0 if mfcc_cache is None else mfcc_cache["feature_dim"],
        acoustic_encoder=args.acoustic_encoder,
        routing=args.routing,
        ssl_layer_count=args.ssl_layer_count,
        reliability_aggregation=args.reliability_aggregation,
    ).to(device)
    protected_names = {"residual_alpha", "mfcc_alpha"}
    ordinary = [
        parameter for name, parameter in model.named_parameters()
        if name not in protected_names
    ]
    parameter_groups = [{"params": ordinary, "lr": args.learning_rate}]
    if model.residual_alpha.numel():
        parameter_groups.append({
            "params": [model.residual_alpha],
            "lr": 10 * args.learning_rate,
            "weight_decay": 0.0,
        })
    if model.mfcc_alpha is not None:
        parameter_groups.append({
            "params": [model.mfcc_alpha],
            "lr": 10 * args.learning_rate,
            "weight_decay": 0.0,
        })
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.lr_factor,
        patience=args.lr_patience,
        threshold=args.min_delta,
        min_lr=args.min_learning_rate,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_uar, best_state, best_epoch, stale = -1.0, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for frames, mfcc, features, reliability, prior, mask, mfcc_mask, labels, coarse, _ in loaders["train"]:
            frames = frames.to(device)
            mask = mask.to(device)
            features = to_device(features, device)
            reliability = to_device(reliability, device)
            prior = to_device(prior, device)
            if mfcc is not None:
                mfcc = mfcc.to(device)
                mfcc_mask = mfcc_mask.to(device)
            frames = apply_time_mask(frames, mask, args.time_mask_probability, args.time_mask_fraction)
            features, reliability, prior = apply_family_dropout(
                features, reliability, prior, args.family_dropout
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                output = model(
                    frames, features, reliability, mask, mfcc, mfcc_mask, prior,
                )
                fine_loss = F.cross_entropy(output.logits, labels.to(device), label_smoothing=0.05)
                coarse_loss = F.cross_entropy(
                    output.coarse_logits, coarse.to(device), label_smoothing=0.05
                )
                consistency = F.mse_loss(
                    output.coarse_logits.softmax(dim=-1), output.implied_coarse_probs
                )
                route_loss = fine_loss.new_zeros(())
                if args.routing == "rpmu" and output.leave_one_out_logits:
                    full_utility_loss = F.cross_entropy(
                        output.leave_one_out_logits["__full__"], labels.to(device),
                        reduction="none",
                    )
                    route_terms = []
                    for name in model.families:
                        without_logits = output.leave_one_out_logits[name]
                        if without_logits.ndim == 3:
                            expanded_labels = labels.to(device).unsqueeze(1).expand(
                                -1, without_logits.shape[1]
                            )
                            without_loss = F.cross_entropy(
                                without_logits.reshape(-1, without_logits.shape[-1]),
                                expanded_labels.reshape(-1), reduction="none",
                            ).reshape(without_logits.shape[:2])
                            comparison_loss = full_utility_loss.unsqueeze(1)
                        else:
                            without_loss = F.cross_entropy(
                                without_logits, labels.to(device), reduction="none",
                            )
                            comparison_loss = full_utility_loss
                        utility_target = torch.sigmoid(
                            (without_loss - comparison_loss) / args.utility_temperature
                        ).detach().unsqueeze(-1)
                        # Probability-form BCE is intentionally evaluated in
                        # FP32 because PyTorch rejects it under CUDA autocast.
                        with torch.autocast(device_type=device.type, enabled=False):
                            route_terms.append(F.binary_cross_entropy(
                                output.family_compatibility[name].float(),
                                utility_target.float(),
                            ))
                    route_loss = torch.stack(route_terms).mean()
                route_weight = (
                    0.0 if epoch <= args.routing_warmup_epochs
                    else args.route_loss_weight * min(
                        1.0, (epoch - args.routing_warmup_epochs) / 5.0
                    )
                )
                loss = (
                    fine_loss
                    + args.coarse_loss_weight * coarse_loss
                    + args.consistency_loss_weight * consistency
                    + route_weight * route_loss
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
        validation, _, _ = evaluate(model, loaders["validation"], device)
        scheduler.step(validation["uar"])
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            alpha = {
                name: round(float(value), 3)
                for name, value in zip(
                    model.families,
                    torch.tanh(model.residual_alpha).detach().cpu().tolist(),
                )
            }
            print(
                f"fold={fold_id + 1} epoch={epoch:02d}/{args.epochs} loss={loss_sum/len(loaders['train']):.4f} "
                f"val_acc={validation['accuracy']:.4f} val_uar={validation['uar']:.4f} alpha={alpha}", flush=True,
            )
        if args.no_early_stopping:
            if epoch == args.epochs:
                best_uar = validation["uar"]
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                best_epoch = epoch
        elif validation["uar"] > best_uar + args.min_delta:
            best_uar = validation["uar"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if epoch >= args.minimum_epochs and stale >= args.patience:
                print(
                    f"fold={fold_id + 1} early_stop epoch={epoch} "
                    f"best_epoch={best_epoch} best_val_uar={best_uar:.4f}",
                    flush=True,
                )
                break

    model.load_state_dict(best_state)
    metrics, rows, gates = evaluate(model, loaders["test"], device, include_rows=True)
    if args.save_checkpoints:
        checkpoint = args.output / f"{args.protocol}_{args.mode}_fold{fold_id + 1}_seed{args.seed + fold_id}.pt"
        torch.save(best_state, checkpoint)
    return {
        "fold": fold_id + 1, "seed": args.seed + fold_id, "metrics": metrics,
        "best_epoch": best_epoch, "best_validation_uar": best_uar,
        "family_gates": gates,
        "residual_scales": {
            name: float(value)
            for name, value in zip(
                model.families,
                torch.tanh(model.residual_alpha).detach().cpu().tolist(),
            )
        },
        "mfcc_scale": (
            None if model.mfcc_alpha is None
            else float(torch.tanh(model.mfcc_alpha).detach().cpu())
        ),
        "ssl_layer_weights": (
            None if model.ssl_layer_logits is None
            else model.ssl_layer_logits.softmax(0).detach().cpu().tolist()
        ),
        "reliability_weights": {
            name: model.reliability_weight_logits[name].softmax(0).detach().cpu().tolist()
            for name in model.families
        },
        "split": split_description(split, ssl_cache),
        "train_size": len(split.train), "validation_size": len(split.validation), "test_size": len(split.test),
        "predictions": rows,
    }


def interval(values):
    array = np.asarray(values, dtype=np.float64)
    half = 0.0 if len(array) < 2 else float(t.ppf(0.975, len(array)-1) * array.std(ddof=1) / np.sqrt(len(array)))
    return {"mean": float(array.mean()), "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "ci95_low": float(array.mean()-half), "ci95_high": float(array.mean()+half)}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../ravdess"))
    parser.add_argument("--ssl-cache", type=Path, default=Path("cache/wavlm_top4_frames.pt"))
    parser.add_argument(
        "--ssl-layer-cache", type=Path, default=None,
        help="Optional cache containing [sample, layer, segment, dim] under 'segments'",
    )
    parser.add_argument("--feature-cache", type=Path, default=Path("cache/safe_dynamics_stfcd.pt"))
    parser.add_argument("--mfcc-cache", type=Path, default=Path("cache/mfcc_delta_frames.pt"))
    parser.add_argument("--use-mfcc", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/safe_dyser_earlystop"))
    parser.add_argument("--protocol", choices=("stratified5", "actor6"), default="stratified5")
    parser.add_argument("--fold", type=int, default=-1, help="-1 runs every fold")
    parser.add_argument("--mode", choices=sorted(SafeDySER.VALID_MODES), default="safe")
    parser.add_argument("--families", default="fan_chirp")
    parser.add_argument("--epochs", type=int, default=80, help="Maximum epochs; early stopping normally ends sooner")
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Train every requested epoch and evaluate the final-epoch checkpoint",
    )
    parser.add_argument("--minimum-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=1e-3)
    parser.add_argument("--inner-validation-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--model-dim", type=int, default=192)
    parser.add_argument("--family-dim", type=int, default=32)
    parser.add_argument("--temporal-encoder", choices=("transformer", "conformer"), default="conformer")
    parser.add_argument("--temporal-layers", type=int, default=1)
    parser.add_argument("--acoustic-encoder", choices=("conformer", "cnn"), default="conformer")
    parser.add_argument("--routing", choices=("standard", "rpmu"), default="standard")
    parser.add_argument("--route-loss-weight", type=float, default=0.1)
    parser.add_argument("--utility-temperature", type=float, default=0.25)
    parser.add_argument("--routing-warmup-epochs", type=int, default=5)
    parser.add_argument(
        "--reliability-aggregation", choices=("fixed", "monotonic"), default="monotonic"
    )
    parser.add_argument("--coarse-loss-weight", type=float, default=0.0)
    parser.add_argument("--consistency-loss-weight", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--time-mask-probability", type=float, default=0.5)
    parser.add_argument("--time-mask-fraction", type=float, default=0.08)
    parser.add_argument("--family-dropout", type=float, default=0.08)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.families = list(FAMILY_SPECS) if args.families == "all" else [x.strip() for x in args.families.split(",") if x.strip()]
    if args.mode == "acoustic":
        args.families = []
    unknown = set(args.families) - set(FAMILY_SPECS)
    if unknown:
        parser.error(f"unknown families: {sorted(unknown)}")
    return args


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = index_ravdess(args.data)
    ssl_cache = torch.load(args.ssl_cache, map_location="cpu", weights_only=False)
    args.ssl_layer_count = 1
    ssl_layer_metadata = None
    if args.ssl_layer_cache is not None:
        layer_cache = torch.load(args.ssl_layer_cache, map_location="cpu", weights_only=False)
        segments = layer_cache.get("segments")
        if segments is None or segments.ndim != 4 or len(segments) != len(records):
            raise RuntimeError("--ssl-layer-cache must contain [sample, layer, segment, dim] 'segments'")
        if segments.shape[-1] != ssl_cache["frames"][0].shape[-1]:
            raise RuntimeError("SSL layer-cache dimension does not match the indexed WavLM cache")
        cached_hash = layer_cache.get("metadata", {}).get("manifest_hash")
        current_hash = manifest_hash([str(record.path) for record in records])
        if cached_hash is not None and cached_hash != current_hash:
            raise RuntimeError("SSL layer-cache manifest differs from the current RAVDESS files")
        ssl_cache["frames"] = segments
        args.ssl_layer_count = int(segments.shape[1])
        ssl_layer_metadata = layer_cache.get("metadata", {})
    feature_cache = torch.load(args.feature_cache, map_location="cpu", weights_only=False)
    mfcc_cache = None
    if args.use_mfcc:
        mfcc_cache = torch.load(args.mfcc_cache, map_location="cpu", weights_only=False)
    paths = [str(record.path) for record in records]
    if ssl_cache["paths"] != paths or feature_cache["paths"] != paths:
        raise RuntimeError("Record paths/order do not match both caches")
    if mfcc_cache is not None:
        if mfcc_cache.get("version") not in {"mfcc-delta-v1", "acoustic-trajectory-v1"}:
            raise RuntimeError(
                "--use-mfcc requires an mfcc-delta-v1 or acoustic-trajectory-v1 cache"
            )
        if mfcc_cache["paths"] != paths:
            raise RuntimeError("Record paths/order do not match MFCC cache")
    if "fan_chirp" in args.families and feature_cache.get("feature_version") not in {
        "stfcd-v1", "stfcd-segment-v1"
    }:
        raise RuntimeError("The selected fan_chirp family requires an STFCD feature cache")
    for name in args.families:
        expected = FAMILY_SPECS[name]
        cached = feature_cache.get("specs", {}).get(name)
        required = {
            "feature_dim": expected.feature_dim,
            "reliability_dim": expected.reliability_dim,
        }
        if cached != required:
            raise RuntimeError(
                f"Feature cache spec mismatch for {name!r}: expected {required}, got {cached}. "
                "Rebuild it with build_safe_feature_cache.py."
            )
    labels = np.asarray([record.fine for record in records])
    if args.protocol == "stratified5":
        cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
        splits = []
        for fold_id, (development, test) in enumerate(cv.split(np.arange(len(labels)), labels)):
            inner = StratifiedShuffleSplit(
                n_splits=1,
                test_size=args.inner_validation_fraction,
                random_state=args.seed + fold_id + 1,
            )
            relative_train, relative_validation = next(
                inner.split(development, labels[development])
            )
            splits.append(
                Split(
                    development[relative_train],
                    development[relative_validation],
                    test,
                )
            )
    else:
        splits = [Split(fold.train, fold.validation, fold.test) for fold in nested_actor_folds(records)]
    selected = range(len(splits)) if args.fold < 0 else [args.fold]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} protocol={args.protocol} mode={args.mode} families={args.families}", flush=True)
    results = [
        train_fold(args, ssl_cache, feature_cache, mfcc_cache, splits[i], i, device)
        for i in selected
    ]
    targets = [row["target"] for result in results for row in result["predictions"]]
    predictions = [row["prediction"] for result in results for row in result["predictions"]]
    summary = {
        "method": "STFCD-RPMU-SER", "protocol": args.protocol, "mode": args.mode, "families": args.families,
        "temporal_encoder": args.temporal_encoder,
        "temporal_layers": args.temporal_layers,
        "acoustic_encoder": args.acoustic_encoder,
        "routing": args.routing,
        "route_loss_weight": args.route_loss_weight,
        "utility_temperature": args.utility_temperature,
        "routing_warmup_epochs": args.routing_warmup_epochs,
        "reliability_aggregation": args.reliability_aggregation,
        "coarse_loss_weight": args.coarse_loss_weight,
        "consistency_loss_weight": args.consistency_loss_weight,
        "ssl_layer_mixture": ssl_layer_metadata,
        "acoustic_trajectory": None if mfcc_cache is None else {
            "version": mfcc_cache.get("version"),
            "feature_dim": mfcc_cache.get("feature_dim"),
            "feature_names": mfcc_cache.get("feature_names"),
            "configuration": mfcc_cache.get("configuration"),
        },
        "early_stopping": {
            "enabled": not args.no_early_stopping,
            "maximum_epochs": args.epochs,
            "minimum_epochs": args.minimum_epochs,
            "patience": args.patience,
            "selection_metric": "final epoch" if args.no_early_stopping else "inner-validation UAR",
            "outer_test_used_for_selection": False,
        },
        "fold_results": results,
        **{name: interval([result["metrics"][name] for result in results]) for name in ("accuracy", "uar", "macro_f1")},
        "pooled": {
            "accuracy": float(accuracy_score(targets, predictions)),
            "uar": float(recall_score(targets, predictions, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(targets, predictions, labels=range(8)).tolist(),
            "per_class_recall": dict(zip(LABELS, map(float, recall_score(targets, predictions, labels=range(8), average=None, zero_division=0)))),
        },
        "parameters": sum(parameter.numel() for parameter in SafeDySER(
            ssl_cache["frames"][0].shape[-1], args.families, args.model_dim, args.family_dim,
            dropout=args.dropout, mode=args.mode,
            temporal_encoder=args.temporal_encoder,
            temporal_layers=args.temporal_layers,
            mfcc_dim=0 if mfcc_cache is None else mfcc_cache["feature_dim"],
            acoustic_encoder=args.acoustic_encoder,
            routing=args.routing,
            ssl_layer_count=args.ssl_layer_count,
            reliability_aggregation=args.reliability_aggregation,
        ).parameters()),
    }
    stem = (
        f"{args.protocol}_{args.mode}_{'-'.join(args.families) or 'none'}_"
        f"{args.temporal_encoder}{'-mfcc' if args.use_mfcc else ''}_"
        f"{args.acoustic_encoder}-{args.routing}_seed{args.seed}"
    )
    destination = args.output / f"{stem}.json"
    destination.write_text(json.dumps(summary, indent=2))
    print("FINAL", json.dumps({k: summary[k] for k in ("accuracy", "uar", "macro_f1", "pooled")}, indent=2), flush=True)
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
