"""Build the lightweight mathematical-feature cache once for all experiments."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dynafuse.protocol import index_ravdess
from safe_dyser.audio import load_audio
from safe_dyser.features import (
    FAMILY_SPECS,
    FAN_CHIRP_FEATURE_NAMES,
    FAN_CHIRP_RELIABILITY_NAMES,
    extract_feature_bank,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../ravdess"))
    parser.add_argument("--ssl-cache", type=Path, default=Path("cache/wavlm_top4_frames.pt"))
    parser.add_argument("--output", type=Path, default=Path("cache/safe_dynamics_stfcd.pt"))
    parser.add_argument("--families", default="rqa,fan_chirp")
    parser.add_argument("--limit", type=int, default=0, help="Smoke test on the first N files; 0 means all")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--segments", type=int, default=1)
    parser.add_argument("--context-seconds", type=float, default=1.28)
    return parser.parse_args()


def extract_one(job: tuple[Path, tuple[str, ...], int, float]):
    """Top-level worker function so Windows spawn can pickle it."""
    path, families, segments, context_seconds = job
    waveform = load_audio(path)
    if segments == 1:
        return extract_feature_bank(waveform, 16_000, families)
    context = max(1024, int(round(context_seconds * 16_000)))
    pad = context // 2
    padded = np.pad(waveform, (pad, pad), mode="reflect")
    centers = np.linspace(0, max(0, len(waveform) - 1), segments).round().astype(int) + pad
    local_banks = [
        extract_feature_bank(
            padded[center - context // 2:center - context // 2 + context],
            16_000,
            families,
        )
        for center in centers
    ]
    return {
        name: type(local_banks[0][name])(
            np.stack([bank[name].values for bank in local_banks]),
            np.stack([bank[name].reliability for bank in local_banks]),
        )
        for name in families
    }


def main() -> None:
    args = parse_args()
    families = tuple(name.strip() for name in args.families.split(",") if name.strip())
    unknown = set(families) - set(FAMILY_SPECS)
    if unknown:
        raise ValueError(f"Unknown feature families: {sorted(unknown)}")
    records = index_ravdess(args.data)
    if args.limit:
        records = records[: args.limit]
    ssl_cache = torch.load(args.ssl_cache, map_location="cpu", weights_only=False)
    expected = [str(record.path) for record in records]
    if ssl_cache["paths"][: len(expected)] != expected:
        raise RuntimeError("Dataset order differs from WavLM cache; rebuild caches from the same --data root")

    values = {name: [] for name in families}
    reliability = {name: [] for name in families}
    started = time.perf_counter()
    executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    jobs = [
        (record.path, families, args.segments, args.context_seconds)
        for record in records
    ]
    banks = map(extract_one, jobs) if executor is None else executor.map(
        extract_one, jobs, chunksize=2
    )
    try:
        for index, bank in enumerate(banks, 1):
            for name, result in bank.items():
                values[name].append(result.values)
                reliability[name].append(result.reliability)
            if index == 1 or index % 25 == 0 or index == len(records):
                elapsed = time.perf_counter() - started
                eta = elapsed / index * (len(records) - index)
                print(f"features {index:4d}/{len(records)} elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m", flush=True)
    finally:
        if executor is not None:
            executor.shutdown()

    payload = {
        "feature_version": "stfcd-v1" if args.segments == 1 else "stfcd-segment-v1",
        "segments": args.segments,
        "context_seconds": args.context_seconds,
        "paths": expected,
        "features": {name: torch.from_numpy(np.stack(rows)).float() for name, rows in values.items()},
        "reliability": {
            name: torch.from_numpy(np.stack(rows)).float() for name, rows in reliability.items()
        },
        "specs": {
            name: {"feature_dim": spec.feature_dim, "reliability_dim": spec.reliability_dim}
            for name, spec in FAMILY_SPECS.items() if name in families
        },
        "feature_names": {"fan_chirp": FAN_CHIRP_FEATURE_NAMES} if "fan_chirp" in families else {},
        "reliability_names": (
            {"fan_chirp": FAN_CHIRP_RELIABILITY_NAMES} if "fan_chirp" in families else {}
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved {args.output} ({time.perf_counter() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
