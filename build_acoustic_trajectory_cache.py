"""Build the frame-level acoustic trajectory cache for STFCD-RPMU-SER.

The cache is label-free and utterance-normalized.  It combines MFCC dynamics
with prosodic, excitation-quality, and formant trajectories at a common hop.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm.auto import tqdm

from dynafuse.protocol import index_ravdess
from safe_dyser.audio import load_audio


EPS = 1e-8
SR = 16_000
HOP = 320
N_FFT = 512
WIN = 400


def align(values: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(values) == length:
        return values
    if len(values) == 0:
        return np.zeros(length, dtype=np.float64)
    return np.interp(
        np.linspace(0.0, 1.0, length),
        np.linspace(0.0, 1.0, len(values)),
        values,
    )


def fill_finite(values: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    if not valid.any():
        return np.full_like(values, fallback)
    indices = np.arange(len(values))
    return np.interp(indices, indices[valid], values[valid])


def robust_relative(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    use = np.isfinite(values) if valid is None else (np.isfinite(values) & valid)
    if not use.any():
        return np.zeros_like(values)
    center = np.median(values[use])
    scale = 1.4826 * np.median(np.abs(values[use] - center))
    if scale < 1e-5:
        scale = np.std(values[use])
    return (fill_finite(values, center) - center) / max(float(scale), 1e-5)


def cepstral_and_hnr(magnitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cpp, hnr = [], []
    low_q = max(1, int(SR / 500))
    high_q = min(N_FFT // 2, int(SR / 60))
    for spectrum in magnitude.T:
        cepstrum = np.fft.irfft(np.log(spectrum + EPS), n=N_FFT)
        region = cepstrum[low_q:high_q]
        cpp.append(float(region.max() - np.median(region)) if region.size else 0.0)
        autocorr = np.fft.irfft(np.square(spectrum), n=N_FFT)
        rho = float(np.max(autocorr[low_q:high_q]) / max(autocorr[0], EPS))
        rho = np.clip(rho, 1e-5, 1.0 - 1e-5)
        hnr.append(10.0 * np.log10(rho / (1.0 - rho)))
    return np.asarray(cpp), np.asarray(hnr)


def formant_track(y: np.ndarray, frame_count: int, stride: int = 3) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(y, (N_FFT // 2, N_FFT // 2))
    times = np.arange(0, frame_count, stride)
    sampled = np.full((len(times), 3), np.nan, dtype=np.float64)
    for row, frame_index in enumerate(times):
        start = frame_index * HOP
        frame = padded[start:start + WIN]
        if len(frame) < WIN or np.sqrt(np.mean(frame * frame)) < 1e-4:
            continue
        emphasized = np.append(frame[0], frame[1:] - 0.97 * frame[:-1]) * np.hamming(WIN)
        try:
            roots = np.roots(librosa.lpc(emphasized, order=12))
        except (FloatingPointError, np.linalg.LinAlgError):
            continue
        roots = roots[np.imag(roots) > 0]
        frequencies = np.angle(roots) * SR / (2.0 * np.pi)
        bandwidths = -0.5 * SR / np.pi * np.log(np.maximum(np.abs(roots), EPS))
        candidates = np.sort(frequencies[(frequencies > 90) & (frequencies < 4000) & (bandwidths < 500)])
        sampled[row, : min(3, len(candidates))] = candidates[:3]
    full = np.zeros((frame_count, 3), dtype=np.float64)
    validity = np.zeros((frame_count, 3), dtype=np.float64)
    frame_axis = np.arange(frame_count)
    for column in range(3):
        valid = np.isfinite(sampled[:, column])
        if valid.any():
            full[:, column] = np.interp(frame_axis, times[valid], sampled[valid, column])
            validity[:, column] = np.interp(frame_axis, times, valid.astype(float))
    return full, validity


def extract(path: Path) -> torch.Tensor:
    y = load_audio(path, SR)
    magnitude = np.abs(librosa.stft(y, n_fft=N_FFT, win_length=WIN, hop_length=HOP))
    frame_count = magnitude.shape[1]
    mfcc = librosa.feature.mfcc(
        y=y, sr=SR, n_mfcc=20, n_fft=N_FFT, win_length=WIN,
        hop_length=HOP, n_mels=64,
    )
    width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 else mfcc.shape[1] - 1)
    width = max(3, width)
    delta = librosa.feature.delta(mfcc, width=width, order=1, mode="nearest")
    delta2 = librosa.feature.delta(mfcc, width=width, order=2, mode="nearest")

    f0, voiced, voiced_probability = librosa.pyin(
        y, fmin=50, fmax=500, sr=SR, frame_length=1024, hop_length=HOP,
    )
    f0 = align(f0, frame_count)
    voiced = align(voiced.astype(float), frame_count) > 0.5
    voiced_probability = align(voiced_probability, frame_count)
    log_f0 = np.log(np.maximum(f0, EPS))
    relative_f0 = robust_relative(log_f0, voiced)
    delta_f0 = np.gradient(relative_f0)

    rms = align(librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0], frame_count)
    relative_rms = robust_relative(np.log(rms + EPS))
    normalized_spectrum = magnitude / np.maximum(magnitude.sum(axis=0, keepdims=True), EPS)
    flux = np.sqrt(np.sum(np.maximum(np.diff(normalized_spectrum, axis=1, prepend=normalized_spectrum[:, :1]), 0.0) ** 2, axis=0))
    cpp, hnr = cepstral_and_hnr(magnitude)
    formants, formant_validity = formant_track(y, frame_count)
    relative_formants = np.column_stack([
        robust_relative(formants[:, column], formant_validity[:, column] > 0.25)
        for column in range(3)
    ])

    trajectory = np.column_stack((
        mfcc.T, delta.T, delta2.T,
        relative_f0, delta_f0, voiced_probability,
        relative_rms, robust_relative(flux), robust_relative(cpp), robust_relative(hnr),
        relative_formants, formant_validity,
    ))
    return torch.from_numpy(np.nan_to_num(trajectory).astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../ravdess"))
    parser.add_argument("--ssl-cache", type=Path, default=Path("cache/wavlm_top4_frames.pt"))
    parser.add_argument("--output", type=Path, default=Path("cache/acoustic_trajectory_frames.pt"))
    args = parser.parse_args()
    records = index_ravdess(args.data)
    ssl = torch.load(args.ssl_cache, map_location="cpu", weights_only=False)
    paths = [str(record.path) for record in records]
    if ssl["paths"] != paths:
        raise RuntimeError("Dataset order differs from WavLM cache")
    frames = [extract(record.path) for record in tqdm(records, desc="Acoustic trajectories")]
    names = (
        [f"mfcc_{index + 1}" for index in range(20)]
        + [f"delta_mfcc_{index + 1}" for index in range(20)]
        + [f"delta2_mfcc_{index + 1}" for index in range(20)]
        + ["relative_log_f0", "delta_log_f0", "voiced_probability", "relative_log_rms",
           "spectral_flux", "cpp", "hnr", "relative_f1", "relative_f2", "relative_f3",
           "f1_validity", "f2_validity", "f3_validity"]
    )
    payload = {
        "version": "acoustic-trajectory-v1",
        "paths": paths,
        "frames": frames,
        "feature_dim": len(names),
        "feature_names": names,
        "configuration": {
            "sample_rate": SR, "n_fft": N_FFT, "win_length": WIN, "hop_length": HOP,
            "normalization": "utterance-robust-relative",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved {args.output}: samples={len(frames)} dim={len(names)}")


if __name__ == "__main__":
    main()
