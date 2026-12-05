"""Numerically stable, fixed-length nonlinear speech-dynamics descriptors.

The two families were selected before final evaluation from the repository's
exploratory ablation: an oscillator-energy proxy and RQA.  The implementation
below corrects two weaknesses of the exploratory code:

* derivatives use physical frame time and smoothing, rather than sample index;
* RQA uses fixed, documented radii and a Theiler window, so recurrence rate is
  informative and is not dominated by trivially adjacent trajectory points.

"Hamiltonian" is deliberately called an *inspired proxy*: an RMS envelope is
not a conservative mechanical system and no physical mass is being claimed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import librosa
import numpy as np
from scipy.signal import savgol_filter


EPS = 1e-8
HAMILTONIAN_DIM = 10
RQA_DIM = 15
DYNAMICS_DIM = HAMILTONIAN_DIM + RQA_DIM


@dataclass(frozen=True)
class DynamicsConfig:
    sample_rate: int = 16_000
    frame_length: int = 400       # 25 ms
    hop_length: int = 160         # 10 ms
    max_frames: int = 400
    embedding_dim: int = 3
    delay: int = 2
    theiler: int = 2
    min_line: int = 2
    recurrence_radii: tuple[float, ...] = (0.25, 0.50, 0.75)


def _finite(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _entropy_from_counts(values: Iterable[int]) -> float:
    counts = np.asarray(list(values), dtype=np.float64)
    if counts.size == 0 or counts.sum() <= 0:
        return 0.0
    _, frequencies = np.unique(counts, return_counts=True)
    p = frequencies / frequencies.sum()
    return float(-(p * np.log(p + EPS)).sum())


def _run_lengths(binary: np.ndarray) -> list[int]:
    padded = np.pad(np.asarray(binary, dtype=np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return (ends - starts).tolist()


def rms_envelope(y: np.ndarray, cfg: DynamicsConfig) -> np.ndarray:
    """Return a smoothed, robustly normalized RMS envelope."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size < cfg.frame_length:
        y = np.pad(y, (0, cfg.frame_length - y.size))
    env = librosa.feature.rms(
        y=y,
        frame_length=cfg.frame_length,
        hop_length=cfg.hop_length,
        center=True,
    )[0].astype(np.float64)
    if env.size > cfg.max_frames:
        indices = np.linspace(0, env.size - 1, cfg.max_frames).round().astype(int)
        env = env[indices]
    if env.size >= 7:
        window = min(11, env.size if env.size % 2 else env.size - 1)
        if window >= 5:
            env = savgol_filter(env, window_length=window, polyorder=2, mode="interp")
    median = np.median(env)
    mad = np.median(np.abs(env - median))
    scale = max(1.4826 * mad, np.std(env), EPS)
    return (env - median) / scale


def _dominant_modulation_frequency(x: np.ndarray, frame_rate: float) -> float:
    """Dominant non-DC envelope modulation frequency in rad/s."""
    if x.size < 4:
        return 2.0 * np.pi
    spectrum = np.abs(np.fft.rfft(x - x.mean())) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / frame_rate)
    valid = (freqs >= 0.5) & (freqs <= min(12.0, frame_rate / 2.0))
    if not valid.any() or spectrum[valid].sum() <= EPS:
        return 2.0 * np.pi
    dominant_hz = freqs[valid][np.argmax(spectrum[valid])]
    return float(2.0 * np.pi * dominant_hz)


def oscillator_energy_features(envelope: np.ndarray, cfg: DynamicsConfig) -> np.ndarray:
    """Ten scale-normalized descriptors of an oscillator-energy proxy."""
    q = np.asarray(envelope, dtype=np.float64)
    if q.size < 5:
        return np.zeros(HAMILTONIAN_DIM, dtype=np.float32)
    dt = cfg.hop_length / cfg.sample_rate
    velocity = np.gradient(q, dt)
    omega = _dominant_modulation_frequency(q, 1.0 / dt)
    kinetic = 0.5 * velocity**2
    potential = 0.5 * (omega * q) ** 2
    energy = kinetic + potential
    energy /= energy.mean() + EPS
    transfer = np.gradient(energy, dt)

    # A robust log-energy slope; it is a decay/growth proxy, not a physical
    # damping coefficient because speech is driven and non-conservative.
    time = np.arange(q.size, dtype=np.float64) * dt
    slope = float(np.polyfit(time, np.log(energy + EPS), 1)[0])
    phase = np.unwrap(np.arctan2(velocity, omega * q + EPS))
    coupling = 0.0
    if np.std(phase) > EPS and np.std(energy) > EPS:
        coupling = float(np.corrcoef(np.sin(phase), energy)[0, 1])
    balance = (kinetic - potential) / (kinetic + potential + EPS)

    return _finite(np.array([
        energy.mean(), energy.std(), np.quantile(energy, 0.90),
        np.mean(np.abs(transfer)), np.std(transfer), slope,
        coupling, np.std(np.angle(np.exp(1j * phase))),
        np.mean(balance), np.std(balance),
    ]))


def delay_embedding(x: np.ndarray, dimension: int, delay: int) -> np.ndarray:
    n = len(x) - (dimension - 1) * delay
    if n <= 0:
        return np.empty((0, dimension), dtype=np.float64)
    return np.stack([x[i * delay : i * delay + n] for i in range(dimension)], axis=1)


def _rqa_at_radius(points: np.ndarray, radius: float, cfg: DynamicsConfig) -> np.ndarray:
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    recurrence = distances <= (radius * np.sqrt(points.shape[1]))
    n = recurrence.shape[0]
    indices = np.arange(n)
    recurrence[np.abs(indices[:, None] - indices[None, :]) <= cfg.theiler] = False
    recurrent_points = int(recurrence.sum())
    admissible = int((np.abs(indices[:, None] - indices[None, :]) > cfg.theiler).sum())
    if recurrent_points == 0 or admissible == 0:
        return np.zeros(5, dtype=np.float32)

    diagonal_lengths: list[int] = []
    for offset in range(-(n - 1), n):
        if abs(offset) <= cfg.theiler:
            continue
        diagonal_lengths.extend(
            length for length in _run_lengths(np.diagonal(recurrence, offset))
            if length >= cfg.min_line
        )
    vertical_lengths: list[int] = []
    for column in range(n):
        vertical_lengths.extend(
            length for length in _run_lengths(recurrence[:, column])
            if length >= cfg.min_line
        )

    diag_sum = float(np.sum(diagonal_lengths))
    vert_sum = float(np.sum(vertical_lengths))
    return _finite(np.array([
        recurrent_points / admissible,
        diag_sum / recurrent_points,
        vert_sum / recurrent_points,
        float(np.mean(vertical_lengths)) if vertical_lengths else 0.0,
        _entropy_from_counts(diagonal_lengths),
    ]))


def multiscale_rqa_features(envelope: np.ndarray, cfg: DynamicsConfig) -> np.ndarray:
    points = delay_embedding(envelope, cfg.embedding_dim, cfg.delay)
    if len(points) < 2 * cfg.theiler + cfg.min_line + 2:
        return np.zeros(RQA_DIM, dtype=np.float32)
    # Per-coordinate z-normalization makes the documented radii transferable
    # across clips without forcing a fixed recurrence rate.
    points = (points - points.mean(axis=0)) / (points.std(axis=0) + EPS)
    features = [_rqa_at_radius(points, radius, cfg) for radius in cfg.recurrence_radii]
    return _finite(np.concatenate(features))


def extract_dynamics_features(
    waveform: np.ndarray,
    sample_rate: int = 16_000,
    config: DynamicsConfig | None = None,
) -> np.ndarray:
    """Return [energy proxy (10), multiscale RQA (15)] = 25 dimensions."""
    cfg = config or DynamicsConfig(sample_rate=sample_rate)
    if sample_rate != cfg.sample_rate:
        waveform = librosa.resample(
            np.asarray(waveform, dtype=np.float32),
            orig_sr=sample_rate,
            target_sr=cfg.sample_rate,
        )
    envelope = rms_envelope(waveform, cfg)
    result = np.concatenate([
        oscillator_energy_features(envelope, cfg),
        multiscale_rqa_features(envelope, cfg),
    ])
    if result.shape != (DYNAMICS_DIM,):
        raise RuntimeError(f"Expected {DYNAMICS_DIM} features, got {result.shape}")
    return _finite(result)
