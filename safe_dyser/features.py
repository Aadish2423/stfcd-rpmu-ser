"""Compact mathematical speech-dynamics families with reliability diagnostics.

Every extractor returns a fixed-length feature vector and a small reliability
vector. Reliability values are observations (condition numbers, valid-cycle
counts, graph connectivity, etc.), not learned labels. All outputs are finite.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Callable

import networkx as nx
import numpy as np
import librosa
from librosa.feature import melspectrogram, rms
try:  # only the unused TDA family needs ripser; the deployed RQA + STFCD model does not
    from ripser import ripser
except ImportError:
    ripser = None
from scipy.linalg import eigh
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import rankdata, wasserstein_distance

from dynafuse.features import (
    DynamicsConfig,
    delay_embedding,
    multiscale_rqa_features,
    oscillator_energy_features,
    rms_envelope,
)


EPS = 1e-8

FAN_CHIRP_FEATURE_NAMES = (
    "active_stable_signed_chirp_rate",
    "active_stable_signed_abs_chirp_rate",
    "active_stable_signed_concentration_gain",
    "active_stable_signed_entropy_reduction",
    "active_stable_signed_peak_sharpening",
    "active_stable_signed_harmonic_gain",
    "transport_chirp_rate",
    "transport_abs_chirp_rate",
    "transport_concentration_gain",
    "transport_entropy_reduction",
    "transport_peak_sharpening",
    "transport_harmonic_gain",
    "chirp_direction_reversal_rate",
    "saliency_abs_chirp_correlation",
    "mean_positive_concentration_gain",
    "positive_dechirping_ratio",
)
FAN_CHIRP_RELIABILITY_NAMES = (
    "voiced_frame_coverage",
    "valid_window_ratio",
    "mean_f0_fit_r2",
    "soft_region_effective_sample_ratio",
    "positive_dechirping_ratio",
)


@dataclass(frozen=True)
class FeatureResult:
    values: np.ndarray
    reliability: np.ndarray


@dataclass(frozen=True)
class FamilySpec:
    feature_dim: int
    reliability_dim: int
    extractor: Callable[[np.ndarray, int], FeatureResult]


def _finite(values, length: int) -> np.ndarray:
    result = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if result.shape != (length,):
        raise RuntimeError(f"Expected ({length},), got {result.shape}")
    return result


def _entropy(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights[np.isfinite(weights) & (weights > 0)]
    if weights.size == 0:
        return 0.0
    probability = weights / weights.sum()
    return float(-(probability * np.log(probability + EPS)).sum())


def _summary(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [0.0, 0.0, 0.0]
    return [float(values.mean()), float(values.std()), float(values.max())]


def _envelope(y: np.ndarray, sr: int, max_frames: int = 160) -> tuple[np.ndarray, float]:
    cfg = DynamicsConfig(sample_rate=sr, max_frames=max_frames)
    envelope = rms_envelope(y, cfg)
    frame_rate = sr / cfg.hop_length
    if len(envelope) > max_frames:
        index = np.linspace(0, len(envelope) - 1, max_frames).round().astype(int)
        envelope = envelope[index]
    return envelope.astype(np.float64), frame_rate


def extract_koopman(y: np.ndarray, sr: int) -> FeatureResult:
    x, _ = _envelope(y, sr, 160)
    delay_dim, max_rank = 10, 8
    if len(x) <= delay_dim + 2:
        return FeatureResult(np.zeros(10, np.float32), np.zeros(3, np.float32))
    columns = len(x) - delay_dim
    hankel = np.stack([x[i : i + columns] for i in range(delay_dim)])
    x1, x2 = hankel[:, :-1], hankel[:, 1:]
    try:
        u, singular, vh = np.linalg.svd(x1, full_matrices=False)
        usable = singular > max(singular[0] * 1e-6, EPS)
        rank = min(max_rank, int(usable.sum()))
        if rank == 0:
            raise np.linalg.LinAlgError
        ur, sr_, vhr = u[:, :rank], singular[:rank], vh[:rank]
        reduced = ur.T @ x2 @ vhr.T @ np.diag(1.0 / sr_)
        eigenvalues, eigenvectors = np.linalg.eig(reduced)
        modes = x2 @ vhr.T @ np.diag(1.0 / sr_) @ eigenvectors
        amplitudes = np.linalg.lstsq(modes, x2[:, 0], rcond=None)[0]
        energies = np.square(np.abs(amplitudes)) * np.square(np.linalg.norm(modes, axis=0))
        magnitude = np.abs(eigenvalues)
        phase = np.angle(eigenvalues)
        reconstructed = modes @ np.diag(eigenvalues) @ amplitudes
        residual = np.linalg.norm(x2[:, 0] - reconstructed.real) / (np.linalg.norm(x2[:, 0]) + EPS)
        condition = float(sr_[0] / max(sr_[-1], EPS))
        features = np.asarray([
            *_summary(magnitude),
            float(np.mean(np.abs(magnitude - 1.0))),
            float(np.std(magnitude - 1.0)),
            float(np.mean(np.abs(phase))),
            float(np.std(phase)),
            _entropy(energies),
            float(np.mean(energies)),
            float(np.std(energies)),
        ])
        reliability = [np.log1p(residual), np.log1p(condition), rank / max_rank]
        return FeatureResult(_finite(features, 10), _finite(reliability, 3))
    except np.linalg.LinAlgError:
        return FeatureResult(np.zeros(10, np.float32), np.zeros(3, np.float32))


def _frame_matrix(y: np.ndarray, sr: int, max_frames: int = 80) -> tuple[np.ndarray, np.ndarray]:
    mel = melspectrogram(y=y, sr=sr, n_fft=512, hop_length=160, n_mels=24, power=2.0)
    energy = mel.sum(axis=0)
    if mel.shape[1] > max_frames:
        index = np.linspace(0, mel.shape[1] - 1, max_frames).round().astype(int)
        mel, energy = mel[:, index], energy[index]
    logmel = np.log(mel + EPS).T
    logmel = (logmel - logmel.mean(axis=0)) / (logmel.std(axis=0) + EPS)
    signal = np.log(energy + EPS)
    signal = (signal - signal.mean()) / (signal.std() + EPS)
    return logmel, signal


def extract_gsp(y: np.ndarray, sr: int) -> FeatureResult:
    frames, signal = _frame_matrix(y, sr)
    n = len(frames)
    if n < 5:
        return FeatureResult(np.zeros(9, np.float32), np.zeros(2, np.float32))
    distances = np.linalg.norm(frames[:, None] - frames[None, :], axis=-1)
    k = min(5, n - 1)
    neighbors = np.argsort(distances, axis=1)[:, 1 : k + 1]
    scale = np.median(distances[np.arange(n)[:, None], neighbors]) + EPS
    weights = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        weights[i, neighbors[i]] = np.exp(-np.square(distances[i, neighbors[i]] / scale))
    weights = np.maximum(weights, weights.T)
    degree = weights.sum(axis=1)
    laplacian = np.diag(degree) - weights
    inverse_root = np.diag(1.0 / np.sqrt(degree + EPS))
    normalized = inverse_root @ laplacian @ inverse_root
    eigenvalues = np.clip(eigh(normalized, eigvals_only=True), 0.0, None)
    nonzero = eigenvalues[eigenvalues > 1e-6]
    smoothness = float(signal @ laplacian @ signal / (signal @ signal + EPS))
    variation = float(np.sum(weights * np.abs(signal[:, None] - signal[None, :])) / (weights.sum() + EPS))
    components = connected_components(weights > 0, directed=False, return_labels=False)
    density = float(np.count_nonzero(np.triu(weights, 1)) / max(n * (n - 1) / 2, 1))
    features = [
        *_summary(eigenvalues),
        float(nonzero.min()) if nonzero.size else 0.0,
        float(np.std(eigenvalues)),
        _entropy(eigenvalues),
        smoothness,
        variation,
        float(np.sum(eigenvalues[: min(5, n)])),
    ]
    return FeatureResult(_finite(features, 9), _finite([1.0 / components, density], 2))


def _persistence_stats(diagram: np.ndarray) -> tuple[list[float], int]:
    if diagram.size == 0:
        return [0.0, 0.0, 0.0, 0.0], 0
    diagram = diagram[np.isfinite(diagram).all(axis=1)]
    life = diagram[:, 1] - diagram[:, 0]
    life = life[life > EPS]
    if life.size == 0:
        return [0.0, 0.0, 0.0, 0.0], 0
    return [float(life.mean()), float(life.std()), float(life.max()), _entropy(life)], len(life)


def extract_tda(y: np.ndarray, sr: int) -> FeatureResult:
    envelope, _ = _envelope(y, sr, 90)
    points = delay_embedding(envelope, 3, 2)
    if len(points) < 8:
        return FeatureResult(np.zeros(10, np.float32), np.zeros(2, np.float32))
    points = (points - points.mean(0)) / (points.std(0) + EPS)
    diagrams = ripser(points, maxdim=1, thresh=3.0)["dgms"]
    h0, count0 = _persistence_stats(diagrams[0])
    h1, count1 = _persistence_stats(diagrams[1])
    thresholds = (0.5, 1.0)
    betti1 = [float(np.sum((diagrams[1][:, 0] <= value) & (diagrams[1][:, 1] > value))) for value in thresholds]
    features = h0 + h1 + betti1
    reliability = [min(len(points) / 80.0, 1.0), np.log1p(count0 + count1)]
    return FeatureResult(_finite(features, 10), _finite(reliability, 2))


def extract_energy(y: np.ndarray, sr: int) -> FeatureResult:
    cfg = DynamicsConfig(sample_rate=sr, max_frames=200)
    envelope = rms_envelope(y, cfg)
    values = oscillator_energy_features(envelope, cfg)
    raw_rms = rms(y=y, frame_length=cfg.frame_length, hop_length=cfg.hop_length)[0]
    active = float(np.mean(raw_rms > max(np.quantile(raw_rms, 0.2), EPS))) if raw_rms.size else 0.0
    snr_proxy = float(np.quantile(raw_rms, 0.9) / (np.quantile(raw_rms, 0.1) + EPS)) if raw_rms.size else 0.0
    return FeatureResult(_finite(values, 10), _finite([active, np.log1p(snr_proxy)], 2))


def extract_rqa(y: np.ndarray, sr: int) -> FeatureResult:
    cfg = DynamicsConfig(sample_rate=sr, max_frames=160)
    envelope = rms_envelope(y, cfg)
    values = multiscale_rqa_features(envelope, cfg)
    points = delay_embedding(envelope, cfg.embedding_dim, cfg.delay)
    valid = min(len(points) / 150.0, 1.0)
    nonzero = float(np.mean(np.asarray(values)[::5] > 0))
    return FeatureResult(_finite(values, 15), _finite([valid, nonzero], 2))


def extract_visibility(y: np.ndarray, sr: int) -> FeatureResult:
    series, _ = _envelope(y, sr, 80)
    n = len(series)
    if n < 4:
        return FeatureResult(np.zeros(8, np.float32), np.zeros(2, np.float32))
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(n - 1):
        graph.add_edge(i, i + 1)
        for j in range(i + 2, n):
            intermediate = np.arange(i + 1, j)
            line = series[i] + (series[j] - series[i]) * (intermediate - i) / (j - i)
            if np.all(series[i + 1 : j] < line):
                graph.add_edge(i, j)
    degrees = np.asarray([degree for _, degree in graph.degree()], dtype=np.float64)
    adjacency = nx.to_numpy_array(graph)
    path = shortest_path(adjacency, directed=False, unweighted=True)
    finite_path = path[np.isfinite(path) & (path > 0)]
    normalized_eigs = nx.normalized_laplacian_spectrum(graph)
    features = [
        *_summary(degrees),
        _entropy(degrees),
        nx.average_clustering(graph),
        float(finite_path.mean()) if finite_path.size else 0.0,
        _entropy(np.abs(normalized_eigs)),
        nx.transitivity(graph),
    ]
    density = nx.density(graph)
    return FeatureResult(_finite(features, 8), _finite([1.0, density], 2))


def extract_information_geometry(y: np.ndarray, sr: int) -> FeatureResult:
    mel = melspectrogram(y=y, sr=sr, n_fft=512, hop_length=160, n_mels=24, power=2.0)
    if mel.shape[1] > 120:
        index = np.linspace(0, mel.shape[1] - 1, 120).round().astype(int)
        mel = mel[:, index]
    probability = (mel + EPS) / (mel.sum(axis=0, keepdims=True) + EPS)
    if probability.shape[1] < 4:
        return FeatureResult(np.zeros(10, np.float32), np.zeros(2, np.float32))
    p, q = probability[:, :-1], probability[:, 1:]
    coefficient = np.clip(np.sum(np.sqrt(p * q), axis=0), 0.0, 1.0)
    fisher_rao = 2.0 * np.arccos(coefficient)
    midpoint = 0.5 * (p + q)
    js = 0.5 * np.sum(p * np.log((p + EPS) / (midpoint + EPS)), axis=0)
    js += 0.5 * np.sum(q * np.log((q + EPS) / (midpoint + EPS)), axis=0)
    renyi = -2.0 * np.log(coefficient + EPS)
    curvature = np.abs(np.diff(fisher_rao, n=2))
    quarter = max(1, probability.shape[1] // 4)
    early, late = probability[:, :quarter].mean(1), probability[:, -quarter:].mean(1)
    early_late = 2.0 * np.arccos(np.clip(np.sum(np.sqrt(early * late)), 0.0, 1.0))
    features = [
        float(fisher_rao.mean()), float(fisher_rao.std()), float(fisher_rao.max()),
        float(js.mean()), float(js.std()), float(renyi.mean()), float(renyi.std()),
        float(curvature.mean()) if curvature.size else 0.0,
        float(curvature.std()) if curvature.size else 0.0,
        float(early_late),
    ]
    spectral_mass = float(np.mean(mel.sum(axis=0) > EPS))
    return FeatureResult(_finite(features, 10), _finite([min(probability.shape[1] / 100, 1), spectral_mass], 2))


def _bandpass(x: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    high = min(high, 0.45 * fs)
    if not 0 < low < high:
        return np.zeros_like(x)
    sos = butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    try:
        return sosfiltfilt(sos, x)
    except ValueError:
        return np.zeros_like(x)


def _modulation_index(phase: np.ndarray, amplitude: np.ndarray, bins: int = 18) -> float:
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    means = np.asarray([
        amplitude[(phase >= edges[i]) & (phase < edges[i + 1])].mean()
        if np.any((phase >= edges[i]) & (phase < edges[i + 1])) else 0.0
        for i in range(bins)
    ])
    probability = means / (means.sum() + EPS)
    return float((np.log(bins) + np.sum(probability * np.log(probability + EPS))) / np.log(bins))


def extract_cfc(y: np.ndarray, sr: int) -> FeatureResult:
    envelope, frame_rate = _envelope(y, sr, 300)
    pairs = ((0.5, 2.0, 4.0, 8.0), (2.0, 4.0, 8.0, 16.0))
    features: list[float] = []
    cycle_counts: list[float] = []
    rng = np.random.default_rng(0)
    for phase_low, phase_high, amp_low, amp_high in pairs:
        low_signal = _bandpass(envelope, frame_rate, phase_low, phase_high)
        high_signal = _bandpass(envelope, frame_rate, amp_low, amp_high)
        phase = np.angle(hilbert(low_signal))
        unwrapped_phase = np.unwrap(phase)
        amplitude = np.abs(hilbert(high_signal))
        amplitude_phase = np.angle(hilbert(amplitude - amplitude.mean()))
        mi = _modulation_index(phase, amplitude)
        plv = float(np.abs(np.mean(np.exp(1j * (phase - amplitude_phase)))))
        coupling = float(np.abs(np.mean(amplitude * np.exp(1j * phase))) / (amplitude.mean() + EPS))
        shifts = rng.integers(max(1, len(amplitude) // 5), max(2, 4 * len(amplitude) // 5), size=10)
        surrogate = np.asarray([_modulation_index(phase, np.roll(amplitude, int(shift))) for shift in shifts])
        mi_z = float((mi - surrogate.mean()) / (surrogate.std() + EPS))
        features.extend([mi, plv, coupling, mi_z])
        cycle_counts.append((unwrapped_phase[-1] - unwrapped_phase[0]) / (2 * np.pi))
    reliability = [min(abs(cycle_counts[0]) / 3, 1.0), min(abs(cycle_counts[1]) / 3, 1.0)]
    return FeatureResult(_finite(features, 8), _finite(reliability, 2))


def _ordinal_distribution(series: np.ndarray, order: int, delay: int = 1) -> np.ndarray:
    pattern_list = list(permutations(range(order)))
    pattern_to_index = {pattern: index for index, pattern in enumerate(pattern_list)}
    count = np.zeros(len(pattern_list), dtype=np.float64)
    length = len(series) - (order - 1) * delay
    for start in range(max(0, length)):
        values = series[start : start + order * delay : delay]
        pattern = tuple(np.argsort(values, kind="stable"))
        count[pattern_to_index[pattern]] += 1
    return count / (count.sum() + EPS)


def extract_ordinal(y: np.ndarray, sr: int) -> FeatureResult:
    series, _ = _envelope(y, sr, 200)
    features: list[float] = []
    coverages: list[float] = []
    for order in (3, 4):
        probability = _ordinal_distribution(series, order)
        uniform = np.full_like(probability, 1.0 / len(probability))
        normalized_entropy = _entropy(probability) / np.log(len(probability))
        midpoint = 0.5 * (probability + uniform)
        js = 0.5 * np.sum(probability * np.log((probability + EPS) / midpoint))
        js += 0.5 * np.sum(uniform * np.log((uniform + EPS) / midpoint))
        complexity = float(normalized_entropy * js)
        transition_entropy = _entropy(np.abs(np.diff(probability)))
        features.extend([normalized_entropy, complexity, transition_entropy, float(probability.max())])
        coverages.append(float(np.mean(probability > 0)))
    return FeatureResult(_finite(features, 8), _finite(coverages, 2))


def _robust_zscore(values: np.ndarray) -> np.ndarray:
    """Within-utterance scaling used only to locate active/stable regions."""
    values = np.asarray(values, dtype=np.float64)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    return np.nan_to_num((values - median) / (1.4826 * mad + EPS))


def _fan_chirp_spectrum(
    segment: np.ndarray, sr: int, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ordinary and adaptive fan-chirp-warped power spectra.

    ``alpha`` is the local logarithmic F0 slope in s^-1.  The quadratic time
    map is the first-order fan-chirp model, tau=t+alpha*t^2/2.  Alpha is
    clipped so the mapping stays monotonic over the analysis interval.
    """
    segment = np.asarray(segment, dtype=np.float64)
    segment = segment - segment.mean()
    n = len(segment)
    t = (np.arange(n, dtype=np.float64) - 0.5 * (n - 1)) / sr
    limit = 0.90 / (np.max(np.abs(t)) + EPS)
    alpha = float(np.clip(alpha, -limit, limit))
    tau = t + 0.5 * alpha * np.square(t)
    warped = np.interp(t, tau, segment, left=0.0, right=0.0)
    window = np.hanning(n)
    ordinary = np.square(np.abs(np.fft.rfft(segment * window)))
    fan_chirp = np.square(np.abs(np.fft.rfft(warped * window)))
    frequency = np.fft.rfftfreq(n, d=1.0 / sr)
    keep = (frequency >= 50.0) & (frequency <= min(5000.0, 0.5 * sr))
    return ordinary[keep], fan_chirp[keep], frequency[keep]


def _spectral_signature(power: np.ndarray, frequency: np.ndarray, f0: float) -> np.ndarray:
    probability = power / (power.sum() + EPS)
    concentration = float(np.square(probability).sum())
    entropy = _entropy(probability) / np.log(max(2, len(probability)))
    peakiness = float(probability.max()) if probability.size else 0.0

    harmonic_mask = np.zeros(len(frequency), dtype=bool)
    if np.isfinite(f0) and f0 > 0:
        for harmonic in np.arange(f0, frequency[-1] + f0, f0):
            bandwidth = max(15.0, 0.06 * harmonic)
            harmonic_mask |= np.abs(frequency - harmonic) <= bandwidth
    harmonic_ratio = float(probability[harmonic_mask].sum()) if harmonic_mask.any() else 0.0
    return np.asarray([concentration, entropy, peakiness, harmonic_ratio])


def extract_fan_chirp(y: np.ndarray, sr: int) -> FeatureResult:
    """Soft-Transport Fan-Chirp Dynamics (16 features + 5 reliabilities).

    Each voiced window produces six paired ordinary/dechirped descriptors.
    Rank-normalized saliency supplies continuous active/stable memberships;
    robust signed displacement and weighted 1-Wasserstein distance then
    compare both within-utterance distributions without emotion labels.
    """
    hop, frame_length = 160, 1024
    try:
        f0, voiced, voiced_probability = librosa.pyin(
            y,
            fmin=65.0,
            fmax=min(500.0, 0.45 * sr),
            sr=sr,
            frame_length=frame_length,
            hop_length=hop,
        )
    except (ValueError, FloatingPointError):
        return FeatureResult(np.zeros(16, np.float32), np.zeros(5, np.float32))

    magnitude = np.abs(librosa.stft(y, n_fft=frame_length, hop_length=hop))
    frame_rms = rms(y=y, frame_length=frame_length, hop_length=hop)[0]
    n_frames = min(len(f0), len(frame_rms), magnitude.shape[1])
    if n_frames < 40:
        return FeatureResult(np.zeros(16, np.float32), np.zeros(5, np.float32))

    f0 = np.asarray(f0[:n_frames], dtype=np.float64)
    voiced = np.asarray(voiced[:n_frames], dtype=bool)
    voiced_probability = np.nan_to_num(voiced_probability[:n_frames]).astype(np.float64)
    frame_rms = np.asarray(frame_rms[:n_frames], dtype=np.float64)
    normalized_spectrum = magnitude[:, :n_frames] / (magnitude[:, :n_frames].sum(axis=0) + EPS)
    flux = np.r_[0.0, np.maximum(np.diff(normalized_spectrum, axis=1), 0.0).sum(axis=0)]
    energy_change = np.abs(np.diff(np.log(frame_rms + EPS), prepend=np.log(frame_rms[0] + EPS)))

    log_f0 = np.full(n_frames, np.nan)
    log_f0[voiced & np.isfinite(f0)] = np.log(f0[voiced & np.isfinite(f0)])
    pitch_change = np.zeros(n_frames)
    valid_pitch = np.flatnonzero(np.isfinite(log_f0))
    if len(valid_pitch) >= 2:
        interpolated = np.interp(np.arange(n_frames), valid_pitch, log_f0[valid_pitch])
        pitch_change = np.abs(np.diff(interpolated, prepend=interpolated[0]))
    frame_saliency = (
        _robust_zscore(energy_change)
        + _robust_zscore(flux)
        + voiced_probability * _robust_zscore(pitch_change)
    )

    window_frames = min(64, max(40, n_frames // 3))
    step_frames = max(16, window_frames // 2)
    rows: list[np.ndarray] = []
    saliencies: list[float] = []
    fits: list[float] = []
    total_windows = 0
    for start in range(0, n_frames - window_frames + 1, step_frames):
        total_windows += 1
        stop = start + window_frames
        local_valid = voiced[start:stop] & np.isfinite(f0[start:stop])
        if local_valid.mean() < 0.35 or local_valid.sum() < 8:
            continue
        local_time = (np.arange(window_frames)[local_valid] - 0.5 * (window_frames - 1)) * hop / sr
        local_log_f0 = np.log(f0[start:stop][local_valid])
        slope, intercept = np.polyfit(local_time, local_log_f0, 1)
        fitted = slope * local_time + intercept
        residual = np.square(local_log_f0 - fitted).sum()
        total = np.square(local_log_f0 - local_log_f0.mean()).sum()
        fit_r2 = float(np.clip(1.0 - residual / (total + EPS), 0.0, 1.0))

        sample_start = start * hop
        sample_stop = min(len(y), stop * hop + frame_length)
        segment = y[sample_start:sample_stop]
        if len(segment) < frame_length:
            continue
        ordinary, warped, frequency = _fan_chirp_spectrum(segment, sr, float(slope))
        local_f0 = float(np.nanmedian(f0[start:stop][local_valid]))
        ordinary_signature = _spectral_signature(ordinary, frequency, local_f0)
        warped_signature = _spectral_signature(warped, frequency, local_f0)
        gain = warped_signature - ordinary_signature
        rows.append(np.asarray([
            slope / 10.0,
            abs(slope) / 10.0,
            gain[0],
            -gain[1],
            gain[2],
            gain[3],
        ]))
        saliencies.append(float(np.mean(frame_saliency[start:stop])))
        fits.append(fit_r2)

    if len(rows) < 3:
        reliability = [float(np.mean(voiced)), 0.0, 0.0, 0.0, 0.0]
        return FeatureResult(np.zeros(16, np.float32), _finite(reliability, 5))

    descriptors = np.vstack(rows)
    saliency = np.asarray(saliencies, dtype=np.float64)

    # Ranks make memberships invariant to the scale and outliers of the
    # label-free saliency score. The temperature retains overlap so short
    # utterances use all valid windows rather than two brittle hard subsets.
    ranks = rankdata(saliency, method="average")
    ranks = 2.0 * (ranks - 1.0) / max(1.0, len(ranks) - 1.0) - 1.0
    temperature = 0.35
    active_weight = 1.0 / (1.0 + np.exp(-ranks / temperature))
    stable_weight = 1.0 / (1.0 + np.exp(ranks / temperature))
    active_probability = active_weight / (active_weight.sum() + EPS)
    stable_probability = stable_weight / (stable_weight.sum() + EPS)

    q25, q75 = np.quantile(descriptors, [0.25, 0.75], axis=0)
    median_magnitude = np.median(np.abs(descriptors), axis=0)
    robust_scale = (q75 - q25) + 0.10 * median_magnitude + 1e-3
    active_mean = np.sum(active_probability[:, None] * descriptors, axis=0)
    stable_mean = np.sum(stable_probability[:, None] * descriptors, axis=0)
    signed_displacement = (active_mean - stable_mean) / robust_scale
    transport = np.asarray([
        wasserstein_distance(
            descriptors[:, column],
            descriptors[:, column],
            u_weights=active_probability,
            v_weights=stable_probability,
        ) / robust_scale[column]
        for column in range(descriptors.shape[1])
    ])

    alpha = descriptors[:, 0]
    signs = np.sign(alpha[np.abs(alpha) > 1e-4])
    reversal_rate = float(np.mean(signs[1:] != signs[:-1])) if len(signs) > 1 else 0.0
    correlation = 0.0
    if np.std(saliency) > EPS and np.std(np.abs(alpha)) > EPS:
        correlation = float(np.corrcoef(saliency, np.abs(alpha))[0, 1])
    concentration_gain = descriptors[:, 2]
    positive_gain = np.maximum(concentration_gain, 0.0)
    global_dynamics = np.asarray([
        reversal_rate,
        correlation,
        float(np.mean(positive_gain) / robust_scale[2]),
        float(np.mean(concentration_gain > 0.0)),
    ])
    active_ess = np.square(active_weight.sum()) / (np.square(active_weight).sum() + EPS)
    stable_ess = np.square(stable_weight.sum()) / (np.square(stable_weight).sum() + EPS)
    effective_sample_ratio = min(active_ess, stable_ess) / len(descriptors)
    reliability = [
        float(np.mean(voiced)),
        len(rows) / max(1, total_windows),
        float(np.mean(fits)),
        float(np.clip(effective_sample_ratio, 0.0, 1.0)),
        float(np.mean(concentration_gain > 0.0)),
    ]
    features = np.r_[signed_displacement, transport, global_dynamics]
    return FeatureResult(_finite(features, 16), _finite(reliability, 5))


FAMILY_SPECS: dict[str, FamilySpec] = {
    "koopman": FamilySpec(10, 3, extract_koopman),
    "gsp": FamilySpec(9, 2, extract_gsp),
    "tda": FamilySpec(10, 2, extract_tda),
    "energy": FamilySpec(10, 2, extract_energy),
    "rqa": FamilySpec(15, 2, extract_rqa),
    "visibility": FamilySpec(8, 2, extract_visibility),
    "information_geometry": FamilySpec(10, 2, extract_information_geometry),
    "cfc": FamilySpec(8, 2, extract_cfc),
    "ordinal": FamilySpec(8, 2, extract_ordinal),
    "fan_chirp": FamilySpec(
        len(FAN_CHIRP_FEATURE_NAMES),
        len(FAN_CHIRP_RELIABILITY_NAMES),
        extract_fan_chirp,
    ),
}


def extract_feature_bank(
    y: np.ndarray, sr: int, families: list[str] | tuple[str, ...] | None = None
) -> dict[str, FeatureResult]:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    peak = np.max(np.abs(y)) if y.size else 0.0
    if peak > EPS:
        y = y / peak
    output: dict[str, FeatureResult] = {}
    selected = list(FAMILY_SPECS) if families is None else list(families)
    unknown = set(selected) - set(FAMILY_SPECS)
    if unknown:
        raise ValueError(f"Unknown feature families: {sorted(unknown)}")
    for name in selected:
        spec = FAMILY_SPECS[name]
        try:
            result = spec.extractor(y, sr)
            values = _finite(result.values, spec.feature_dim)
            reliability = _finite(result.reliability, spec.reliability_dim)
            output[name] = FeatureResult(values, reliability)
        except Exception:
            output[name] = FeatureResult(
                np.zeros(spec.feature_dim, np.float32),
                np.zeros(spec.reliability_dim, np.float32),
            )
    return output
