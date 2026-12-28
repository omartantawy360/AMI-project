"""Signal Quality Index (SQI) Gate & Probability Calibration utilities.

Pre-hardware edge-readiness module providing:
1. Lightweight real-time ECG Signal Quality Index (SQI) checks suitable for
   porting to ESP32-S3 before running CNN inference.
2. Temperature scaling & Expected Calibration Error (ECE) utilities fitted
   strictly on Validation Fold 9.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import welch


def assess_signal_quality(
    signal: np.ndarray,
    fs: int = 100,
    min_std: float = 1e-4,
    max_clip_ratio: float = 0.15,
    max_hf_ratio: float = 0.22,
    max_drift_ratio: float = 0.40,
    min_snr_proxy_db: float = 6.0,
) -> Dict[str, Any]:
    """Assess single- or multi-lead ECG quality before edge inference.

    Args:
        signal: Array of shape (channels, samples) or (samples,).
        fs: Sampling frequency in Hz (default 100 Hz).
        min_std: Minimum per-channel standard deviation to reject flatlines.
        max_clip_ratio: Maximum fraction of samples pinned near min/max rail.
        max_hf_ratio: Maximum ratio of high-frequency (>=20 Hz) power to total power.
        max_drift_ratio: Maximum ratio of sub-0.5 Hz baseline drift power to total power.
        min_snr_proxy_db: Minimum in-band (0.5-40 Hz) vs out-of-band power ratio in dB.

    Returns:
        Dictionary with `is_acceptable`, `sqi_score` in [0, 1], `reasons`, and `metrics`.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2 or arr.shape[1] < max(fs, 32):
        return {
            "is_acceptable": False,
            "sqi_score": 0.0,
            "reasons": ["invalid_shape"],
            "metrics": {},
        }

    reasons: List[str] = []
    if not np.all(np.isfinite(arr)):
        return {
            "is_acceptable": False,
            "sqi_score": 0.0,
            "reasons": ["non_finite_values"],
            "metrics": {},
        }

    stds = np.std(arr, axis=1)
    min_channel_std = float(np.min(stds))
    if min_channel_std < min_std:
        reasons.append("flatline_or_leads_off")

    clip_ratios = []
    hf_ratios = []
    drift_ratios = []
    snr_proxies_db = []
    for ch in arr:
        c_min, c_max = float(np.min(ch)), float(np.max(ch))
        span = c_max - c_min
        if span <= 1e-9:
            clip_ratios.append(1.0)
        else:
            tol = 0.01 * span
            pinned = np.mean((ch <= c_min + tol) | (ch >= c_max - tol))
            clip_ratios.append(float(pinned))

        nperseg = min(len(ch), max(64, fs * 5))
        freqs, psd = welch(ch, fs=fs, nperseg=nperseg)
        total_power = float(np.trapezoid(psd, freqs)) + 1e-12
        hf_mask = freqs >= 20.0
        drift_mask = freqs <= 0.5
        inband_mask = (freqs > 0.5) & (freqs <= min(40.0, 0.5 * fs))
        hf_power = float(np.trapezoid(psd[hf_mask], freqs[hf_mask])) if np.any(hf_mask) else 0.0
        drift_power = float(np.trapezoid(psd[drift_mask], freqs[drift_mask])) if np.any(drift_mask) else 0.0
        inband_power = float(np.trapezoid(psd[inband_mask], freqs[inband_mask])) if np.any(inband_mask) else 0.0
        oob_power = max(1e-12, total_power - inband_power)
        hf_ratios.append(hf_power / total_power)
        drift_ratios.append(drift_power / total_power)
        snr_proxies_db.append(float(10.0 * np.log10(max(1e-12, inband_power) / oob_power)))

    worst_clip = float(np.max(clip_ratios))
    worst_hf = float(np.max(hf_ratios))
    worst_drift = float(np.max(drift_ratios))
    worst_snr_proxy = float(np.min(snr_proxies_db))

    if worst_clip > max_clip_ratio:
        reasons.append("rail_clipping")
    if worst_hf > max_hf_ratio:
        reasons.append("high_frequency_emg_noise")
    if worst_drift > max_drift_ratio:
        reasons.append("severe_baseline_drift")
    if worst_snr_proxy < min_snr_proxy_db:
        reasons.append("low_inband_snr")

    # Continuous SQI score in [0, 1]
    penalties = (
        (0.5 if min_channel_std < min_std else 0.0)
        + min(0.4, max(0.0, worst_clip - 0.02) * 2.0)
        + min(0.4, max(0.0, worst_hf - 0.12) * 1.6)
        + min(0.3, max(0.0, worst_drift - 0.25) * 1.0)
        + min(0.4, max(0.0, min_snr_proxy_db - worst_snr_proxy) * 0.08)
    )
    sqi_score = float(np.clip(1.0 - penalties, 0.0, 1.0))

    return {
        "is_acceptable": len(reasons) == 0,
        "sqi_score": round(sqi_score, 4),
        "reasons": reasons,
        "metrics": {
            "min_channel_std": round(min_channel_std, 6),
            "max_clip_ratio": round(worst_clip, 4),
            "max_hf_power_ratio": round(worst_hf, 4),
            "max_drift_power_ratio": round(worst_drift, 4),
            "min_snr_proxy_db": round(worst_snr_proxy, 2),
        },
    }


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable numpy sigmoid."""
    z = np.clip(np.asarray(logits, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature_scaler(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits using NLL minimization."""
    logits = np.asarray(val_logits, dtype=np.float64).ravel()
    y = np.asarray(val_targets, dtype=np.float64).ravel()

    def nll(temp: float) -> float:
        p = np.clip(sigmoid_np(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Return calibrated probabilities using fitted temperature."""
    return sigmoid_np(np.asarray(logits, dtype=np.float64) / float(temperature))


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if np.any(mask):
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)

    return {
        "brier_score": round(brier, 5),
        "ece": round(float(ece), 5),
    }
