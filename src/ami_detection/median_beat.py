"""500 Hz Median Beat construction and J-point / ST-segment clinical feature extraction.

Implements Phase 6 of the Wearable AMI Detection pipeline:
ECG (500 Hz) -> Zero-phase filtering -> R-peak alignment -> Median Beat ->
J-point, ST40/60/80, ST slope, QRS energy, T/R ratio, RR intervals.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import signal

from ami_detection.data_loader import PTBXL_LEAD_NAMES, load_wfdb_signal
from ami_detection.preprocessing import preprocess_ecg


def detect_r_peaks_500hz(ecg: np.ndarray, fs: float = 500.0) -> np.ndarray:
    """Detect R-peak sample indices from a multichannel 500 Hz ECG array (C, N).

    Uses a QRS-bandpass (5-18 Hz) composite energy envelope across available leads
    followed by adaptive peak detection.
    """
    n_samples = ecg.shape[1]
    if n_samples < int(fs * 0.5):
        return np.array([], dtype=np.int32)

    nyq = 0.5 * fs
    sos = signal.butter(2, [5.0 / nyq, min(18.0 / nyq, 0.99)], btype="bandpass", output="sos")
    qrs_filtered = signal.sosfiltfilt(sos, ecg.astype(np.float64), axis=1)

    # Composite energy across channels
    energy = np.mean(qrs_filtered ** 2, axis=0)
    win = max(int(0.12 * fs), 1)
    kernel = np.ones(win, dtype=np.float64) / win
    envelope = np.convolve(energy, kernel, mode="same")

    # Adaptive threshold
    med = float(np.median(envelope))
    mad = float(np.median(np.abs(envelope - med))) + 1e-8
    height_thresh = max(med + 3.0 * mad, 0.15 * float(np.percentile(envelope, 98)))

    min_dist = int(0.35 * fs)  # max ~171 bpm
    peaks, _ = signal.find_peaks(envelope, height=height_thresh, distance=min_dist)

    # Refine each peak to the local maximum absolute deflection in raw/filtered ECG within +-30 ms
    ref_win = int(0.03 * fs)
    composite_abs = np.sum(np.abs(qrs_filtered), axis=0)
    refined = []
    for p in peaks:
        lo = max(0, p - ref_win)
        hi = min(n_samples, p + ref_win + 1)
        local_idx = lo + int(np.argmax(composite_abs[lo:hi]))
        refined.append(local_idx)

    return np.unique(np.array(refined, dtype=np.int32))


def construct_median_beat(
    ecg: np.ndarray,
    r_peaks: np.ndarray,
    fs: float = 500.0,
    pre_ms: float = 200.0,
    post_ms: float = 450.0,
) -> Tuple[np.ndarray, int]:
    """Align beats on R-peaks and compute per-lead Median Beat.

    Returns:
        median_beat: Array of shape (C, beat_len)
        n_valid_beats: Number of beats included in the median
    """
    n_channels, n_samples = ecg.shape
    pre_samples = int(round(pre_ms * fs / 1000.0))
    post_samples = int(round(post_ms * fs / 1000.0))
    beat_len = pre_samples + post_samples

    beats = []
    # PR / isoelectric baseline window: [-120ms, -60ms] relative to R-peak
    iso_start = pre_samples - int(round(120.0 * fs / 1000.0))
    iso_end = pre_samples - int(round(60.0 * fs / 1000.0))

    for r in r_peaks:
        start = r - pre_samples
        end = r + post_samples
        if start >= 0 and end <= n_samples:
            beat = ecg[:, start:end].astype(np.float64)
            # Baseline-correct each lead using PR segment
            if iso_end > iso_start >= 0:
                baseline = np.median(beat[:, iso_start:iso_end], axis=1, keepdims=True)
                beat = beat - baseline
            beats.append(beat)

    if len(beats) == 0:
        return np.zeros((n_channels, beat_len), dtype=np.float32), 0

    beats_arr = np.stack(beats, axis=0)  # (B, C, beat_len)
    median_beat = np.median(beats_arr, axis=0).astype(np.float32)
    return median_beat, len(beats)


def extract_median_beat_features(
    ecg_500hz: np.ndarray,
    fs: float = 500.0,
    lead_names: Optional[List[str]] = None,
    pre_ms: float = 200.0,
) -> Dict[str, float]:
    """Extract clinical J-point, ST-segment, QRS, T-wave, and RR features at 500 Hz."""
    n_channels = ecg_500hz.shape[0]
    if lead_names is None:
        lead_names = PTBXL_LEAD_NAMES[:n_channels] if n_channels <= 12 else [f"ch_{i}" for i in range(n_channels)]

    r_peaks = detect_r_peaks_500hz(ecg_500hz, fs=fs)
    median_beat, n_beats = construct_median_beat(ecg_500hz, r_peaks, fs=fs, pre_ms=pre_ms, post_ms=450.0)

    # Global rhythm / RR features
    if len(r_peaks) >= 2:
        rr_ms = np.diff(r_peaks) * (1000.0 / fs)
        mean_rr = float(np.mean(rr_ms))
        sdnn = float(np.std(rr_ms))
        rmssd = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2))) if len(rr_ms) >= 2 else 0.0
        hr_bpm = float(60000.0 / max(mean_rr, 1.0))
    else:
        mean_rr, sdnn, rmssd, hr_bpm = 800.0, 0.0, 0.0, 75.0

    feats: Dict[str, float] = {
        "global_n_beats": float(n_beats),
        "global_mean_rr_ms": mean_rr,
        "global_sdnn_ms": sdnn,
        "global_rmssd_ms": rmssd,
        "global_hr_bpm": hr_bpm,
    }

    r_idx = int(round(pre_ms * fs / 1000.0))
    ms_to_idx = lambda ms: int(round(ms * fs / 1000.0))

    # Key anatomical offsets relative to R-peak
    qrs_lo = max(0, r_idx - ms_to_idx(50.0))
    qrs_hi = min(median_beat.shape[1], r_idx + ms_to_idx(50.0))
    j_idx = min(median_beat.shape[1] - 1, r_idx + ms_to_idx(40.0))
    j40_idx = min(median_beat.shape[1] - 1, j_idx + ms_to_idx(40.0))
    j60_idx = min(median_beat.shape[1] - 1, j_idx + ms_to_idx(60.0))
    j80_idx = min(median_beat.shape[1] - 1, j_idx + ms_to_idx(80.0))
    t_lo = min(median_beat.shape[1] - 1, j_idx + ms_to_idx(100.0))
    t_hi = min(median_beat.shape[1], j_idx + ms_to_idx(280.0))

    for ch_idx, name in enumerate(lead_names):
        mb = median_beat[ch_idx].astype(np.float64)

        r_amp = float(mb[r_idx])
        qrs_seg = mb[qrs_lo:qrs_hi]
        qrs_energy = float(np.sum(qrs_seg ** 2))
        qrs_ptp = float(np.max(qrs_seg) - np.min(qrs_seg))

        j_amp = float(mb[j_idx])
        st_40 = float(mb[j40_idx])
        st_60 = float(mb[j60_idx])
        st_80 = float(mb[j80_idx])
        st_slope = float((st_80 - j_amp) / 80.0)
        st_area = float(np.trapezoid(mb[j_idx : j80_idx + 1])) if j80_idx > j_idx else 0.0

        t_seg = mb[t_lo:t_hi] if t_hi > t_lo else np.array([0.0])
        t_max = float(np.max(t_seg))
        t_min = float(np.min(t_seg))
        t_abs = t_max if abs(t_max) >= abs(t_min) else t_min
        t_r_ratio = float(t_abs / (abs(r_amp) + 1e-4))

        feats[f"{name}_r_amp"] = r_amp
        feats[f"{name}_qrs_energy"] = qrs_energy
        feats[f"{name}_qrs_ptp"] = qrs_ptp
        feats[f"{name}_j_amp"] = j_amp
        feats[f"{name}_st40"] = st_40
        feats[f"{name}_st60"] = st_60
        feats[f"{name}_st80"] = st_80
        feats[f"{name}_st_slope"] = st_slope
        feats[f"{name}_st_area"] = st_area
        feats[f"{name}_t_max"] = t_max
        feats[f"{name}_t_min"] = t_min
        feats[f"{name}_t_r_ratio"] = t_r_ratio

    return feats

