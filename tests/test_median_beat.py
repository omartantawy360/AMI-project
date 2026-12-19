"""Unit tests for 500 Hz Median Beat and J-point/ST feature extraction."""

import numpy as np
from ami_detection.data_loader import PTBXL_LEAD_NAMES
from ami_detection.median_beat import (
    construct_median_beat,
    detect_r_peaks_500hz,
    extract_median_beat_features,
)
from ami_detection.preprocessing import generate_synthetic_ecg


def test_r_peak_and_median_beat_500hz():
    ecg = generate_synthetic_ecg(n_channels=12, n_samples=5000, fs=500.0, ami_pattern=True, random_seed=42)
    peaks = detect_r_peaks_500hz(ecg, fs=500.0)
    assert len(peaks) >= 5
    median_beat, n_beats = construct_median_beat(ecg, peaks, fs=500.0)
    assert n_beats >= 3
    assert median_beat.shape == (12, 325)  # (200 + 450) ms * 500 Hz / 1000
    assert not np.isnan(median_beat).any()


def test_extract_median_beat_features_keys():
    ecg = generate_synthetic_ecg(n_channels=12, n_samples=5000, fs=500.0, ami_pattern=False, random_seed=7)
    feats = extract_median_beat_features(ecg, fs=500.0, lead_names=PTBXL_LEAD_NAMES)
    assert "global_hr_bpm" in feats
    assert "I_j_amp" in feats
    assert "V2_st40" in feats
    assert "V2_st_slope" in feats
    assert "II_t_r_ratio" in feats
    # 5 global + 12 leads * 12 features = 149 features
    assert len(feats) == 149
