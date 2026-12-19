"""Unit tests verifying ECG data shapes across Phase 1 and Phase 2.

Checks:
- Raw waveform shapes at 100 Hz (channels=12, samples=1000) and 500 Hz (channels=12, samples=5000).
- Transposed inputs standardized to (channels, samples).
- Lead subset shapes: all_12 (12, N), lead_I (1, N), reduced_3 (3, N).
- Zero-phase filtered array shapes match input shapes exactly.
- ECGStandardScaler output shapes across 2D (channels, samples) and 3D (batch, channels, samples).
"""

import numpy as np
import pytest

from src.data_loading import PTBXL_LEAD_NAMES
from src.preprocessing import (
    ECGStandardScaler,
    apply_bandpass_filter,
    apply_notch_filter,
    generate_synthetic_ecg,
    resample_signal,
    select_leads,
    standardize_signal_length,
    validate_signal_shape,
)


def test_synthetic_ecg_shapes():
    """Verify synthetic ECG generator produces expected shapes at 100 Hz and 500 Hz."""
    sig_100 = generate_synthetic_ecg(n_channels=12, n_samples=1000, fs=100.0)
    assert sig_100.shape == (12, 1000)
    assert sig_100.dtype == np.float32

    sig_500 = generate_synthetic_ecg(n_channels=12, n_samples=5000, fs=500.0)
    assert sig_500.shape == (12, 5000)
    assert sig_500.dtype == np.float32


def test_validate_signal_shape_transposition():
    """Verify standard (channels, samples) shape validation and auto-transposition."""
    # Correct shape
    correct = np.zeros((12, 1000), dtype=np.float32)
    out = validate_signal_shape(correct, expected_channels=12, expected_samples=1000)
    assert out.shape == (12, 1000)

    # Transposed shape (samples, channels)
    transposed = np.zeros((1000, 12), dtype=np.float32)
    out_transposed = validate_signal_shape(transposed, expected_channels=12, expected_samples=1000)
    assert out_transposed.shape == (12, 1000)


def test_lead_subsets_shapes():
    """Verify shapes for all_12, single-lead (lead_I), and reduced-lead subsets."""
    ecg_12 = np.random.randn(12, 1000).astype(np.float32)

    # All 12 leads
    all_12 = select_leads(ecg_12, lead_names=PTBXL_LEAD_NAMES, target_leads=PTBXL_LEAD_NAMES)
    assert all_12.shape == (12, 1000)

    # Single-lead smartwatch baseline: Lead I
    lead_I = select_leads(ecg_12, lead_names=PTBXL_LEAD_NAMES, target_leads=["I"])
    assert lead_I.shape == (1, 1000)

    # Reduced 3-lead configuration: I, II, V2
    reduced_3 = select_leads(ecg_12, lead_names=PTBXL_LEAD_NAMES, target_leads=["I", "II", "V2"])
    assert reduced_3.shape == (3, 1000)


def test_zero_phase_filter_shapes():
    """Verify zero-phase filtering preserves exact temporal and channel shapes."""
    sig_100 = np.random.randn(12, 1000).astype(np.float32)
    filtered_100 = apply_bandpass_filter(sig_100, fs=100.0, lowcut=0.5, highcut=40.0)
    assert filtered_100.shape == (12, 1000)
    assert filtered_100.dtype == np.float32

    sig_500 = np.random.randn(12, 5000).astype(np.float32)
    filtered_500 = apply_bandpass_filter(sig_500, fs=500.0, lowcut=0.5, highcut=40.0)
    assert filtered_500.shape == (12, 5000)
    assert filtered_500.dtype == np.float32

    notched = apply_notch_filter(filtered_500, fs=500.0, notch_freq=50.0)
    assert notched.shape == (12, 5000)


def test_resample_and_standardize_length_shapes():
    """Verify resampling and length standardization produce expected sample dimensions."""
    sig = np.random.randn(12, 1000).astype(np.float32)

    # Downsample 100 Hz -> 50 Hz: 1000 samples -> 500 samples
    downsampled = resample_signal(sig, fs_in=100.0, fs_out=50.0)
    assert downsampled.shape == (12, 500)

    # Upsample 100 Hz -> 200 Hz: 1000 samples -> 2000 samples
    upsampled = resample_signal(sig, fs_in=100.0, fs_out=200.0)
    assert upsampled.shape == (12, 2000)

    # Standardize length (crop to 800)
    cropped = standardize_signal_length(sig, target_samples=800)
    assert cropped.shape == (12, 800)

    # Standardize length (pad to 1200)
    padded = standardize_signal_length(sig, target_samples=1200)
    assert padded.shape == (12, 1200)


def test_ecg_standard_scaler_shapes():
    """Verify ECGStandardScaler preserves shapes in 2D and 3D representations."""
    # 3D: (batch, channels, samples)
    train_3d = np.random.randn(8, 12, 1000).astype(np.float32)
    scaler = ECGStandardScaler(per_channel=True)
    scaler.fit(train_3d)

    assert scaler.mean_.shape == (12, 1)
    assert scaler.std_.shape == (12, 1)

    scaled_3d = scaler.transform(train_3d)
    assert scaled_3d.shape == (8, 12, 1000)

    # 2D: single record (channels, samples)
    single_2d = np.random.randn(12, 1000).astype(np.float32)
    scaled_2d = scaler.transform(single_2d)
    assert scaled_2d.shape == (12, 1000)

    # List of 2D records
    list_2d = [np.random.randn(12, 1000).astype(np.float32) for _ in range(4)]
    scaled_list = scaler.transform(list_2d)
    assert len(scaled_list) == 4
    for item in scaled_list:
        assert item.shape == (12, 1000)
