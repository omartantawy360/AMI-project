"""Unit tests for ECG preprocessing module."""

import numpy as np
import pytest

from ami_detection.preprocessing import (
    apply_bandpass_filter,
    apply_notch_filter,
    check_missing_and_artifacts,
    generate_synthetic_ecg,
    normalize_record,
    preprocess_ecg,
    resample_signal,
    standardize_signal_length,
    validate_signal_shape,
)


def test_validate_signal_shape_standard(sample_ecg_12lead):
    """Test shape validation with correct (12, 1000) shape."""
    out = validate_signal_shape(sample_ecg_12lead, expected_channels=12, expected_samples=1000)
    assert out.shape == (12, 1000)
    assert out.dtype == np.float32


def test_validate_signal_shape_transposed(sample_ecg_12lead):
    """Test automatic transposition from (1000, 12) to (12, 1000)."""
    transposed = sample_ecg_12lead.T  # (1000, 12)
    out = validate_signal_shape(transposed, expected_channels=12, expected_samples=1000)
    assert out.shape == (12, 1000)


def test_validate_signal_shape_invalid_channels():
    """Test ValueError is raised on unexpected channel count."""
    bad_data = np.zeros((8, 1000), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected 12 channels"):
        validate_signal_shape(bad_data, expected_channels=12)


def test_validate_signal_shape_invalid_ndim():
    """Test ValueError is raised for non-2D arrays."""
    with pytest.raises(ValueError, match="must be a 2D array"):
        validate_signal_shape(np.zeros((12, 100, 10)), expected_channels=12)


def test_check_missing_clean_signal(sample_ecg_12lead):
    """Clean signal should have zero invalid samples and no flatlined channels."""
    out, diag = check_missing_and_artifacts(sample_ecg_12lead)
    assert diag["invalid_count"] == 0
    assert diag["invalid_ratio"] == 0.0
    assert len(diag["flatlined_channels"]) == 0
    assert np.all(out == sample_ecg_12lead)


def test_check_missing_zero_fill():
    """Test NaN/Inf values are replaced with zero when within threshold."""
    ecg = np.ones((12, 100), dtype=np.float32)
    ecg[0, 5] = np.nan
    ecg[1, 10] = np.inf
    out, diag = check_missing_and_artifacts(ecg, max_missing_ratio=0.1, handle_missing="zero_fill")
    assert diag["invalid_count"] == 2
    assert out[0, 5] == 0.0
    assert out[1, 10] == 0.0


def test_check_missing_exceeds_threshold():
    """Test ValueError is raised when NaN ratio exceeds threshold."""
    ecg = np.full((12, 100), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="invalid samples"):
        check_missing_and_artifacts(ecg, max_missing_ratio=0.05)


def test_apply_bandpass_filter(sample_ecg_12lead):
    """Test bandpass filter maintains shape and removes DC baseline."""
    # Add DC offset to raw signal
    offset_ecg = sample_ecg_12lead + 5.0
    filtered = apply_bandpass_filter(offset_ecg, fs=100.0, lowcut=0.5, highcut=40.0)
    assert filtered.shape == offset_ecg.shape
    # DC offset should be attenuated near zero
    assert np.abs(np.mean(filtered)) < 0.2


def test_apply_bandpass_invalid_frequencies():
    """Highcut >= Nyquist should raise ValueError."""
    data = np.zeros((12, 500))
    with pytest.raises(ValueError, match="must be less than Nyquist"):
        apply_bandpass_filter(data, fs=100.0, lowcut=0.5, highcut=55.0)


def test_resample_signal():
    """Test polyphase resampling changes sample dimension appropriately."""
    data = np.random.randn(12, 1000).astype(np.float32)
    # Resample 100 Hz -> 50 Hz
    resampled = resample_signal(data, fs_in=100.0, fs_out=50.0)
    assert resampled.shape == (12, 500)


def test_standardize_signal_length():
    """Test cropping and padding to target samples."""
    # Crop test
    data_long = np.ones((12, 1200))
    cropped = standardize_signal_length(data_long, target_samples=1000)
    assert cropped.shape == (12, 1000)

    # Pad test
    data_short = np.ones((12, 800))
    padded = standardize_signal_length(data_short, target_samples=1000)
    assert padded.shape == (12, 1000)


def test_normalize_record():
    """Each lead should have zero mean and unit variance."""
    data = np.random.randn(12, 1000).astype(np.float32) * 5.0 + 10.0
    normed = normalize_record(data)
    for ch in range(12):
        assert pytest.approx(float(np.mean(normed[ch])), abs=1e-5) == 0.0
        assert pytest.approx(float(np.std(normed[ch])), abs=1e-3) == 1.0


def test_full_pipeline_execution(sample_ecg_12lead):
    """Test end-to-end preprocess_ecg pipeline."""
    proc, diag = preprocess_ecg(
        sample_ecg_12lead,
        fs=100.0,
        expected_channels=12,
        target_samples=1000,
        apply_bandpass=True,
        normalize=True,
    )
    assert proc.shape == (12, 1000)
    assert not np.any(np.isnan(proc))
    assert not np.any(np.isinf(proc))
