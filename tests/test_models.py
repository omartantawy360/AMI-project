"""Unit tests for feature extraction and 1D CNN model architectures."""

import numpy as np
import pytest
import torch

from ami_detection.features import extract_lead_features, extract_multichannel_features
from ami_detection.train_cnn import ConvBlock1D, ECG1DCNN


def test_extract_lead_features():
    """Verify statistical and morphological feature calculation on single lead."""
    signal = np.sin(np.linspace(0, 10 * np.pi, 1000)).astype(np.float64)
    feat = extract_lead_features(signal, lead_name="Lead_I")

    assert "Lead_I_mean" in feat
    assert "Lead_I_std" in feat
    assert "Lead_I_ptp" in feat
    assert "Lead_I_rms" in feat
    assert "Lead_I_zero_cross" in feat
    assert pytest.approx(feat["Lead_I_mean"], abs=1e-3) == 0.0
    assert feat["Lead_I_ptp"] > 1.8


def test_extract_multichannel_features(sample_ecg_12lead):
    """Verify extraction across 12 leads produces expected feature count."""
    features = extract_multichannel_features(sample_ecg_12lead)
    # 12 leads * 12 features per lead = 144 features
    assert len(features) == 144
    for val in features.values():
        assert not np.isnan(val)
        assert not np.isinf(val)


def test_conv_block_1d():
    """Verify ConvBlock1D downsampling and channel expansion."""
    block = ConvBlock1D(in_channels=12, out_channels=32, kernel_size=7, pool_size=2)
    x = torch.randn(4, 12, 1000)
    out = block(x)
    assert out.shape == (4, 32, 500)


def test_ecg_1d_cnn_forward():
    """Verify full 1D CNN forward pass shape."""
    model = ECG1DCNN(in_channels=12, seq_len=1000, base_channels=16, dropout=0.2)
    x = torch.randn(2, 12, 1000)
    out = model(x)
    # Output should be (batch_size, 1) raw logit
    assert out.shape == (2, 1)
    assert not torch.isnan(out).any()


def test_ecg_1d_cnn_reduced_lead():
    """Verify model flexibility for single-lead (future wearable simulation)."""
    model_single = ECG1DCNN(in_channels=1, seq_len=1000, base_channels=16)
    x_single = torch.randn(3, 1, 1000)
    out = model_single(x_single)
    assert out.shape == (3, 1)
