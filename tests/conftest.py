"""Pytest fixtures for ECG signal processing and model testing."""

from pathlib import Path
import sys
import tempfile
import numpy as np
import pytest

# Ensure repository root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ami_detection.data_loader import create_synthetic_test_dataset
from ami_detection.preprocessing import generate_synthetic_ecg



@pytest.fixture
def sample_ecg_12lead():
    """Return synthetic 12-lead ECG array of shape (12, 1000) at 100 Hz."""
    return generate_synthetic_ecg(
        n_channels=12,
        n_samples=1000,
        fs=100.0,
        heart_rate_bpm=60.0,
        ami_pattern=False,
        random_seed=42,
    )


@pytest.fixture
def sample_ecg_ami():
    """Return synthetic 12-lead ECG array with AMI ST-elevation morphology."""
    return generate_synthetic_ecg(
        n_channels=12,
        n_samples=1000,
        fs=100.0,
        heart_rate_bpm=75.0,
        ami_pattern=True,
        random_seed=123,
    )


@pytest.fixture
def mock_dataset_dir():
    """Create a temporary directory containing a synthetic PTB-XL dataset."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        create_synthetic_test_dataset(
            output_dir=tmp_path,
            n_patients=10,
            records_per_patient=2,
            fs=100.0,
            n_samples=1000,
        )
        yield tmp_path
