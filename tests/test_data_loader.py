"""Unit tests for PTB-XL metadata loading, label mapping, and patient splits."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from ami_detection.data_loader import (
    get_patient_splits,
    load_ptbxl_metadata,
    load_wfdb_signal,
    map_diagnostic_labels,
)
from ami_detection.utils import check_patient_leakage


def test_load_metadata_and_scp(mock_dataset_dir):
    """Test loading database metadata and SCP dictionary."""
    df_meta, df_scp = load_ptbxl_metadata(mock_dataset_dir, sampling_rate=100)
    assert len(df_meta) == 20
    assert "scp_codes" in df_meta.columns
    assert isinstance(df_meta.iloc[0]["scp_codes"], dict)
    assert "AMI" in df_scp.index
    assert "NORM" in df_scp.index


def test_map_diagnostic_labels(mock_dataset_dir):
    """Test mapping SCP codes to binary AMI vs NORM labels."""
    df_meta, df_scp = load_ptbxl_metadata(mock_dataset_dir, sampling_rate=100)
    labeled = map_diagnostic_labels(df_meta, df_scp, task="ami_vs_norm")

    assert "target" in labeled.columns
    assert set(labeled["target"].unique()).issubset({0, 1})
    # Balanced mock generation has equal distribution
    assert (labeled["target"] == 1).sum() > 0
    assert (labeled["target"] == 0).sum() > 0


def test_patient_splits_no_leakage(mock_dataset_dir):
    """Test that train, val, and test splits have mutually exclusive patient IDs."""
    df_meta, df_scp = load_ptbxl_metadata(mock_dataset_dir, sampling_rate=100)
    labeled = map_diagnostic_labels(df_meta, df_scp, task="ami_vs_norm")

    train_df, val_df, test_df = get_patient_splits(
        labeled,
        train_folds=[1, 2, 3, 4, 5, 6, 7, 8],
        val_folds=[9],
        test_folds=[10],
    )

    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    test_patients = set(test_df["patient_id"])

    assert len(train_patients & val_patients) == 0, "Patient leakage between train and val!"
    assert len(train_patients & test_patients) == 0, "Patient leakage between train and test!"
    assert len(val_patients & test_patients) == 0, "Patient leakage between val and test!"


def test_check_patient_leakage_raises_error():
    """Verify check_patient_leakage catches artificial leakage."""
    train_pts = [101, 102, 103, 104]
    val_pts = [105, 106]
    test_pts = [104, 107]  # Patient 104 leaks between train and test!

    with pytest.raises(ValueError, match="Patient leakage detected between TRAIN and TEST"):
        check_patient_leakage(train_pts, val_pts, test_pts)


def test_load_wfdb_signal(mock_dataset_dir):
    """Test loading WFDB signal waveform file."""
    df_meta, _ = load_ptbxl_metadata(mock_dataset_dir, sampling_rate=100)
    record_rel_path = df_meta.iloc[0]["filename_lr"]
    full_path = mock_dataset_dir / record_rel_path

    sig = load_wfdb_signal(full_path)
    assert sig.shape == (12, 1000)
    assert sig.dtype == np.float32 or sig.dtype == "float32"
