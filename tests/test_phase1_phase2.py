"""Comprehensive unit tests for Phase 1 and Phase 2 implementation.

Verifies:
1. Environment & Config: configs/baseline.yaml structure, dual sampling rates (100 and 500 Hz),
   zero-phase filter parameters, folds, and lead subsets.
2. Data Loading: Safe ast.literal_eval parsing of scp_codes, dual-rate WFDB loading,
   proper (channels, samples) shape, and strict ECG sanity check.
3. Refined Labeling: Standard superclass schemes (mi_vs_norm, mi_vs_all),
   acute_mi_ischemia with active ST-T changes and chronic/old MI exclusion,
   and cohort summary statistics.
4. Strict Patient-Level Splits: strat_fold partitioning and verify_no_patient_leakage assertions.
5. Zero-Phase Preprocessing: Butterworth filtfilt zero-phase filtering, select_leads subsetting,
   and ECGStandardScaler fitted strictly on training data.
"""

from pathlib import Path
import tempfile
import yaml
import numpy as np
import pandas as pd
import pytest

from src.data_loading import (
    PTBXL_LEAD_NAMES,
    check_ecg_sanity,
    create_synthetic_test_dataset,
    load_ptbxl_database,
    load_ptbxl_metadata,
    load_record_by_id,
    load_scp_statements,
    load_wfdb_signal,
    parse_scp_codes,
)
from src.labels import (
    create_acute_mi_ischemia_labels,
    create_standard_labels,
    get_labeled_dataset,
    has_active_st_changes,
    summarize_labels,
)
from src.splits import (
    get_stratified_patient_splits,
    summarize_splits,
    verify_no_patient_leakage,
)
from src.preprocessing import (
    ECGStandardScaler,
    apply_bandpass_filter,
    apply_notch_filter,
    generate_synthetic_ecg,
    preprocess_ecg,
    select_leads,
    validate_signal_shape,
)


# =========================================================================
# 1. Environment & Config Tests
# =========================================================================

def test_baseline_config_content():
    """Verify configs/baseline.yaml has all required keys and biomedical specifications."""
    config_path = Path("configs/baseline.yaml")
    assert config_path.is_file(), "configs/baseline.yaml does not exist!"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Check PTB-XL paths
    assert "ptbxl" in cfg
    assert "raw_dir" in cfg["ptbxl"]
    assert "database_csv" in cfg["ptbxl"]
    assert "scp_statements_csv" in cfg["ptbxl"]

    # Check dual sampling rate support
    assert "sampling_rates" in cfg
    assert cfg["sampling_rates"]["low_res"] == 100
    assert cfg["sampling_rates"]["high_res"] == 500
    assert cfg["sampling_rates"]["expected_samples"][100] == 1000
    assert cfg["sampling_rates"]["expected_samples"][500] == 5000

    # Check zero-phase filter parameters
    filt = cfg["preprocessing"]["filter"]
    assert filt["zero_phase"] is True
    assert filt["lowcut"] == 0.5
    assert filt["highcut"] == 40.0
    assert filt["order"] == 4

    # Check official folds
    splits = cfg["splits"]
    assert splits["train"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert splits["val"] == [9]
    assert splits["test"] == [10]

    # Check lead subsets
    lead_subsets = cfg["lead_subsets"]
    assert len(lead_subsets["all_12"]) == 12
    assert lead_subsets["lead_I"] == ["I"]
    assert lead_subsets["reduced_3"] == ["I", "II", "V2"]


# =========================================================================
# 2. Data Loading Tests (Safe ast parsing, Dual Rates, Sanity Check)
# =========================================================================

@pytest.fixture(scope="module")
def mock_dataset_dual_fs():
    """Create a temporary mock PTB-XL directory with both 100 Hz and 500 Hz records."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        create_synthetic_test_dataset(
            output_dir=tmp_path,
            n_patients=30,
            records_per_patient=2,
            generate_500hz=True,
            random_seed=101,
        )
        yield tmp_path



def test_parse_scp_codes_safe():
    """Verify safe ast.literal_eval parsing of scp_codes with error handling."""
    # Standard valid stringified dict
    parsed = parse_scp_codes("{'AMI': 100.0, 'STE_': 80.0}")
    assert parsed == {"AMI": 100.0, "STE_": 80.0}

    # Already a dict
    parsed_dict = parse_scp_codes({"NORM": 100.0})
    assert parsed_dict == {"NORM": 100.0}

    # Empty / NaN cases
    assert parse_scp_codes("") == {}
    assert parse_scp_codes(np.nan) == {}
    assert parse_scp_codes(None) == {}

    # Malformed syntax should not crash, returns empty dict
    assert parse_scp_codes("{'AMI': invalid_syntax}") == {}


def test_load_ptbxl_metadata(mock_dataset_dual_fs):
    """Verify loading of metadata and SCP dictionary."""
    df_db, df_scp = load_ptbxl_metadata(mock_dataset_dual_fs, sampling_rate=100)
    assert len(df_db) == 60
    assert "scp_codes" in df_db.columns
    assert isinstance(df_db.iloc[0]["scp_codes"], dict)
    assert "strat_fold" in df_db.columns
    assert "filename_lr" in df_db.columns
    assert "filename_hr" in df_db.columns

    # SCP statements check
    assert "NORM" in df_scp.index
    assert "AMI" in df_scp.index


def test_dual_frequency_wfdb_loading(mock_dataset_dual_fs):
    """Verify WFDB loading supporting both 100 Hz (1000 samples) and 500 Hz (5000 samples)."""
    df_db, _ = load_ptbxl_metadata(mock_dataset_dual_fs, sampling_rate=100)
    ecg_id = df_db.index[0]

    # Load 100 Hz record
    sig_100, hdr_100 = load_record_by_id(
        df_db, ecg_id=ecg_id, dataset_dir=mock_dataset_dual_fs, sampling_rate=100, return_header=True
    )
    assert sig_100.shape == (12, 1000)
    assert sig_100.dtype == np.float32
    assert hdr_100["fs"] == 100
    assert hdr_100["sig_name"] == PTBXL_LEAD_NAMES

    # Load 500 Hz record
    sig_500, hdr_500 = load_record_by_id(
        df_db, ecg_id=ecg_id, dataset_dir=mock_dataset_dual_fs, sampling_rate=500, return_header=True
    )
    assert sig_500.shape == (12, 5000)
    assert sig_500.dtype == np.float32
    assert hdr_500["fs"] == 500
    assert hdr_500["sig_name"] == PTBXL_LEAD_NAMES


def test_check_ecg_sanity_clean(mock_dataset_dual_fs):
    """Sanity check passes for clean 100 Hz and 500 Hz signals."""
    df_db, _ = load_ptbxl_metadata(mock_dataset_dual_fs, sampling_rate=100)
    ecg_id = df_db.index[0]

    # 100 Hz check
    sig_100, hdr_100 = load_record_by_id(
        df_db, ecg_id=ecg_id, dataset_dir=mock_dataset_dual_fs, sampling_rate=100, return_header=True
    )
    diag_100 = check_ecg_sanity(
        sig_100,
        header_or_fields=hdr_100,
        expected_fs=100.0,
        expected_leads=PTBXL_LEAD_NAMES,
        expected_samples=1000,
        strict=True,
    )
    assert diag_100["is_valid"] is True
    assert diag_100["nan_count"] == 0
    assert diag_100["inf_count"] == 0

    # 500 Hz check
    sig_500, hdr_500 = load_record_by_id(
        df_db, ecg_id=ecg_id, dataset_dir=mock_dataset_dual_fs, sampling_rate=500, return_header=True
    )
    diag_500 = check_ecg_sanity(
        sig_500,
        header_or_fields=hdr_500,
        expected_fs=500.0,
        expected_leads=PTBXL_LEAD_NAMES,
        expected_samples=5000,
        strict=True,
    )
    assert diag_500["is_valid"] is True


def test_check_ecg_sanity_catches_corrupted():
    """Sanity check strictly catches NaNs, Infs, wrong sample rates, and flatlines."""
    bad_sig = np.zeros((12, 1000), dtype=np.float32)
    bad_sig[0, 10] = np.nan
    bad_sig[1, 20] = np.inf

    # Should raise error when strict=True
    with pytest.raises(ValueError, match="Sanity check failed"):
        check_ecg_sanity(bad_sig, strict=True)

    # Should report violations when strict=False
    diag = check_ecg_sanity(bad_sig, strict=False)
    assert diag["is_valid"] is False
    assert diag["nan_count"] == 1
    assert diag["inf_count"] == 1
    assert len(diag["flatlined_channels"]) > 0


# =========================================================================
# 3. Refined Labeling Tests
# =========================================================================

def test_has_active_st_changes():
    """Verify detection of active ischemic and ST-T statements."""
    has_active, matched = has_active_st_changes({"AMI", "STE_"})
    assert has_active is True
    assert set(matched) == {"AMI", "STE_"}

    has_active, matched = has_active_st_changes({"ISCA", "STD_"})
    assert has_active is True

    # Pure chronic/normal should not match active changes
    has_active, matched = has_active_st_changes({"NORM", "OLDMI"})
    assert has_active is False
    assert len(matched) == 0


def test_standard_labeling_schemes(mock_dataset_dual_fs):
    """Verify standard superclass schemes mi_vs_norm and mi_vs_all."""
    df_db, df_scp = load_ptbxl_metadata(mock_dataset_dual_fs, sampling_rate=100)

    # mi_vs_norm
    df_norm = create_standard_labels(df_db, df_scp, task="mi_vs_norm")
    assert "target" in df_norm.columns
    assert set(df_norm["target"].unique()) == {0, 1}

    # mi_vs_all
    df_all = create_standard_labels(df_db, df_scp, task="mi_vs_all")
    assert "target" in df_all.columns
    assert set(df_all["target"].unique()) == {0, 1}


def test_acute_mi_ischemia_labeling_excludes_chronic(mock_dataset_dual_fs):
    """Verify acute_mi_ischemia isolates acute records and strictly excludes purely chronic MI."""
    df_db, df_scp = load_ptbxl_metadata(mock_dataset_dual_fs, sampling_rate=100)

    labeled = create_acute_mi_ischemia_labels(df_db, df_scp, control_group="norm")
    assert "target" in labeled.columns
    assert set(labeled["target"].unique()) == {0, 1}

    # Verify that purely chronic/old MI cases were excluded
    # The synthetic dataset has Patient % 3 == 1 as OLDMI/IMI without active changes
    # None of the records in labeled should have is_chronic_old_mi == True
    assert not labeled["is_chronic_old_mi"].any(), "Purely chronic/old MI was not excluded!"

    # Positive records must have active ST changes or acute report
    pos_records = labeled[labeled["target"] == 1]
    for _, row in pos_records.iterrows():
        has_active = len(row["active_st_codes"]) > 0 or len(row["acute_report_matched"]) > 0
        assert has_active, "Positive acute record has no active ST codes or acute report indicators!"


def test_summarize_labels(mock_dataset_dual_fs):
    """Verify cohort summary calculates records, unique patients, and imbalance ratio."""
    df_db, df_scp = load_ptbxl_metadata(mock_dataset_dual_fs, sampling_rate=100)
    labeled = create_acute_mi_ischemia_labels(df_db, df_scp, control_group="norm")

    summary = summarize_labels(labeled, label_col="target", patient_col="patient_id", verbose=False)

    assert summary["total_records"] == len(labeled)
    assert summary["positive_records"] > 0
    assert summary["negative_records"] > 0
    assert summary["total_patients"] > 0
    assert summary["imbalance_ratio_neg_to_pos"] > 0
    assert summary["overlapping_patients_between_classes"] == 0


# =========================================================================
# 4. Strict Patient-Level Splits Tests
# =========================================================================

def test_stratified_patient_splits_no_leakage(mock_dataset_dual_fs):
    """Verify strat_fold partitioning and zero patient leakage across splits."""
    df_db, df_scp = load_ptbxl_metadata(mock_dataset_dual_fs, sampling_rate=100)
    labeled = get_labeled_dataset(df_db, df_scp, scheme="acute_mi_ischemia")

    train_df, val_df, test_df = get_stratified_patient_splits(
        labeled,
        train_folds=[1, 2, 3, 4, 5, 6, 7, 8],
        val_folds=[9],
        test_folds=[10],
        verify=True,
    )

    # Verify partitions are non-empty
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0

    # Explicit check
    train_pts = set(train_df["patient_id"])
    val_pts = set(val_df["patient_id"])
    test_pts = set(test_df["patient_id"])

    assert len(train_pts & val_pts) == 0, "Patient leakage: Train & Val!"
    assert len(train_pts & test_pts) == 0, "Patient leakage: Train & Test!"
    assert len(val_pts & test_pts) == 0, "Patient leakage: Val & Test!"


def test_verify_no_patient_leakage_assertion_failure():
    """Verify that verify_no_patient_leakage raises AssertionError upon artificial leakage."""
    train_df = pd.DataFrame({"patient_id": [101, 102, 103], "target": [1, 0, 1]})
    val_df = pd.DataFrame({"patient_id": [104, 105], "target": [0, 1]})
    # Patient 101 artificially leaks into test set
    test_df = pd.DataFrame({"patient_id": [101, 106], "target": [1, 0]})

    with pytest.raises(AssertionError, match="CRITICAL PATIENT DATA LEAKAGE"):
        verify_no_patient_leakage(train_df, val_df, test_df)


def test_summarize_splits(mock_dataset_dual_fs):
    """Verify summarize_splits returns proper breakdown."""
    df_db, df_scp = load_ptbxl_metadata(mock_dataset_dual_fs, sampling_rate=100)
    labeled = get_labeled_dataset(df_db, df_scp, scheme="acute_mi_ischemia")
    train_df, val_df, test_df = get_stratified_patient_splits(labeled)

    summary = summarize_splits(train_df, val_df, test_df, verbose=False)
    assert summary["train"]["records"] == len(train_df)
    assert summary["val"]["records"] == len(val_df)
    assert summary["test"]["records"] == len(test_df)
    assert summary["total_records"] == len(train_df) + len(val_df) + len(test_df)


# =========================================================================
# 5. Zero-Phase Preprocessing Tests
# =========================================================================

def test_zero_phase_filtering_preserves_peak_timing():
    """Verify zero-phase Butterworth filtfilt does NOT shift the time alignment of peaks.

    A causal IIR filter shifts peaks forward in time; filtfilt must preserve exact sample index.
    """
    fs = 500.0
    n_samples = 2000
    t = np.linspace(0, n_samples / fs, n_samples, endpoint=False)

    # Create a sharp Gaussian peak (simulating R-peak / J-point)
    center_idx = 1000
    peak_sig = np.exp(-((t - t[center_idx]) ** 2) / (2 * 0.005**2))[np.newaxis, :]  # shape (1, n_samples)

    # Filter with zero-phase bandpass (0.5 - 40 Hz)
    filtered = apply_bandpass_filter(peak_sig, fs=fs, lowcut=0.5, highcut=40.0, order=4)

    # Peak index must remain exactly at center_idx (zero phase shift)
    filtered_peak_idx = int(np.argmax(filtered[0, :]))
    assert filtered_peak_idx == center_idx, (
        f"Phase distortion detected! Original peak at {center_idx}, filtered at {filtered_peak_idx}"
    )


def test_select_leads():
    """Verify lead selection for smartwatch simulation and reduced lead configurations."""
    ecg = np.random.randn(12, 1000).astype(np.float32)
    all_leads = PTBXL_LEAD_NAMES

    # Single-lead smartwatch baseline: Lead I
    lead_I = select_leads(ecg, lead_names=all_leads, target_leads=["I"])
    assert lead_I.shape == (1, 1000)
    np.testing.assert_array_equal(lead_I[0], ecg[0])

    # Reduced 3-lead configuration: I, II, V2
    reduced_3 = select_leads(ecg, lead_names=all_leads, target_leads=["I", "II", "V2"])
    assert reduced_3.shape == (3, 1000)
    np.testing.assert_array_equal(reduced_3[0], ecg[0])   # Lead I is index 0
    np.testing.assert_array_equal(reduced_3[1], ecg[1])   # Lead II is index 1
    np.testing.assert_array_equal(reduced_3[2], ecg[7])   # V2 is index 7

    # Non-existent lead should raise ValueError
    with pytest.raises(ValueError, match="Target lead 'XYZ' not present"):
        select_leads(ecg, lead_names=all_leads, target_leads=["XYZ"])


def test_ecg_standard_scaler_patient_leakage_safety():
    """Verify ECGStandardScaler fits strictly on training data without test leakage."""
    rng = np.random.RandomState(42)

    # Training signals: mean ~ 2.0, std ~ 3.0
    train_signals = rng.normal(loc=2.0, scale=3.0, size=(10, 12, 1000)).astype(np.float32)

    # Test signals: mean ~ 10.0, std ~ 5.0 (different distribution)
    test_signals = rng.normal(loc=10.0, scale=5.0, size=(5, 12, 1000)).astype(np.float32)

    scaler = ECGStandardScaler(per_channel=True)
    scaler.fit(train_signals)

    assert scaler.is_fitted_ is True
    # Learned mean should be close to 2.0
    assert np.allclose(scaler.mean_, 2.0, atol=0.2)
    # Learned std should be close to 3.0
    assert np.allclose(scaler.std_, 3.0, atol=0.2)

    # Standardize training data
    train_scaled = scaler.transform(train_signals)
    assert np.allclose(np.mean(train_scaled), 0.0, atol=1e-2)
    assert np.allclose(np.std(train_scaled), 1.0, atol=1e-2)

    # Transform test signals with TRAINING statistics (no leakage)
    test_scaled = scaler.transform(test_signals)
    # Since test mean is 10.0, (10 - 2) / 3 ~ 2.67 != 0.0
    assert not np.isclose(np.mean(test_scaled), 0.0, atol=0.5)

    # Verify inverse transform recovers original
    reconstructed = scaler.inverse_transform(train_scaled)
    np.testing.assert_allclose(reconstructed, train_signals, atol=1e-5)
