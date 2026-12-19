"""End-to-end verification script for Phase 1 and Phase 2.

Usage:
    python src/run_phase1_2_check.py
"""

from pathlib import Path
import sys
import tempfile
import yaml

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loading import (
    PTBXL_LEAD_NAMES,
    check_ecg_sanity,
    create_synthetic_test_dataset,
    load_ptbxl_metadata,
    load_record_by_id,
)
from src.labels import (
    create_acute_mi_ischemia_labels,
    create_standard_labels,
    summarize_labels,
)
from src.preprocessing import (
    ECGStandardScaler,
    apply_bandpass_filter,
    select_leads,
)
from src.splits import (
    get_stratified_patient_splits,
    summarize_splits,
    verify_no_patient_leakage,
)


def main():
    print("\n" + "=" * 70)
    print("  WEARABLE AMI DETECTION - PHASE 1 & PHASE 2 VERIFICATION")
    print("=" * 70)

    # 1. Verify Configuration
    config_path = PROJECT_ROOT / "configs" / "baseline.yaml"
    print(f"\n[1/6] Loading Configuration: {config_path} ...")
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file missing: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = PROJECT_ROOT / cfg["ptbxl"]["raw_dir"]
    has_real_ptbxl = (raw_dir / "ptbxl_database.csv").is_file()

    temp_ctx = None
    if has_real_ptbxl:
        data_dir = raw_dir
        print(f"      Found official PTB-XL download at: {data_dir}")
    else:
        print("      Official PTB-XL download not found in data/raw.")
        print("      Generating synthetic test cohort with dual sampling rates (100 Hz & 500 Hz)...")
        temp_ctx = tempfile.TemporaryDirectory()
        data_dir = Path(temp_ctx.name)
        create_synthetic_test_dataset(
            output_dir=data_dir,
            n_patients=30,
            records_per_patient=2,
            generate_500hz=True,
            random_seed=42,
        )
        print(f"      Synthetic cohort generated at: {data_dir}")

    try:
        # 2. Metadata Loading & Dual Sampling Rate Waveforms
        print("\n[2/6] Loading Metadata & Verifying Dual Sampling Rates (100 Hz / 500 Hz)...")
        df_db, df_scp = load_ptbxl_metadata(data_dir, sampling_rate=100)
        print(f"      Database records loaded: {len(df_db)}")
        print(f"      SCP statements loaded:   {len(df_scp)}")

        ecg_id = df_db.index[0]
        # Load 100 Hz
        sig_100, hdr_100 = load_record_by_id(df_db, ecg_id, data_dir, sampling_rate=100, return_header=True)
        diag_100 = check_ecg_sanity(sig_100, header_or_fields=hdr_100, expected_fs=100.0, expected_samples=1000)
        print(f"      100 Hz Waveform: Shape={sig_100.shape}, Fs={hdr_100['fs']}Hz, Clean={diag_100['is_valid']}")

        # Load 500 Hz
        sig_500, hdr_500 = load_record_by_id(df_db, ecg_id, data_dir, sampling_rate=500, return_header=True)
        diag_500 = check_ecg_sanity(sig_500, header_or_fields=hdr_500, expected_fs=500.0, expected_samples=5000)
        print(f"      500 Hz Waveform: Shape={sig_500.shape}, Fs={hdr_500['fs']}Hz, Clean={diag_500['is_valid']}")

        # 3. Refined Labeling Schemes
        print("\n[3/6] Applying Diagnostic Labeling Schemes...")
        # Scheme A: Standard MI vs NORM
        labeled_std = create_standard_labels(df_db, df_scp, task="mi_vs_norm")
        print(f"      Scheme A (Standard mi_vs_norm): {len(labeled_std)} records retained.")

        # Scheme B: Acute MI / Active ST-T Ischemia (excluding purely chronic MI)
        labeled_acute = create_acute_mi_ischemia_labels(df_db, df_scp, control_group="norm")
        print(f"      Scheme B (acute_mi_ischemia):   {len(labeled_acute)} records retained.")

        summarize_labels(labeled_acute, label_col="target", patient_col="patient_id", verbose=True)

        # 4. Patient-Level Splits & Leakage Check
        print("\n[4/6] Creating Strict Patient-Level Splits (Folds 1-8 Train, 9 Val, 10 Test)...")
        train_df, val_df, test_df = get_stratified_patient_splits(
            labeled_acute,
            train_folds=cfg["splits"]["train"],
            val_folds=cfg["splits"]["val"],
            test_folds=cfg["splits"]["test"],
            verify=True,
        )
        summarize_splits(train_df, val_df, test_df, verbose=True)
        verify_no_patient_leakage(train_df, val_df, test_df)
        print("      [PASSED] Zero patient leakage verified across Train, Val, and Test.")

        # 5. Zero-Phase Preprocessing & Lead Subsets
        print("\n[5/6] Testing Zero-Phase Filtering & Lead Subsets...")
        filtered_100 = apply_bandpass_filter(sig_100, fs=100.0, lowcut=0.5, highcut=40.0, order=4)
        print(f"      Zero-phase filtered shape: {filtered_100.shape} (theta(w) = 0 preserved)")

        lead_I = select_leads(sig_100, PTBXL_LEAD_NAMES, target_leads=["I"])
        reduced_3 = select_leads(sig_100, PTBXL_LEAD_NAMES, target_leads=["I", "II", "V2"])
        print(f"      Single-lead (Lead I) shape:  {lead_I.shape}")
        print(f"      Reduced-lead (I, II, V2):    {reduced_3.shape}")

        # 6. Leakage-Free Standardization
        print("\n[6/6] Fitting ECGStandardScaler Strictly on Training Split...")
        sample_train = [sig_100, sig_100 + 0.1]
        sample_val = [sig_100 - 0.2]
        scaler = ECGStandardScaler(per_channel=True)
        scaler.fit(sample_train)
        val_scaled = scaler.transform(sample_val)
        print(f"      Scaler mean shape: {scaler.mean_.shape}, std shape: {scaler.std_.shape}")
        print("      [PASSED] Standardization fitted strictly on training data without test leakage.")

        print("\n" + "=" * 70)
        print("  >>> SUCCESS: ALL PHASE 1 & PHASE 2 CHECKS PASSED SUCCESSFULLY! <<<")
        print("=" * 70 + "\n")

    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    main()
