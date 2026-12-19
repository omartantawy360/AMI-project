"""Inspect PTB-XL ECG dataset metadata, diagnostic labels, and waveforms."""

import argparse
from pathlib import Path
import sys
import pandas as pd

from ami_detection.config import load_config
from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    load_ptbxl_metadata,
    load_wfdb_signal,
    map_diagnostic_labels,
)
from ami_detection.preprocessing import preprocess_ecg
from ami_detection.visualization import plot_filter_comparison, plot_multichannel_ecg


def inspect_dataset(raw_dir: str, use_mock: bool = False, sampling_rate: int = 100) -> None:
    data_path = Path(raw_dir)

    print("=" * 65)
    print("PTB-XL ECG Dataset Inspection")
    print("=" * 65)

    if not data_path.exists() or not (data_path / "ptbxl_database.csv").exists():
        if not use_mock:
            print(f"[-] PTB-XL dataset directory not found at: {data_path.resolve()}")
            print("\nHow to acquire PTB-XL:")
            print("  1. Visit: https://physionet.org/content/ptb-xl/1.0.3/")
            print("  2. Download 'ptbxl_database.csv', 'scp_statements.csv', and 'records100/'")
            print(f"  3. Extract into: {data_path.resolve()}\n")
            print("To inspect using a mock synthetic dataset right now, run:")
            print("  python scripts/inspect_dataset.py --use-mock\n")
            return
        else:
            print("[*] Generating temporary synthetic dataset for software inspection...")
            mock_dir = Path("data/processed/synthetic_demo")
            create_synthetic_test_dataset(mock_dir, n_patients=10, records_per_patient=2, fs=sampling_rate)
            data_path = mock_dir
            print(f"[+] Synthetic demo created at: {mock_dir.resolve()}\n")

    # 1. Load metadata and statements
    df_meta, df_scp = load_ptbxl_metadata(data_path, sampling_rate=sampling_rate)
    print(f"Total ECG Records Loaded: {len(df_meta):,}")
    print(f"Distinct Patient IDs   : {df_meta['patient_id'].nunique():,}")
    print(f"Patient Folds Present  : {sorted(df_meta['strat_fold'].unique().tolist())}")

    # 2. Map diagnostic labels
    labeled_df = map_diagnostic_labels(df_meta, df_scp, task="ami_vs_norm")
    pos_count = int((labeled_df["target"] == 1).sum())
    neg_count = int((labeled_df["target"] == 0).sum())
    total_included = len(labeled_df)

    print("\nDiagnostic Label Mapping (Task: AMI vs. NORM):")
    print(f"  Total Included Records : {total_included:,}")
    print(f"  Positive Class (AMI)   : {pos_count:,} ({pos_count / total_included:.1%})")
    print(f"  Negative Class (NORM)  : {neg_count:,} ({neg_count / total_included:.1%})")
    print(f"  Excluded/Ambiguous     : {len(df_meta) - total_included:,}")

    # 3. Waveform inspection
    sample_row = labeled_df.iloc[0]
    filename_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    record_file = data_path / sample_row[filename_col]

    print(f"\nInspecting sample record: {record_file}")
    raw_signal = load_wfdb_signal(record_file)
    print(f"  Raw Signal Shape    : {raw_signal.shape} (channels, samples)")

    proc_signal, diag = preprocess_ecg(raw_signal, fs=float(sampling_rate))
    print(f"  Processed Shape     : {proc_signal.shape}")
    print(f"  Signal Diagnostics  : Invalid samples = {diag['invalid_count']}, Flat channels = {diag['flatlined_channels']}")

    # 4. Generate visualization
    save_fig_dir = Path("reports/figures")
    save_fig_dir.mkdir(parents=True, exist_ok=True)

    fig_path = save_fig_dir / "sample_record_inspection.png"
    plot_multichannel_ecg(
        proc_signal,
        fs=float(sampling_rate),
        title=f"Sample Record ECG ({'AMI' if sample_row['target'] == 1 else 'Normal'})",
        save_path=fig_path,
    )
    print(f"[+] Saved 12-lead waveform plot to: {fig_path.resolve()}")

    filt_cmp_path = save_fig_dir / "filter_comparison.png"
    plot_filter_comparison(
        raw_signal,
        proc_signal,
        fs=float(sampling_rate),
        save_path=filt_cmp_path,
    )
    print(f"[+] Saved filter comparison plot to: {filt_cmp_path.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect PTB-XL ECG dataset")
    parser.add_argument("--use-mock", action="store_true", help="Use synthetic dataset for verification")
    parser.add_argument("--sampling-rate", type=int, default=100, help="Sampling frequency (100 or 500)")
    args = parser.parse_args()

    cfg = load_config()
    inspect_dataset(raw_dir=cfg.dataset.raw_dir, use_mock=args.use_mock, sampling_rate=args.sampling_rate)
