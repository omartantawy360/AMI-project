"""Data loading and dataset management module for PTB-XL and wearable ECG records.

Handles reading metadata, SCP diagnostic code mapping, patient-level splits,
and WFDB waveform ingestion.
"""

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import wfdb

from ami_detection.preprocessing import (
    generate_synthetic_ecg,
    preprocess_ecg,
    validate_signal_shape,
)
from ami_detection.utils import check_patient_leakage


# Standard 12-lead layout defined in PTB-XL documentation
PTBXL_LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@dataclass
class WearableECGRecord:
    """Documented data interface for future external/wearable ECG recordings.

    Specifications:
        lead_names: List of measured channel names (e.g. ['Lead_I'] or ['Wrist_Ch1']).
        sampling_rate: Sampling frequency in Hertz (Hz).
        signal: 2D numpy array of shape (channels, samples).
        unit: Signal units (typically 'mV' or 'uV').
        patient_id: Optional identifier for patient-level isolation.
        device_id: Identifier of the recording device/sensor hardware.
    """
    lead_names: List[str]
    sampling_rate: float
    signal: np.ndarray
    unit: str = "mV"
    patient_id: Optional[str] = None
    device_id: Optional[str] = None


def load_ptbxl_metadata(
    dataset_dir: Union[str, Path],
    sampling_rate: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load PTB-XL database CSV and SCP statements dictionary.

    Args:
        dataset_dir: Path to directory containing 'ptbxl_database.csv' and 'scp_statements.csv'.
        sampling_rate: 100 or 500 Hz.

    Returns:
        Tuple of (metadata_df, scp_statements_df).

    Raises:
        FileNotFoundError: If metadata files are missing.
    """
    data_path = Path(dataset_dir)
    db_file = data_path / "ptbxl_database.csv"
    scp_file = data_path / "scp_statements.csv"

    if not db_file.exists():
        raise FileNotFoundError(
            f"PTB-XL metadata file not found at {db_file}. "
            f"Please download the dataset following instructions in data/README.md"
        )
    if not scp_file.exists():
        raise FileNotFoundError(f"SCP statements file not found at {scp_file}.")

    # Parse metadata
    df = pd.read_csv(db_file, index_col="ecg_id")
    # Parse stringified dicts in scp_codes column
    df["scp_codes"] = df["scp_codes"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else {}
    )

    # Parse SCP statements mapping
    scp_df = pd.read_csv(scp_file, index_col=0)

    # Validate filename column for requested sampling rate
    filename_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    if filename_col not in df.columns:
        raise ValueError(f"Requested filename column '{filename_col}' not found in metadata.")

    return df, scp_df


def map_diagnostic_labels(
    df: pd.DataFrame,
    scp_df: pd.DataFrame,
    task: str = "ami_vs_norm",
    min_confidence: float = 50.0,
) -> pd.DataFrame:
    """Map granular SCP codes to classification target labels.

    SCIENTIFIC NOTE:
    PTB-XL labels represent institutional diagnostic archive readings. An 'MI' label
    does NOT guarantee that an acute infarction event was occurring in real time during
    a 10-second measurement.

    Classes for 'ami_vs_norm':
        - 1 (Positive): Records where at least one code maps to diagnostic_class == 'MI'
          with likelihood >= min_confidence.
        - 0 (Negative): Records with 'NORM' diagnostic superclass and NO MI codes.
        - Ambiguous/Mixed records are excluded to prevent label contamination.
    """
    # Create lookup dictionary mapping SCP code -> diagnostic_class
    diag_map = scp_df["diagnostic_class"].dropna().to_dict()

    labels = []
    included = []

    for _, row in df.iterrows():
        scp_dict = row["scp_codes"]
        # Find all diagnostic classes associated with codes meeting confidence threshold
        active_classes = set()
        for code, conf in scp_dict.items():
            if conf >= min_confidence and code in diag_map:
                active_classes.add(diag_map[code])

        if task == "ami_vs_norm":
            if "MI" in active_classes:
                labels.append(1)
                included.append(True)
            elif "NORM" in active_classes and "MI" not in active_classes:
                labels.append(0)
                included.append(True)
            else:
                # Exclude records that are non-MI other pathology (e.g. STTC, CD, HYP)
                labels.append(-1)
                included.append(False)
        elif task in ("mi_vs_all", "mi_all_vs_other"):
            if "MI" in active_classes:
                labels.append(1)
                included.append(True)
            elif len(active_classes) > 0:
                # Include NORM and all non-MI hard negatives (STTC, CD, HYP)
                labels.append(0)
                included.append(True)
            else:
                labels.append(-1)
                included.append(False)
        else:
            raise ValueError(f"Unsupported labeling task: {task}")

    df_out = df.copy()
    df_out["target"] = labels
    df_out["is_included"] = included
    return df_out[df_out["is_included"]].copy()


def load_wfdb_signal(record_path: Union[str, Path]) -> np.ndarray:
    """Load raw ECG waveform from WFDB format (.dat and .hea files).

    Returns:
        Array of shape (channels, samples), e.g. (12, 1000).
    """
    path_str = str(record_path)
    # Remove extension if provided, as wfdb takes record stem
    if path_str.endswith(".dat") or path_str.endswith(".hea"):
        path_str = str(Path(path_str).with_suffix(""))

    signal_data, fields = wfdb.rdsamp(path_str)
    # wfdb.rdsamp returns (samples, channels)
    return signal_data.T.astype(np.float32)


def get_patient_splits(
    metadata_df: pd.DataFrame,
    train_folds: List[int] = (1, 2, 3, 4, 5, 6, 7, 8),
    val_folds: List[int] = (9,),
    test_folds: List[int] = (10,),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split metadata into train, validation, and test subsets based on strat_fold.

    Verifies patient isolation across splits to strictly prevent patient data leakage.
    """
    train_df = metadata_df[metadata_df["strat_fold"].isin(train_folds)].copy()
    val_df = metadata_df[metadata_df["strat_fold"].isin(val_folds)].copy()
    test_df = metadata_df[metadata_df["strat_fold"].isin(test_folds)].copy()

    # Verify patient isolation
    check_patient_leakage(
        train_patients=train_df["patient_id"],
        val_patients=val_df["patient_id"],
        test_patients=test_df["patient_id"],
    )

    return train_df, val_df, test_df


def create_synthetic_test_dataset(
    output_dir: Union[str, Path],
    n_patients: int = 20,
    records_per_patient: int = 2,
    fs: float = 100.0,
    n_samples: int = 1000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a valid mock PTB-XL directory structure and synthetic dataset for testing.

    DISCLAIMER: Purely for software testing and pipeline validation.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_dir = out_dir / "records100" / "synthetic"
    records_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = []
    ecg_id = 1

    for p_idx in range(1, n_patients + 1):
        patient_id = 1000 + p_idx
        is_ami_patient = (p_idx % 2 == 0)
        group_idx = (p_idx - 1) // 2
        fold = (group_idx % 10) + 1

        for r_idx in range(records_per_patient):
            ami_record = is_ami_patient
            sig = generate_synthetic_ecg(
                n_channels=12,
                n_samples=n_samples,
                fs=fs,
                ami_pattern=ami_record,
                random_seed=ecg_id,
            )

            record_name = f"synth_{ecg_id:05d}"
            # Save WFDB format (.hea + .dat)
            wfdb.wrsamp(
                record_name=record_name,
                fs=int(fs),
                units=["mV"] * 12,
                sig_name=PTBXL_LEAD_NAMES,
                p_signal=sig.T,
                fmt=["16"] * 12,
                write_dir=str(records_dir),
            )

            rel_filename = f"records100/synthetic/{record_name}"
            scp_codes = {"AMI": 100.0} if ami_record else {"NORM": 100.0}

            metadata_rows.append({
                "ecg_id": ecg_id,
                "patient_id": patient_id,
                "age": 55,
                "sex": 0 if p_idx % 2 == 0 else 1,
                "strat_fold": fold,
                "filename_lr": rel_filename,
                "filename_hr": rel_filename,
                "scp_codes": str(scp_codes),
            })
            ecg_id += 1

    df_meta = pd.DataFrame(metadata_rows).set_index("ecg_id")
    df_meta.to_csv(out_dir / "ptbxl_database.csv")

    scp_rows = [
        {"code": "AMI", "diagnostic_class": "MI", "description": "Anterior Myocardial Infarction"},
        {"code": "NORM", "diagnostic_class": "NORM", "description": "Normal ECG"},
    ]
    df_scp = pd.DataFrame(scp_rows).set_index("code")
    df_scp.to_csv(out_dir / "scp_statements.csv")

    return df_meta, df_scp
