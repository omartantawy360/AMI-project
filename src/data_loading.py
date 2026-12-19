"""Data loading module for PTB-XL ECG database and WFDB waveforms.

Supports:
- Safe parsing of scp_codes dictionaries via ast.literal_eval.
- Dual sampling rate loading: 100 Hz (filename_lr) and 500 Hz (filename_hr).
- Returning waveforms formatted as (channels, samples).
- Rigorous sanity checks verifying sampling rates, lead names, shapes, and absence of NaNs/Infs.
"""

import ast
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import wfdb

logger = logging.getLogger(__name__)

# Standard 12-lead layout in PTB-XL records
PTBXL_LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def parse_scp_codes(val: Union[str, dict, float]) -> Dict[str, float]:
    """Safely parse scp_codes string representation into a Python dictionary.

    Args:
        val: Stringified dictionary, existing dict, or NaN.

    Returns:
        Dict mapping SCP code string to confidence/likelihood float.
    """
    if isinstance(val, dict):
        return {str(k): float(v) for k, v in val.items()}
    if pd.isna(val) or val is None or val == "":
        return {}
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, dict):
                return {str(k): float(v) for k, v in parsed.items()}
            return {}
        except (ValueError, SyntaxError) as err:
            logger.warning("Failed to parse scp_codes string '%s': %s", val, err)
            return {}
    return {}


def load_ptbxl_database(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Load ptbxl_database.csv and parse scp_codes column.

    Args:
        csv_path: Path to ptbxl_database.csv.

    Returns:
        DataFrame indexed by ecg_id with parsed scp_codes.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"PTB-XL database file not found at: {path}")

    df = pd.read_csv(path)
    if "ecg_id" in df.columns:
        df = df.set_index("ecg_id")

    if "scp_codes" in df.columns:
        df["scp_codes"] = df["scp_codes"].apply(parse_scp_codes)
    else:
        raise ValueError(f"Required column 'scp_codes' missing from {path}")

    return df


def load_scp_statements(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Load scp_statements.csv mapping table.

    Args:
        csv_path: Path to scp_statements.csv.

    Returns:
        DataFrame indexed by statement code string.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"SCP statements file not found at: {path}")

    # Index column 0 is the diagnostic/form/rhythm code string
    df = pd.read_csv(path, index_col=0)
    return df


def load_ptbxl_metadata(
    dataset_dir: Union[str, Path],
    sampling_rate: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load both ptbxl_database.csv and scp_statements.csv from a PTB-XL directory.

    Args:
        dataset_dir: Root directory of PTB-XL containing CSV files.
        sampling_rate: 100 or 500 Hz. Used to validate existence of filename columns.

    Returns:
        Tuple of (df_database, df_scp_statements).
    """
    dir_path = Path(dataset_dir)
    db_path = dir_path / "ptbxl_database.csv"
    scp_path = dir_path / "scp_statements.csv"

    df_db = load_ptbxl_database(db_path)
    df_scp = load_scp_statements(scp_path)

    # Validate that filename column for requested rate is present
    target_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    if target_col not in df_db.columns:
        raise ValueError(
            f"Expected filename column '{target_col}' for {sampling_rate} Hz not found in database."
        )

    return df_db, df_scp


def load_wfdb_signal(
    record_path: Union[str, Path],
    return_header: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """Load ECG waveform from WFDB record files (.hea / .dat).

    Ensures the returned signal array is formatted as (channels, samples).

    Args:
        record_path: Path to record stem or .dat/.hea file.
        return_header: If True, returns (signal_array, fields_dict).

    Returns:
        signal_array of shape (channels, samples) and dtype float32,
        or tuple (signal_array, header_fields) if return_header=True.
    """
    p = Path(record_path)
    # Strip extension if passed directly
    if p.suffix in [".hea", ".dat"]:
        record_stem = str(p.with_suffix(""))
    else:
        record_stem = str(p)

    try:
        p_signal, fields = wfdb.rdsamp(record_stem)
    except Exception as exc:
        raise IOError(f"Failed to load WFDB record from '{record_stem}': {exc}") from exc

    # wfdb.rdsamp returns array of shape (samples, channels)
    # Transpose to standard biomedical ML shape: (channels, samples)
    signal = p_signal.T.astype(np.float32)

    if return_header:
        return signal, fields
    return signal


def load_record_by_id(
    df: pd.DataFrame,
    ecg_id: int,
    dataset_dir: Union[str, Path],
    sampling_rate: int = 100,
    return_header: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """Load an ECG record by its ecg_id using relative filename from metadata.

    Args:
        df: PTB-XL database DataFrame (indexed by ecg_id or containing ecg_id column).
        ecg_id: Integer ECG record ID.
        dataset_dir: Base directory containing PTB-XL records.
        sampling_rate: 100 or 500 Hz.
        return_header: Whether to return WFDB header fields.

    Returns:
        ECG signal array of shape (channels, samples), optionally with header.
    """
    if ecg_id in df.index:
        row = df.loc[ecg_id]
    elif "ecg_id" in df.columns:
        matched = df[df["ecg_id"] == ecg_id]
        if len(matched) == 0:
            raise KeyError(f"ecg_id {ecg_id} not found in database.")
        row = matched.iloc[0]
    else:
        raise KeyError(f"ecg_id {ecg_id} not found in database index or columns.")

    filename_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    rel_path = row[filename_col]
    full_path = Path(dataset_dir) / rel_path

    return load_wfdb_signal(full_path, return_header=return_header)


def check_ecg_sanity(
    signal: np.ndarray,
    header_or_fields: Optional[dict] = None,
    expected_fs: Optional[float] = None,
    expected_leads: Optional[List[str]] = None,
    expected_samples: Optional[int] = None,
    strict: bool = True,
    min_variance: float = 1e-6,
) -> dict:
    """Rigorous sanity check function for an ECG recording.

    Verifies:
    1. Signal array is 2D with shape (channels, samples).
    2. Absence of NaNs, Infs, or non-finite values.
    3. Sampling rate matches expected_fs.
    4. Lead names match expected_leads (e.g. standard 12-lead names).
    5. Duration/sample count matches expected_samples.
    6. Channels are not flatlined/disconnected (variance >= min_variance).

    Args:
        signal: 2D numpy array of shape (channels, samples).
        header_or_fields: Optional WFDB fields dictionary from rdsamp.
        expected_fs: Optional expected sampling frequency in Hz (e.g. 100.0 or 500.0).
        expected_leads: Optional list of expected lead names in order.
        expected_samples: Optional expected number of samples (e.g. 1000 or 5000).
        strict: If True, raises ValueError or AssertionError on any violation.
        min_variance: Minimum variance per channel to flag flatlining.

    Returns:
        Diagnostic summary dict.
    """
    errors = []

    # 1. Dimension and type
    if not isinstance(signal, np.ndarray):
        errors.append(f"Expected numpy.ndarray, got {type(signal)}")
    elif signal.ndim != 2:
        errors.append(f"Expected 2D array of shape (channels, samples), got ndim={signal.ndim}")

    channels, samples = (signal.shape[0], signal.shape[1]) if signal.ndim == 2 else (0, 0)

    # 2. Non-finite values
    nan_count = int(np.isnan(signal).sum()) if isinstance(signal, np.ndarray) else 0
    inf_count = int(np.isinf(signal).sum()) if isinstance(signal, np.ndarray) else 0
    if nan_count > 0:
        errors.append(f"Signal contains {nan_count} NaN values.")
    if inf_count > 0:
        errors.append(f"Signal contains {inf_count} Inf values.")

    # 3. Expected samples
    if expected_samples is not None and samples != expected_samples:
        errors.append(f"Expected {expected_samples} samples, got {samples}.")

    # 4. Header checks (sampling rate and lead names)
    actual_fs = None
    actual_leads = None
    if header_or_fields is not None:
        actual_fs = header_or_fields.get("fs")
        actual_leads = header_or_fields.get("sig_name")

        if expected_fs is not None and actual_fs is not None:
            if not np.isclose(actual_fs, expected_fs, atol=1e-2):
                errors.append(f"Expected sampling rate {expected_fs} Hz, got {actual_fs} Hz.")

        if expected_leads is not None and actual_leads is not None:
            if actual_leads != expected_leads:
                errors.append(
                    f"Lead names mismatch. Expected: {expected_leads}, Got: {actual_leads}"
                )

    # 5. Flatline check
    flatlined = []
    if signal.ndim == 2 and samples > 1:
        variances = np.var(signal, axis=1)
        flatlined = [ch for ch, var in enumerate(variances) if var < min_variance]
        if flatlined:
            errors.append(f"Channels {flatlined} appear flatlined (variance < {min_variance}).")

    diagnostic = {
        "is_valid": len(errors) == 0,
        "channels": channels,
        "samples": samples,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "actual_fs": actual_fs,
        "actual_leads": actual_leads,
        "flatlined_channels": flatlined,
        "errors": errors,
    }

    if strict and errors:
        raise ValueError(f"ECG Sanity check failed: {'; '.join(errors)}")

    return diagnostic


def create_synthetic_test_dataset(
    output_dir: Union[str, Path],
    n_patients: int = 20,
    records_per_patient: int = 2,
    generate_500hz: bool = True,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a valid mock PTB-XL directory structure and dataset for reproducible testing.

    Includes:
    - 100 Hz records (1000 samples) in records100/
    - 500 Hz records (5000 samples) in records500/
    - Diverse clinical cohorts: Acute MI / Ischemia (STE_/STD_/INJ_), Chronic/Old MI, and NORM.
    - Official 10-fold patient assignment guaranteeing zero leakage.
    - ptbxl_database.csv and scp_statements.csv.
    """
    from src.preprocessing import generate_synthetic_ecg

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec100_dir = out_dir / "records100" / "synthetic"
    rec100_dir.mkdir(parents=True, exist_ok=True)
    if generate_500hz:
        rec500_dir = out_dir / "records500" / "synthetic"
        rec500_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = []
    ecg_id = 1

    # Cohort pattern assignment per patient:
    # Patient modulo 3 == 0: Acute MI / active ischemia (AMI, STE_, acute report)
    # Patient modulo 3 == 1: Chronic/old MI (OLDMI / IMI without active ST changes)
    # Patient modulo 3 == 2: Normal controls (NORM)
    for p_idx in range(1, n_patients + 1):
        patient_id = 1000 + p_idx
        cohort_type = p_idx % 3
        # Ensure all 10 folds are populated across patients
        fold = ((p_idx - 1) % 10) + 1

        for r_idx in range(records_per_patient):
            record_seed = random_seed + ecg_id

            if cohort_type == 0:
                # Acute MI / Ischemia
                scp_codes = {"AMI": 100.0, "STE_": 80.0}
                report = "Akuter Vorderwandinfarkt, ST-Hebung in V1-V4."
                is_ami_pattern = True
            elif cohort_type == 1:
                # Pure Chronic/Old MI
                scp_codes = {"OLDMI": 100.0, "IMI": 80.0}
                report = "Alter Hinterwandinfarkt ohne frische Erregungsrueckbildungsstoerung."
                is_ami_pattern = False
            else:
                # Clean Normal
                scp_codes = {"NORM": 100.0}
                report = "Normales EKG."
                is_ami_pattern = False

            rec_stem = f"synth_{ecg_id:05d}"

            # 100 Hz record (1000 samples)
            sig_100 = generate_synthetic_ecg(
                n_channels=12,
                n_samples=1000,
                fs=100.0,
                ami_pattern=is_ami_pattern,
                random_seed=record_seed,
            )
            wfdb.wrsamp(
                record_name=rec_stem,
                fs=100,
                units=["mV"] * 12,
                sig_name=PTBXL_LEAD_NAMES,
                p_signal=sig_100.T,
                fmt=["16"] * 12,
                write_dir=str(rec100_dir),
            )
            rel_path_lr = f"records100/synthetic/{rec_stem}"

            # 500 Hz record (5000 samples)
            if generate_500hz:
                sig_500 = generate_synthetic_ecg(
                    n_channels=12,
                    n_samples=5000,
                    fs=500.0,
                    ami_pattern=is_ami_pattern,
                    random_seed=record_seed,
                )
                wfdb.wrsamp(
                    record_name=rec_stem,
                    fs=500,
                    units=["mV"] * 12,
                    sig_name=PTBXL_LEAD_NAMES,
                    p_signal=sig_500.T,
                    fmt=["16"] * 12,
                    write_dir=str(rec500_dir),
                )
                rel_path_hr = f"records500/synthetic/{rec_stem}"
            else:
                rel_path_hr = rel_path_lr

            metadata_rows.append({
                "ecg_id": ecg_id,
                "patient_id": patient_id,
                "age": 55 + (p_idx % 25),
                "sex": p_idx % 2,
                "strat_fold": fold,
                "filename_lr": rel_path_lr,
                "filename_hr": rel_path_hr,
                "scp_codes": str(scp_codes),
                "report": report,
            })
            ecg_id += 1

    df_meta = pd.DataFrame(metadata_rows).set_index("ecg_id")
    df_meta.to_csv(out_dir / "ptbxl_database.csv")

    scp_statements_data = [
        {"code": "NORM", "diagnostic_class": "NORM", "diagnostic_subclass": "NORM", "description": "Normal ECG"},
        {"code": "AMI", "diagnostic_class": "MI", "diagnostic_subclass": "AMI", "description": "Acute Anterior Myocardial Infarction"},
        {"code": "OLDMI", "diagnostic_class": "MI", "diagnostic_subclass": "OLDMI", "description": "Old Myocardial Infarction"},
        {"code": "IMI", "diagnostic_class": "MI", "diagnostic_subclass": "IMI", "description": "Inferior Myocardial Infarction"},
        {"code": "STE_", "diagnostic_class": np.nan, "diagnostic_subclass": np.nan, "description": "ST elevation"},
        {"code": "STD_", "diagnostic_class": np.nan, "diagnostic_subclass": np.nan, "description": "ST depression"},
        {"code": "INJAS", "diagnostic_class": "MI", "diagnostic_subclass": "INJAS", "description": "Subendocardial injury anterior"},
        {"code": "STTC", "diagnostic_class": "STTC", "diagnostic_subclass": "STTC", "description": "ST/T changes"},
    ]
    df_scp = pd.DataFrame(scp_statements_data).set_index("code")
    df_scp.to_csv(out_dir / "scp_statements.csv")

    return df_meta, df_scp

