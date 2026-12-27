"""Open-access loader for Figshare ACS/OMI 12-Lead ECG Dataset.

Dataset:
    DOI: 10.6084/m9.figshare.29925314 (Scientific Data)
    19,955 ten-second 500 Hz 12-lead ECGs from 18,909 patients verified by
    digital subtraction angiography (DSA).
    Archives: CSV.zip, ECG_row_data.zip (note typo 'row' on Figshare),
    ECG_median_data.zip.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import zipfile

import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset
import wfdb

from ami_detection.data_loader import PTBXL_LEAD_NAMES
from ami_detection.preprocessing import (
    generate_synthetic_ecg,
    preprocess_ecg,
    resample_signal,
    validate_signal_shape,
)
from ami_detection.utils import check_patient_leakage


SUPPORTED_SIGNAL_EXTS = (".npy", ".npz", ".mat", ".hea", ".csv", ".txt")

RECORD_ID_ALIASES = (
    "ecg_row_record",
    "ecg_med_record",
    "ecg_id",
    "record_id",
    "file_name",
    "filename",
    "file",
    "sample_id",
    "id",
    "name",
)

VESSEL_FLAG_COLS = (
    "LM", "PLAD", "MLAD", "DLAD", "DB",
    "PLCX", "MLCX", "DLCX", "OM",
    "PRCA", "MRCA", "DRCA",
)

PATIENT_ID_ALIASES = (
    "patient_id",
    "pat_id",
    "subject_id",
    "pid",
)

DIAGNOSIS_COL_ALIASES = (
    "diagnosis",
    "label",
    "group",
    "class",
    "acs_type",
    "omi_label",
    "type",
    "category",
)

CULPRIT_COL_ALIASES = (
    "culprit_vessel",
    "culprit_artery",
    "culprit",
    "occluded_artery",
    "vessel",
    "infarct_location",
    "location",
)

AGE_COL_ALIASES = ("age", "patient_age", "age_years")
SEX_COL_ALIASES = ("sex", "gender", "patient_sex")
VF_VT_COL_ALIASES = ("vf_vt", "vfvt", "ventricular_fibrillation", "vf", "vt")


def _find_col(columns: List[str], aliases: Tuple[str, ...]) -> Optional[str]:
    lower_map = {str(c).strip().lower(): str(c) for c in columns}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    return None


def _to_binary_flag(series: pd.Series) -> np.ndarray:
    """Convert numeric/boolean/string indicator series into 0/1 int array."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(np.int64).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(np.int64).to_numpy()
    vals = series.fillna("").astype(str).str.strip().str.lower()
    pos_tokens = {"1", "true", "yes", "y", "positive", "pos", "present"}
    return vals.isin(pos_tokens).astype(np.int64).to_numpy()


def _load_metadata_tables(root: Path) -> List[Tuple[str, pd.DataFrame]]:
    """Read CSV metadata tables from extracted files or CSV.zip."""
    tables: List[Tuple[str, pd.DataFrame]] = []
    # Prefer extracted CSV files outside raw signal directories
    csv_files = sorted(
        p
        for p in root.rglob("*.csv")
        if "ecg_row_data" not in str(p).lower()
        and "ecg_raw_data" not in str(p).lower()
        and "ecg_median_data" not in str(p).lower()
    )
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            if len(df) > 0 and len(df.columns) >= 2:
                tables.append((str(csv_path.name), df))
        except Exception:
            continue

    if not tables:
        zip_candidates = sorted(root.rglob("*.zip"))
        for zp in zip_candidates:
            if "csv" not in zp.name.lower():
                continue
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    for member in sorted(zf.namelist()):
                        if member.lower().endswith(".csv") and not member.startswith("__MACOSX"):
                            with zf.open(member) as fh:
                                df = pd.read_csv(fh, low_memory=False)
                                if len(df) > 0 and len(df.columns) >= 2:
                                    tables.append((f"{zp.name}:{member}", df))
            except Exception:
                continue

    return tables


def inspect_acs_omi_directory(root_dir: Union[str, Path]) -> Dict[str, Any]:
    """Inspect extracted or zipped ACS/OMI Figshare directory structure and schema."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"ACS/OMI directory not found: {root}")

    tables = _load_metadata_tables(root)
    csv_summaries: List[Dict[str, Any]] = []
    for name, df in tables:
        sample_row = df.iloc[0].to_dict() if len(df) > 0 else {}
        csv_summaries.append(
            {
                "name": name,
                "rows": int(len(df)),
                "columns": [str(c) for c in df.columns],
                "sample_row": {str(k): str(v)[:80] for k, v in list(sample_row.items())[:15]},
            }
        )

    signal_files: List[Path] = []
    ext_counts: Dict[str, int] = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in SUPPORTED_SIGNAL_EXTS:
            # Skip metadata CSVs when counting waveform files
            if ext == ".csv" and "ecg_row_data" not in str(p).lower() and "ecg_median_data" not in str(p).lower():
                continue
            signal_files.append(p)
            ext_counts[ext] = ext_counts.get(ext, 0) + 1

    zip_summaries: List[Dict[str, Any]] = []
    for zp in sorted(root.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = [n for n in zf.namelist() if not n.endswith("/")]
                zip_summaries.append(
                    {
                        "name": zp.name,
                        "size_mb": round(zp.stat().st_size / (1024.0 * 1024.0), 2),
                        "entry_count": len(names),
                        "sample_entries": names[:5],
                    }
                )
        except Exception:
            zip_summaries.append({"name": zp.name, "error": "unreadable zip"})

    sample_signal_shape: Optional[List[int]] = None
    sample_signal_path: Optional[str] = None
    if signal_files:
        sp = sorted(signal_files)[0]
        sample_signal_path = str(sp)
        try:
            arr = _read_raw_signal_array(sp)[0]
            sample_signal_shape = [int(d) for d in arr.shape]
        except Exception:
            sample_signal_shape = None

    return {
        "root_dir": str(root),
        "csv_tables": csv_summaries,
        "signal_file_count": len(signal_files),
        "signal_ext_counts": ext_counts,
        "sample_signal_path": sample_signal_path,
        "sample_signal_shape": sample_signal_shape,
        "zip_archives": zip_summaries,
    }


def _has_label_columns(df: pd.DataFrame) -> bool:
    cols_lower = {str(c).strip().lower() for c in df.columns}
    explicit = {"ami", "stemi", "nstemi", "omi", "ua", "mi", "acs"}
    return bool(cols_lower & explicit) or (_find_col(list(df.columns), DIAGNOSIS_COL_ALIASES) is not None)


def _merge_metadata_tables(tables: List[Tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """Select the primary labeled metadata CSV and left-merge additional CSVs if they share record IDs."""
    if not tables:
        raise FileNotFoundError("No valid metadata CSV files found in ACS/OMI directory.")

    # Prefer labeled tables (e.g. train.csv) over unlabeled tables (e.g. test.csv)
    tables_sorted = sorted(
        tables,
        key=lambda kv: (_has_label_columns(kv[1]), len(kv[1]), len(kv[1].columns)),
        reverse=True,
    )
    _, base_df = tables_sorted[0]
    base_df = base_df.copy()

    base_id_col = _find_col(list(base_df.columns), RECORD_ID_ALIASES)
    if base_id_col is None:
        return base_df

    base_key = base_df[base_id_col].astype(str).str.strip().str.replace(r"\.[^.]+$", "", regex=True)
    base_df["__merge_key__"] = base_key

    for _, extra in tables_sorted[1:]:
        if not _has_label_columns(extra) and len(extra) != len(base_df):
            # Skip unlabeled split tables (such as Figshare test.csv)
            continue
        extra_id_col = _find_col(list(extra.columns), RECORD_ID_ALIASES)
        if extra_id_col is None:
            continue
        extra_copy = extra.copy()
        extra_copy["__merge_key__"] = (
            extra_copy[extra_id_col].astype(str).str.strip().str.replace(r"\.[^.]+$", "", regex=True)
        )
        new_cols = [c for c in extra_copy.columns if c not in base_df.columns or c == "__merge_key__"]
        if len(new_cols) <= 1:
            continue
        extra_dedup = extra_copy[new_cols].drop_duplicates(subset=["__merge_key__"])
        base_df = base_df.merge(extra_dedup, on="__merge_key__", how="left")

    return base_df.drop(columns=["__merge_key__"], errors="ignore")


def _build_signal_file_map(root: Path, prefer_raw: bool = True) -> Dict[str, Path]:
    """Index waveform files on disk by lowercase stem, preferring raw over median when requested."""
    raw_map: Dict[str, Path] = {}
    median_map: Dict[str, Path] = {}
    other_map: Dict[str, Path] = {}

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in SUPPORTED_SIGNAL_EXTS:
            continue
        parent_l = str(p.parent).lower()
        if ext == ".csv" and "ecg_row_data" not in parent_l and "ecg_raw_data" not in parent_l and "ecg_median_data" not in parent_l:
            continue

        stem = p.stem.strip().lower()
        if "median" in parent_l:
            median_map.setdefault(stem, p)
        elif "row" in parent_l or "raw" in parent_l:
            raw_map.setdefault(stem, p)
        else:
            other_map.setdefault(stem, p)

    merged: Dict[str, Path] = {}
    merged.update(other_map)
    if prefer_raw:
        merged.update(median_map)
        merged.update(raw_map)
    else:
        merged.update(raw_map)
        merged.update(median_map)
    return merged


def _infer_labels_from_df(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive standardized (subtype, is_omi, binary_target) arrays from flexible ACS/OMI schemas."""
    cols_lower = {str(c).strip().lower(): str(c) for c in df.columns}
    n = len(df)
    subtype = np.full(n, "NON_ACS", dtype=object)
    is_omi = np.zeros(n, dtype=np.int64)
    target = np.zeros(n, dtype=np.int64)

    has_explicit_cols = any(k in cols_lower for k in ("ami", "stemi", "nstemi", "omi", "ua", "mi", "acs"))
    if has_explicit_cols:
        ami = _to_binary_flag(df[cols_lower["ami"]]) if "ami" in cols_lower else np.zeros(n, dtype=np.int64)
        stemi = _to_binary_flag(df[cols_lower["stemi"]]) if "stemi" in cols_lower else np.zeros(n, dtype=np.int64)
        nstemi = _to_binary_flag(df[cols_lower["nstemi"]]) if "nstemi" in cols_lower else np.zeros(n, dtype=np.int64)
        omi = _to_binary_flag(df[cols_lower["omi"]]) if "omi" in cols_lower else np.zeros(n, dtype=np.int64)
        ua = _to_binary_flag(df[cols_lower["ua"]]) if "ua" in cols_lower else np.zeros(n, dtype=np.int64)
        mi = _to_binary_flag(df[cols_lower["mi"]]) if "mi" in cols_lower else np.zeros(n, dtype=np.int64)
        acs = _to_binary_flag(df[cols_lower["acs"]]) if "acs" in cols_lower else np.zeros(n, dtype=np.int64)

        for i in range(n):
            if stemi[i]:
                subtype[i] = "STEMI"
                target[i] = 1
                is_omi[i] = 1 if (omi[i] or "omi" not in cols_lower) else 0
            elif nstemi[i]:
                subtype[i] = "NSTEMI"
                target[i] = 1
                is_omi[i] = int(omi[i])
            elif omi[i]:
                subtype[i] = "OMI"
                target[i] = 1
                is_omi[i] = 1
            elif ami[i]:
                subtype[i] = "AMI"
                target[i] = 1
                is_omi[i] = int(omi[i])
            elif mi[i]:
                subtype[i] = "MI"
                target[i] = 1
                is_omi[i] = int(omi[i])
            elif ua[i]:
                subtype[i] = "UA"
                target[i] = 0
                is_omi[i] = 0
            elif acs[i]:
                # Unspecified ACS without STEMI/NSTEMI/OMI/UA breakdown defaults to UA/non-MI if absent
                subtype[i] = "UA"
                target[i] = 0
            else:
                subtype[i] = "NON_ACS"
                target[i] = 0
        return subtype, is_omi, target

    diag_col = _find_col(list(df.columns), DIAGNOSIS_COL_ALIASES)
    if diag_col is None:
        raise ValueError(f"Could not infer ACS/OMI label columns from CSV headers: {list(df.columns)}")

    for i, raw_val in enumerate(df[diag_col].fillna("").astype(str)):
        val = raw_val.strip().upper()
        if "NSTEMI" in val:
            subtype[i] = "NSTEMI"
            target[i] = 1
            if "OMI" in val:
                is_omi[i] = 1
        elif "STEMI" in val:
            subtype[i] = "STEMI"
            target[i] = 1
            is_omi[i] = 1
        elif "OMI" in val:
            subtype[i] = "OMI"
            target[i] = 1
            is_omi[i] = 1
        elif "UA" in val or "UNSTABLE ANGINA" in val:
            subtype[i] = "UA"
            target[i] = 0
        elif "NORM" in val or "CONTROL" in val or "HEALTHY" in val:
            subtype[i] = "NORM"
            target[i] = 0
        elif val in {"MI", "AMI", "1"}:
            subtype[i] = "MI"
            target[i] = 1
        else:
            subtype[i] = "NON_ACS"
            target[i] = 0

    return subtype, is_omi, target


def index_acs_omi_dataset(
    root_dir: Union[str, Path],
    prefer_raw: bool = True,
    max_records: Optional[int] = None,
    default_fs: float = 500.0,
) -> pd.DataFrame:
    """Index Figshare ACS/OMI dataset into a standardized metadata DataFrame."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"ACS/OMI dataset directory not found: {root}")

    tables = _load_metadata_tables(root)
    meta_df = _merge_metadata_tables(tables)

    id_col = _find_col(list(meta_df.columns), RECORD_ID_ALIASES)
    if id_col is None:
        raise ValueError(f"No record ID column found in ACS/OMI metadata: {list(meta_df.columns)}")
    pid_col = _find_col(list(meta_df.columns), PATIENT_ID_ALIASES)
    culprit_col = _find_col(list(meta_df.columns), CULPRIT_COL_ALIASES)
    age_col = _find_col(list(meta_df.columns), AGE_COL_ALIASES)
    sex_col = _find_col(list(meta_df.columns), SEX_COL_ALIASES)
    vf_vt_col = _find_col(list(meta_df.columns), VF_VT_COL_ALIASES)
    cols_upper = {str(c).strip().upper(): str(c) for c in meta_df.columns}
    active_vessel_cols = [cols_upper[v] for v in VESSEL_FLAG_COLS if v in cols_upper]

    subtype, is_omi, target = _infer_labels_from_df(meta_df)
    file_map = _build_signal_file_map(root, prefer_raw=prefer_raw)

    rows: List[Dict[str, Any]] = []
    missing_files = 0
    for i, row in meta_df.iterrows():
        raw_rid = str(row[id_col]).strip()
        stem = Path(raw_rid).stem.strip().lower()
        fpath = file_map.get(stem)
        if fpath is None:
            missing_files += 1
            continue

        raw_pid = str(row[pid_col]).strip() if pid_col is not None and pd.notna(row[pid_col]) else raw_rid
        patient_id = raw_pid if raw_pid.startswith("acsomi_") else f"acsomi_{raw_pid}"
        if culprit_col is not None and pd.notna(row[culprit_col]):
            culprit = str(row[culprit_col]).strip()
        elif active_vessel_cols:
            hit_vessels = [
                vc.strip().upper()
                for vc in active_vessel_cols
                if pd.notna(row[vc]) and str(row[vc]).strip() not in ("", "0", "0.0", "false", "False")
            ]
            culprit = "+".join(hit_vessels)
        else:
            culprit = ""

        age_val = float("nan")
        if age_col is not None and pd.notna(row[age_col]):
            try:
                age_val = float(row[age_col])
            except Exception:
                age_val = float("nan")
        sex_val = ""
        if sex_col is not None and pd.notna(row[sex_col]):
            sex_val = str(row[sex_col]).strip()
        vf_vt_val = 0
        if vf_vt_col is not None and pd.notna(row[vf_vt_col]):
            s_vf = str(row[vf_vt_col]).strip().lower()
            vf_vt_val = 1 if s_vf in ("1", "1.0", "true", "yes", "y", "pos", "positive") else 0

        rows.append(
            {
                "record_id": Path(raw_rid).stem.strip(),
                "patient_id": patient_id,
                "file_path": str(fpath.resolve()),
                "subtype": str(subtype[i]),
                "is_omi": int(is_omi[i]),
                "target": int(target[i]),
                "culprit_vessel": culprit,
                "age": age_val,
                "sex": sex_val,
                "vf_vt": int(vf_vt_val),
                "fs": float(default_fs),
            }
        )
        if max_records is not None and len(rows) >= int(max_records):
            break

    if missing_files > 0:
        print(f"[!] ACS/OMI indexer: {missing_files} metadata rows had no matching waveform file on disk.", flush=True)

    columns = [
        "record_id", "patient_id", "file_path", "subtype", "is_omi",
        "target", "culprit_vessel", "age", "sex", "vf_vt", "fs",
    ]
    return pd.DataFrame(rows, columns=columns)


def split_acs_omi_by_patient(
    df: pd.DataFrame,
    train_ratio: float = 0.75,
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict patient-level stratified split (train / val / test) with leakage check."""
    if len(df) == 0:
        empty = df.copy()
        return empty, empty, empty

    total_r = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_r, 1.0):
        train_ratio /= total_r
        val_ratio /= total_r
        test_ratio /= total_r

    pat_targets = df.groupby("patient_id")["target"].max()
    pos_pats = pat_targets[pat_targets == 1].index.to_numpy(dtype=object, copy=True)
    neg_pats = pat_targets[pat_targets == 0].index.to_numpy(dtype=object, copy=True)

    rng = np.random.default_rng(seed)
    rng.shuffle(pos_pats)
    rng.shuffle(neg_pats)

    def _split_group(pats: np.ndarray) -> Tuple[List[str], List[str], List[str]]:
        m = len(pats)
        if m == 0:
            return [], [], []
        n_test = max(1, int(round(m * test_ratio))) if m >= 3 else 0
        n_val = max(1, int(round(m * val_ratio))) if m >= 5 else 0
        n_train = max(0, m - n_val - n_test)
        tr = pats[:n_train].tolist()
        va = pats[n_train : n_train + n_val].tolist()
        te = pats[n_train + n_val :].tolist()
        return tr, va, te

    p_tr, p_va, p_te = _split_group(pos_pats)
    n_tr, n_va, n_te = _split_group(neg_pats)

    tr_set = set(p_tr + n_tr)
    va_set = set(p_va + n_va)
    te_set = set(p_te + n_te)

    tr_df = df[df["patient_id"].isin(tr_set)].reset_index(drop=True)
    va_df = df[df["patient_id"].isin(va_set)].reset_index(drop=True)
    te_df = df[df["patient_id"].isin(te_set)].reset_index(drop=True)

    check_patient_leakage(
        train_patients=tr_df["patient_id"].tolist(),
        val_patients=va_df["patient_id"].tolist(),
        test_patients=te_df["patient_id"].tolist(),
    )
    return tr_df, va_df, te_df


def _read_raw_signal_array(
    file_path: Union[str, Path],
) -> Tuple[np.ndarray, Optional[List[str]], Optional[float]]:
    """Read raw 2D ECG array from .npy, .npz, .mat, .hea/.dat (WFDB), or .csv/.txt."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".npy":
        return np.load(path).astype(np.float32), None, None

    if ext == ".npz":
        data = np.load(path, allow_pickle=False)
        best_arr = None
        for key in data.files:
            arr = data[key]
            if isinstance(arr, np.ndarray) and arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
                if best_arr is None or arr.size > best_arr.size:
                    best_arr = arr
        if best_arr is None:
            raise ValueError(f"No 2D numeric array found in {path}")
        return best_arr.astype(np.float32), None, None

    if ext == ".mat":
        mat = loadmat(str(path))
        best_arr = None
        for key, val in mat.items():
            if key.startswith("__"):
                continue
            if isinstance(val, np.ndarray) and val.ndim == 2 and np.issubdtype(val.dtype, np.number):
                if best_arr is None or val.size > best_arr.size:
                    best_arr = val
        if best_arr is None:
            raise ValueError(f"No 2D numeric ECG array found in MATLAB file {path}")
        return best_arr.astype(np.float32), None, None

    if ext == ".hea":
        rec = wfdb.rdrecord(str(path.with_suffix("")))
        if rec.p_signal is None:
            raise ValueError(f"WFDB record has no physical signal: {path}")
        return rec.p_signal.T.astype(np.float32), list(rec.sig_name), float(rec.fs)

    if ext in (".csv", ".txt"):
        df = pd.read_csv(path)
        lead_upper = {c.strip().upper() for c in df.columns}
        canonical_upper = {c.upper() for c in PTBXL_LEAD_NAMES}
        if len(lead_upper & canonical_upper) >= 8:
            names = [str(c).strip() for c in df.columns]
            arr = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).T
            return arr, names, None
        # Headerless numeric CSV
        df_raw = pd.read_csv(path, header=None)
        arr = df_raw.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        return arr, None, None

    raise ValueError(f"Unsupported ACS/OMI signal format: {path}")


def _reorder_leads_if_named(sig: np.ndarray, lead_names: Optional[List[str]]) -> np.ndarray:
    """Reorder channels to canonical PTBXL_LEAD_NAMES if names are provided."""
    if not lead_names:
        return sig
    upper_map = {str(n).strip().upper(): i for i, n in enumerate(lead_names)}
    if all(c.upper() in upper_map for c in PTBXL_LEAD_NAMES):
        idx = [upper_map[c.upper()] for c in PTBXL_LEAD_NAMES]
        return sig[idx, :]
    return sig


def load_acs_omi_signal(
    file_path: Union[str, Path],
    target_fs: int = 500,
    target_samples: int = 5000,
    selected_leads: Optional[List[str]] = None,
    src_fs: float = 500.0,
    lead_names: Optional[List[str]] = None,
) -> np.ndarray:
    """Load, orient, canonically reorder, resample, filter, and normalize an ACS/OMI ECG."""
    raw_arr, file_lead_names, file_fs = _read_raw_signal_array(file_path)
    arr = validate_signal_shape(raw_arr, expected_channels=12)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = _reorder_leads_if_named(arr, lead_names or file_lead_names)

    actual_fs = float(file_fs if file_fs is not None else src_fs)
    if actual_fs != float(target_fs):
        arr = resample_signal(arr, fs_in=actual_fs, fs_out=float(target_fs))

    arr, _ = preprocess_ecg(
        arr,
        fs=float(target_fs),
        expected_channels=12,
        target_samples=target_samples,
        apply_bandpass=True,
        lowcut=0.5,
        highcut=40.0,
        normalize=True,
    )

    if selected_leads is not None:
        lead_idx = [PTBXL_LEAD_NAMES.index(lead) for lead in selected_leads]
        arr = arr[lead_idx, :]

    return arr.astype(np.float32)


class ACSOMIECGDataset(Dataset):
    """PyTorch Dataset wrapper for indexed Figshare ACS/OMI ECG records."""

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        target_fs: int = 500,
        target_samples: int = 5000,
        selected_leads: Optional[List[str]] = None,
        cache_in_memory: bool = False,
    ):
        self.df = metadata_df.reset_index(drop=True)
        self.target_fs = int(target_fs)
        self.target_samples = int(target_samples)
        self.selected_leads = list(selected_leads) if selected_leads is not None else None
        self.cache_in_memory = cache_in_memory
        self._cache: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        row = self.df.iloc[idx]
        if self.cache_in_memory and idx in self._cache:
            sig = self._cache[idx]
        else:
            sig = load_acs_omi_signal(
                row["file_path"],
                target_fs=self.target_fs,
                target_samples=self.target_samples,
                selected_leads=self.selected_leads,
                src_fs=float(row["fs"]),
            )
            if self.cache_in_memory:
                self._cache[idx] = sig

        info = {
            "record_id": str(row["record_id"]),
            "patient_id": str(row["patient_id"]),
            "subtype": str(row["subtype"]),
            "is_omi": int(row["is_omi"]),
            "culprit_vessel": str(row.get("culprit_vessel", "")),
        }
        return (
            torch.from_numpy(sig).float(),
            torch.tensor([float(row["target"])], dtype=torch.float32),
            info,
        )


def create_synthetic_acs_omi_dataset(
    output_dir: Union[str, Path],
    n_patients: int = 30,
    records_per_patient: int = 1,
    fs: int = 500,
    duration_sec: int = 10,
) -> Path:
    """Create a realistic synthetic Figshare ACS/OMI directory for offline testing."""
    out_dir = Path(output_dir)
    raw_dir = out_dir / "ECG_row_data"
    raw_dir.mkdir(parents=True, exist_ok=True)

    n_samples = int(fs * duration_sec)
    # Cycle through angiography-verified subtypes
    subtypes = [
        (1, 0, 1, 0, "LAD"),   # STEMI + OMI
        (0, 1, 1, 0, "LCX"),   # NSTEMI + OMI
        (0, 1, 0, 0, "RCA"),   # NSTEMI (non-OMI)
        (0, 0, 0, 1, "NONE"),  # UA (hard negative)
        (0, 0, 0, 0, "NONE"),  # NON_ACS
    ]

    meta_rows: List[Dict[str, Any]] = []
    rec_idx = 0
    for p in range(n_patients):
        stemi, nstemi, omi, ua, vessel = subtypes[p % len(subtypes)]
        is_pos = bool(stemi or nstemi or omi)
        pid = f"P{p + 1:05d}"
        for r in range(records_per_patient):
            rec_idx += 1
            rid = f"ACS_{rec_idx:06d}"
            sig = generate_synthetic_ecg(
                n_channels=12,
                n_samples=n_samples,
                fs=float(fs),
                ami_pattern=is_pos,
                random_seed=9000 + rec_idx,
            )
            np.save(raw_dir / f"{rid}.npy", sig.astype(np.float32))
            meta_rows.append(
                {
                    "record_id": rid,
                    "patient_id": pid,
                    "STEMI": stemi,
                    "NSTEMI": nstemi,
                    "OMI": omi,
                    "UA": ua,
                    "culprit_vessel": vessel,
                    "VF_VT": 1 if (stemi == 1 and p % 10 == 0) else 0,
                    "age": 50 + (p % 30),
                    "sex": 1 if (p % 2 == 0) else 0,
                }
            )

    pd.DataFrame(meta_rows).to_csv(out_dir / "metadata.csv", index=False)
    return out_dir
