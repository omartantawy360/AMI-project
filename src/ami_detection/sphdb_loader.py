"""Open-access loader for Shandong Provincial Hospital ECG Database (SPHDB).

Dataset:
    Figshare Collection DOI: 10.6084/m9.figshare.c.5779802 (CC BY 4.0, Scientific Data 2022)
    25,770 clinical 12-lead ECG records from 24,666 patients sampled at 500 Hz
    (10-60 seconds, HDF5 `.h5` files inside `records.tar.gz`).
    NOTE: Despite the `.tar.gz` extension, Figshare's `records.tar.gz` is an
    uncompressed `.tar` archive; `extract_sphdb_tar` handles both automatically.
"""

from __future__ import annotations

from pathlib import Path
import re
import tarfile
from typing import Any, Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ami_detection.code15_loader import CODE15_LABEL_COLS
from ami_detection.data_loader import PTBXL_LEAD_NAMES
from ami_detection.preprocessing import (
    generate_synthetic_ecg,
    preprocess_ecg,
    resample_signal,
    validate_signal_shape,
)


SPHDB_SRC_FS = 500.0


def extract_sphdb_tar(archive_path: Union[str, Path], out_dir: Union[str, Path]) -> Path:
    """Safely extract SPHDB `records.tar.gz` (handles both uncompressed tar and gzip tar)."""
    src = Path(archive_path)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    # `r:*` automatically detects uncompressed tar vs gzip/bzip2/xz
    with tarfile.open(src, mode="r:*") as tf:
        tf.extractall(dst)
    return dst


def _parse_aha_codes(raw_val: Any) -> List[str]:
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return []
    tokens = re.split(r"[;,\s|]+", str(raw_val).strip())
    return [t.strip() for t in tokens if t.strip()]


def _map_sphdb_text_and_codes(
    aha_codes: List[str],
    code_desc_map: Dict[str, str],
) -> Tuple[str, int, np.ndarray]:
    """Map SPHDB AHA codes to (binary_group, binary_target, 7D_CODE15_multilabel).

    Aligned with CODE15_LABEL_COLS = ['1dAVb', 'RBBB', 'LBBB', 'SB', 'AF', 'ST', 'normal_ecg'].
    """
    desc_parts = [code_desc_map.get(c, c).lower() for c in aha_codes]
    joined = " | ".join(desc_parts)
    ml = np.zeros(len(CODE15_LABEL_COLS), dtype=np.float32)

    if not aha_codes:
        return "EXCLUDED", -1, ml

    # Multi-label mapping for Stage 1 pre-training (aligned with CODE-15%)
    if "1st degree av" in joined or "first degree" in joined or "1davb" in joined or "140" in aha_codes:
        ml[0] = 1.0  # 1dAVb
    if "rbbb" in joined or "right bundle branch" in joined or "105" in aha_codes:
        ml[1] = 1.0  # RBBB
    if "lbbb" in joined or "left bundle branch" in joined or "104" in aha_codes:
        ml[2] = 1.0  # LBBB
    if "sinus bradycardia" in joined or "22" in aha_codes:
        ml[3] = 1.0  # SB
    if "atrial fibrillation" in joined or "50" in aha_codes:
        ml[4] = 1.0  # AF
    if "sinus tachycardia" in joined or "21" in aha_codes:
        ml[5] = 1.0  # ST
    if "normal ecg" in joined or "normal sinus" in joined or ("1" in aha_codes and len(aha_codes) == 1):
        ml[6] = 1.0  # normal_ecg

    # Binary / hard-negative grouping (priority mirrors chapman_loader.py)
    if "myocardial infarction" in joined or re.search(r"\b(mi|stemi|nstemi|ami)\b", joined):
        return "MI", 1, ml
    if "st elevation" in joined or "injury" in joined:
        return "EXCLUDED", -1, ml
    if ml[1] > 0 or ml[2] > 0 or "bundle branch" in joined or "av block" in joined:
        return "HARD_NEG_CD", 0, ml
    if "hypertrophy" in joined or "lvh" in joined or "rvh" in joined:
        return "HARD_NEG_HYP", 0, ml
    if "st depression" in joined or "t wave" in joined or "st-t" in joined or "repolarization" in joined:
        return "HARD_NEG_STTC", 0, ml
    if ml[4] > 0 or "flutter" in joined or "arrhythmia" in joined or ml[3] > 0 or ml[5] > 0:
        return "HARD_NEG_ARR", 0, ml
    if ml[6] > 0 or "normal" in joined:
        return "NORM", 0, ml
    return "OTHER_NEG", 0, ml


def _load_code_desc_map(root: Path) -> Dict[str, str]:
    code_csvs = sorted(root.rglob("code.csv"))
    if not code_csvs:
        return {}
    df = pd.read_csv(code_csvs[0])
    cols_l = {str(c).strip().lower(): str(c) for c in df.columns}
    code_col = cols_l.get("code") or cols_l.get("aha_code") or df.columns[0]
    desc_col = cols_l.get("description") or cols_l.get("statement") or cols_l.get("name") or (df.columns[1] if len(df.columns) > 1 else df.columns[0])
    return {
        str(r[code_col]).strip(): str(r[desc_col]).strip()
        for _, r in df.iterrows()
        if pd.notna(r[code_col])
    }


def index_sphdb_dataset(
    root_dir: Union[str, Path],
    max_records: Optional[int] = None,
    include_excluded: bool = False,
) -> pd.DataFrame:
    """Index SPHDB `metadata.csv` + `records/*.h5` into a clean metadata DataFrame."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"SPHDB directory not found: {root}")

    meta_csvs = sorted(root.rglob("metadata.csv"))
    if not meta_csvs:
        raise FileNotFoundError(f"SPHDB metadata.csv not found under: {root}")

    meta_df = pd.read_csv(meta_csvs[0], low_memory=False)
    code_desc_map = _load_code_desc_map(root)

    # Index available .h5 files by lowercase stem
    h5_map = {p.stem.strip().lower(): p.resolve() for p in root.rglob("*.h5")}

    cols_l = {str(c).strip().lower(): str(c) for c in meta_df.columns}
    id_col = cols_l.get("ecg_id") or cols_l.get("record_id") or cols_l.get("filename") or meta_df.columns[0]
    pid_col = cols_l.get("patient_id") or cols_l.get("pat_id") or id_col
    code_col = cols_l.get("aha_code") or cols_l.get("code") or cols_l.get("diagnosis") or cols_l.get("labels")

    rows: List[Dict[str, Any]] = []
    for _, r in meta_df.iterrows():
        raw_id = Path(str(r[id_col]).strip()).stem
        h5_path = h5_map.get(raw_id.lower())
        if h5_path is None:
            continue

        codes = _parse_aha_codes(r[code_col]) if code_col is not None else []
        group, target, ml = _map_sphdb_text_and_codes(codes, code_desc_map)
        if not include_excluded and target == -1:
            continue

        raw_pid = str(r[pid_col]).strip() if pd.notna(r[pid_col]) else raw_id
        entry: Dict[str, Any] = {
            "record_id": raw_id,
            "patient_id": f"sphdb_{raw_pid}",
            "file_path": str(h5_path),
            "group": group,
            "target": int(target),
        }
        for i, col in enumerate(CODE15_LABEL_COLS):
            entry[col] = float(ml[i])
        rows.append(entry)
        if max_records is not None and len(rows) >= int(max_records):
            break

    columns = ["record_id", "patient_id", "file_path", "group", "target"] + CODE15_LABEL_COLS
    return pd.DataFrame(rows, columns=columns)


def _read_sphdb_h5(file_path: Union[str, Path]) -> np.ndarray:
    """Read 12-lead ECG array from an SPHDB `.h5` file."""
    with h5py.File(file_path, "r") as hf:
        if "ecg" in hf:
            return np.asarray(hf["ecg"][:], dtype=np.float32)
        best = None
        for key in hf.keys():
            obj = hf[key]
            if isinstance(obj, h5py.Dataset) and obj.ndim == 2:
                arr = np.asarray(obj[:], dtype=np.float32)
                if best is None or arr.size > best.size:
                    best = arr
        if best is None:
            raise ValueError(f"No 2D ECG dataset found in SPHDB file: {file_path}")
        return best


class SPHDBDataset(Dataset):
    """PyTorch Dataset wrapper for SPHDB `.h5` records (`mode='multilabel'` or `'binary'`)."""

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        target_fs: int = 500,
        target_samples: int = 5000,
        selected_leads: Optional[List[str]] = None,
        mode: str = "binary",
    ):
        self.df = metadata_df.reset_index(drop=True)
        self.target_fs = int(target_fs)
        self.target_samples = int(target_samples)
        self.selected_leads = list(selected_leads) if selected_leads is not None else None
        self.mode = str(mode).strip().lower()
        self._selected_idx = (
            [PTBXL_LEAD_NAMES.index(lead) for lead in self.selected_leads]
            if self.selected_leads is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        row = self.df.iloc[idx]
        raw = _read_sphdb_h5(row["file_path"])
        sig = validate_signal_shape(raw, expected_channels=12)
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)

        if float(self.target_fs) != SPHDB_SRC_FS:
            sig = resample_signal(sig, fs_in=SPHDB_SRC_FS, fs_out=float(self.target_fs))

        sig, _ = preprocess_ecg(
            sig,
            fs=float(self.target_fs),
            expected_channels=12,
            target_samples=self.target_samples,
            apply_bandpass=True,
            lowcut=0.5,
            highcut=40.0,
            normalize=True,
        )
        if self._selected_idx is not None:
            sig = sig[self._selected_idx, :]

        if self.mode == "multilabel":
            tgt = np.array([float(row[c]) for c in CODE15_LABEL_COLS], dtype=np.float32)
            tgt_tensor = torch.from_numpy(tgt).float()
        else:
            tgt_tensor = torch.tensor([float(max(0, int(row["target"])))], dtype=torch.float32)

        info = {
            "record_id": str(row["record_id"]),
            "patient_id": str(row["patient_id"]),
            "group": str(row["group"]),
        }
        return torch.from_numpy(sig).float(), tgt_tensor, info


def create_synthetic_sphdb_dataset(
    output_dir: Union[str, Path],
    n_records: int = 24,
    fs: int = 500,
    duration_sec: int = 10,
) -> Path:
    """Create a realistic synthetic SPHDB directory (`metadata.csv`, `code.csv`, `records/*.h5`)."""
    out_dir = Path(output_dir)
    rec_dir = out_dir / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)

    code_rows = [
        {"Code": "1", "Description": "Normal ECG"},
        {"Code": "21", "Description": "Sinus tachycardia"},
        {"Code": "22", "Description": "Sinus bradycardia"},
        {"Code": "50", "Description": "Atrial fibrillation"},
        {"Code": "104", "Description": "Complete LBBB"},
        {"Code": "105", "Description": "Complete RBBB"},
        {"Code": "140", "Description": "1st degree AV block"},
        {"Code": "120", "Description": "Left ventricular hypertrophy"},
        {"Code": "160", "Description": "Anterior myocardial infarction"},
    ]
    pd.DataFrame(code_rows).to_csv(out_dir / "code.csv", index=False)

    n_samples = int(fs * duration_sec)
    code_cycle = ["160", "104", "105", "120", "50", "21", "22", "140", "1"]
    meta_rows: List[Dict[str, Any]] = []
    for i in range(n_records):
        rec_id = f"A{i + 1:05d}"
        code = code_cycle[i % len(code_cycle)]
        is_mi = code == "160"
        sig = generate_synthetic_ecg(
            n_channels=12,
            n_samples=n_samples,
            fs=float(fs),
            ami_pattern=is_mi,
            random_seed=6000 + i,
        )
        with h5py.File(rec_dir / f"{rec_id}.h5", "w") as hf:
            hf.create_dataset("ecg", data=sig.astype(np.float32))
        meta_rows.append(
            {
                "ECG_ID": rec_id,
                "Patient_ID": f"SP{i + 1:05d}",
                "AHA_Code": code,
                "Age": 40 + (i % 40),
                "Sex": "M" if i % 2 == 0 else "F",
            }
        )

    pd.DataFrame(meta_rows).to_csv(out_dir / "metadata.csv", index=False)
    return out_dir
