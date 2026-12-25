"""Memory-safe HDF5 streaming loader for CODE-15% 12-lead ECG dataset.

Dataset:
    Zenodo DOI: 10.5281/zenodo.4916206 (Open Access)
    345,779 ECGs from 233,770 patients sampled at 400 Hz, shape (N, 4096, 12).
    Split across 18 HDF5 parts (`exams_part0.hdf5` .. `exams_part17.hdf5`).
    Labels: ['1dAVb', 'RBBB', 'LBBB', 'SB', 'AF', 'ST', 'normal_ecg']
    (Used for multi-label encoder pre-training, not direct AMI evaluation.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ami_detection.data_loader import PTBXL_LEAD_NAMES
from ami_detection.preprocessing import (
    generate_synthetic_ecg,
    preprocess_ecg,
    resample_signal,
)
from ami_detection.utils import check_patient_leakage


CODE15_LEAD_NAMES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CODE15_LABEL_COLS = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST", "normal_ecg"]
CODE15_SRC_FS = 400.0


def index_code15_dataset(
    root_dir: Union[str, Path],
    max_parts: Optional[int] = None,
    max_records: Optional[int] = None,
) -> pd.DataFrame:
    """Index available local CODE-15% HDF5 parts against `exams.csv` without loading waveforms."""
    root = Path(root_dir)
    exams_csv = root / "exams.csv"
    if not exams_csv.exists():
        matches = sorted(root.rglob("exams.csv"))
        if not matches:
            raise FileNotFoundError(f"CODE-15% exams.csv not found under: {root}")
        exams_csv = matches[0]

    hdf5_files = sorted(root.rglob("exams_part*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No CODE-15% HDF5 part files (exams_part*.hdf5) found under: {root}")
    if max_parts is not None:
        hdf5_files = hdf5_files[: int(max_parts)]

    part_paths = {p.name: p.resolve() for p in hdf5_files}

    # Build (trace_file_name, exam_id) -> h5_row_idx index reading only the small exam_id vector
    exam_to_row: Dict[Tuple[str, int], int] = {}
    for p in hdf5_files:
        with h5py.File(p, "r") as hf:
            exam_ids = hf["exam_id"][:]
            for idx, eid in enumerate(exam_ids):
                exam_to_row[(p.name, int(eid))] = int(idx)

    exams_df = pd.read_csv(exams_csv, low_memory=False)
    required_cols = {"exam_id", "patient_id", "trace_file"}
    missing = required_cols - set(exams_df.columns)
    if missing:
        raise ValueError(f"exams.csv missing required columns: {sorted(missing)}")

    # Ensure all 7 multi-label columns exist
    for col in CODE15_LABEL_COLS:
        if col not in exams_df.columns:
            exams_df[col] = 0

    rows: List[Dict[str, Any]] = []
    for _, r in exams_df.iterrows():
        tf_name = Path(str(r["trace_file"]).strip()).name
        if tf_name not in part_paths:
            continue
        eid = int(r["exam_id"])
        row_idx = exam_to_row.get((tf_name, eid))
        if row_idx is None:
            continue

        entry: Dict[str, Any] = {
            "exam_id": eid,
            "patient_id": f"code15_{int(r['patient_id']) if pd.notna(r['patient_id']) else eid}",
            "trace_file": str(part_paths[tf_name]),
            "h5_row_idx": int(row_idx),
        }
        for col in CODE15_LABEL_COLS:
            val = r[col]
            entry[col] = int(bool(val)) if pd.notna(val) else 0
        rows.append(entry)

        if max_records is not None and len(rows) >= int(max_records):
            break

    columns = ["exam_id", "patient_id", "trace_file", "h5_row_idx"] + CODE15_LABEL_COLS
    return pd.DataFrame(rows, columns=columns)


def split_code15_by_patient(
    df: pd.DataFrame,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Strict patient-level train/val split for CODE-15% pre-training."""
    if len(df) == 0:
        return df.copy(), df.copy()

    pats = np.array(df["patient_id"].unique().tolist(), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(pats)

    n_val = max(1, int(round(len(pats) * val_ratio))) if len(pats) >= 2 else 0
    val_set = set(pats[:n_val].tolist())
    tr_set = set(pats[n_val:].tolist())

    tr_df = df[df["patient_id"].isin(tr_set)].reset_index(drop=True)
    va_df = df[df["patient_id"].isin(val_set)].reset_index(drop=True)
    check_patient_leakage(
        train_patients=tr_df["patient_id"].tolist(),
        val_patients=va_df["patient_id"].tolist(),
        test_patients=[],
    )
    return tr_df, va_df


class CODE15StreamingDataset(Dataset):
    """Streaming PyTorch Dataset for CODE-15% HDF5 files (resamples 400 Hz -> target_fs)."""

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        target_fs: int = 500,
        target_samples: int = 5000,
        selected_leads: Optional[List[str]] = None,
    ):
        self.df = metadata_df.reset_index(drop=True)
        self.target_fs = int(target_fs)
        self.target_samples = int(target_samples)
        self.selected_leads = list(selected_leads) if selected_leads is not None else None
        self._handles: Dict[str, h5py.File] = {}

        # Canonical reorder indices from CODE15_LEAD_NAMES -> PTBXL_LEAD_NAMES
        code_upper = {name.upper(): idx for idx, name in enumerate(CODE15_LEAD_NAMES)}
        self._canonical_idx = [code_upper[name.upper()] for name in PTBXL_LEAD_NAMES]
        self._selected_idx = (
            [PTBXL_LEAD_NAMES.index(lead) for lead in self.selected_leads]
            if self.selected_leads is not None
            else None
        )

    def _get_handle(self, file_path: str) -> h5py.File:
        hf = self._handles.get(file_path)
        if hf is None or not hf.id.valid:
            hf = h5py.File(file_path, "r")
            self._handles[file_path] = hf
        return hf

    def close(self) -> None:
        for hf in self._handles.values():
            try:
                hf.close()
            except Exception:
                pass
        self._handles.clear()

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        row = self.df.iloc[idx]
        hf = self._get_handle(str(row["trace_file"]))
        # Raw HDF5 tracing shape is (4096, 12) at 400 Hz
        raw = np.asarray(hf["tracings"][int(row["h5_row_idx"])], dtype=np.float32).T
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        sig = raw[self._canonical_idx, :]

        if float(self.target_fs) != CODE15_SRC_FS:
            sig = resample_signal(sig, fs_in=CODE15_SRC_FS, fs_out=float(self.target_fs))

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

        labels = np.array([float(row[c]) for c in CODE15_LABEL_COLS], dtype=np.float32)
        info = {
            "exam_id": int(row["exam_id"]),
            "patient_id": str(row["patient_id"]),
        }
        return torch.from_numpy(sig).float(), torch.from_numpy(labels).float(), info


def create_synthetic_code15_dataset(
    output_dir: Union[str, Path],
    n_records: int = 24,
    n_parts: int = 2,
) -> Path:
    """Create synthetic CODE-15% `exams.csv` and HDF5 part files for offline testing."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_part = max(1, int(np.ceil(n_records / n_parts)))
    exam_rows: List[Dict[str, Any]] = []
    exam_counter = 1000

    for part_idx in range(n_parts):
        remaining = n_records - len(exam_rows)
        if remaining <= 0:
            break
        k = min(per_part, remaining)
        part_name = f"exams_part{part_idx}.hdf5"
        part_path = out_dir / part_name
        tracings = np.zeros((k, 4096, 12), dtype=np.float32)
        exam_ids = np.zeros(k, dtype=np.int64)

        for j in range(k):
            exam_counter += 1
            pid = 5000 + (len(exam_rows) % max(1, n_records // 2))
            is_abn = (j % 3 == 0)
            sig = generate_synthetic_ecg(
                n_channels=12,
                n_samples=4096,
                fs=CODE15_SRC_FS,
                ami_pattern=is_abn,
                random_seed=8000 + exam_counter,
            )
            tracings[j] = sig.T
            exam_ids[j] = exam_counter

            row: Dict[str, Any] = {
                "exam_id": exam_counter,
                "patient_id": pid,
                "trace_file": part_name,
            }
            for ci, col in enumerate(CODE15_LABEL_COLS):
                if col == "normal_ecg":
                    row[col] = 0 if is_abn else 1
                else:
                    row[col] = 1 if (is_abn and (j % (len(CODE15_LABEL_COLS) - 1) == ci)) else 0
            exam_rows.append(row)

        with h5py.File(part_path, "w") as hf:
            hf.create_dataset("exam_id", data=exam_ids)
            hf.create_dataset("tracings", data=tracings)

    pd.DataFrame(exam_rows).to_csv(out_dir / "exams.csv", index=False)
    return out_dir
