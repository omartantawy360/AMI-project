"""Open-access loader for PhysioNet/CinC Challenge 2021 12-lead ECG datasets.

Reuses SNOMED-CT mapping and canonical WFDB preprocessing from `chapman_loader`
to ingest multi-hospital cohorts (e.g., Georgia G12EC, CPSC, Ningbo, Chapman).

CRITICAL ANTI-LEAKAGE GUARD:
    By default (`exclude_ptbxl=True`), any PTB-XL subset / `HR*` record inside
    CinC 2021 is automatically excluded so PTB-XL Fold 9 / Fold 10 can never leak
    into training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import wfdb

from ami_detection.chapman_loader import (
    classify_chapman_dx,
    load_chapman_signal,
    parse_wfdb_dx_header,
    sample_prioritized_negatives,
)
from ami_detection.data_loader import PTBXL_LEAD_NAMES
from ami_detection.preprocessing import generate_synthetic_ecg


def infer_cinc2021_cohort(hea_path: Union[str, Path]) -> str:
    """Infer contributing hospital cohort name from file path or WFDB record prefix."""
    p = Path(hea_path)
    path_l = str(p).lower()
    stem_u = p.stem.upper()

    if "ptb-xl" in path_l or "ptbxl" in path_l or stem_u.startswith("HR"):
        return "ptbxl"
    if "georgia" in path_l or "g12ec" in path_l or (stem_u.startswith("E") and stem_u[1:].isdigit()):
        return "georgia"
    if "cpsc" in path_l or ((stem_u.startswith("A") or stem_u.startswith("Q")) and stem_u[1:].isdigit()):
        return "cpsc"
    if "ningbo" in path_l:
        return "ningbo"
    if "chapman" in path_l or stem_u.startswith("JS"):
        return "chapman"
    if "st-petersburg" in path_l or "incart" in path_l or stem_u.startswith("I"):
        return "incart"
    return "other"


def index_cinc2021_dataset(
    root_dir: Union[str, Path],
    cohorts: Optional[List[str]] = None,
    include_groups: Optional[List[str]] = None,
    exclude_ptbxl: bool = True,
    max_records: Optional[int] = None,
) -> pd.DataFrame:
    """Scan CinC 2021 `.hea` (+ `.mat`) WFDB records into a clean metadata DataFrame."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"CinC 2021 dataset directory not found: {root}")

    allowed_cohorts = {c.strip().lower() for c in cohorts} if cohorts is not None else None
    allowed_groups = set(include_groups) if include_groups is not None else None

    rows: List[Dict[str, Any]] = []
    skipped_ptbxl = 0
    for hea_path in sorted(root.rglob("*.hea")):
        cohort = infer_cinc2021_cohort(hea_path)
        if exclude_ptbxl and cohort == "ptbxl":
            skipped_ptbxl += 1
            continue
        if allowed_cohorts is not None and cohort not in allowed_cohorts:
            continue

        try:
            meta = parse_wfdb_dx_header(hea_path)
        except Exception:
            continue

        group, target = classify_chapman_dx(meta["dx_codes"])
        if target == -1:
            continue
        if allowed_groups is not None and group not in allowed_groups:
            continue

        record_id = hea_path.stem
        rows.append(
            {
                "record_id": record_id,
                "patient_id": f"cinc2021_{cohort}_{record_id}",
                "cohort": cohort,
                "record_stem": str(hea_path.with_suffix("").resolve()),
                "fs": meta["fs"],
                "n_leads": meta["n_leads"],
                "n_samples": meta["n_samples"],
                "age": meta["age"],
                "sex": meta["sex"],
                "dx_codes": meta["dx_codes"],
                "group": group,
                "target": target,
            }
        )
        if max_records is not None and len(rows) >= int(max_records):
            break

    if skipped_ptbxl > 0:
        print(f"[+] CinC 2021 anti-leakage guard: excluded {skipped_ptbxl} PTB-XL records.", flush=True)

    columns = [
        "record_id",
        "patient_id",
        "cohort",
        "record_stem",
        "fs",
        "n_leads",
        "n_samples",
        "age",
        "sex",
        "dx_codes",
        "group",
        "target",
    ]
    return pd.DataFrame(rows, columns=columns)


class CinC2021ECGDataset(Dataset):
    """PyTorch Dataset wrapper for indexed PhysioNet/CinC 2021 WFDB records."""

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
            sig = load_chapman_signal(
                row["record_stem"],
                target_fs=self.target_fs,
                target_samples=self.target_samples,
                selected_leads=self.selected_leads,
            )
            if self.cache_in_memory:
                self._cache[idx] = sig

        info = {
            "record_id": str(row["record_id"]),
            "patient_id": str(row["patient_id"]),
            "cohort": str(row["cohort"]),
            "group": str(row["group"]),
        }
        return (
            torch.from_numpy(sig).float(),
            torch.tensor([float(row["target"])], dtype=torch.float32),
            info,
        )


def create_synthetic_cinc2021_dataset(
    output_dir: Union[str, Path],
    n_records: int = 20,
    fs: int = 500,
    duration_sec: int = 10,
) -> Path:
    """Create a synthetic CinC 2021 WFDB tree with georgia/, cpsc/, and ptbxl/ subfolders."""
    out_dir = Path(output_dir)
    georgia_dir = out_dir / "training" / "georgia" / "g1"
    cpsc_dir = out_dir / "training" / "cpsc_2018" / "g1"
    ptbxl_dir = out_dir / "training" / "ptb-xl" / "g1"
    for d in (georgia_dir, cpsc_dir, ptbxl_dir):
        d.mkdir(parents=True, exist_ok=True)

    dx_cycle = [
        ("164865005", True),   # MI
        ("164909002", False),  # HARD_NEG_CD
        ("164873001", False),  # HARD_NEG_HYP
        ("429622005", False),  # HARD_NEG_STTC
        ("426783006", False),  # NORM
    ]
    n_samples = int(fs * duration_sec)

    # Create Georgia and CPSC records
    for i in range(n_records):
        dx_code, is_mi = dx_cycle[i % len(dx_cycle)]
        if i % 2 == 0:
            write_dir = georgia_dir
            rec_name = f"E{i + 1:05d}"
        else:
            write_dir = cpsc_dir
            rec_name = f"A{i + 1:05d}"

        sig = generate_synthetic_ecg(
            n_channels=12,
            n_samples=n_samples,
            fs=float(fs),
            ami_pattern=is_mi,
            random_seed=7100 + i,
        )
        sig_names = list(PTBXL_LEAD_NAMES)
        if i % 3 == 1:
            perm = [1, 0, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11]
            sig = sig[perm, :]
            sig_names = [sig_names[p] for p in perm]

        wfdb.wrsamp(
            record_name=rec_name,
            fs=int(fs),
            units=["mV"] * 12,
            sig_name=sig_names,
            p_signal=sig.T,
            fmt=["16"] * 12,
            comments=[f"Age: {50 + (i % 30)}", "Sex: Male", f"Dx: {dx_code}"],
            write_dir=str(write_dir),
        )

    # Create dummy PTB-XL records to verify exclude_ptbxl=True drops them
    for j in range(3):
        sig = generate_synthetic_ecg(n_channels=12, n_samples=n_samples, fs=float(fs), ami_pattern=(j == 0), random_seed=7900 + j)
        wfdb.wrsamp(
            record_name=f"HR{j + 1:05d}",
            fs=int(fs),
            units=["mV"] * 12,
            sig_name=list(PTBXL_LEAD_NAMES),
            p_signal=sig.T,
            fmt=["16"] * 12,
            comments=["Age: 60", "Sex: Female", "Dx: 164865005" if j == 0 else "Dx: 426783006"],
            write_dir=str(ptbxl_dir),
        )

    return out_dir


__all__ = [
    "CinC2021ECGDataset",
    "create_synthetic_cinc2021_dataset",
    "index_cinc2021_dataset",
    "infer_cinc2021_cohort",
    "sample_prioritized_negatives",
]
