"""Open-access WFDB loader for Chapman-Shaoxing + Ningbo 12-lead ECG dataset.

Maps SNOMED-CT diagnostic codes from WFDB `.hea` headers into MI positives and
prioritized hard-negative confounder groups (LBBB/RBBB, LVH, STTC, arrhythmias)
to reduce false positives without requiring credentialed PhysioNet access.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import wfdb

from ami_detection.data_loader import PTBXL_LEAD_NAMES
from ami_detection.preprocessing import (
    generate_synthetic_ecg,
    preprocess_ecg,
    resample_signal,
)


# SNOMED-CT diagnostic code groupings for Chapman-Shaoxing + Ningbo
MI_SNOMED_CODES = {
    "164865005",
    "426434006",
    "54329005",
    "57054005",
    "164861001",
    "425419005",
    "413444003",
    "426995002",
    "164867002",
    "704997005",
    "425623009",
}

# ST elevation alone can represent acute ischemia/AMI or benign early repolarization;
# exclude from pure negatives to prevent label contamination.
AMBIGUOUS_ISCHEMIA_CODES = {"164931005"}

HARD_NEG_CD_CODES = {
    "164909002",  # LBBB
    "733534002",  # Complete LBBB
    "59118001",   # RBBB
    "713427006",  # Complete RBBB
    "713426002",  # Incomplete RBBB
}

HARD_NEG_HYP_CODES = {
    "164873001",  # LVH
    "89792004",   # Right ventricular hypertrophy
    "446358003",  # Right atrial hypertrophy
    "55827005",   # Left ventricular hypertrophy (alt)
}

HARD_NEG_STTC_CODES = {
    "429622005",  # ST depression
    "164934002",  # T wave abnormal
    "59931005",   # T wave inversion
    "428750005",  # Nonspecific ST-T abnormality
}

HARD_NEG_ARR_CODES = {
    "164889003",  # Atrial fibrillation
    "164890007",  # Atrial flutter
    "427084000",  # Sinus tachycardia
    "426177001",  # Sinus bradycardia
    "427393009",  # Sinus arrhythmia
}

NORM_SNOMED_CODES = {"426783006"}  # Sinus rhythm

HARD_NEG_PRIORITY = [
    "HARD_NEG_CD",
    "HARD_NEG_HYP",
    "HARD_NEG_STTC",
    "HARD_NEG_ARR",
    "NORM",
    "OTHER_NEG",
]


def parse_wfdb_dx_header(hea_path: Union[str, Path]) -> Dict[str, Any]:
    """Parse record metadata, lead names, age, sex, and SNOMED-CT #Dx codes from a .hea file."""
    path = Path(hea_path)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty WFDB header file: {path}")

    header_parts = lines[0].split()
    if len(header_parts) < 4:
        raise ValueError(f"Malformed WFDB header line 0 in {path}: {lines[0]}")

    record_name = header_parts[0]
    n_leads = int(header_parts[1])
    fs = float(header_parts[2].split("/")[0])
    n_samples = int(header_parts[3])

    lead_names: List[str] = []
    for i in range(1, min(len(lines), 1 + n_leads)):
        sig_tokens = lines[i].split()
        if sig_tokens:
            lead_names.append(sig_tokens[-1])

    age: Optional[float] = None
    sex: str = "Unknown"
    dx_codes: List[str] = []

    for line in lines[1 + n_leads :]:
        if not line.startswith("#"):
            continue
        content = line[1:].strip()
        if ":" not in content:
            continue
        key, val = content.split(":", 1)
        key_l = key.strip().lower()
        val_s = val.strip()

        if key_l == "dx":
            dx_codes = [c.strip() for c in val_s.split(",") if c.strip()]
        elif key_l == "age":
            try:
                parsed = float(val_s)
                age = parsed if np.isfinite(parsed) and parsed >= 0 else None
            except ValueError:
                age = None
        elif key_l == "sex":
            sex = val_s or "Unknown"

    return {
        "record_name": record_name,
        "n_leads": n_leads,
        "fs": fs,
        "n_samples": n_samples,
        "lead_names": lead_names,
        "age": age,
        "sex": sex,
        "dx_codes": dx_codes,
    }


def classify_chapman_dx(dx_codes: List[str]) -> Tuple[str, int]:
    """Map SNOMED-CT diagnosis codes into (group_name, binary_target).

    Priority:
        1. MI codes -> ("MI", 1)
        2. Ambiguous ischemia (ST elevation) or empty -> ("EXCLUDED", -1)
        3. HARD_NEG_CD -> ("HARD_NEG_CD", 0)
        4. HARD_NEG_HYP -> ("HARD_NEG_HYP", 0)
        5. HARD_NEG_STTC -> ("HARD_NEG_STTC", 0)
        6. HARD_NEG_ARR -> ("HARD_NEG_ARR", 0)
        7. NORM -> ("NORM", 0)
        8. Otherwise -> ("OTHER_NEG", 0)
    """
    code_set = {str(c).strip() for c in dx_codes if str(c).strip()}
    if not code_set:
        return "EXCLUDED", -1
    if code_set & MI_SNOMED_CODES:
        return "MI", 1
    if code_set & AMBIGUOUS_ISCHEMIA_CODES:
        return "EXCLUDED", -1
    if code_set & HARD_NEG_CD_CODES:
        return "HARD_NEG_CD", 0
    if code_set & HARD_NEG_HYP_CODES:
        return "HARD_NEG_HYP", 0
    if code_set & HARD_NEG_STTC_CODES:
        return "HARD_NEG_STTC", 0
    if code_set & HARD_NEG_ARR_CODES:
        return "HARD_NEG_ARR", 0
    if code_set & NORM_SNOMED_CODES:
        return "NORM", 0
    return "OTHER_NEG", 0


def index_chapman_dataset(
    root_dir: Union[str, Path],
    include_groups: Optional[List[str]] = None,
    max_records: Optional[int] = None,
) -> pd.DataFrame:
    """Recursively scan Chapman-Shaoxing/Ningbo WFDB headers into a clean metadata DataFrame."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Chapman dataset directory not found: {root}")

    hea_files = sorted(root.rglob("*.hea"))
    if max_records is not None:
        hea_files = hea_files[: int(max_records)]

    rows: List[Dict[str, Any]] = []
    allowed = set(include_groups) if include_groups is not None else None

    for hea_path in hea_files:
        try:
            meta = parse_wfdb_dx_header(hea_path)
        except Exception:
            continue

        group, target = classify_chapman_dx(meta["dx_codes"])
        if target == -1:
            continue
        if allowed is not None and group not in allowed:
            continue

        record_stem = str(hea_path.with_suffix("").resolve())
        record_id = hea_path.stem
        rows.append(
            {
                "record_id": record_id,
                "patient_id": f"chapman_{record_id}",
                "record_stem": record_stem,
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

    columns = [
        "record_id",
        "patient_id",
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


def sample_prioritized_negatives(
    chapman_df: pd.DataFrame,
    max_negatives: int,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Select up to `max_negatives` non-MI records prioritizing hard confounder groups."""
    neg_df = chapman_df[chapman_df["target"] == 0].copy()
    if len(neg_df) <= max_negatives:
        return neg_df.reset_index(drop=True)

    selected_parts: List[pd.DataFrame] = []
    remaining = int(max_negatives)
    rng = np.random.default_rng(random_seed)

    for grp in HARD_NEG_PRIORITY:
        if remaining <= 0:
            break
        sub = neg_df[neg_df["group"] == grp]
        if len(sub) == 0:
            continue
        if len(sub) <= remaining:
            selected_parts.append(sub)
            remaining -= len(sub)
        else:
            idx = rng.choice(len(sub), size=remaining, replace=False)
            selected_parts.append(sub.iloc[idx])
            remaining = 0

    if not selected_parts:
        return neg_df.iloc[:0].copy()
    return pd.concat(selected_parts, axis=0, ignore_index=True)


def load_chapman_signal(
    record_stem: Union[str, Path],
    target_fs: int = 100,
    target_samples: int = 1000,
    selected_leads: Optional[List[str]] = None,
) -> np.ndarray:
    """Load, canonically reorder 12 leads, resample, filter, and normalize a Chapman WFDB record."""
    stem_str = str(record_stem)
    if stem_str.endswith(".hea") or stem_str.endswith(".dat"):
        stem_str = str(Path(stem_str).with_suffix(""))

    rec = wfdb.rdrecord(stem_str)
    if rec.p_signal is None:
        raise ValueError(f"Record has no physical signal: {stem_str}")

    sig_names_upper = {str(name).strip().upper(): idx for idx, name in enumerate(rec.sig_name)}
    ordered_indices: List[int] = []
    missing_leads: List[str] = []
    for canonical in PTBXL_LEAD_NAMES:
        key = canonical.upper()
        if key not in sig_names_upper:
            missing_leads.append(canonical)
        else:
            ordered_indices.append(sig_names_upper[key])

    if missing_leads:
        raise ValueError(f"Record {stem_str} missing required leads: {missing_leads}")

    sig = rec.p_signal[:, ordered_indices].T.astype(np.float32)
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)

    src_fs = float(rec.fs)
    if src_fs != float(target_fs):
        sig = resample_signal(sig, fs_in=src_fs, fs_out=float(target_fs))

    sig, _ = preprocess_ecg(
        sig,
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
        sig = sig[lead_idx, :]

    return sig.astype(np.float32)


class ChapmanECGDataset(Dataset):
    """PyTorch Dataset wrapper for indexed Chapman-Shaoxing + Ningbo records."""

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        target_fs: int = 100,
        target_samples: int = 1000,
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

        signal_tensor = torch.from_numpy(sig).float()
        target_tensor = torch.tensor([float(row["target"])], dtype=torch.float32)
        info = {
            "record_id": str(row["record_id"]),
            "patient_id": str(row["patient_id"]),
            "group": str(row["group"]),
        }
        return signal_tensor, target_tensor, info


def create_synthetic_chapman_dataset(
    output_dir: Union[str, Path],
    n_records: int = 24,
    fs: int = 500,
    duration_sec: int = 10,
) -> Path:
    """Create a synthetic Chapman-Shaoxing WFDB directory for offline unit testing."""
    out_dir = Path(output_dir)
    records_dir = out_dir / "WFDBRecords" / "01" / "010"
    records_dir.mkdir(parents=True, exist_ok=True)

    dx_cycle = [
        ("164865005", True),   # MI
        ("164909002", False),  # HARD_NEG_CD (LBBB)
        ("164873001", False),  # HARD_NEG_HYP (LVH)
        ("429622005", False),  # HARD_NEG_STTC
        ("164889003", False),  # HARD_NEG_ARR (AFib)
        ("426783006", False),  # NORM
        ("164931005", False),  # EXCLUDED (ST elevation only)
    ]

    n_samples = int(fs * duration_sec)
    for i in range(n_records):
        dx_code, is_mi = dx_cycle[i % len(dx_cycle)]
        sig = generate_synthetic_ecg(
            n_channels=12,
            n_samples=n_samples,
            fs=float(fs),
            ami_pattern=is_mi,
            random_seed=5000 + i,
        )
        # Shuffle lead order slightly on odd records to verify canonical reordering
        sig_names = list(PTBXL_LEAD_NAMES)
        if i % 2 == 1:
            perm = [1, 0, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11]
            sig = sig[perm, :]
            sig_names = [sig_names[p] for p in perm]

        record_name = f"JS{i + 1:05d}"
        wfdb.wrsamp(
            record_name=record_name,
            fs=int(fs),
            units=["mV"] * 12,
            sig_name=sig_names,
            p_signal=sig.T,
            fmt=["16"] * 12,
            comments=[f"Age: {45 + (i % 35)}", f"Sex: {'Male' if i % 2 == 0 else 'Female'}", f"Dx: {dx_code}"],
            write_dir=str(records_dir),
        )

    return out_dir
