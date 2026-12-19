"""General utility functions for reproducibility, file operations, and validation."""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Union
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds across standard library, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure directory exists, creating parent directories if necessary."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy scalars and arrays."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return super().default(obj)


def save_json(data: Dict[str, Any], path: Union[str, Path]) -> None:
    """Save dictionary to JSON with formatting and NumPy type support."""
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)


def load_json(path: Union[str, Path]) -> Dict[str, Any]:
    """Load JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_patient_leakage(
    train_patients: Iterable[Any],
    val_patients: Optional[Iterable[Any]] = None,
    test_patients: Optional[Iterable[Any]] = None,
) -> Dict[str, int]:
    """Verify that patient IDs are strictly disjoint across train, validation, and test sets.

    Raises:
        ValueError: If any patient ID is present in multiple splits.

    Returns:
        Dictionary with unique patient counts per split.
    """
    train_set: Set[Any] = set(train_patients)
    val_set: Set[Any] = set(val_patients) if val_patients is not None else set()
    test_set: Set[Any] = set(test_patients) if test_patients is not None else set()

    leakage_train_val = train_set & val_set
    leakage_train_test = train_set & test_set
    leakage_val_test = val_set & test_set

    if leakage_train_val:
        raise ValueError(
            f"Patient leakage detected between TRAIN and VAL! Overlapping count: {len(leakage_train_val)}"
        )
    if leakage_train_test:
        raise ValueError(
            f"Patient leakage detected between TRAIN and TEST! Overlapping count: {len(leakage_train_test)}"
        )
    if leakage_val_test:
        raise ValueError(
            f"Patient leakage detected between VAL and TEST! Overlapping count: {len(leakage_val_test)}"
        )

    return {
        "train_unique_patients": len(train_set),
        "val_unique_patients": len(val_set),
        "test_unique_patients": len(test_set),
    }
