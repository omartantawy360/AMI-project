"""Patient-level data splitting and leakage verification module.

Guarantees zero patient leakage across train, validation, and test splits
by using PTB-XL official stratified folds (`strat_fold`) and enforcing strict
patient_id separation assertions.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_TRAIN_FOLDS = (1, 2, 3, 4, 5, 6, 7, 8)
DEFAULT_VAL_FOLDS = (9,)
DEFAULT_TEST_FOLDS = (10,)


def verify_no_patient_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    patient_col: str = "patient_id",
) -> bool:
    """Verify strictly that no patient_id appears in more than one split.

    BIOMEDICAL ML RATIONALE:
    ECG signals from the same patient have shared baseline morphology, heart rate,
    axis, and conductive quirks. Allowing recordings from the same individual
    to span train and test sets leads to catastrophic optimistic bias (the model
    memorizes the patient, not the pathology).

    Args:
        train_df: Training set DataFrame.
        val_df: Validation set DataFrame.
        test_df: Held-out test set DataFrame.
        patient_col: Column name containing patient identifiers.

    Returns:
        True if zero leakage confirmed.

    Raises:
        AssertionError: If any patient appears in multiple splits.
        KeyError: If patient_col is missing from any DataFrame.
    """
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if patient_col not in df.columns:
            raise KeyError(f"Patient column '{patient_col}' missing from {name} split.")

    train_pts: Set[Any] = set(train_df[patient_col].dropna().unique())
    val_pts: Set[Any] = set(val_df[patient_col].dropna().unique())
    test_pts: Set[Any] = set(test_df[patient_col].dropna().unique())

    train_val_overlap = train_pts.intersection(val_pts)
    train_test_overlap = train_pts.intersection(test_pts)
    val_test_overlap = val_pts.intersection(test_pts)

    # Strict assertions as required by protocol
    assert len(train_val_overlap) == 0, (
        f"CRITICAL PATIENT DATA LEAKAGE: {len(train_val_overlap)} patient(s) found in BOTH TRAIN and VAL splits! "
        f"Sample leaking IDs: {sorted(list(train_val_overlap))[:5]}"
    )
    assert len(train_test_overlap) == 0, (
        f"CRITICAL PATIENT DATA LEAKAGE: {len(train_test_overlap)} patient(s) found in BOTH TRAIN and TEST splits! "
        f"Sample leaking IDs: {sorted(list(train_test_overlap))[:5]}"
    )
    assert len(val_test_overlap) == 0, (
        f"CRITICAL PATIENT DATA LEAKAGE: {len(val_test_overlap)} patient(s) found in BOTH VAL and TEST splits! "
        f"Sample leaking IDs: {sorted(list(val_test_overlap))[:5]}"
    )

    logger.info(
        "Patient isolation verified: %d train, %d val, %d test unique patients (0 overlap).",
        len(train_pts), len(val_pts), len(test_pts)
    )
    return True


def get_stratified_patient_splits(
    df: pd.DataFrame,
    train_folds: Sequence[int] = DEFAULT_TRAIN_FOLDS,
    val_folds: Sequence[int] = DEFAULT_VAL_FOLDS,
    test_folds: Sequence[int] = DEFAULT_TEST_FOLDS,
    fold_col: str = "strat_fold",
    patient_col: str = "patient_id",
    verify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partition dataset into train, validation, and test splits using strat_fold.

    Args:
        df: Input DataFrame containing fold_col and patient_col.
        train_folds: Sequence of fold numbers for training (default [1..8]).
        val_folds: Sequence of fold numbers for validation (default [9]).
        test_folds: Sequence of fold numbers for testing (default [10]).
        fold_col: Column name containing fold assignments (default 'strat_fold').
        patient_col: Column name containing patient identifiers (default 'patient_id').
        verify: If True, executes verify_no_patient_leakage assertions.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    if fold_col not in df.columns:
        raise KeyError(f"Fold column '{fold_col}' not found in DataFrame.")

    train_df = df[df[fold_col].isin(train_folds)].copy()
    val_df = df[df[fold_col].isin(val_folds)].copy()
    test_df = df[df[fold_col].isin(test_folds)].copy()

    if len(train_df) == 0:
        raise ValueError(f"No records found for train_folds={train_folds}")
    if len(val_df) == 0:
        raise ValueError(f"No records found for val_folds={val_folds}")
    if len(test_df) == 0:
        raise ValueError(f"No records found for test_folds={test_folds}")

    if verify and patient_col in df.columns:
        verify_no_patient_leakage(train_df, val_df, test_df, patient_col=patient_col)

    return train_df, val_df, test_df


def summarize_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: Optional[str] = "target",
    patient_col: str = "patient_id",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Generate detailed breakdown of record, patient, and class counts across splits."""
    def _split_stats(split_df: pd.DataFrame, name: str) -> Dict[str, Any]:
        stats = {
            "name": name,
            "records": len(split_df),
            "patients": split_df[patient_col].nunique() if patient_col in split_df.columns else None,
        }
        if label_col and label_col in split_df.columns:
            pos = int((split_df[label_col] == 1).sum())
            neg = int((split_df[label_col] == 0).sum())
            stats["positive"] = pos
            stats["negative"] = neg
            stats["prevalence_pct"] = (pos / len(split_df) * 100.0) if len(split_df) > 0 else 0.0
        return stats

    summary = {
        "train": _split_stats(train_df, "Train (Folds 1-8)"),
        "val": _split_stats(val_df, "Validation (Fold 9)"),
        "test": _split_stats(test_df, "Test (Fold 10)"),
        "total_records": len(train_df) + len(val_df) + len(test_df),
    }

    if verbose:
        sep = "-" * 70
        print(f"\n{sep}")
        print(f"{'SPLIT':<22} | {'RECORDS':<9} | {'PATIENTS':<9} | {'POS (AMI)':<10} | {'NEG (NORM)':<10} | {'PREV %':<6}")
        print(sep)
        for s_key in ["train", "val", "test"]:
            s = summary[s_key]
            pos_str = str(s.get("positive", "-"))
            neg_str = str(s.get("negative", "-"))
            prev_str = f"{s.get('prevalence_pct', 0.0):.1f}%" if "prevalence_pct" in s else "-"
            pts_str = str(s.get("patients", "-"))
            print(f"{s['name']:<22} | {s['records']:<9} | {pts_str:<9} | {pos_str:<10} | {neg_str:<10} | {prev_str:<6}")
        print(sep)
        print(f"Total Cohort Records: {summary['total_records']}")
        print(f"{sep}\n")

    return summary
