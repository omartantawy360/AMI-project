"""Refined ECG labeling module for PTB-XL.

Implements two primary labeling schemes:
1. Standard superclass schemes:
   - `mi_vs_norm`: MI superclass vs NORM superclass.
   - `mi_vs_all`: MI superclass vs All other non-MI classes (NORM, STTC, CD, HYP).
2. `acute_mi_ischemia`:
   Isolates active ST-T and J-point ischemic changes (STE_, STD_, ISC_, INJ_,
   acute report indicators) while strictly excluding purely chronic/old MI records
   without active ST changes.

Also provides a comprehensive dataset summary function reporting record counts,
unique patient counts, and class imbalance ratios.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Active ST-T and acute injury statement prefixes/codes in PTB-XL / SCP-ECG
ACTIVE_ISCHEMIC_PREFIXES = ("STE_", "STD_", "ISC_", "INJ_")
ACUTE_SUBCLASS_CODES = {
    "AMI",     # Acute myocardial infarction
    "INJAS",   # Subendocardial injury, anteroseptal
    "INJAL",   # Subendocardial injury, anterolateral
    "INJIN",   # Subendocardial injury, inferior
    "INJLA",   # Subendocardial injury, lateral
    "ISCA",    # Ischemia, anterior
    "ISCI",    # Ischemia, inferior
    "ISCLA",   # Ischemia, lateral
    "ISCIN",   # Ischemia, inferolateral
    "ISC_",    # Non-specific ischemic ST-T changes
    "STE_",    # ST elevation
    "STD_",    # ST depression
}

# Chronic / Old MI codes in PTB-XL (infarct scars without implied acute ischemia)
CHRONIC_OLD_MI_CODES = {
    "OLDMI",   # Explicit old myocardial infarction
    "IMI",     # Inferior MI (can be acute or old scar; chronic unless active ST code present)
    "ASMI",    # Anteroseptal MI
    "ALMI",    # Anterolateral MI
    "ILMI",    # Inferolateral MI
    "LMI",     # Lateral MI
    "IPLMI",   # Inferoposterolateral MI
    "IPMI",    # Inferoposterior MI
    "PMI",     # Posterior MI
}

# Free-text clinical report keywords indicating acute infarction or ST deviation
ACUTE_REPORT_KEYWORDS = [
    r"\bakut\b",
    r"\bacute\b",
    r"\bst-hebung\b",
    r"\bst elevation\b",
    r"\bfrisch\b",
    r"\bst-senkung\b",
    r"\bst depression\b",
    r"\binfarkt,?\s+akut\b",
    r"\bfrischer\s+infarkt\b",
    r"\bhyperakut\b",
    r"\bhyperacute\b",
]
ACUTE_REGEX = re.compile("|".join(ACUTE_REPORT_KEYWORDS), re.IGNORECASE)


def get_record_active_codes(
    scp_codes: Dict[str, float],
    min_confidence: float = 50.0,
) -> Set[str]:
    """Filter SCP codes meeting minimum confidence threshold."""
    return {
        code for code, conf in scp_codes.items()
        if conf >= min_confidence
    }


def map_codes_to_superclasses(
    active_codes: Set[str],
    scp_df: pd.DataFrame,
) -> Set[str]:
    """Map a set of SCP codes to their diagnostic superclasses via scp_statements.csv."""
    superclasses = set()
    diag_map = scp_df["diagnostic_class"].dropna().to_dict() if "diagnostic_class" in scp_df.columns else {}
    for code in active_codes:
        if code in diag_map:
            superclasses.add(diag_map[code])
    return superclasses


def has_active_st_changes(active_codes: Set[str]) -> Tuple[bool, List[str]]:
    """Determine if active codes include acute ST elevation, depression, or injury."""
    matched = []
    for code in active_codes:
        if code in ACUTE_SUBCLASS_CODES or any(code.startswith(prefix) for prefix in ACTIVE_ISCHEMIC_PREFIXES):
            matched.append(code)
    return len(matched) > 0, matched


def check_acute_report(report_text: Any) -> Tuple[bool, List[str]]:
    """Check if free-text physician report contains acute ischemia/infarction keywords."""
    if not isinstance(report_text, str) or not report_text.strip():
        return False, []
    matches = ACUTE_REGEX.findall(report_text)
    return len(matches) > 0, list(set(m.lower() for m in matches))


def create_standard_labels(
    df: pd.DataFrame,
    scp_df: pd.DataFrame,
    task: str = "mi_vs_norm",
    min_confidence: float = 50.0,
) -> pd.DataFrame:
    """Label dataset using standard PTB-XL superclass mappings.

    Tasks:
    - 'mi_vs_norm':
        Positive (1): diagnostic_class contains 'MI'.
        Negative (0): diagnostic_class contains 'NORM' and does NOT contain 'MI'.
        Other records: Excluded.
    - 'mi_vs_all':
        Positive (1): diagnostic_class contains 'MI'.
        Negative (0): Any non-MI diagnostic record (NORM, STTC, CD, HYP without MI).
        Records with no diagnostic codes meeting threshold: Excluded.

    Args:
        df: PTB-XL database DataFrame with 'scp_codes' dict column.
        scp_df: scp_statements DataFrame indexed by statement code.
        task: 'mi_vs_norm' or 'mi_vs_all'.
        min_confidence: Confidence threshold for scp_codes (default 50.0).

    Returns:
        Filtered DataFrame with added columns 'target' (int), 'diagnostic_superclasses' (list).
    """
    if task not in ("mi_vs_norm", "mi_vs_all"):
        raise ValueError(f"Task '{task}' not recognized. Use 'mi_vs_norm' or 'mi_vs_all'.")

    diag_map = scp_df["diagnostic_class"].dropna().to_dict()

    targets = []
    superclasses_list = []
    included = []

    for _, row in df.iterrows():
        scp_dict = row["scp_codes"] if isinstance(row["scp_codes"], dict) else {}
        active_codes = {c for c, conf in scp_dict.items() if conf >= min_confidence}
        superclasses = {diag_map[c] for c in active_codes if c in diag_map}

        has_mi = "MI" in superclasses
        has_norm = "NORM" in superclasses

        if task == "mi_vs_norm":
            if has_mi:
                targets.append(1)
                superclasses_list.append(list(superclasses))
                included.append(True)
            elif has_norm and not has_mi:
                targets.append(0)
                superclasses_list.append(list(superclasses))
                included.append(True)
            else:
                targets.append(-1)
                superclasses_list.append(list(superclasses))
                included.append(False)

        elif task == "mi_vs_all":
            if has_mi:
                targets.append(1)
                superclasses_list.append(list(superclasses))
                included.append(True)
            elif len(superclasses) > 0 and not has_mi:
                targets.append(0)
                superclasses_list.append(list(superclasses))
                included.append(True)
            else:
                targets.append(-1)
                superclasses_list.append(list(superclasses))
                included.append(False)

    out = df.copy()
    out["target"] = targets
    out["diagnostic_superclasses"] = superclasses_list
    out["is_included"] = included

    filtered = out[out["is_included"]].drop(columns=["is_included"]).copy()
    filtered["target"] = filtered["target"].astype(int)
    return filtered


def create_acute_mi_ischemia_labels(
    df: pd.DataFrame,
    scp_df: pd.DataFrame,
    control_group: str = "norm",
    min_confidence: float = 50.0,
) -> pd.DataFrame:
    """Isolate active ST-T / J-point ischemic changes and exclude purely chronic/old MI.

    BIOMEDICAL ML RATIONALE:
    Standard PTB-XL 'MI' labels combine acute infarctions and chronic/old infarct scars.
    For an emergency/wearable AMI classifier:
    1. Positive class (1): Active myocardial ischemia or acute infarction:
       - Displays active ST deviation/ischemia codes: STE_ (elevation), STD_ (depression),
         ISC_ / ISCA / ISCI / ISCLA (ischemic ST-T changes), INJ_ / INJAS / INJAL (subendocardial injury),
         or acute MI subclass 'AMI'.
       - OR clinical free-text report explicitly documents acute ischemia/infarction
         ('akut', 'acute', 'st-hebung', 'frisch', etc.).
    2. Negative class (0): Clean controls:
       - 'norm': NORM superclass with no MI, no active ST changes, and no acute keywords.
       - 'all_non_ischemic': Any non-ischemic record without MI, active ST codes, or acute indicators.
    3. Excluded cohort:
       - Purely chronic/old MI records: Records with MI diagnostic codes (e.g. OLDMI, IMI, ASMI)
         that do NOT exhibit any active ST-T/J-point changes and have no acute report indicators.
         Excluding these prevents old inactive scars from contaminating either positive or negative classes.
       - Ambiguous non-normal records without active ischemia (when control_group='norm').

    Args:
        df: PTB-XL database DataFrame with 'scp_codes' and 'report' columns.
        scp_df: scp_statements DataFrame.
        control_group: 'norm' (standard) or 'all_non_ischemic'.
        min_confidence: Confidence threshold for SCP codes (default 50.0).

    Returns:
        Filtered DataFrame with columns:
        - 'target' (int: 1 for acute/ischemic, 0 for control)
        - 'active_st_codes' (list)
        - 'acute_report_matched' (list)
        - 'is_chronic_old_mi' (bool)
        - 'diagnostic_superclasses' (list)
    """
    diag_map = scp_df["diagnostic_class"].dropna().to_dict()

    targets = []
    active_st_codes_list = []
    acute_report_matched_list = []
    is_chronic_old_list = []
    superclasses_list = []
    included = []

    has_report_col = "report" in df.columns

    for _, row in df.iterrows():
        scp_dict = row["scp_codes"] if isinstance(row["scp_codes"], dict) else {}
        active_codes = {c for c, conf in scp_dict.items() if conf >= min_confidence}
        superclasses = {diag_map[c] for c in active_codes if c in diag_map}

        has_mi_class = "MI" in superclasses
        has_norm_class = "NORM" in superclasses

        has_st_change, matched_st_codes = has_active_st_changes(active_codes)
        has_acute_rep, matched_rep_keywords = (
            check_acute_report(row["report"]) if has_report_col else (False, [])
        )

        is_active_ischemic = has_st_change or has_acute_rep

        # Identify purely chronic/old MI: has MI superclass or code, but NO active ST-T change or acute indicator
        is_pure_chronic = has_mi_class and not is_active_ischemic

        active_st_codes_list.append(matched_st_codes)
        acute_report_matched_list.append(matched_rep_keywords)
        is_chronic_old_list.append(is_pure_chronic)
        superclasses_list.append(list(superclasses))

        if is_active_ischemic:
            # Active acute ST-T / injury event -> Positive
            targets.append(1)
            included.append(True)
        elif is_pure_chronic:
            # Chronic/old MI without active changes -> Strictly exclude to avoid confounding
            targets.append(-1)
            included.append(False)
        else:
            # Control candidate
            if control_group == "norm":
                if has_norm_class and not has_mi_class:
                    targets.append(0)
                    included.append(True)
                else:
                    targets.append(-1)
                    included.append(False)
            elif control_group == "all_non_ischemic":
                if not has_mi_class and len(superclasses) > 0:
                    targets.append(0)
                    included.append(True)
                else:
                    targets.append(-1)
                    included.append(False)
            else:
                raise ValueError(f"Unknown control_group: '{control_group}'")

    out = df.copy()
    out["target"] = targets
    out["active_st_codes"] = active_st_codes_list
    out["acute_report_matched"] = acute_report_matched_list
    out["is_chronic_old_mi"] = is_chronic_old_list
    out["diagnostic_superclasses"] = superclasses_list
    out["is_included"] = included

    filtered = out[out["is_included"]].drop(columns=["is_included"]).copy()
    filtered["target"] = filtered["target"].astype(int)
    return filtered


def get_labeled_dataset(
    df: pd.DataFrame,
    scp_df: pd.DataFrame,
    scheme: str = "acute_mi_ischemia",
    control_group: str = "norm",
    min_confidence: float = 50.0,
) -> pd.DataFrame:
    """Unified entry point to generate labeled datasets according to configured scheme.

    Supported schemes:
    - 'acute_mi_ischemia': Isolates active ST-T / J-point ischemia vs controls (excludes old MI).
    - 'mi_vs_norm': Standard PTB-XL MI superclass vs NORM superclass.
    - 'mi_vs_all': Standard PTB-XL MI superclass vs all other classes.
    """
    if scheme == "acute_mi_ischemia":
        return create_acute_mi_ischemia_labels(
            df=df,
            scp_df=scp_df,
            control_group=control_group,
            min_confidence=min_confidence,
        )
    elif scheme in ("mi_vs_norm", "mi_vs_all"):
        return create_standard_labels(
            df=df,
            scp_df=scp_df,
            task=scheme,
            min_confidence=min_confidence,
        )
    else:
        raise ValueError(
            f"Unsupported labeling scheme '{scheme}'. Choose from: "
            "['acute_mi_ischemia', 'mi_vs_norm', 'mi_vs_all']"
        )


def summarize_labels(
    df: pd.DataFrame,
    label_col: str = "target",
    patient_col: str = "patient_id",
    positive_val: int = 1,
    negative_val: int = 0,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Calculate and format comprehensive class and patient statistics.

    Reports:
    - Total records and records per class.
    - Unique patient counts total and per class.
    - Class imbalance ratios (e.g. Neg:Pos ratio) and positive prevalence.

    Args:
        df: Labeled DataFrame.
        label_col: Column name containing target binary labels (0/1).
        patient_col: Column name containing unique patient IDs.
        positive_val: Value representing the positive class (default 1).
        negative_val: Value representing the negative class (default 0).
        verbose: If True, prints a formatted summary table.

    Returns:
        Dictionary containing all calculated metrics.
    """
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' not found in DataFrame.")

    total_records = len(df)
    pos_mask = df[label_col] == positive_val
    neg_mask = df[label_col] == negative_val

    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    n_other = total_records - (n_pos + n_neg)

    has_patient = patient_col in df.columns
    if has_patient:
        total_patients = int(df[patient_col].nunique())
        pos_patients = int(df.loc[pos_mask, patient_col].nunique())
        neg_patients = int(df.loc[neg_mask, patient_col].nunique())
        # Check patient overlap between classes if any
        pos_pt_set = set(df.loc[pos_mask, patient_col])
        neg_pt_set = set(df.loc[neg_mask, patient_col])
        overlapping_patients = len(pos_pt_set & neg_pt_set)
    else:
        total_patients = None
        pos_patients = None
        neg_patients = None
        overlapping_patients = 0

    prevalence = (n_pos / total_records * 100.0) if total_records > 0 else 0.0
    imbalance_ratio = (n_neg / n_pos) if n_pos > 0 else float("inf")

    summary = {
        "total_records": total_records,
        "positive_records": n_pos,
        "negative_records": n_neg,
        "other_records": n_other,
        "positive_prevalence_pct": prevalence,
        "imbalance_ratio_neg_to_pos": imbalance_ratio,
        "total_patients": total_patients,
        "positive_patients": pos_patients,
        "negative_patients": neg_patients,
        "overlapping_patients_between_classes": overlapping_patients,
    }

    if verbose:
        sep = "=" * 60
        header = "DATASET LABELING & COHORT SUMMARY"
        pt_info = (
            f"Patients (Pos / Neg / Total): {pos_patients} / {neg_patients} / {total_patients}\n"
            f"Patient Class Overlap:        {overlapping_patients} patients"
            if has_patient else "Patient ID: Not Available"
        )
        print(f"\n{sep}\n{header:^60}\n{sep}")
        print(f"Total Records:                {total_records}")
        print(f"Positive Class (label={positive_val}):       {n_pos} ({prevalence:.1f}%)")
        print(f"Negative Class (label={negative_val}):       {n_neg} ({100.0 - prevalence:.1f}%)")
        print(f"Class Imbalance (Neg : Pos):  {imbalance_ratio:.2f} : 1")
        print(pt_info)
        print(f"{sep}\n")

    return summary
