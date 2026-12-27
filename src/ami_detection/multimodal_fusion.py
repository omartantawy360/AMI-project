"""Lightweight (< 1 KB) Multimodal Context Late Fusion for ESP32-S3.

Combines calibrated EdgeStudent ECG logits with patient demographics
(age, sex) and physiological/morphology features (HR, RMSSD HRV, SDNN,
and 6 compact Median-Beat ST/T summaries) using L2-regularized logistic
regression tuned strictly on the validation split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ami_detection.median_beat import extract_median_beat_features
from ami_detection.sqi import apply_temperature_scaling, fit_temperature_scaler, sigmoid_np


MULTIMODAL_FEATURE_NAMES: List[str] = [
    "ecg_logit",
    "age_years",
    "sex_male",
    "hr_bpm",
    "rmssd_ms",
    "sdnn_ms",
    "max_abs_st40",
    "max_abs_st60",
    "max_abs_st80",
    "max_pos_st60",
    "min_t_r_ratio",
    "max_abs_st_slope",
]


def _parse_sex_male(val: Any) -> float:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return 0.5
    s = str(val).strip().lower()
    if s in ("1", "1.0", "m", "male", "man", "true"):
        return 1.0
    if s in ("0", "0.0", "f", "female", "woman", "false"):
        return 0.0
    try:
        num = float(s)
        if num > 0.5:
            return 1.0
        if num >= 0.0:
            return 0.0
    except Exception:
        pass
    return 0.5


def _parse_age(val: Any) -> float:
    try:
        a = float(val)
        if np.isfinite(a) and 0.0 < a <= 120.0:
            return float(np.clip(a, 18.0, 100.0))
    except Exception:
        pass
    return float("nan")


def extract_context_matrix(
    X_f16: np.ndarray,
    ecg_logits: np.ndarray,
    df: Optional[pd.DataFrame] = None,
    fs: int = 500,
    lead_names: Sequence[str] = ("I", "II", "V2", "V5"),
    tag: str = "Context",
    age_median: Optional[float] = None,
) -> np.ndarray:
    """Build (N, 12) multimodal feature matrix for late fusion."""
    n = int(len(X_f16))
    leads = [str(l) for l in lead_names]
    logits = np.asarray(ecg_logits, dtype=np.float32).reshape(-1)
    if len(logits) != n:
        raise ValueError(f"Expected ecg_logits length {n}, got {len(logits)}")

    ages = np.full(n, np.nan, dtype=np.float32)
    sexes = np.full(n, 0.5, dtype=np.float32)

    if df is not None and len(df) == n:
        cols = {str(c).strip().lower(): c for c in df.columns}
        if "age" in cols:
            raw_age = df[cols["age"]].to_numpy()
            for i in range(n):
                ages[i] = _parse_age(raw_age[i])
        sex_col = cols.get("sex") or cols.get("gender")
        if sex_col is not None:
            raw_sex = df[sex_col].to_numpy()
            for i in range(n):
                sexes[i] = _parse_sex_male(raw_sex[i])

    if age_median is None:
        valid_ages = ages[np.isfinite(ages)]
        imp_age = float(np.median(valid_ages)) if len(valid_ages) > 0 else 58.0
    else:
        imp_age = float(age_median)
    ages = np.where(np.isfinite(ages), ages, imp_age).astype(np.float32)

    mat = np.zeros((n, len(MULTIMODAL_FEATURE_NAMES)), dtype=np.float32)
    mat[:, 0] = np.nan_to_num(logits, nan=0.0, posinf=15.0, neginf=-15.0)
    mat[:, 1] = ages
    mat[:, 2] = sexes

    for i in range(n):
        sig = np.nan_to_num(X_f16[i].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if np.std(sig) < 1e-6:
            mat[i, 3] = 75.0
            continue
        try:
            feats = extract_median_beat_features(sig, fs=float(fs), lead_names=leads)
            st40s = [float(feats.get(f"{l}_st40", feats.get(f"{l}_st_40", 0.0))) for l in leads]
            st60s = [float(feats.get(f"{l}_st60", feats.get(f"{l}_st_60", 0.0))) for l in leads]
            st80s = [float(feats.get(f"{l}_st80", feats.get(f"{l}_st_80", 0.0))) for l in leads]
            tr_ratios = [float(feats.get(f"{l}_t_r_ratio", 0.0)) for l in leads]
            slopes = [float(feats.get(f"{l}_st_slope", 0.0)) for l in leads]

            mat[i, 3] = float(np.clip(feats.get("global_hr_bpm", 75.0), 30.0, 220.0))
            mat[i, 4] = float(np.clip(feats.get("global_rmssd_ms", 0.0), 0.0, 500.0))
            mat[i, 5] = float(np.clip(feats.get("global_sdnn_ms", 0.0), 0.0, 500.0))
            mat[i, 6] = float(np.max(np.abs(st40s)))
            mat[i, 7] = float(np.max(np.abs(st60s)))
            mat[i, 8] = float(np.max(np.abs(st80s)))
            mat[i, 9] = float(np.max(st60s))
            mat[i, 10] = float(np.min(tr_ratios))
            mat[i, 11] = float(np.max(np.abs(slopes)))
        except Exception:
            mat[i, 3] = 75.0

        if (i + 1) % 3000 == 0 or (i + 1) == n:
            print(f"  [{tag}] Extracted {i + 1}/{n} multimodal context rows", flush=True)

    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _find_spec_threshold(y_true: np.ndarray, probs: np.ndarray, min_spec: float = 0.96) -> float:
    best_thr = 0.50
    best_sens = -1.0
    neg = np.sum(y_true == 0)
    pos = np.sum(y_true == 1)
    if neg == 0 or pos == 0:
        return 0.50
    for thr in np.linspace(0.05, 0.95, 181):
        pred = probs >= thr
        spec = np.sum((~pred) & (y_true == 0)) / neg
        sens = np.sum(pred & (y_true == 1)) / pos
        if spec >= min_spec and sens > best_sens:
            best_sens = sens
            best_thr = float(thr)
    return round(best_thr, 4)


class MultimodalContextFusion:
    """Compact L2 logistic late-fusion model exportable as a < 2 KB C99 header."""

    def __init__(self) -> None:
        self.scaler_mean: np.ndarray = np.zeros(len(MULTIMODAL_FEATURE_NAMES), dtype=np.float32)
        self.scaler_scale: np.ndarray = np.ones(len(MULTIMODAL_FEATURE_NAMES), dtype=np.float32)
        self.weights: np.ndarray = np.zeros(len(MULTIMODAL_FEATURE_NAMES), dtype=np.float32)
        self.weights[0] = 1.0
        self.bias: float = 0.0
        self.temperature: float = 1.0
        self.threshold_fpr4: float = 0.45
        self.best_c: float = 0.0
        self.blend_alpha: float = 1.0
        self.age_median: float = 58.0

    def _safe_auc(self, y: np.ndarray, p: np.ndarray) -> float:
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, p))

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        seed: int = 42,
        va_norm_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Tune L2 C strictly on validation AUROC; prevent any degradation vs ECG-only."""
        X_tr_clean = np.nan_to_num(np.asarray(X_tr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X_va_clean = np.nan_to_num(np.asarray(X_va, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y_tr_bin = (np.asarray(y_tr) > 0.5).astype(np.int64)
        y_va_bin = (np.asarray(y_va) > 0.5).astype(np.int64)

        self.age_median = float(np.median(X_tr_clean[:, 1])) if len(X_tr_clean) > 0 else 58.0
        ecg_va_auc = self._safe_auc(y_va_bin, sigmoid_np(X_va_clean[:, 0]))

        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(X_tr_clean)
        Xs_va = scaler.transform(X_va_clean)
        self.scaler_mean = scaler.mean_.astype(np.float32)
        self.scaler_scale = np.where(scaler.scale_ < 1e-6, 1.0, scaler.scale_).astype(np.float32)

        best_auc = -1.0
        best_c = 0.25
        best_w = np.zeros(X_tr_clean.shape[1], dtype=np.float32)
        best_w[0] = 1.0
        best_b = 0.0

        if len(np.unique(y_tr_bin)) >= 2:
            for c_val in (0.05, 0.1, 0.25, 0.5, 1.0):
                clf = LogisticRegression(
                    C=float(c_val),
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                )
                clf.fit(Xs_tr, y_tr_bin)
                va_logits = (Xs_va @ clf.coef_.ravel() + float(clf.intercept_[0])).astype(np.float32)
                auc = self._safe_auc(y_va_bin, sigmoid_np(va_logits))
                if np.isfinite(auc) and auc > best_auc:
                    best_auc = auc
                    best_c = float(c_val)
                    best_w = clf.coef_.ravel().astype(np.float32)
                    best_b = float(clf.intercept_[0])

        # Blend guard: guarantee no Val AUROC degradation vs pure ECG logit
        if np.isfinite(ecg_va_auc) and best_auc < ecg_va_auc:
            # Find best convex combination with pure standardized ecg_logit
            ecg_only_w = np.zeros_like(best_w)
            ecg_only_w[0] = max(0.5, float(best_w[0]))
            chosen_alpha = 0.0
            chosen_auc = ecg_va_auc
            for alpha in np.linspace(0.0, 1.0, 21):
                cw = alpha * best_w + (1.0 - alpha) * ecg_only_w
                cb = alpha * best_b
                vl = (Xs_va @ cw + cb).astype(np.float32)
                a = self._safe_auc(y_va_bin, sigmoid_np(vl))
                if np.isfinite(a) and a > chosen_auc:
                    chosen_auc = a
                    chosen_alpha = float(alpha)
            self.weights = (chosen_alpha * best_w + (1.0 - chosen_alpha) * ecg_only_w).astype(np.float32)
            self.bias = float(chosen_alpha * best_b)
            self.blend_alpha = chosen_alpha
            final_va_auc = float(chosen_auc)
        else:
            self.weights = best_w
            self.bias = best_b
            self.blend_alpha = 1.0
            final_va_auc = float(best_auc) if np.isfinite(best_auc) else float(ecg_va_auc)

        self.best_c = best_c
        va_raw_logits = self.predict_raw_logits(X_va_clean)
        self.temperature = float(fit_temperature_scaler(va_raw_logits, y_va_bin.astype(np.float32)))
        va_cal_probs = apply_temperature_scaling(va_raw_logits, self.temperature)
        if va_norm_mask is not None and int(np.sum(va_norm_mask)) > 0:
            self.threshold_fpr4 = _find_spec_threshold(
                y_va_bin[va_norm_mask], va_cal_probs[va_norm_mask], min_spec=0.96
            )
        else:
            self.threshold_fpr4 = _find_spec_threshold(y_va_bin, va_cal_probs, min_spec=0.96)

        return {
            "ecg_only_val_auroc": round(ecg_va_auc, 4) if np.isfinite(ecg_va_auc) else None,
            "fused_val_auroc": round(final_va_auc, 4) if np.isfinite(final_va_auc) else None,
            "best_c": self.best_c,
            "blend_alpha": round(self.blend_alpha, 3),
            "temperature": round(self.temperature, 6),
            "threshold_fpr4": self.threshold_fpr4,
            "age_median": round(self.age_median, 2),
            "feature_weights": {
                name: round(float(self.weights[i]), 5)
                for i, name in enumerate(MULTIMODAL_FEATURE_NAMES)
            },
        }

    def predict_raw_logits(self, X: np.ndarray) -> np.ndarray:
        xc = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        xs = (xc - self.scaler_mean[None, :]) / self.scaler_scale[None, :]
        return (xs @ self.weights + self.bias).astype(np.float32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return apply_temperature_scaling(self.predict_raw_logits(X), self.temperature).astype(np.float32)

    def export_c99_header(
        self,
        out_path: Union[str, Path],
        symbol_prefix: str = "ischa_multimodal_v3",
    ) -> Dict[str, Any]:
        """Export lightweight (< 2 KB) standalone C99 header for ESP32-S3."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = len(MULTIMODAL_FEATURE_NAMES)

        def _fmt(arr: Sequence[float]) -> str:
            return ", ".join(f"{float(v):.6f}f" for v in arr)

        guard = f"{symbol_prefix.upper()}_H"
        lines = [
            "/* Auto-generated by Ischa v3 Multimodal Context Late Fusion */",
            f"#ifndef {guard}",
            f"#define {guard}",
            "#include <math.h>",
            "",
            f"#define {symbol_prefix.upper()}_NUM_FEATURES {n}",
            f"static const float {symbol_prefix}_temperature = {self.temperature:.6f}f;",
            f"static const float {symbol_prefix}_threshold_fpr4 = {self.threshold_fpr4:.6f}f;",
            f"static const float {symbol_prefix}_bias = {self.bias:.6f}f;",
            f"static const float {symbol_prefix}_mean[{n}] = {{{_fmt(self.scaler_mean)}}};",
            f"static const float {symbol_prefix}_scale[{n}] = {{{_fmt(self.scaler_scale)}}};",
            f"static const float {symbol_prefix}_weights[{n}] = {{{_fmt(self.weights)}}};",
            "",
            f"static inline float {symbol_prefix}_predict(const float features[{n}]) {{",
            f"    float z = {symbol_prefix}_bias;",
            f"    for (int i = 0; i < {n}; ++i) {{",
            f"        float x = (features[i] - {symbol_prefix}_mean[i]) / {symbol_prefix}_scale[i];",
            f"        z += x * {symbol_prefix}_weights[i];",
            "    }",
            f"    float zt = z / ({symbol_prefix}_temperature > 1e-4f ? {symbol_prefix}_temperature : 1.0f);",
            "    if (zt > 30.0f) return 1.0f;",
            "    if (zt < -30.0f) return 0.0f;",
            "    return 1.0f / (1.0f + expf(-zt));",
            "}",
            "",
            f"#endif /* {guard} */",
            "",
        ]
        content = "\n".join(lines)
        path.write_text(content, encoding="utf-8")
        return {
            "header_path": str(path),
            "header_bytes": int(path.stat().st_size),
            "header_kb": round(path.stat().st_size / 1024.0, 2),
            "num_features": n,
        }
