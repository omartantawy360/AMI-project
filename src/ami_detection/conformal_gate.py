"""Mondrian Split Conformal Uncertainty Gate for Ischa v4 (< 1 KB C99 header).

Classifies every calibrated probability into:
  - CERTAIN_NORMAL (0): prob <= p_low
  - UNCERTAIN_RETAKE (1): p_low < prob < p_high  (ask user to hold still & retake)
  - CERTAIN_AMI (2): prob >= p_high
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np


STATUS_NORMAL = "CERTAIN_NORMAL"
STATUS_RETAKE = "UNCERTAIN_RETAKE"
STATUS_AMI = "CERTAIN_AMI"


class ConformalUncertaintyGate:
    """Class-conditional split conformal prediction gate calibrated on Val Fold 9."""

    def __init__(self) -> None:
        self.alpha_pos: float = 0.08
        self.alpha_neg: float = 0.08
        self.p_low: float = 0.20
        self.p_high: float = 0.60
        self.n_cal_pos: int = 0
        self.n_cal_neg: int = 0

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        n = int(len(scores))
        if n == 0:
            return 1.0
        q_level = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha)) / n))
        return float(np.quantile(scores, q_level, method="higher" if q_level < 1.0 else "linear"))

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_y: np.ndarray,
        alpha_pos: float = 0.08,
        alpha_neg: float = 0.08,
    ) -> Dict[str, Any]:
        probs = np.clip(np.asarray(cal_probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
        y = (np.asarray(cal_y).reshape(-1) > 0.5).astype(np.int64)
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = float(alpha_neg)

        pos_p = probs[y == 1]
        neg_p = probs[y == 0]
        self.n_cal_pos = int(len(pos_p))
        self.n_cal_neg = int(len(neg_p))

        if self.n_cal_pos > 0:
            s_pos = 1.0 - pos_p
            q_pos = self._conformal_quantile(s_pos, self.alpha_pos)
            p_low = float(np.clip(1.0 - q_pos, 0.02, 0.98))
        else:
            p_low = 0.20

        if self.n_cal_neg > 0:
            s_neg = neg_p
            q_neg = self._conformal_quantile(s_neg, self.alpha_neg)
            p_high = float(np.clip(q_neg, 0.02, 0.98))
        else:
            p_high = 0.60

        # Ensure well-ordered interval (no empty sets when distributions are well-separated)
        if p_low > p_high:
            mid = 0.5 * (p_low + p_high)
            p_low = mid
            p_high = mid

        self.p_low = round(p_low, 4)
        self.p_high = round(p_high, 4)
        return {
            "alpha_pos": self.alpha_pos,
            "alpha_neg": self.alpha_neg,
            "p_low": self.p_low,
            "p_high": self.p_high,
            "n_cal_pos": self.n_cal_pos,
            "n_cal_neg": self.n_cal_neg,
        }

    def predict_status(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        out = np.full(len(p), STATUS_RETAKE, dtype=object)
        out[p <= self.p_low] = STATUS_NORMAL
        out[p >= self.p_high] = STATUS_AMI
        return out

    def evaluate(
        self,
        y_true: np.ndarray,
        probs: np.ndarray,
        fallback_threshold: float = 0.45,
    ) -> Dict[str, Any]:
        y = (np.asarray(y_true).reshape(-1) > 0.5).astype(np.int64)
        p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
        n_total = int(len(y))
        if n_total == 0:
            return {"n_total": 0}

        status = self.predict_status(p)
        is_unc = status == STATUS_RETAKE
        is_dec = ~is_unc
        n_dec = int(np.sum(is_dec))
        n_unc = int(np.sum(is_unc))

        # Empirical Mondrian coverage: true class is contained inside prediction set
        pos_mask = y == 1
        neg_mask = y == 0
        emp_pos_cov = float(np.mean(status[pos_mask] != STATUS_NORMAL)) if np.any(pos_mask) else None
        emp_neg_cov = float(np.mean(status[neg_mask] != STATUS_AMI)) if np.any(neg_mask) else None

        sel_sens = sel_spec = sel_fpr = sel_acc = None
        if n_dec > 0:
            yd = y[is_dec]
            pred_d = (status[is_dec] == STATUS_AMI).astype(np.int64)
            # Handle boundary p_low == p_high exact tie via fallback_threshold
            if self.p_low == self.p_high:
                pred_d = (p[is_dec] >= fallback_threshold).astype(np.int64)
            sel_acc = round(float(np.mean(pred_d == yd)), 4)
            if np.any(yd == 1):
                sel_sens = round(float(np.mean(pred_d[yd == 1] == 1)), 4)
            if np.any(yd == 0):
                sel_spec = round(float(np.mean(pred_d[yd == 0] == 0)), 4)
                sel_fpr = round(1.0 - sel_spec, 4)

        return {
            "n_total": n_total,
            "n_decisive": n_dec,
            "n_uncertain": n_unc,
            "p_low": self.p_low,
            "p_high": self.p_high,
            "decisive_coverage_pct": round(100.0 * n_dec / n_total, 2),
            "retake_rate_pct": round(100.0 * n_unc / n_total, 2),
            "selective_sensitivity": sel_sens,
            "selective_specificity": sel_spec,
            "selective_fpr": sel_fpr,
            "selective_accuracy": sel_acc,
            "empirical_pos_coverage": round(emp_pos_cov, 4) if emp_pos_cov is not None else None,
            "empirical_neg_coverage": round(emp_neg_cov, 4) if emp_neg_cov is not None else None,
        }

    def export_c99_header(
        self,
        out_path: Union[str, Path],
        symbol_prefix: str = "ischa_conformal_v4",
    ) -> Dict[str, Any]:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        guard = f"{symbol_prefix.upper()}_H"
        lines = [
            "/* Auto-generated by Ischa v4 Conformal Uncertainty Gate */",
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            "#define ISCHA_CONFORMAL_NORMAL 0",
            "#define ISCHA_CONFORMAL_RETAKE 1",
            "#define ISCHA_CONFORMAL_AMI    2",
            "",
            f"static const float {symbol_prefix}_p_low  = {self.p_low:.6f}f;",
            f"static const float {symbol_prefix}_p_high = {self.p_high:.6f}f;",
            f"static const float {symbol_prefix}_alpha_pos = {self.alpha_pos:.6f}f;",
            f"static const float {symbol_prefix}_alpha_neg = {self.alpha_neg:.6f}f;",
            "",
            f"static inline int {symbol_prefix}_classify(float prob) {{",
            f"    if (prob >= {symbol_prefix}_p_high) return ISCHA_CONFORMAL_AMI;",
            f"    if (prob <= {symbol_prefix}_p_low)  return ISCHA_CONFORMAL_NORMAL;",
            "    return ISCHA_CONFORMAL_RETAKE;",
            "}",
            "",
            f"#endif /* {guard} */",
            "",
        ]
        path.write_text("\n".join(lines), encoding="utf-8")
        return {
            "header_path": str(path),
            "header_bytes": int(path.stat().st_size),
            "header_kb": round(path.stat().st_size / 1024.0, 2),
            "p_low": self.p_low,
            "p_high": self.p_high,
        }
