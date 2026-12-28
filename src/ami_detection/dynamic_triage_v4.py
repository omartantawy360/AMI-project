"""Python mirror of Ischa v4 Dynamic Triage (ST-Trend + Severity Grade 0-3).

Matches `exports/esp32_s3/ischa_dynamic_triage_v4.h` exactly so the ESP32-S3
C99 heuristic layer can be unit-tested and demonstrated cleanly on PC/web.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple

TREND_INSUFFICIENT = 0
TREND_STABLE = 1
TREND_EVOLVING = 2
TREND_ACUTE_SURGE = 3

TREND_EVOLVING_MV_PER_MIN = 0.015
TREND_SURGE_MV_PER_MIN = 0.050

GRADE_0_NONE = 0
GRADE_1_HYPERACUTE = 1
GRADE_2_ST_ELEV = 2
GRADE_3_QRS_DIST = 3

TREND_LABELS = {
    TREND_INSUFFICIENT: "insufficient",
    TREND_STABLE: "stable",
    TREND_EVOLVING: "evolving",
    TREND_ACUTE_SURGE: "acute_surge",
}


@dataclass
class DynamicTriageResult:
    trend_state: int
    trend_label: str
    dst_dt_mv_per_min: float
    severity_grade: int
    escalation_boost: bool


class StTrendTracker:
    """3-sample sliding window tracking dST/dt in mV/min."""

    def __init__(self) -> None:
        self._buf: Deque[Tuple[float, float]] = deque(maxlen=3)

    def push(self, st60_mv: float, timestamp_sec: float) -> None:
        self._buf.append((float(timestamp_sec), float(st60_mv)))

    def evaluate(self) -> Tuple[int, float]:
        if len(self._buf) < 2:
            return TREND_INSUFFICIENT, 0.0
        t0 = self._buf[0][0]
        ts = [(t - t0) / 60.0 for t, _ in self._buf]
        ys = [y for _, y in self._buf]
        mean_t = sum(ts) / len(ts)
        mean_y = sum(ys) / len(ys)
        num = sum((t - mean_t) * (y - mean_y) for t, y in zip(ts, ys))
        den = sum((t - mean_t) ** 2 for t in ts)
        slope = (num / den) if den > 1e-6 else 0.0
        abs_slope = abs(slope)
        if abs_slope >= TREND_SURGE_MV_PER_MIN:
            return TREND_ACUTE_SURGE, slope
        if abs_slope >= TREND_EVOLVING_MV_PER_MIN:
            return TREND_EVOLVING, slope
        return TREND_STABLE, slope


def evaluate_severity_grade(
    st60_mv: float,
    t_to_r_ratio: float,
    j_to_r_ratio: float,
    is_precordial: bool = True,
) -> int:
    """Sclarovsky-Birnbaum-inspired ischemia severity grade (0-3)."""
    st_thr = 0.15 if is_precordial else 0.10
    if st60_mv >= st_thr:
        if j_to_r_ratio >= 0.50:
            return GRADE_3_QRS_DIST
        return GRADE_2_ST_ELEV
    if t_to_r_ratio >= 1.00 and st60_mv >= 0.02:
        return GRADE_1_HYPERACUTE
    return GRADE_0_NONE


def evaluate_dynamic_triage(
    tracker: StTrendTracker,
    st60_mv: float,
    t_to_r_ratio: float,
    j_to_r_ratio: float,
    is_precordial: bool = True,
) -> DynamicTriageResult:
    trend_state, slope = tracker.evaluate()
    grade = evaluate_severity_grade(st60_mv, t_to_r_ratio, j_to_r_ratio, is_precordial)
    return DynamicTriageResult(
        trend_state=trend_state,
        trend_label=TREND_LABELS[trend_state],
        dst_dt_mv_per_min=round(slope, 5),
        severity_grade=grade,
        escalation_boost=(trend_state >= TREND_EVOLVING or grade >= GRADE_2_ST_ELEV),
    )


def summarize_triage_dict(res: DynamicTriageResult) -> Dict[str, object]:
    return {
        "trend_state": res.trend_state,
        "trend_label": res.trend_label,
        "dst_dt_mv_per_min": res.dst_dt_mv_per_min,
        "severity_grade": res.severity_grade,
        "escalation_boost": res.escalation_boost,
    }
