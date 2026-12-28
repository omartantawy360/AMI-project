"""Python mirror of Ischa P2 ECG+PPG Pulse Arrival Time (PAT) shock monitor.

Matches ``exports/esp32_s3/ischa_pat_shock_v4.h`` exactly so the C99 wearable
heuristic layer can be unit-tested offline before ESP32-S3 deployment.
"""

from __future__ import annotations

from dataclasses import dataclass

PAT_MIN_MS = 80.0
PAT_MAX_MS = 450.0

SHOCK_NONE = 0
SHOCK_WATCH = 1
SHOCK_HIGH_RISK = 2

SHOCK_LABELS = {
    SHOCK_NONE: "none",
    SHOCK_WATCH: "watch",
    SHOCK_HIGH_RISK: "high_risk",
}


@dataclass
class PatShockResult:
    pat_ms: float
    delta_pat_ms: float
    risk_level: int
    risk_label: str
    priority_escalate: bool


def compute_pat_ms(t_r_sec: float, t_ppg_foot_sec: float) -> float:
    """Compute Pulse Arrival Time (ms), or ``-1.0`` if outside physiological bounds."""
    pat_ms = (float(t_ppg_foot_sec) - float(t_r_sec)) * 1000.0
    if pat_ms < PAT_MIN_MS or pat_ms > PAT_MAX_MS:
        return -1.0
    return pat_ms


def evaluate_pat_shock_risk(
    pat_ms: float,
    baseline_pat_ms: float,
    hr_bpm: float,
    ami_alert_active: bool = False,
) -> PatShockResult:
    """Evaluate heuristic hemodynamic / shock-risk flag from delta-PAT + HR."""
    if (
        pat_ms < PAT_MIN_MS
        or pat_ms > PAT_MAX_MS
        or baseline_pat_ms < PAT_MIN_MS
        or baseline_pat_ms > PAT_MAX_MS
    ):
        return PatShockResult(
            pat_ms=float(pat_ms),
            delta_pat_ms=0.0,
            risk_level=SHOCK_NONE,
            risk_label=SHOCK_LABELS[SHOCK_NONE],
            priority_escalate=False,
        )

    dpat = float(pat_ms) - float(baseline_pat_ms)
    abs_dpat = abs(dpat)

    if ami_alert_active and abs_dpat >= 35.0 and hr_bpm >= 100.0:
        level = SHOCK_HIGH_RISK
        escalate = True
    elif (abs_dpat >= 20.0 and hr_bpm >= 95.0) or (ami_alert_active and abs_dpat >= 25.0):
        level = SHOCK_WATCH
        escalate = False
    else:
        level = SHOCK_NONE
        escalate = False

    return PatShockResult(
        pat_ms=float(pat_ms),
        delta_pat_ms=round(dpat, 2),
        risk_level=level,
        risk_label=SHOCK_LABELS[level],
        priority_escalate=escalate,
    )
