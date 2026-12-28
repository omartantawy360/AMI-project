"""Unit tests for P2 ECG+PPG Pulse Arrival Time (PAT) shock-risk monitor."""

from __future__ import annotations

from ami_detection.pat_shock_v4 import (
    SHOCK_HIGH_RISK,
    SHOCK_NONE,
    SHOCK_WATCH,
    compute_pat_ms,
    evaluate_pat_shock_risk,
)


def test_compute_pat_ms_bounds() -> None:
    assert abs(compute_pat_ms(1.000, 1.240) - 240.0) < 1e-6
    assert compute_pat_ms(1.000, 1.030) == -1.0  # too short (< 80 ms)
    assert compute_pat_ms(1.000, 1.600) == -1.0  # too long (> 450 ms)


def test_evaluate_pat_shock_risk_tiers() -> None:
    # Invalid PAT safely returns NONE
    r_inv = evaluate_pat_shock_risk(-1.0, 220.0, hr_bpm=110.0, ami_alert_active=True)
    assert r_inv.risk_level == SHOCK_NONE and not r_inv.priority_escalate

    # Stable resting reading
    r0 = evaluate_pat_shock_risk(225.0, 220.0, hr_bpm=72.0, ami_alert_active=False)
    assert r0.risk_level == SHOCK_NONE and r0.delta_pat_ms == 5.0

    # Moderate shift + elevated HR -> WATCH
    r1 = evaluate_pat_shock_risk(245.0, 220.0, hr_bpm=98.0, ami_alert_active=False)
    assert r1.risk_level == SHOCK_WATCH and not r1.priority_escalate

    # AMI active + large delta-PAT + tachycardia -> HIGH_RISK
    r2 = evaluate_pat_shock_risk(265.0, 220.0, hr_bpm=112.0, ami_alert_active=True)
    assert r2.risk_level == SHOCK_HIGH_RISK and r2.priority_escalate is True
