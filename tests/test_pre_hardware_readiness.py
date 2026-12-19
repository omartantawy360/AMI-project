"""Unit & integration tests for Pre-Hardware Readiness (SQI, Calibration, INT8 Export)."""

import json
from pathlib import Path
import numpy as np

from ami_detection.baseline_tracker import PersonalBaselineTracker
from ami_detection.decision_engine import EdgeDecisionEngine, check_imu_rest
from ami_detection.sqi import (
    apply_temperature_scaling,
    assess_signal_quality,
    compute_calibration_metrics,
    fit_temperature_scaler,
)


def test_sqi_accepts_clean_ecg_like_signal():
    rng = np.random.default_rng(0)
    t = np.linspace(0.0, 10.0, 1000, endpoint=False)
    # Clean 1.2 Hz cardiac-like waveform + tiny sensor floor
    clean = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 6.0 * t) + 0.02 * rng.normal(size=1000)
    res = assess_signal_quality(clean, fs=100)
    assert res["is_acceptable"] is True
    assert res["sqi_score"] >= 0.7


def test_sqi_rejects_flatline_clipping_drift_and_emg():
    rng = np.random.default_rng(1)
    t = np.linspace(0.0, 10.0, 1000, endpoint=False)
    clean = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 6.0 * t)

    assert assess_signal_quality(np.zeros(1000), fs=100)["is_acceptable"] is False
    assert assess_signal_quality(np.clip(clean * 10.0, -0.5, 0.5), fs=100)["is_acceptable"] is False
    assert assess_signal_quality(clean + 15.0 * np.sin(2 * np.pi * 0.1 * t), fs=100)["is_acceptable"] is False
    assert assess_signal_quality(clean + 3.0 * rng.normal(size=1000), fs=100)["is_acceptable"] is False
    assert assess_signal_quality(np.array([np.nan] * 1000), fs=100)["is_acceptable"] is False


def test_temperature_scaling_and_calibration_metrics():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=200).astype(float)
    logits = (y * 2.0 - 1.0) * 3.0 + rng.normal(0.0, 0.8, size=200)
    temp = fit_temperature_scaler(logits, y)
    assert 0.2 <= temp <= 5.0
    probs = apply_temperature_scaling(logits, temp)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    cal = compute_calibration_metrics(y, probs)
    assert 0.0 <= cal["ece"] <= 1.0
    assert 0.0 <= cal["brier_score"] <= 1.0


def test_pre_hardware_artifacts_exist_and_valid():
    report_path = Path("reports/metrics/pre_hardware_verification.json")
    manifest_path = Path("exports/esp32_s3/firmware_manifest.json")
    assert report_path.exists()
    assert manifest_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["test_cohort"]["total"] == 1369
    assert report["models"]["lead_I"]["int8_parity"]["auroc_drop"] <= 0.005
    assert report["models"]["reduced_3lead"]["int8_parity"]["auroc_drop"] <= 0.005
    assert report["sqi_benchmark"]["clean_pass_rate"] >= 0.95

    for key in ("lead_I", "reduced_3lead"):
        hdr = Path(report["esp32_exports"][key]["header_path"])
        assert hdr.exists()
        assert hdr.stat().st_size > 100_000


def test_personal_baseline_tracker_reduces_chronic_false_alarms():
    tracker = PersonalBaselineTracker(min_samples=3, base_threshold=0.35, delta_margin=0.22)
    # Simulate a chronic LVH/LBBB patient whose resting baseline prob is ~0.38
    for p in (0.37, 0.39, 0.38):
        assert tracker.update(p, sqi_acceptable=True) is True

    assert tracker.is_calibrated is True
    # Resting scan at 0.40 should NOT trigger a false alarm
    res_rest = tracker.evaluate(0.40, sqi_acceptable=True)
    assert res_rest["alert"] is False
    # Acute upward shift to 0.65 MUST trigger an alert
    res_acute = tracker.evaluate(0.65, sqi_acceptable=True)
    assert res_acute["alert"] is True
    # Serialization round-trip
    restored = PersonalBaselineTracker.from_dict(tracker.to_dict())
    assert restored.baseline_mean == tracker.baseline_mean


def test_edge_decision_engine_imu_gate_and_2_of_3_voting():
    t = np.linspace(0.0, 10.0, 1000, endpoint=False)
    clean_ecg = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 6.0 * t)

    # 1. Stationary IMU passes, shaking IMU rejects
    rest_imu = np.tile([0.0, 0.0, 1.0], (100, 1))
    shake_imu = rest_imu + np.random.default_rng(7).normal(0.0, 0.35, size=(100, 3))
    assert check_imu_rest(rest_imu)["is_stationary"] is True
    assert check_imu_rest(shake_imu)["is_stationary"] is False

    engine = EdgeDecisionEngine(window_size=3, required_votes=2, critical_override_prob=0.92)
    # Motion-corrupted scan must be rejected without adding a vote
    r_motion = engine.step(clean_ecg, model_prob=0.80, accel_xyz=shake_imu)
    assert r_motion["status"] == "REJECTED_MOTION"
    assert r_motion["final_alert"] is False

    # Single positive scan -> PENDING_CONFIRMATION (1/1 votes), no false alarm yet
    r1 = engine.step(clean_ecg, model_prob=0.60, accel_xyz=rest_imu)
    assert r1["status"] == "PENDING_CONFIRMATION"
    assert r1["final_alert"] is False

    # Next scan is normal -> vote stays 1/2, transient spike suppressed!
    r2 = engine.step(clean_ecg, model_prob=0.10, accel_xyz=rest_imu)
    assert r2["final_alert"] is False

    # Second positive scan within window -> CONFIRMED_ALERT_2_OF_3
    r3 = engine.step(clean_ecg, model_prob=0.62, accel_xyz=rest_imu)
    assert r3["status"] == "CONFIRMED_ALERT_2_OF_3"
    assert r3["final_alert"] is True
