"""Edge Decision Engine: IMU Motion Gate + SQI Gate + Personal Baseline + 2-of-3 Voting."""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional
import numpy as np

from ami_detection.baseline_tracker import PersonalBaselineTracker
from ami_detection.sqi import assess_signal_quality


def check_imu_rest(
    accel_xyz: Optional[np.ndarray],
    max_std_g: float = 0.04,
    max_peak_delta_g: float = 0.15,
) -> Dict[str, Any]:
    """Check 3-axis IMU accelerometer (in g) to ensure wrist is stationary during ECG."""
    if accel_xyz is None:
        return {"is_stationary": True, "reason": "imu_not_provided", "std_g": 0.0, "peak_delta_g": 0.0}

    arr = np.asarray(accel_xyz, dtype=np.float64)
    if arr.ndim == 1:
        mag = np.abs(arr)
    else:
        mag = np.linalg.norm(arr, axis=-1)

    if len(mag) < 5 or not np.all(np.isfinite(mag)):
        return {"is_stationary": False, "reason": "invalid_imu_data", "std_g": 999.0, "peak_delta_g": 999.0}

    std_g = float(np.std(mag))
    peak_delta_g = float(np.max(mag) - np.min(mag))
    is_stationary = (std_g <= max_std_g) and (peak_delta_g <= max_peak_delta_g)
    return {
        "is_stationary": bool(is_stationary),
        "reason": "stationary" if is_stationary else "motion_artifact_detected",
        "std_g": round(std_g, 5),
        "peak_delta_g": round(peak_delta_g, 5),
    }


class EdgeDecisionEngine:
    """Combines IMU + SQI + PersonalBaselineTracker + 2-out-of-3 temporal voting."""

    def __init__(
        self,
        window_size: int = 3,
        required_votes: int = 2,
        critical_override_prob: float = 0.92,
        baseline_tracker: Optional[PersonalBaselineTracker] = None,
        fs: int = 100,
    ):
        self.window_size = int(window_size)
        self.required_votes = int(required_votes)
        self.critical_override_prob = float(critical_override_prob)
        self.baseline = baseline_tracker or PersonalBaselineTracker()
        self.fs = int(fs)
        self._votes: Deque[bool] = deque(maxlen=self.window_size)

    def reset_votes(self) -> None:
        self._votes.clear()

    def step(
        self,
        ecg_signal: np.ndarray,
        model_prob: float,
        accel_xyz: Optional[np.ndarray] = None,
        update_baseline_if_safe: bool = True,
    ) -> Dict[str, Any]:
        """Process one 10s scan window and return the gated temporal decision."""
        imu = check_imu_rest(accel_xyz)
        if not imu["is_stationary"]:
            return {
                "status": "REJECTED_MOTION",
                "final_alert": False,
                "imu": imu,
                "sqi": None,
                "votes": f"{sum(self._votes)}/{len(self._votes)}",
            }

        sqi = assess_signal_quality(ecg_signal, fs=self.fs)
        if not sqi["is_acceptable"]:
            return {
                "status": "REJECTED_SQI",
                "final_alert": False,
                "imu": imu,
                "sqi": sqi,
                "votes": f"{sum(self._votes)}/{len(self._votes)}",
            }

        eval_res = self.baseline.evaluate(model_prob, sqi_acceptable=True)
        is_positive = bool(eval_res["alert"])
        self._votes.append(is_positive)

        if update_baseline_if_safe and not is_positive:
            self.baseline.update(model_prob, sqi_acceptable=True)

        vote_count = sum(self._votes)
        critical_override = float(model_prob) >= self.critical_override_prob
        final_alert = critical_override or (vote_count >= self.required_votes)

        if final_alert:
            status = "CRITICAL_OVERRIDE_ALERT" if critical_override else "CONFIRMED_ALERT_2_OF_3"
        elif is_positive:
            status = "PENDING_CONFIRMATION"
        else:
            status = "NORMAL"

        return {
            "status": status,
            "final_alert": bool(final_alert),
            "window_alert": is_positive,
            "prob": round(float(model_prob), 4),
            "effective_threshold": eval_res["effective_threshold"],
            "votes": f"{vote_count}/{len(self._votes)}",
            "imu": imu,
            "sqi": sqi,
        }
