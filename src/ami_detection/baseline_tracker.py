"""Personal Baseline (Delta-ECG) tracker for patient-specific false-alarm reduction.

Stores a patient's resting baseline AMI probability from initial clean (SQI-passed)
scans so chronic baseline abnormalities (e.g., LVH, LBBB) do not trigger repeated
false alarms unless a sharp acute upward shift occurs.
"""

from __future__ import annotations

from typing import Any, Dict, List


class PersonalBaselineTracker:
    """Lightweight, serializable per-patient baseline tracker (ESP32-S3 NVS ready)."""

    def __init__(
        self,
        min_samples: int = 3,
        max_samples: int = 10,
        base_threshold: float = 0.35,
        delta_margin: float = 0.22,
        absolute_ceiling: float = 0.75,
    ):
        self.min_samples = int(min_samples)
        self.max_samples = int(max_samples)
        self.base_threshold = float(base_threshold)
        self.delta_margin = float(delta_margin)
        self.absolute_ceiling = float(absolute_ceiling)
        self.samples: List[float] = []

    @property
    def is_calibrated(self) -> bool:
        return len(self.samples) >= self.min_samples

    @property
    def baseline_mean(self) -> float | None:
        if not self.samples:
            return None
        return float(sum(self.samples) / len(self.samples))

    @property
    def effective_threshold(self) -> float:
        if not self.is_calibrated or self.baseline_mean is None:
            return self.base_threshold
        return min(self.absolute_ceiling, max(self.base_threshold, self.baseline_mean + self.delta_margin))

    def update(self, prob: float, sqi_acceptable: bool = True) -> bool:
        """Record a resting scan into the baseline if quality is good and not acute."""
        p = float(prob)
        if not sqi_acceptable or not (0.0 <= p <= 1.0) or p >= self.absolute_ceiling:
            return False
        if len(self.samples) < self.max_samples:
            self.samples.append(p)
        return True

    def evaluate(self, prob: float, sqi_acceptable: bool = True) -> Dict[str, Any]:
        """Evaluate a new scan against the patient's personalized threshold."""
        p = float(prob)
        if not sqi_acceptable:
            return {
                "alert": False,
                "reason": "sqi_rejected",
                "prob": round(p, 4),
                "effective_threshold": round(self.effective_threshold, 4),
                "baseline_mean": round(self.baseline_mean, 4) if self.baseline_mean is not None else None,
                "is_calibrated": self.is_calibrated,
            }

        thresh = self.effective_threshold
        alert = p >= thresh
        return {
            "alert": bool(alert),
            "reason": "acute_shift_above_baseline" if alert else "within_personal_baseline",
            "prob": round(p, 4),
            "effective_threshold": round(thresh, 4),
            "baseline_mean": round(self.baseline_mean, 4) if self.baseline_mean is not None else None,
            "delta": round(p - self.baseline_mean, 4) if self.baseline_mean is not None else None,
            "is_calibrated": self.is_calibrated,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_samples": self.min_samples,
            "max_samples": self.max_samples,
            "base_threshold": self.base_threshold,
            "delta_margin": self.delta_margin,
            "absolute_ceiling": self.absolute_ceiling,
            "samples": list(self.samples),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PersonalBaselineTracker":
        obj = cls(
            min_samples=data["min_samples"],
            max_samples=data["max_samples"],
            base_threshold=data["base_threshold"],
            delta_margin=data["delta_margin"],
            absolute_ceiling=data["absolute_ceiling"],
        )
        obj.samples = [float(x) for x in data.get("samples", [])]
        return obj
