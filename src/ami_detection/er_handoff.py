"""Offline ER Handoff packet builder (JSON / HL7 FHIR-ready structure).

Produces a compact, clinician-friendly summary packet for BLE/QR/PDF handoff
from the Ischa wearable or companion app to Emergency Room staff.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional

VIRTUAL_12L_TAG = "VIRTUAL_NOT_FOR_INTERVENTION"
TROPONIN_WARNING = (
    "ECG screening cannot rule out ECG-silent NSTEMI. "
    "Obtain standard 12-lead ECG and serial high-sensitivity Troponin for symptomatic patients."
)


def build_er_handoff_packet(
    device_id: str,
    ami_prob: float,
    conformal_status: int,
    confirmed_2of3: bool,
    alert_level: int,
    patient_message_en: str,
    patient_message_ar: str,
    trend_label: str = "insufficient",
    dst_dt_mv_per_min: float = 0.0,
    severity_grade: int = 0,
    omi_equivalent: str = "none",
    pat_ms: Optional[float] = None,
    delta_pat_ms: Optional[float] = None,
    shock_risk_label: str = "none",
    culprit_probs: Optional[Dict[str, float]] = None,
    vf_vt_er_report_note: bool = False,
    arrhythmia_probs: Optional[Dict[str, float]] = None,
    sqi_score: float = 1.0,
    serial_recheck_min: int = 0,
    timestamp_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a structured, safety-tagged ER handoff packet (JSON-serializable)."""
    ts = timestamp_iso or datetime.now(timezone.utc).isoformat()
    return {
        "schema": "ischa.er_handoff.v1",
        "fhir_bundle_hint": "Observation+DiagnosticReport",
        "generated_at_utc": ts,
        "device_id": str(device_id),
        "research_prototype": True,
        "virtual_12l_tag": VIRTUAL_12L_TAG,
        "troponin_warning": TROPONIN_WARNING,
        "signal_quality": {
            "sqi_score": round(float(sqi_score), 4),
        },
        "ami_screening": {
            "probability": round(float(ami_prob), 4),
            "conformal_status": int(conformal_status),
            "confirmed_2of3": bool(confirmed_2of3),
            "alert_level": int(alert_level),
            "serial_recheck_min": int(serial_recheck_min),
            "message_en": patient_message_en,
            "message_ar": patient_message_ar,
        },
        "dynamic_triage": {
            "trend_label": str(trend_label),
            "dst_dt_mv_per_min": round(float(dst_dt_mv_per_min), 5),
            "severity_grade": int(severity_grade),
            "omi_equivalent": str(omi_equivalent),
        },
        "hemodynamics_pat": {
            "pat_ms": round(float(pat_ms), 2) if pat_ms is not None else None,
            "delta_pat_ms": round(float(delta_pat_ms), 2) if delta_pat_ms is not None else None,
            "shock_risk_label": str(shock_risk_label),
        },
        "culprit_artery_estimate": {
            k: round(float(v), 4) for k, v in (culprit_probs or {}).items()
        },
        "vf_vt_er_report_note": bool(vf_vt_er_report_note),
        "arrhythmia_coscreen": {
            k: round(float(v), 4) for k, v in (arrhythmia_probs or {}).items()
        },
    }


def serialize_er_handoff_json(packet: Dict[str, Any], compact: bool = True) -> str:
    """Serialize handoff packet to UTF-8 JSON (compact for QR/BLE MTU friendliness)."""
    if compact:
        return json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(packet, ensure_ascii=False, indent=2)
