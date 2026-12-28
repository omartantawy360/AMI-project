"""Unit tests for P2 offline ER Handoff JSON/FHIR-ready packet builder."""

from __future__ import annotations

import json

from ami_detection.er_handoff import (
    TROPONIN_WARNING,
    VIRTUAL_12L_TAG,
    build_er_handoff_packet,
    serialize_er_handoff_json,
)


def test_build_and_serialize_er_handoff_packet() -> None:
    pkt = build_er_handoff_packet(
        device_id="ISCHA-ESP32S3-001",
        ami_prob=0.8842,
        conformal_status=2,
        confirmed_2of3=True,
        alert_level=3,
        patient_message_en="High-risk acute MI pattern confirmed.",
        patient_message_ar="تم تأكيد نمط جلطة عالية الخطورة.",
        trend_label="evolving",
        dst_dt_mv_per_min=0.032,
        severity_grade=2,
        omi_equivalent="de_winter",
        pat_ms=262.5,
        delta_pat_ms=42.5,
        shock_risk_label="high_risk",
        culprit_probs={"LAD": 0.81, "RCA": 0.14, "LCx": 0.22},
        vf_vt_er_report_note=True,
        arrhythmia_probs={"AFIB_AFLT": 0.12, "TACHY": 0.91, "BRADY": 0.03, "CONDUCTION": 0.18},
        sqi_score=0.94,
        serial_recheck_min=15,
    )
    assert pkt["schema"] == "ischa.er_handoff.v1"
    assert pkt["virtual_12l_tag"] == VIRTUAL_12L_TAG
    assert pkt["troponin_warning"] == TROPONIN_WARNING
    assert pkt["ami_screening"]["confirmed_2of3"] is True
    assert pkt["dynamic_triage"]["omi_equivalent"] == "de_winter"
    assert pkt["hemodynamics_pat"]["shock_risk_label"] == "high_risk"
    assert pkt["vf_vt_er_report_note"] is True

    raw = serialize_er_handoff_json(pkt, compact=True)
    parsed = json.loads(raw)
    assert parsed["device_id"] == "ISCHA-ESP32S3-001"
    assert parsed["culprit_artery_estimate"]["LAD"] == 0.81
