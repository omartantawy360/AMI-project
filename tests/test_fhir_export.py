"""Unit tests for HL7 FHIR R4 Bundle exporter."""

from __future__ import annotations

from ami_detection.er_handoff import build_er_handoff_packet
from ami_detection.fhir_export import er_handoff_to_fhir_r4_bundle, validate_fhir_r4_bundle


def test_er_handoff_to_fhir_r4_bundle_valid() -> None:
    pkt = build_er_handoff_packet(
        device_id="ISCHA-ESP32S3-001",
        ami_prob=0.84,
        conformal_status=2,
        confirmed_2of3=True,
        alert_level=3,
        patient_message_en="High-risk acute MI pattern confirmed.",
        patient_message_ar="تم تأكيد نمط جلطة عالية الخطورة.",
        trend_label="evolving",
        dst_dt_mv_per_min=0.03,
        severity_grade=2,
        omi_equivalent="de_winter",
        pat_ms=258.0,
        delta_pat_ms=38.0,
        shock_risk_label="high_risk",
        culprit_probs={"LAD": 0.82, "RCA": 0.19, "LCx": 0.24},
        vf_vt_er_report_note=True,
        arrhythmia_probs={"AFIB_AFLT": 0.72, "TACHY": 0.88, "BRADY": 0.04, "CONDUCTION": 0.12},
        sqi_score=0.92,
        serial_recheck_min=15,
        timestamp_iso="2026-12-29T22:00:00+00:00",
    )
    bundle = er_handoff_to_fhir_r4_bundle(pkt, patient_ref="Patient/demo-01")
    ok, errs = validate_fhir_r4_bundle(bundle)
    assert ok, f"FHIR validation failed: {errs}"
    obs_count = sum(1 for e in bundle["entry"] if e["resource"]["resourceType"] == "Observation")
    assert obs_count == 5


def test_validate_fhir_r4_bundle_catches_missing_tag() -> None:
    ok, errs = validate_fhir_r4_bundle({"resourceType": "Bundle", "type": "collection", "entry": []})
    assert not ok
    assert len(errs) >= 1
