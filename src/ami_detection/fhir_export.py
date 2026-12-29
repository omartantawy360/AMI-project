"""HL7 FHIR R4 Bundle exporter for Ischa v4 offline ER Handoff packets.

Converts an ``er_handoff.py`` dictionary (``schema: ischa.er_handoff.v1``) into
a structurally valid HL7 FHIR R4 ``Bundle`` (``type: "collection"``) containing:
  - Anonymized ``Patient`` resource
  - LOINC-coded ``Observation`` resources (AMI risk, SQI, PAT, culprit, arrhythmia)
  - ``DiagnosticReport`` referencing all observations with mandatory Troponin
    warning and ``VIRTUAL_NOT_FOR_INTERVENTION`` disclaimer.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Tuple

from ami_detection.er_handoff import TROPONIN_WARNING, VIRTUAL_12L_TAG


def _make_obs(
    obs_id: str,
    code_system: str,
    code: str,
    display: str,
    patient_ref: str,
    effective_dt: str,
    value_quantity: Dict[str, Any] | None = None,
    value_string: str | None = None,
) -> Dict[str, Any]:
    obs: Dict[str, Any] = {
        "resourceType": "Observation",
        "id": obs_id,
        "status": "preliminary",
        "category": [
            {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                        "code": "procedure",
                        "display": "Procedure",
                    }
                ]
            }
        ],
        "code": {
            "coding": [{"system": code_system, "code": code, "display": display}],
            "text": display,
        },
        "subject": {"reference": patient_ref},
        "effectiveDateTime": effective_dt,
    }
    if value_quantity is not None:
        obs["valueQuantity"] = value_quantity
    elif value_string is not None:
        obs["valueString"] = value_string
    return obs


def er_handoff_to_fhir_r4_bundle(
    packet: Dict[str, Any],
    patient_ref: str = "Patient/anonymous",
) -> Dict[str, Any]:
    """Convert an ``er_handoff`` dict into an HL7 FHIR R4 collection Bundle."""
    pid = patient_ref.split("/", 1)[-1] if "/" in patient_ref else patient_ref
    ts = str(packet.get("generated_at_utc", ""))
    ami = packet.get("ami_screening", {})
    sqi = packet.get("signal_quality", {})
    triage = packet.get("dynamic_triage", {})
    pat = packet.get("hemodynamics_pat", {})
    culprit = packet.get("culprit_artery_estimate", {})
    arr = packet.get("arrhythmia_coscreen", {})

    patient = {
        "resourceType": "Patient",
        "id": pid,
        "active": True,
    }

    entries: List[Dict[str, Any]] = [
        {"fullUrl": f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_OID, 'patient-' + pid)}", "resource": patient}
    ]
    obs_refs: List[Dict[str, str]] = []

    def _add_obs(obs: Dict[str, Any]) -> None:
        entries.append(
            {"fullUrl": f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_OID, obs['id'] + '-' + ts)}", "resource": obs}
        )
        obs_refs.append({"reference": f"Observation/{obs['id']}"})

    _add_obs(
        _make_obs(
            "ischa-ami-prob",
            "http://loinc.org",
            "LP29684-5",
            "Ischa v4 AMI Screening Probability",
            patient_ref,
            ts,
            value_quantity={"value": float(ami.get("probability", 0.0)), "unit": "probability", "system": "http://unitsofmeasure.org", "code": "1"},
        )
    )
    _add_obs(
        _make_obs(
            "ischa-sqi-score",
            "http://loinc.org",
            "LP173418-7",
            "ECG Signal Quality Index (SQI)",
            patient_ref,
            ts,
            value_quantity={"value": float(sqi.get("sqi_score", 0.0)), "unit": "score", "system": "http://unitsofmeasure.org", "code": "1"},
        )
    )
    if pat.get("pat_ms") is not None:
        _add_obs(
            _make_obs(
                "ischa-pat-ms",
                "http://loinc.org",
                "73761-9",
                "Pulse Arrival Time (ECG-PPG)",
                patient_ref,
                ts,
                value_quantity={"value": float(pat["pat_ms"]), "unit": "ms", "system": "http://unitsofmeasure.org", "code": "ms"},
            )
        )
    if culprit:
        top_art = max(culprit.items(), key=lambda kv: kv[1])[0]
        _add_obs(
            _make_obs(
                "ischa-culprit-est",
                "http://loinc.org",
                "LP7800-8",
                "Estimated Culprit Coronary Territory",
                patient_ref,
                ts,
                value_string=f"{top_art} ({culprit[top_art]:.2f})",
            )
        )
    if arr:
        flagged = [k for k, v in arr.items() if float(v) >= 0.5]
        _add_obs(
            _make_obs(
                "ischa-arrhythmia-screen",
                "http://loinc.org",
                "8884-9",
                "Arrhythmia Co-Screen Flags",
                patient_ref,
                ts,
                value_string=", ".join(flagged) if flagged else "none_above_0.50",
            )
        )

    conclusion = (
        f"[{VIRTUAL_12L_TAG}] Alert level {ami.get('alert_level', 0)} | "
        f"Trend: {triage.get('trend_label', 'insufficient')} | "
        f"OMI eq: {triage.get('omi_equivalent', 'none')} | "
        f"VF/VT silent note: {bool(packet.get('vf_vt_er_report_note', False))}. "
        f"{TROPONIN_WARNING}"
    )

    report = {
        "resourceType": "DiagnosticReport",
        "id": "ischa-er-handoff-report",
        "status": "preliminary",
        "code": {
            "coding": [{"system": "http://loinc.org", "code": "11524-6", "display": "EKG study"}],
            "text": "Ischa v4 Pre-Hospital 4-Lead AMI Screening Report",
        },
        "subject": {"reference": patient_ref},
        "effectiveDateTime": ts,
        "result": obs_refs,
        "conclusion": conclusion,
    }
    entries.append(
        {"fullUrl": f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_OID, 'report-' + ts)}", "resource": report}
    )

    return {
        "resourceType": "Bundle",
        "id": f"ischa-bundle-{uuid.uuid5(uuid.NAMESPACE_OID, ts).hex[:12]}",
        "type": "collection",
        "timestamp": ts,
        "entry": entries,
    }


def validate_fhir_r4_bundle(bundle: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Lightweight structural validator for HL7 FHIR R4 Bundle output."""
    errors: List[str] = []
    if bundle.get("resourceType") != "Bundle":
        errors.append("resourceType must be 'Bundle'")
    if bundle.get("type") != "collection":
        errors.append("type must be 'collection'")
    entries = bundle.get("entry")
    if not isinstance(entries, list) or len(entries) < 3:
        errors.append("entry must be a list with Patient, Observations, and DiagnosticReport")
        return False, errors

    types = [e.get("resource", {}).get("resourceType") for e in entries]
    if "Patient" not in types:
        errors.append("missing Patient resource")
    if "Observation" not in types:
        errors.append("missing Observation resource")
    if "DiagnosticReport" not in types:
        errors.append("missing DiagnosticReport resource")
    else:
        rep = next(e["resource"] for e in entries if e["resource"].get("resourceType") == "DiagnosticReport")
        conc = str(rep.get("conclusion", ""))
        if VIRTUAL_12L_TAG not in conc:
            errors.append("DiagnosticReport conclusion missing VIRTUAL_NOT_FOR_INTERVENTION tag")
        if "Troponin" not in conc:
            errors.append("DiagnosticReport conclusion missing Troponin warning")
        if not rep.get("result"):
            errors.append("DiagnosticReport missing Observation references in result[]")
    return len(errors) == 0, errors
