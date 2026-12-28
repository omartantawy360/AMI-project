"""Tests for Ischa v4 Senior Upgrades: manifest sync, C99 headers, dynamic triage, and rhythm-code fix."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ami_detection.dynamic_triage_v4 import (
    GRADE_0_NONE,
    GRADE_1_HYPERACUTE,
    GRADE_2_ST_ELEV,
    GRADE_3_QRS_DIST,
    StTrendTracker,
    TREND_ACUTE_SURGE,
    TREND_EVOLVING,
    TREND_INSUFFICIENT,
    TREND_STABLE,
    evaluate_dynamic_triage,
)
from ami_detection.multitask_heads_v4 import build_arrhythmia_targets
from scripts.verify_c99_parity_v4 import (
    EXPORT_DIR,
    load_delta_from_header,
    load_multitask_from_header,
    load_stage2_from_header,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_metrics_manifest_zero_drift() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "sync_manifest.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Manifest drift:\n{res.stdout}\n{res.stderr}"


def test_c99_headers_load_strict_into_pytorch() -> None:
    s2 = load_stage2_from_header(EXPORT_DIR / "cardioguard_stage2_chest_4lead_v4_int8.h")
    dl = load_delta_from_header(EXPORT_DIR / "ischa_personal_delta_v3_int8.h")
    cp = load_multitask_from_header(EXPORT_DIR / "ischa_culprit_artery_v4_int8.h", "ischa_culprit_v4")
    ar = load_multitask_from_header(EXPORT_DIR / "ischa_arrhythmia_coscreen_v4_int8.h", "ischa_arrhythmia_v4")
    assert s2.emb_dim == 128
    assert dl.emb_dim == 128 and dl.hidden_dim == 64
    assert cp.num_outputs == 4 and ar.num_outputs == 4


def test_dynamic_triage_all_states_and_grades() -> None:
    t = StTrendTracker()
    assert evaluate_dynamic_triage(t, 0.01, 0.4, 0.0, True).trend_state == TREND_INSUFFICIENT
    t.push(0.10, 0.0)
    t.push(0.11, 120.0)
    t.push(0.11, 240.0)
    assert evaluate_dynamic_triage(t, 0.11, 0.5, 0.1, True).trend_state == TREND_STABLE

    t2 = StTrendTracker()
    t2.push(0.05, 0.0)
    t2.push(0.10, 120.0)
    t2.push(0.15, 240.0)
    r2 = evaluate_dynamic_triage(t2, 0.15, 0.8, 0.2, True)
    assert r2.trend_state == TREND_EVOLVING
    assert r2.severity_grade == GRADE_2_ST_ELEV
    assert r2.escalation_boost is True

    t3 = StTrendTracker()
    t3.push(0.05, 0.0)
    t3.push(0.20, 120.0)
    t3.push(0.35, 240.0)
    r3 = evaluate_dynamic_triage(t3, 0.35, 1.2, 0.6, True)
    assert r3.trend_state == TREND_ACUTE_SURGE
    assert r3.severity_grade == GRADE_3_QRS_DIST

    assert evaluate_dynamic_triage(t, 0.05, 1.1, 0.1, True).severity_grade == GRADE_1_HYPERACUTE
    assert evaluate_dynamic_triage(t, 0.01, 0.4, 0.0, True).severity_grade == GRADE_0_NONE


def test_clinical_safety_policy_and_differentials() -> None:
    from ami_detection.dynamic_triage_v4 import (
        ALERT_EMERGENCY_SIREN,
        ALERT_NO_CLEAR_AMI_TROPONIN_WARN,
        ALERT_RETAKE_10S,
        ALERT_URGENT_EVAL,
        DIFF_CONSIDER_PERICARDITIS,
        DIFF_CONSIDER_POSTERIOR,
        VIRTUAL_12L_ADVISORY_TAG,
        evaluate_clinical_safety_policy,
    )

    # 1. Never reassure "NORMAL" — always warn about Troponin / ECG-silent NSTEMI
    d0 = evaluate_clinical_safety_policy(0, 0, True, False, 0.80, vf_vt_thr=0.24)
    assert d0.alert_level == ALERT_NO_CLEAR_AMI_TROPONIN_WARN
    assert "Troponin" in d0.patient_message_en and "Troponin" in d0.patient_message_ar
    assert d0.serial_recheck_min == 15
    assert d0.vf_vt_er_report_note is False  # no standalone VF/VT alarm fatigue
    assert d0.virtual_12l_tag == VIRTUAL_12L_ADVISORY_TAG

    # 2. First asymptomatic retake -> RETAKE_10S; 2nd retake or symptomatic -> URGENT_EVAL
    assert evaluate_clinical_safety_policy(1, 1, False, False, 0.10).alert_level == ALERT_RETAKE_10S
    assert evaluate_clinical_safety_policy(1, 2, False, False, 0.10).alert_level == ALERT_URGENT_EVAL
    assert evaluate_clinical_safety_policy(1, 1, True, False, 0.10).alert_level == ALERT_URGENT_EVAL

    # 3. Confirmed AMI (2-of-3) -> EMERGENCY_SIREN + silent VF/VT ER note when prob >= thr
    d_em = evaluate_clinical_safety_policy(2, 0, True, True, 0.65, vf_vt_thr=0.24, st_v2=-0.15)
    assert d_em.alert_level == ALERT_EMERGENCY_SIREN
    assert d_em.vf_vt_er_report_note is True
    assert d_em.diff_flag == DIFF_CONSIDER_POSTERIOR

    # 4. Diffuse STE across all 4 leads -> consider Pericarditis
    d_p = evaluate_clinical_safety_policy(2, 0, False, False, 0.10, st_i=0.12, st_ii=0.10, st_v2=0.14, st_v5=0.11)
    assert d_p.diff_flag == DIFF_CONSIDER_PERICARDITIS


def test_arrhythmia_rhythm_codes_conf_zero_fix() -> None:
    """PTB-XL stores rhythm codes (AFIB/AFLT/STACH/SBRAD) with conf=0.0 while diagnostic codes carry >=50."""
    df = pd.DataFrame({
        "scp_codes": [
            {"AFIB": 0.0, "NORM": 100.0},
            {"STACH": 0.0},
            {"SBRAD": 0.0},
            {"CLBBB": 80.0},
            {"CLBBB": 20.0},  # below min_confidence=50.0 -> must NOT trigger CONDUCTION
        ]
    })
    Y = build_arrhythmia_targets(df, min_confidence=50.0)
    expected = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    assert np.array_equal(Y, expected)
