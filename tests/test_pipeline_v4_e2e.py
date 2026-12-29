"""End-to-end integration tests for unified IschaV4Pipeline."""

from __future__ import annotations

import json
import numpy as np
import pytest

from ami_detection.dry_electrode_noise import inject_noise_at_snr, synthesize_dry_electrode_noise
from ami_detection.er_handoff import TROPONIN_WARNING, VIRTUAL_12L_TAG
from ami_detection.pipeline_v4 import IschaV4Pipeline


@pytest.fixture(scope="module")
def pipeline() -> IschaV4Pipeline:
    return IschaV4Pipeline.from_headers(device="cpu")


def _make_clean_sinus(fs: float = 500.0, sec: float = 10.0, st_v2: float = 0.0) -> np.ndarray:
    t = np.arange(int(fs * sec), dtype=np.float32) / fs
    out = np.zeros((4, len(t)), dtype=np.float32)
    gains = [(0.65, 0.0, 0.18), (0.85, 0.0, 0.22), (1.10, st_v2, 0.35), (0.90, 0.0, 0.24)]
    for k in range(11):
        c = 0.5 + k * 0.88
        if c + 0.35 > sec:
            break
        for ch, (r_g, st_g, t_g) in enumerate(gains):
            out[ch] += -0.18 * r_g * np.exp(-0.5 * ((t - (c - 0.032)) / 0.009) ** 2)
            out[ch] += r_g * np.exp(-0.5 * ((t - c) / 0.015) ** 2)
            out[ch] += -0.26 * r_g * np.exp(-0.5 * ((t - (c + 0.030)) / 0.010) ** 2)
            out[ch] += st_g * np.exp(-0.5 * ((t - (c + 0.11)) / 0.055) ** 2)
            out[ch] += t_g * np.exp(-0.5 * ((t - (c + 0.24)) / 0.045) ** 2)
    # Add tiny physiological baseline variation + remove DC offset (AC-coupled ECG)
    for ch in range(4):
        out[ch] += 0.03 * np.sin(2.0 * np.pi * (0.28 + 0.03 * ch) * t + ch * 0.7)
    out -= out.mean(axis=1, keepdims=True)
    return out


def test_pipeline_clean_scan_and_gradcam(pipeline: IschaV4Pipeline) -> None:
    ecg = _make_clean_sinus()
    res = pipeline.run(ecg, fs=500.0, include_gradcam=True, gradcam_downsample=10)
    assert res["status"] == "OK"
    assert res["baseline_mode"] == "self_reference"
    assert res["conformal_status"] in (0, 1, 2)
    assert set(res["culprit_probs"].keys()) == {"LAD", "RCA", "LCx", "VF_VT"}
    assert set(res["arrhythmia_probs"].keys()) == {"AFIB_AFLT", "TACHY", "BRADY", "CONDUCTION"}
    assert res["gradcam"] is not None
    assert len(res["gradcam"]["heatmap"]) == 500
    assert res["er_handoff"]["virtual_12l_tag"] == VIRTUAL_12L_TAG
    assert res["er_handoff"]["troponin_warning"] == TROPONIN_WARNING
    parsed = json.loads(res["er_handoff_json"])
    assert parsed["schema"] == "ischa.er_handoff.v1"


def test_pipeline_with_personal_baseline_omi_and_pat(pipeline: IschaV4Pipeline) -> None:
    base_ecg = _make_clean_sinus(st_v2=0.0)
    cur_ecg = _make_clean_sinus(st_v2=0.25)
    base_emb = pipeline.extract_embedding(base_ecg)
    res = pipeline.run(
        cur_ecg,
        fs=500.0,
        baseline_embedding=base_emb,
        pat_ms=265.0,
        baseline_pat_ms=220.0,
        patient_has_symptoms=True,
        confirmed_2of3=True,
        omi_features={"qrs_ms": 96, "st_j_mv": -0.18, "st60_mv": -0.05, "r_amp_mv": 0.45, "s_amp_mv": -0.30, "t_amp_mv": 0.65, "is_v2": True, "hr_bpm": 112.0},
    )
    assert res["status"] == "OK"
    assert res["baseline_mode"] == "personal_baseline"
    assert res["omi_equivalent"]["label"] == "de_winter"
    assert res["pat_shock"]["delta_pat_ms"] == 45.0
    assert res["safety_policy"]["serial_recheck_min"] == 15


def test_pipeline_rejects_motion_artifact(pipeline: IschaV4Pipeline) -> None:
    ecg = _make_clean_sinus()
    rng = np.random.default_rng(1)
    accel = rng.normal(1.0, 0.35, size=(50, 3)).astype(np.float32)
    res = pipeline.run(ecg, fs=500.0, accel_xyz=accel)
    assert res["status"] == "REJECTED_MOTION"
    assert res["er_handoff"] is None


def test_pipeline_rejects_0db_dry_electrode_noise(pipeline: IschaV4Pipeline) -> None:
    ecg = _make_clean_sinus()
    rng = np.random.default_rng(7)
    noise = synthesize_dry_electrode_noise(ecg.shape, fs=500.0, mode="mixed", rng=rng)
    noisy = inject_noise_at_snr(ecg, noise, snr_db=0.0)
    res = pipeline.run(noisy, fs=500.0)
    assert res["status"] == "REJECTED_SQI"
    assert res["er_handoff"] is None
