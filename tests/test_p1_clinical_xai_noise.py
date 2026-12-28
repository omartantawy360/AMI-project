"""Unit tests for P1: OMI Equivalents, 1D Grad-CAM, and Dry-Electrode Noise."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ami_detection.dry_electrode_noise import (
    VALID_MODES,
    inject_noise_at_snr,
    load_nstdb_or_synthetic_noise,
    synthesize_dry_electrode_noise,
)
from ami_detection.dynamic_triage_v4 import (
    OMI_EQ_DE_WINTER,
    OMI_EQ_NONE,
    OMI_EQ_SGARBOSSA,
    OMI_EQ_WELLENS,
    evaluate_omi_equivalent,
)
from ami_detection.gradcam_1d import (
    compute_stage2_gradcam_1d,
    export_gradcam_demo_payload,
)
from scripts.verify_c99_parity_v4 import EXPORT_DIR, load_stage2_from_header


def test_omi_equivalents_all_four_outcomes() -> None:
    # 0. NONE (normal narrow QRS, flat ST, upright moderate T)
    code, label, en, ar = evaluate_omi_equivalent(
        qrs_ms=90, st_j_mv=0.02, st60_mv=0.02, r_amp_mv=0.80, s_amp_mv=-0.20, t_amp_mv=0.25, is_v2=True
    )
    assert code == OMI_EQ_NONE and label == "none" and en and ar

    # 1a. Smith-Modified Sgarbossa — concordant STE in wide QRS
    code, label, _, _ = evaluate_omi_equivalent(
        qrs_ms=138, st_j_mv=0.14, st60_mv=0.16, r_amp_mv=0.90, s_amp_mv=-0.20, t_amp_mv=0.30, is_v2=False
    )
    assert code == OMI_EQ_SGARBOSSA and label == "smith_modified_sgarbossa"

    # 1b. Smith-Modified Sgarbossa — concordant V2 STD
    code, _, _, _ = evaluate_omi_equivalent(
        qrs_ms=144, st_j_mv=-0.15, st60_mv=-0.18, r_amp_mv=0.20, s_amp_mv=-0.80, t_amp_mv=-0.10, is_v2=True
    )
    assert code == OMI_EQ_SGARBOSSA

    # 1c. Smith-Modified Sgarbossa — excessive discordance (st_j / |S| >= 0.25)
    code, _, _, _ = evaluate_omi_equivalent(
        qrs_ms=132, st_j_mv=0.30, st60_mv=0.28, r_amp_mv=0.10, s_amp_mv=-1.00, t_amp_mv=0.30, is_v2=True
    )
    assert code == OMI_EQ_SGARBOSSA

    # 2. De Winter (V2 upsloping ST depression + tall symmetric T-wave)
    code, label, _, _ = evaluate_omi_equivalent(
        qrs_ms=96, st_j_mv=-0.18, st60_mv=-0.05, r_amp_mv=0.45, s_amp_mv=-0.30, t_amp_mv=0.65, is_v2=True
    )
    assert code == OMI_EQ_DE_WINTER and label == "de_winter"

    # De Winter should NOT trigger on non-V2 lead
    code, _, _, _ = evaluate_omi_equivalent(
        qrs_ms=96, st_j_mv=-0.18, st60_mv=-0.05, r_amp_mv=0.45, s_amp_mv=-0.30, t_amp_mv=0.65, is_v2=False
    )
    assert code == OMI_EQ_NONE

    # 3. Wellens' (V2 deep T-wave inversion, near-isoelectric ST, narrow QRS)
    code, label, _, _ = evaluate_omi_equivalent(
        qrs_ms=92, st_j_mv=0.02, st60_mv=0.03, r_amp_mv=0.60, s_amp_mv=-0.35, t_amp_mv=-0.35, is_v2=True
    )
    assert code == OMI_EQ_WELLENS and label == "wellens"


def test_stage2_gradcam_1d_and_export_payload() -> None:
    model = load_stage2_from_header(EXPORT_DIR / "cardioguard_stage2_chest_4lead_v4_int8.h")
    rng = np.random.default_rng(7)
    ecg = rng.normal(0.0, 0.25, size=(4, 1000)).astype(np.float32)
    res = compute_stage2_gradcam_1d(model, ecg, device="cpu", fs=100.0)

    assert isinstance(res["logit"], float)
    assert 0.0 <= res["prob"] <= 1.0
    hm = res["heatmap"]
    assert hm.shape == (1000,)
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0 + 1e-6
    assert len(res["top_windows"]) <= 3
    for w in res["top_windows"]:
        assert 0.0 <= w["start_sec"] <= w["end_sec"] <= 10.0

    payload = export_gradcam_demo_payload(ecg, res, fs=100.0, downsample=5)
    assert payload["leads"] == ["I", "II", "V2", "V5"]
    assert len(payload["ecg"]) == 4
    assert len(payload["ecg"][0]) == 200
    assert len(payload["heatmap"]) == 200


@pytest.mark.parametrize("mode", VALID_MODES)
@pytest.mark.parametrize("target_snr_db", [24.0, 12.0, 0.0])
def test_dry_electrode_noise_snr_accuracy(mode: str, target_snr_db: float) -> None:
    rng = np.random.default_rng(123)
    t = np.arange(2500, dtype=np.float32) / 500.0
    clean = np.stack([np.sin(2.0 * np.pi * (1.2 + 0.1 * i) * t) for i in range(4)], axis=0).astype(np.float32)
    noise = synthesize_dry_electrode_noise(clean.shape, fs=500.0, mode=mode, rng=rng)
    noisy = inject_noise_at_snr(clean, noise, target_snr_db)

    assert noisy.shape == clean.shape
    for c in range(4):
        err = noisy[c].astype(np.float64) - clean[c].astype(np.float64)
        p_sig = float(np.mean(clean[c].astype(np.float64) ** 2))
        p_err = float(np.mean(err ** 2))
        measured_snr = 10.0 * math.log10(p_sig / p_err)
        assert abs(measured_snr - target_snr_db) <= 0.5, f"{mode} ch{c}: {measured_snr:.2f} != {target_snr_db}"


def test_load_nstdb_falls_back_to_synthetic() -> None:
    noise, src = load_nstdb_or_synthetic_noise(
        nstdb_dir="C:/definitely_does_not_exist_nstdb",
        length=1000,
        fs=500.0,
        mode="mixed",
        n_channels=4,
    )
    assert src == "synthetic"
    assert noise.shape == (4, 1000)


def test_sqi_tightened_gate_accepts_clean_and_rejects_heavy_noise() -> None:
    from ami_detection.sqi import assess_signal_quality

    rng = np.random.default_rng(99)
    t = np.arange(2500, dtype=np.float32) / 500.0
    clean = np.stack([np.sin(2.0 * np.pi * 1.2 * t) for _ in range(4)], axis=0).astype(np.float32)
    clean_res = assess_signal_quality(clean, fs=500)
    assert clean_res["is_acceptable"] is True
    assert "min_snr_proxy_db" in clean_res["metrics"]

    heavy_emg = synthesize_dry_electrode_noise(clean.shape, fs=500.0, mode="ma", rng=rng)
    noisy = inject_noise_at_snr(clean, heavy_emg, snr_db=0.0)
    noisy_res = assess_signal_quality(noisy, fs=500)
    assert noisy_res["is_acceptable"] is False
    assert len(noisy_res["reasons"]) >= 1
