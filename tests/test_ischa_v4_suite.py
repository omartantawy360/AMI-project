"""Unit and end-to-end mock tests for the Ischa v4 Ultimate Suite."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ami_detection.architectures import EdgeStudentResNetSE
from ami_detection.clinical_explainer import explain_ami_prediction
from ami_detection.conformal_gate import ConformalUncertaintyGate, STATUS_AMI, STATUS_NORMAL, STATUS_RETAKE
from ami_detection.ecgfounder_adapter import build_ecgfounder_net1d, load_ecgfounder_backbone
from ami_detection.multimodal_fusion import MultimodalContextFusion, extract_context_matrix
from ami_detection.multitask_heads_v4 import (
    train_and_eval_arrhythmia_head,
    train_and_eval_culprit_artery_head,
)
from ami_detection.preprocessing import generate_synthetic_ecg
from ami_detection.virtual_12lead import (
    Virtual12LeadPrecordialNet,
    reconstruct_full_12lead_from_4lead_mv,
    reconstruct_limb_leads_exact,
)
from scripts.extract_ecgfounder_teacher import extract_ecgfounder_teachers
from scripts.train_ischa_v4_ultimate import run_ischa_v4_pipeline


def test_st40_60_80_extraction_and_explainer_v4() -> None:
    """Confirm ST40/60/80 key fix produces non-zero values and enriched EN/AR reasons."""
    rng = np.random.default_rng(7)
    X = np.stack([generate_synthetic_ecg(4, 5000, fs=500.0, ami_pattern=True, random_seed=10 + i) for i in range(6)])
    logits = np.array([2.2, 1.8, -1.5, -2.0, 0.3, 1.1], dtype=np.float32)
    df = pd.DataFrame({"age": [62, 54, 41, 38, 70, 59], "sex": [1, 0, 1, 0, 1, 0]})

    mat = extract_context_matrix(X.astype(np.float16), logits, df=df, fs=500, lead_names=("I", "II", "V2", "V5"))
    assert mat.shape == (6, 12)
    # ST40 / ST60 / ST80 columns (indices 6, 7, 8) must NOT be all zero anymore!
    assert float(np.max(np.abs(mat[:, 6:9]))) > 0.0

    # Fit with va_norm_mask
    y = np.array([1, 1, 0, 0, 1, 0], dtype=np.float32)
    mm = MultimodalContextFusion()
    info = mm.fit(mat, y, mat, y, seed=42, va_norm_mask=np.array([True, True, True, True, False, True]))
    assert "threshold_fpr4" in info

    exp = explain_ami_prediction(
        X[0],
        model_prob=0.82,
        fs=500.0,
        threshold=0.45,
        culprit_probs={"LAD": 0.84, "LCx": 0.12, "RCA": 0.09, "VF_VT": 0.61},
        arrhythmia_probs={"AFIB_AFLT": 0.78, "TACHY": 0.15, "BRADY": 0.05, "CONDUCTION": 0.12},
        conformal_status="UNCERTAIN_RETAKE",
    )
    assert exp["conformal_status"] == "UNCERTAIN_RETAKE"
    assert exp["culprit_artery"]["top_artery"] == "LAD"
    assert exp["culprit_artery"]["vf_vt_watch"] is True
    assert exp["arrhythmia_coscreen"]["afib_detected"] is True
    assert any("LAD" in r for r in exp["reasons_en"])
    assert any("LAD" in r for r in exp["reasons_ar"])
    assert any("VF/VT" in r for r in exp["reasons_en"])
    assert any("AFib" in r for r in exp["reasons_en"])
    assert "Uncertain scan" in exp["reasons_en"][0]
    assert "قياس غير حاسم" in exp["reasons_ar"][0]
    # Verify per-lead st_40/st_60/st_80 are populated with real non-zero values
    assert any(abs(v["st_60"]) > 0.0 for v in exp["per_lead_summary"].values())


def test_ecgfounder_net1d_12l_and_1l(tmp_path: Path) -> None:
    """Verify Net1D forward pass for both 12-lead and 1-lead + strict key round-trip."""
    for in_ch in (12, 1):
        net = build_ecgfounder_net1d(in_channels=in_ch, n_classes=150, return_features=True, compact_mock=True)
        x = torch.randn(2, in_ch, 5000)
        logits, feats = net(x)
        assert logits.shape == (2, 150)
        assert feats.shape == (2, 64)

        ckpt = tmp_path / f"ef_{in_ch}l.pth"
        torch.save({"state_dict": net.state_dict()}, ckpt)
        loaded, info = load_ecgfounder_backbone(ckpt, in_channels=in_ch, device=torch.device("cpu"), compact_mock=True)
        assert info["matched"] == info["total"]
        l2, f2 = loaded(x)
        assert l2.shape == (2, 150) and f2.shape == (2, 64)


def test_conformal_uncertainty_gate_and_c99(tmp_path: Path) -> None:
    """Verify Mondrian split conformal calibration, coverage stats, and < 1 KB C99 export."""
    rng = np.random.default_rng(123)
    cal_y = np.array([0] * 100 + [1] * 100)
    cal_p = np.concatenate([rng.uniform(0.01, 0.55, 100), rng.uniform(0.30, 0.99, 100)])

    gate = ConformalUncertaintyGate()
    fit = gate.fit(cal_p, cal_y, alpha_pos=0.08, alpha_neg=0.08)
    assert 0.0 < fit["p_low"] < fit["p_high"] < 1.0

    mid_p = 0.5 * (fit["p_low"] + fit["p_high"])
    statuses = gate.predict_status(np.array([0.05, mid_p, 0.95]))
    assert statuses[0] == STATUS_NORMAL
    assert statuses[1] == STATUS_RETAKE
    assert statuses[2] == STATUS_AMI

    ev = gate.evaluate(cal_y, cal_p)
    assert ev["n_total"] == 200
    assert ev["n_decisive"] + ev["n_uncertain"] == 200
    assert ev["empirical_pos_coverage"] is not None and ev["empirical_pos_coverage"] >= 0.90
    assert ev["empirical_neg_coverage"] is not None and ev["empirical_neg_coverage"] >= 0.90

    hdr = gate.export_c99_header(tmp_path / "conformal.h")
    assert Path(hdr["header_path"]).exists()
    assert hdr["header_bytes"] < 1024
    assert "ischa_conformal_v4_classify" in Path(hdr["header_path"]).read_text(encoding="utf-8")


def test_multitask_culprit_and_arrhythmia_heads_int8(tmp_path: Path) -> None:
    """Verify both multi-task heads train on frozen student embeddings and export INT8 C99."""
    device = torch.device("cpu")
    student = EdgeStudentResNetSE(in_channels=4, base_channels=8, dropout=0.0).to(device).eval()
    X = np.stack([generate_synthetic_ecg(4, 1000, fs=100.0, ami_pattern=(i % 2 == 0), random_seed=i) for i in range(24)]).astype(np.float16)

    acs_df = pd.DataFrame({
        "culprit_vessel": ["LAD", "LCX", "RCA", "NONE"] * 6,
        "vf_vt": [1 if i % 6 == 0 else 0 for i in range(24)],
        "target": [1, 1, 1, 0] * 6,
    })
    cres = train_and_eval_culprit_artery_head(
        student, X[:12], acs_df.iloc[:12], X[12:18], acs_df.iloc[12:18], X[18:], acs_df.iloc[18:],
        device=device, export_dir=tmp_path, models_dir=tmp_path, epochs=2, seed=42,
    )
    assert Path(cres["int8_export"]["header_path"]).exists()
    assert set(cres["per_class"].keys()) == {"LAD", "LCx", "RCA", "VF_VT"}
    assert cres["mi_positive_localization"]["n_single_culprit_mi"] > 0

    ptb_df = pd.DataFrame({
        "scp_codes": [
            {"AFIB": 100.0, "MI": 100.0},
            {"STACH": 100.0},
            {"SBRAD": 100.0},
            {"CLBBB": 100.0},
        ] * 6
    })
    ares = train_and_eval_arrhythmia_head(
        student, X[:12], ptb_df.iloc[:12], X[12:18], ptb_df.iloc[12:18], X[18:], ptb_df.iloc[18:],
        device=device, export_dir=tmp_path, models_dir=tmp_path, epochs=2, seed=42,
    )
    assert Path(ares["int8_export"]["header_path"]).exists()
    assert set(ares["per_class"].keys()) == {"AFIB_AFLT", "TACHY", "BRADY", "CONDUCTION"}


def test_virtual_12lead_physics_and_precordials() -> None:
    """Verify exact Einthoven/Goldberger physics laws (mV) + neural reconstruction shape."""
    rng = np.random.default_rng(9)
    I = rng.normal(0.0, 0.5, size=500).astype(np.float32)
    II = rng.normal(0.0, 0.6, size=500).astype(np.float32)
    limb = reconstruct_limb_leads_exact(I, II)
    assert np.allclose(limb["III"], II - I, atol=1e-5)
    assert np.allclose(limb["aVR"], -0.5 * (I + II), atol=1e-5)
    assert np.allclose(limb["aVL"], I - 0.5 * II, atol=1e-5)
    assert np.allclose(limb["aVF"], II - 0.5 * I, atol=1e-5)

    net = Virtual12LeadPrecordialNet(base_ch=8)
    ecg_4l = rng.normal(0.0, 0.5, size=(4, 500)).astype(np.float32)
    full_12 = reconstruct_full_12lead_from_4lead_mv(ecg_4l, net)
    assert full_12.shape == (12, 500)
    assert np.allclose(full_12[0], ecg_4l[0], atol=1e-5)
    assert np.allclose(full_12[1], ecg_4l[1], atol=1e-5)
    assert np.allclose(full_12[2], ecg_4l[1] - ecg_4l[0], atol=1e-5)


def test_v4_end_to_end_mock_pipeline(tmp_path: Path) -> None:
    """End-to-end mock run: ECGFounder extractor -> full Ischa v4 pipeline -> all C99 headers."""
    ef_dir = tmp_path / "ef_out"
    ef_args = SimpleNamespace(
        mock=True, ptbxl_dir=None, acs_omi_dir=None, ckpt_12l=None, ckpt_1l=None,
        batch_size=16, probe_epochs=2, seed=42, output_dir=str(ef_dir),
    )
    ef_out = extract_ecgfounder_teachers(ef_args)
    assert Path(ef_out["npz_path"]).exists()
    assert (ef_dir / "ecgfounder_teacher_metrics.json").exists()

    v4_dir = tmp_path / "v4_out"
    v4_args = SimpleNamespace(
        mock=True, ptbxl_dir=None, acs_omi_dir=None, ecgfm_npz=None,
        ecgfounder_npz=ef_out["npz_path"],
        m1_ckpt=None, m2_ckpt=None, m3_ckpt=None, m4_ckpt=None, m5_ckpt=None,
        m6_ckpt=None, m7_ckpt=None, m8_ckpt=None, m9_ckpt=None,
        include_clinical_xgb=False,
        student_leads="I,II,V2,V5", sampling_rate=500, student_base_channels=8,
        distill_epochs=2, delta_epochs=2, multitask_epochs=2, v12l_epochs=2,
        conformal_alpha=0.08, distill_temp=2.5, distill_alpha=0.6,
        batch_size=16, lr=8e-4, skip_virtual_12lead=False, seed=42,
        output_dir=str(v4_dir),
    )
    report = run_ischa_v4_pipeline(v4_args)
    assert report["version"] == "v4"
    assert "ECGFounder_12L" in report["teacher_members"]
    assert (v4_dir / "reports" / "metrics" / "ischa_v4_master_report.json").exists()
    assert (v4_dir / "models" / "virtual_12lead_v4_best.pt").exists()

    export_dir = v4_dir / "exports" / "esp32_s3"
    expected_headers = [
        "cardioguard_stage2_chest_4lead_v4_int8.h",
        "cardioguard_stage1_wrist_1lead_v4_int8.h",
        "ischa_multimodal_fusion_v4.h",
        "ischa_personal_delta_v3_int8.h",
        "ischa_conformal_gate_v4.h",
        "ischa_culprit_artery_v4_int8.h",
        "ischa_arrhythmia_coscreen_v4_int8.h",
    ]
    for h in expected_headers:
        assert (export_dir / h).exists(), f"Missing exported header: {h}"
