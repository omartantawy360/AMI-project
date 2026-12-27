"""Offline unit & end-to-end mock tests for the Ischa v3 Ultimate Suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ami_detection.architectures import EdgeStudentResNetSE
from ami_detection.clinical_explainer import explain_ami_prediction
from ami_detection.multimodal_fusion import MULTIMODAL_FEATURE_NAMES, MultimodalContextFusion
from ami_detection.personal_baseline_v3 import (
    PersonalBaselineDeltaHead,
    build_longitudinal_patient_pairs,
)
from scripts.train_ischa_v3_ultimate import build_arg_parser, run_ischa_v3_pipeline


def test_edge_student_extract_embedding_parity() -> None:
    model = EdgeStudentResNetSE(in_channels=4, base_channels=16, num_classes=1, dropout=0.0)
    model.eval()
    x = torch.randn(3, 4, 1000)
    with torch.no_grad():
        emb = model.extract_embedding(x)
        out_direct = model(x)
        out_from_emb = model.head(emb)
    assert emb.shape == (3, model.emb_dim)
    assert model.emb_dim == 64
    assert torch.allclose(out_direct, out_from_emb, atol=1e-6)


def test_clinical_explainer_handles_signal_and_flatline() -> None:
    t = np.linspace(0, 10, 5000, dtype=np.float32)
    beat = 0.8 * np.exp(-((t % 0.8 - 0.3) ** 2) / 0.0008) + 0.25 * np.exp(-((t % 0.8 - 0.5) ** 2) / 0.005)
    ecg = np.stack([beat, beat * 0.9, beat * 1.1, beat * 0.85], axis=0)
    base = ecg * 0.5

    res = explain_ami_prediction(ecg, model_prob=0.82, fs=500.0, baseline_ecg_4l=base, threshold=0.45)
    assert res["risk_tier"] in ("HIGH", "CRITICAL")
    assert not res["is_flat_or_invalid"]
    assert len(res["reasons_en"]) >= 1
    assert len(res["reasons_ar"]) >= 1
    assert set(res["per_lead_summary"].keys()) == {"I", "II", "V2", "V5"}

    flat = explain_ami_prediction(np.zeros((4, 5000), dtype=np.float32), model_prob=0.1, fs=500.0)
    assert flat["is_flat_or_invalid"]
    assert flat["risk_tier"] == "LOW"


def test_multimodal_fusion_fit_and_c99_export(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_tr, n_va = 120, 60
    y_tr = rng.integers(0, 2, size=n_tr)
    y_va = rng.integers(0, 2, size=n_va)

    X_tr = rng.normal(0.0, 1.0, size=(n_tr, len(MULTIMODAL_FEATURE_NAMES))).astype(np.float32)
    X_tr[:, 0] += 2.2 * y_tr - 1.1
    X_va = rng.normal(0.0, 1.0, size=(n_va, len(MULTIMODAL_FEATURE_NAMES))).astype(np.float32)
    X_va[:, 0] += 2.2 * y_va - 1.1

    fusion = MultimodalContextFusion()
    info = fusion.fit(X_tr, y_tr, X_va, y_va, seed=42)
    assert info["fused_val_auroc"] is not None and info["fused_val_auroc"] >= 0.75

    hdr = tmp_path / "ischa_multimodal_fusion_v3.h"
    exp = fusion.export_c99_header(hdr)
    assert hdr.exists()
    assert exp["header_bytes"] < 4096
    content = hdr.read_text(encoding="utf-8")
    assert "ischa_multimodal_v3_predict" in content

    probs = fusion.predict_proba(X_va)
    assert probs.shape == (n_va,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_personal_baseline_pairs_and_int8_export(tmp_path: Path) -> None:
    n = 12
    X = np.random.default_rng(3).normal(size=(n, 4, 500)).astype(np.float16)
    y = np.array([0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.float32)
    df = pd.DataFrame({"patient_id": ["p1", "p1", "p1", "p2", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9"]})

    pairs = build_longitudinal_patient_pairs(df, X, y, split_name="Unit", fs=500.0, seed=42)
    assert pairs["X_base_f16"].shape == X.shape
    assert pairs["n_real_neg"] >= 4
    assert pairs["n_real_pos"] >= 1

    head = PersonalBaselineDeltaHead(emb_dim=32, hidden_dim=16)
    out = head(torch.randn(4, 32), torch.randn(4, 32))
    assert out.shape == (4, 1)

    hdr = tmp_path / "delta_v3.h"
    exp = head.export_int8_c99_header(hdr)
    assert hdr.exists()
    assert exp["raw_weight_bytes"] > 0


def test_train_ischa_v3_ultimate_mock_end_to_end(tmp_path: Path) -> None:
    args = build_arg_parser().parse_args(
        [
            "--mock",
            "--student-base-channels", "8",
            "--distill-epochs", "2",
            "--delta-epochs", "2",
            "--batch-size", "16",
            "--output-dir", str(tmp_path),
        ]
    )
    report = run_ischa_v3_pipeline(args)
    assert report["version"] == "v3"
    assert (tmp_path / "reports" / "metrics" / "ischa_v3_master_report.json").exists()
    assert (tmp_path / "exports" / "esp32_s3" / "cardioguard_stage2_chest_4lead_v3_int8.h").exists()
    assert (tmp_path / "exports" / "esp32_s3" / "ischa_multimodal_fusion_v3.h").exists()
    assert (tmp_path / "exports" / "esp32_s3" / "ischa_personal_delta_v3_int8.h").exists()
    assert report["noise_and_edge_safety"]["sqi_clean_pass_rate"] >= 0.0
    assert len(report["clinical_explainer_samples"]) >= 1
