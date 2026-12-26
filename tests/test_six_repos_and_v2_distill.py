"""Offline verification suite for the 6-GitHub-Repo integration and Super-Ensemble v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ami_detection.architectures import (
    CODEResNet1D,
    XResNet1D101,
    build_backbone_model,
    export_model_int8,
)
from ami_detection.ecg_fm_adapter import (
    ECG_FM_INFARCTION_IDX,
    ECG_FM_LEAD_ORDER,
    ECGFMBackbone,
    ECGFMClassifier,
    load_ecg_fm_checkpoint,
    prepare_ecgfm_5s_segments,
)
from scripts.build_super_ensemble_and_distill import (
    _optimize_simplex_weights,
    run_super_ensemble_and_distill,
)
from scripts.extract_ecgfm_teacher import run_extract_ecgfm_teacher


def test_ecgfm_adapter_segments_and_legacy_weight_norm_load(tmp_path: Path) -> None:
    assert len(ECG_FM_LEAD_ORDER) == 12
    assert ECG_FM_INFARCTION_IDX == 7

    x = np.random.randn(3, 12, 5000).astype(np.float32)
    # Force one constant lead to verify safe zeroing
    x[0, 5, :] = 4.2
    segs = prepare_ecgfm_5s_segments(x)
    assert segs.shape == (6, 12, 2500)
    assert np.allclose(segs[0, 5, :], 0.0)
    assert np.isfinite(segs).all()

    backbone = ECGFMBackbone(
        in_d=12,
        conv_layers=[(16, 4, 4), (32, 4, 4)],
        embed_dim=32,
        ffn_dim=64,
        n_layers=2,
        n_heads=2,
        conv_pos=8,
        conv_pos_groups=4,
    )
    model = ECGFMClassifier(backbone, num_labels=17)
    out = model(torch.from_numpy(segs[:2]))
    assert out["emb"].shape == (2, 32)
    assert out["logits"].shape == (2, 17)

    # Save with legacy fairseq `weight_g`/`weight_v` keys & verify remapped reload
    legacy_sd = {}
    for k, v in model.state_dict().items():
        nk = k.replace("parametrizations.weight.original0", "weight_g")
        nk = nk.replace("parametrizations.weight.original1", "weight_v")
        legacy_sd[nk] = v
    ckpt = tmp_path / "mock_ecgfm.pt"
    torch.save(
        {
            "model": legacy_sd,
            "cfg": {
                "model": {
                    "conv_feature_layers": "[(16, 4, 4), (32, 4, 4)]",
                    "encoder_attention_heads": 2,
                }
            },
        },
        ckpt,
    )

    reloaded, info = load_ecg_fm_checkpoint(ckpt, torch.device("cpu"))
    assert info["matched_keys"] == info["total_model_keys"]
    assert info["num_labels"] == 17
    out2 = reloaded(torch.from_numpy(segs[:2]))
    assert torch.allclose(out["logits"], out2["logits"], atol=1e-4)


def test_xresnet1d101_and_code_resnet1d_forward_and_int8(tmp_path: Path) -> None:
    x = torch.randn(2, 12, 5000)
    for arch, cls in (("xresnet1d101", XResNet1D101), ("code_resnet1d", CODEResNet1D)):
        m = build_backbone_model(arch=arch, in_channels=12, base_channels=8, num_classes=1, dropout=0.0)
        assert isinstance(m, cls)
        logits = m(x)
        assert logits.shape == (2, 1)
        assert torch.isfinite(logits).all()

        info = export_model_int8(
            model=m,
            arch=arch,
            in_channels=12,
            seq_len=5000,
            base_channels=8,
            out_npz=tmp_path / f"{arch}.npz",
            out_header=tmp_path / f"{arch}.h",
            symbol_prefix=f"cg_test_{arch}",
        )
        assert Path(info["header_path"]).exists()
        assert info["max_logit_diff"] < 1.0


def test_continuous_simplex_optimizer_breaks_uniform_tie() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=300)
    # Make member 0 strongly informative and others pure noise
    p_good = np.clip(y * 0.7 + rng.normal(0.15, 0.12, size=300), 0.01, 0.99)
    p_noise = [rng.uniform(0.0, 1.0, size=300) for _ in range(6)]
    w, score = _optimize_simplex_weights(y, [p_good] + p_noise, n_dirichlet=600, seed=42)
    assert abs(float(np.sum(w)) - 1.0) < 1e-6
    assert w[0] > 0.55
    assert score > 0.90


def test_extract_ecgfm_and_super_ensemble_v2_joint_distill_mock(tmp_path: Path) -> None:
    # 1. Mock ECG-FM teacher extraction
    ecgfm_out = tmp_path / "ecgfm_out"
    ecgfm_args = argparse.Namespace(
        ptbxl_dir=None,
        acs_omi_dir=None,
        ckpt_path=None,
        sampling_rate=500,
        batch_size=8,
        probe_epochs=2,
        output_dir=str(ecgfm_out),
        seed=42,
        mock=True,
    )
    ecgfm_rep = run_extract_ecgfm_teacher(ecgfm_args)
    ecgfm_npz = Path(ecgfm_rep["predictions_npz"])
    assert ecgfm_npz.exists()
    data = np.load(ecgfm_npz)
    assert "ptb_tr_p" in data and "acs_tr_p" in data

    # 2. Mock Super-Ensemble v2 with ECG_FM_12L + Clinical_XGB + Joint ACS/OMI + Wrist distill
    distill_out = tmp_path / "distill_out"
    distill_args = argparse.Namespace(
        mock=True,
        ptbxl_dir=None,
        acs_omi_dir=None,
        m1_ckpt=None,
        m2_ckpt=None,
        m3_ckpt=None,
        m4_ckpt=None,
        m5_ckpt=None,
        m6_ckpt=None,
        m7_ckpt=None,
        m8_ckpt=None,
        m9_ckpt=None,
        ecgfm_npz=str(ecgfm_npz),
        include_clinical_xgb=True,
        distill_wrist=True,
        student_leads="I,II,V2,V5",
        sampling_rate=500,
        student_base_channels=8,
        distill_epochs=2,
        distill_temp=2.5,
        distill_alpha=0.6,
        dirichlet_samples=200,
        batch_size=16,
        lr=1e-3,
        grid_step=0.05,
        seed=42,
        output_dir=str(distill_out),
    )
    rep = run_super_ensemble_and_distill(distill_args)
    assert rep["joint_acs_omi_distillation"] is True
    assert "ECG_FM_12L" in rep["teacher_members"]
    assert abs(sum(rep["teacher_weights"].values()) - 1.0) < 0.02
    assert (distill_out / "exports" / "esp32_s3" / "cardioguard_stage2_chest_4lead_distilled_int8.h").exists()
    assert (distill_out / "exports" / "esp32_s3" / "cardioguard_stage1_wrist_1lead_distilled_int8.h").exists()
    assert rep["wrist_student"] is not None


def test_firmware_and_manifest_integrity() -> None:
    repo = Path(__file__).resolve().parents[1]
    manifest_path = repo / "exports" / "esp32_s3" / "firmware_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "stage2_chest_4lead_distilled_v1" in manifest
    assert "stage1_wrist_1lead_multicohort_v1" in manifest
    assert manifest["stage2_chest_4lead_distilled_v1"]["metrics_ptbxl_fold10_int8"]["ami_vs_norm_auroc"] == 0.9763

    expected_files = [
        repo / "exports" / "esp32_s3" / "cardioguard_stage2_chest_4lead_distilled_int8.h",
        repo / "firmware" / "esp32_c3_ppg_poc" / "platformio.ini",
        repo / "firmware" / "esp32_c3_ppg_poc" / "src" / "main.cpp",
        repo / "firmware" / "esp32_c3_ppg_poc" / "README.md",
        repo / "firmware" / "esp32_s3" / "include" / "afe_max30001.h",
        repo / "firmware" / "esp32_s3" / "include" / "ischa_int8_inference.h",
        repo / "firmware" / "esp32_s3" / "platformio.ini",
        repo / "firmware" / "esp32_s3" / "src" / "main.cpp",
    ]
    for f in expected_files:
        assert f.exists(), f"Missing expected file: {f}"
