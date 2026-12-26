"""Offline CPU unit & end-to-end smoke tests for the Master Open-Data -> ESP32-S3 pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from ami_detection.architectures import (
    EdgeStudentResNetSE,
    MultiScaleInception1D,
    build_backbone_model,
    export_model_int8,
)
from ami_detection.code15_loader import CODE15_LABEL_COLS
from ami_detection.sphdb_loader import (
    SPHDBDataset,
    create_synthetic_sphdb_dataset,
    extract_sphdb_tar,
    index_sphdb_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_super_ensemble_and_distill import (
    build_arg_parser as distill_parser,
    run_super_ensemble_and_distill,
)
from scripts.pretrain_code15_gpu import (
    build_arg_parser as pretrain_parser,
    run_code15_pretrain,
)
from scripts.run_hardware_readiness_stress_test import (
    build_arg_parser as stress_parser,
    run_stress_test,
)
from scripts.train_multi_cohort_acs_omi_gpu import (
    build_arg_parser as mc_parser,
    run_multi_cohort_training,
)


def test_sphdb_loader_and_tar_extraction(tmp_path: Path) -> None:
    raw_dir = create_synthetic_sphdb_dataset(tmp_path / "sphdb_src", n_records=18, fs=500, duration_sec=10)
    # Test uncompressed tar disguised as .tar.gz (exact Figshare SPHDB archive quirk)
    tar_path = tmp_path / "records.tar.gz"
    with tarfile.open(tar_path, mode="w") as tf:
        tf.add(raw_dir / "records", arcname="records")
        tf.add(raw_dir / "metadata.csv", arcname="metadata.csv")
        tf.add(raw_dir / "code.csv", arcname="code.csv")

    extracted = extract_sphdb_tar(tar_path, tmp_path / "sphdb_ext")
    df = index_sphdb_dataset(extracted, include_excluded=True)
    assert len(df) == 18
    assert all(str(p).startswith("sphdb_") for p in df["patient_id"])
    assert "MI" in set(df["group"].unique())

    ds_bin = SPHDBDataset(df, target_fs=500, target_samples=5000, selected_leads=["I", "II", "V2", "V5"], mode="binary")
    sig_b, tgt_b, _ = ds_bin[0]
    assert tuple(sig_b.shape) == (4, 5000)
    assert torch.isfinite(sig_b).all()
    assert tuple(tgt_b.shape) == (1,)

    ds_ml = SPHDBDataset(df, target_fs=500, target_samples=5000, selected_leads=["I", "II", "V2", "V5"], mode="multilabel")
    _, tgt_ml, _ = ds_ml[0]
    assert tuple(tgt_ml.shape) == (len(CODE15_LABEL_COLS),)


def test_inception1d_and_edge_student_shapes_and_int8_export(tmp_path: Path) -> None:
    x = torch.randn(2, 4, 1000)

    inc = MultiScaleInception1D(in_channels=4, base_channels=16, num_classes=1, dropout=0.0)
    assert tuple(inc(x).shape) == (2, 1)
    assert len(inc.extract_backbone_state_dict()) > 0

    stu = EdgeStudentResNetSE(in_channels=4, base_channels=16, num_classes=1, dropout=0.0)
    assert tuple(stu(x).shape) == (2, 1)

    exp = export_model_int8(
        model=stu,
        arch="edge_student",
        in_channels=4,
        seq_len=1000,
        base_channels=16,
        out_npz=tmp_path / "stu_int8.npz",
        out_header=tmp_path / "stu_int8.h",
        symbol_prefix="cg_test_stu",
        temperature=1.05,
        threshold_medical=0.34,
    )
    assert Path(exp["header_path"]).exists()
    assert Path(exp["npz_path"]).exists()
    assert np.isfinite(exp["max_logit_diff"])
    assert exp["max_logit_diff"] < 0.25


def test_pretrain_code15_plus_sphdb_both_archs_mock(tmp_path: Path) -> None:
    for arch in ("resnet_se", "inception1d"):
        out_dir = tmp_path / f"pt_{arch}"
        args = pretrain_parser().parse_args(
            [
                "--mock",
                "--arch", arch,
                "--sampling-rate", "100",
                "--epochs", "1",
                "--batch-size", "8",
                "--base-channels", "8",
                "--output-dir", str(out_dir),
            ]
        )
        summary = run_code15_pretrain(args)
        assert summary["arch"] == arch
        assert summary["sphdb"]["used"] is True
        ckpt = Path(summary["backbone_checkpoint"])
        assert ckpt.exists()

        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        bb = payload["backbone_state_dict"]
        target = build_backbone_model(arch=arch, in_channels=4, base_channels=8, num_classes=1, dropout=0.0).state_dict()
        for k, v in bb.items():
            assert k in target and target[k].shape == v.shape


def test_train_multicohort_twostage_soft_balanced_mock(tmp_path: Path) -> None:
    # Stage 2 chest Inception1D with two-stage fine-tuning
    out_chest = tmp_path / "mc_inc"
    args_chest = mc_parser().parse_args(
        [
            "--mock",
            "--arch", "inception1d",
            "--sampling-mode", "soft_balanced",
            "--epochs", "1",
            "--stage2-finetune-epochs", "1",
            "--stage2-lr", "1e-4",
            "--batch-size", "8",
            "--base-channels", "8",
            "--sampling-rate", "100",
            "--export-int8",
            "--output-dir", str(out_chest),
        ]
    )
    res_chest = run_multi_cohort_training(args_chest)
    assert res_chest["arch"] == "inception1d"
    assert res_chest["sampling_mode"] == "soft_balanced"
    assert "sphdb" in res_chest["cohorts"]
    assert res_chest["int8_export"] is not None
    assert Path(res_chest["int8_export"]["header_path"]).exists()

    # Dedicated Stage 1 Wrist (Lead I)
    out_wrist = tmp_path / "mc_wrist"
    args_wrist = mc_parser().parse_args(
        [
            "--mock",
            "--arch", "resnet_se",
            "--leads", "I",
            "--epochs", "1",
            "--stage2-finetune-epochs", "0",
            "--batch-size", "8",
            "--base-channels", "8",
            "--sampling-rate", "100",
            "--output-dir", str(out_wrist),
        ]
    )
    res_wrist = run_multi_cohort_training(args_wrist)
    assert res_wrist["selected_leads"] == ["I"]
    assert Path(res_wrist["checkpoint_path"]).exists()


def test_super_ensemble_and_distill_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "distill_out"
    args = distill_parser().parse_args(
        [
            "--mock",
            "--sampling-rate", "100",
            "--student-base-channels", "8",
            "--distill-epochs", "1",
            "--batch-size", "8",
            "--grid-step", "0.25",
            "--output-dir", str(out_dir),
        ]
    )
    summary = run_super_ensemble_and_distill(args)
    assert set(summary["teacher_members"]) == {"M6", "M7"}
    assert abs(sum(summary["teacher_weights"].values()) - 1.0) < 1e-3
    assert Path(summary["student_checkpoint"]).exists()
    assert Path(summary["int8_export"]["header_path"]).exists()
    assert "ami_vs_norm" in summary["ptbxl_fold10"]
    assert summary["acs_omi_test"]["evaluated"] is True


def test_hardware_readiness_stress_test_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "stress_out"
    args = stress_parser().parse_args(
        [
            "--mock",
            "--sampling-rate", "100",
            "--output-dir", str(out_dir),
        ]
    )
    report = run_stress_test(args)
    b = report["benchmarks"]
    assert "ami_vs_norm" in b["ptbxl_fold10"]
    assert "mi_vs_all" in b["ptbxl_fold10"]
    assert "cardiac_only" in b["ptbxl_fold10"]
    assert set(b["confounder_fpr"].keys()) == {"STTC", "CD", "HYP"}
    assert b["acs_omi_test"]["evaluated"] is True
    assert b["noise_and_edge_safety"]["imu_motion_rejected"] is True
    assert b["noise_and_edge_safety"]["temporal_2of3_single_spike_held"] is True
    assert b["noise_and_edge_safety"]["temporal_2of3_confirmed_alert"] is True
    assert b["adaptive_2tier"]["evaluated"] is True

    rp = out_dir / "reports" / "metrics" / "master_hardware_readiness_report.json"
    assert rp.exists()
    loaded = json.loads(rp.read_text(encoding="utf-8"))
    assert loaded["student_arch"] == "edge_student"
