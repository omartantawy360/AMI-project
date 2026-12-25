"""Offline CPU unit and end-to-end smoke tests for multi-cohort open-data pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from ami_detection.cinc2021_loader import (
    CinC2021ECGDataset,
    create_synthetic_cinc2021_dataset,
    index_cinc2021_dataset,
)
from ami_detection.code15_loader import (
    CODE15_LABEL_COLS,
    CODE15StreamingDataset,
    create_synthetic_code15_dataset,
    index_code15_dataset,
    split_code15_by_patient,
)
from ami_detection.figshare_acs_omi_loader import (
    ACSOMIECGDataset,
    create_synthetic_acs_omi_dataset,
    index_acs_omi_dataset,
    inspect_acs_omi_directory,
    split_acs_omi_by_patient,
)
from ami_detection.utils import check_patient_leakage

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_multi_cohort_ensemble import build_arg_parser as ensemble_parser, run_ensemble_eval
from scripts.pretrain_code15_gpu import build_arg_parser as pretrain_parser, run_code15_pretrain
from scripts.train_4lead_resnet_chapman_gpu import ECG4Lead500HzResNetSE
from scripts.train_multi_cohort_acs_omi_gpu import (
    build_arg_parser as mc_parser,
    run_multi_cohort_training,
)


def test_figshare_acs_omi_loader_and_split(tmp_path: Path) -> None:
    ds_dir = create_synthetic_acs_omi_dataset(tmp_path / "acs_omi", n_patients=25, records_per_patient=2, fs=500, duration_sec=10)

    info = inspect_acs_omi_directory(ds_dir)
    assert info["signal_file_count"] == 50
    assert info["sample_signal_shape"] == [12, 5000]
    assert len(info["csv_tables"]) == 1

    df = index_acs_omi_dataset(ds_dir, prefer_raw=True)
    assert len(df) == 50
    assert {"STEMI", "NSTEMI", "OMI", "UA"}.intersection(set(df["subtype"].unique()))
    assert all(str(p).startswith("acsomi_") for p in df["patient_id"])

    tr_df, va_df, te_df = split_acs_omi_by_patient(df, seed=42)
    assert len(tr_df) + len(va_df) + len(te_df) == len(df)
    check_patient_leakage(
        train_patients=tr_df["patient_id"].tolist(),
        val_patients=va_df["patient_id"].tolist(),
        test_patients=te_df["patient_id"].tolist(),
    )

    ds_4l = ACSOMIECGDataset(tr_df, target_fs=500, target_samples=5000, selected_leads=["I", "II", "V2", "V5"])
    sig4, tgt4, meta4 = ds_4l[0]
    assert tuple(sig4.shape) == (4, 5000)
    assert torch.isfinite(sig4).all()
    assert tuple(tgt4.shape) == (1,)
    assert meta4["subtype"] in {"STEMI", "NSTEMI", "OMI", "UA", "NON_ACS", "MI"}

    ds_12l = ACSOMIECGDataset(tr_df, target_fs=500, target_samples=5000, selected_leads=None)
    sig12, _, _ = ds_12l[0]
    assert tuple(sig12.shape) == (12, 5000)


def test_cinc2021_loader_excludes_ptbxl(tmp_path: Path) -> None:
    ds_dir = create_synthetic_cinc2021_dataset(tmp_path / "cinc", n_records=16, fs=500, duration_sec=10)

    df_safe = index_cinc2021_dataset(ds_dir, exclude_ptbxl=True)
    assert len(df_safe) == 16
    assert "ptbxl" not in set(df_safe["cohort"].unique())
    assert {"georgia", "cpsc"}.issubset(set(df_safe["cohort"].unique()))

    df_all = index_cinc2021_dataset(ds_dir, exclude_ptbxl=False)
    assert len(df_all) == 19
    assert "ptbxl" in set(df_all["cohort"].unique())

    ds = CinC2021ECGDataset(df_safe, target_fs=500, target_samples=5000, selected_leads=["I", "II", "V2", "V5"])
    sig, tgt, info = ds[1]
    assert tuple(sig.shape) == (4, 5000)
    assert torch.isfinite(sig).all()
    assert tuple(tgt.shape) == (1,)
    assert info["cohort"] in {"georgia", "cpsc"}


def test_code15_hdf5_streaming_loader(tmp_path: Path) -> None:
    ds_dir = create_synthetic_code15_dataset(tmp_path / "code15", n_records=20, n_parts=2)
    df = index_code15_dataset(ds_dir, max_parts=2)
    assert len(df) == 20
    assert all(col in df.columns for col in CODE15_LABEL_COLS)

    tr_df, va_df = split_code15_by_patient(df, val_ratio=0.2, seed=42)
    assert len(tr_df) + len(va_df) == len(df)
    check_patient_leakage(
        train_patients=tr_df["patient_id"].tolist(),
        val_patients=va_df["patient_id"].tolist(),
        test_patients=[],
    )

    ds = CODE15StreamingDataset(tr_df, target_fs=500, target_samples=5000, selected_leads=["I", "II", "V2", "V5"])
    try:
        sig, labels, info = ds[0]
        assert tuple(sig.shape) == (4, 5000)
        assert torch.isfinite(sig).all()
        assert tuple(labels.shape) == (len(CODE15_LABEL_COLS),)
        assert "exam_id" in info and "patient_id" in info
    finally:
        ds.close()


def test_pretrain_code15_mock_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "pretrain_out"
    args = pretrain_parser().parse_args(
        [
            "--mock",
            "--epochs", "1",
            "--batch-size", "8",
            "--base-channels", "8",
            "--output-dir", str(out_dir),
        ]
    )
    summary = run_code15_pretrain(args)
    ckpt_path = Path(summary["backbone_checkpoint"])
    assert ckpt_path.exists()

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb_state = payload["backbone_state_dict"]
    target_model = ECG4Lead500HzResNetSE(in_channels=4, base_channels=8, dropout=0.0)
    target_state = target_model.state_dict()
    assert len(bb_state) > 0
    for k, v in bb_state.items():
        assert k in target_state, f"Unexpected backbone key: {k}"
        assert target_state[k].shape == v.shape, f"Shape mismatch for {k}"


def test_train_multi_cohort_acs_omi_mock_end_to_end(tmp_path: Path) -> None:
    # First produce a tiny CODE-15% backbone to verify --init-backbone handoff
    pt_out = tmp_path / "pt_out"
    pt_args = pretrain_parser().parse_args(
        ["--mock", "--epochs", "1", "--batch-size", "8", "--base-channels", "8", "--output-dir", str(pt_out)]
    )
    pt_summary = run_code15_pretrain(pt_args)
    bb_ckpt = pt_summary["backbone_checkpoint"]

    mc_out = tmp_path / "mc_out"
    mc_args = mc_parser().parse_args(
        [
            "--mock",
            "--epochs", "1",
            "--batch-size", "8",
            "--base-channels", "8",
            "--sampling-rate", "100",
            "--init-backbone", str(bb_ckpt),
            "--export-int8",
            "--output-dir", str(mc_out),
        ]
    )
    summary = run_multi_cohort_training(mc_args)
    assert summary["init_backbone_tensors_loaded"] > 0
    assert "ami_vs_norm" in summary["ptbxl_fold10"]
    assert "mi_vs_all" in summary["ptbxl_fold10"]
    assert "cardiac_only" in summary["ptbxl_fold10"]
    assert summary["acs_omi_test"]["evaluated"] is True
    assert len(summary["acs_omi_test"]["subtypes_at_0_35"]) >= 1

    exp = summary["int8_export"]
    assert exp is not None
    assert Path(exp["header_path"]).exists()
    assert Path(exp["npz_path"]).exists()
    assert np.isfinite(exp["max_logit_diff"])


def test_eval_multi_cohort_ensemble_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "ens_out"
    args = ensemble_parser().parse_args(
        ["--mock", "--grid-step", "0.2", "--output-dir", str(out_dir)]
    )
    summary = run_ensemble_eval(args)
    assert set(summary["models_loaded"]) == {"M5", "M6"}
    assert abs(sum(summary["weights"].values()) - 1.0) < 1e-3
    assert "ami_vs_norm" in summary["ptbxl_fold10"]
    assert summary["acs_omi_test"]["evaluated"] is True

    report_path = out_dir / "reports" / "metrics" / "multi_cohort_ensemble_metrics.json"
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["models_loaded"] == ["M5", "M6"]


def test_figshare_real_schema_train_and_unlabeled_test_csv(tmp_path: Path) -> None:
    """Matches exact Figshare ACS/OMI schema: CSV/train.csv + unlabeled CSV/test.csv + row_data/*.hea."""
    import pandas as pd
    import wfdb
    from ami_detection.data_loader import PTBXL_LEAD_NAMES
    from ami_detection.preprocessing import generate_synthetic_ecg

    root = tmp_path / "acs_real"
    csv_dir = root / "CSV"
    raw_dir = root / "row_data"
    csv_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 WFDB 500 Hz 10s records
    for idx in range(1, 5):
        sig = generate_synthetic_ecg(n_channels=12, n_samples=5000, fs=500.0, ami_pattern=(idx <= 2), random_seed=300 + idx)
        wfdb.wrsamp(
            record_name=f"{idx:05d}",
            fs=500,
            units=["mV"] * 12,
            sig_name=list(PTBXL_LEAD_NAMES),
            p_signal=sig.T,
            fmt=["16"] * 12,
            write_dir=str(raw_dir),
        )

    # Unlabeled test.csv (should be ignored in favor of labeled train.csv)
    pd.DataFrame(
        [{"Patient_id": "P00099", "ecg_row_record": "00004.dat", "ecg_med_record": "00004.med", "gender": 1, "age": 55, "Time_Interval": 100}]
    ).to_csv(csv_dir / "test.csv", index=False)

    # Labeled train.csv matching real Figshare column names
    pd.DataFrame(
        [
            {"Patient_id": "P00001", "ecg_row_record": "00001.dat", "ecg_med_record": "00001.med", "AMI": 1, "OMI": 0, "NSTEMI": 0, "STEMI": 0, "UA": 0, "PLAD": 1},
            {"Patient_id": "P00002", "ecg_row_record": "00002.dat", "ecg_med_record": "00002.med", "AMI": 1, "OMI": 1, "NSTEMI": 0, "STEMI": 1, "UA": 0, "PRCA": 1},
            {"Patient_id": "P00003", "ecg_row_record": "00003.dat", "ecg_med_record": "00003.med", "AMI": 0, "OMI": 0, "NSTEMI": 0, "STEMI": 0, "UA": 1, "PLAD": 0},
        ]
    ).to_csv(csv_dir / "train.csv", index=False)

    df = index_acs_omi_dataset(root, prefer_raw=True)
    assert len(df) == 3
    assert list(df["subtype"]) == ["AMI", "STEMI", "UA"]
    assert list(df["target"]) == [1, 1, 0]
    assert list(df["culprit_vessel"]) == ["PLAD", "PRCA", ""]

    ds = ACSOMIECGDataset(df, target_fs=500, target_samples=5000, selected_leads=["I", "II", "V2", "V5"])
    sig, tgt, info = ds[0]
    assert tuple(sig.shape) == (4, 5000)
    assert torch.isfinite(sig).all()
    assert float(tgt.item()) == 1.0
    assert info["culprit_vessel"] == "PLAD"
