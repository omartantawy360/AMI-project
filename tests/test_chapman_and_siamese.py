"""Offline unit & integration tests for Chapman-Shaoxing loader and Siamese Delta-ECG."""

from pathlib import Path
import numpy as np
import torch

from ami_detection.chapman_loader import (
    ChapmanECGDataset,
    classify_chapman_dx,
    create_synthetic_chapman_dataset,
    index_chapman_dataset,
    load_chapman_signal,
    parse_wfdb_dx_header,
    sample_prioritized_negatives,
)
from ami_detection.siamese_delta import (
    SiameseDeltaECG,
    SiameseECGPairDataset,
    augment_resting_drift,
)
from scripts.kaggle_train_siamese_chapman import build_arg_parser, run_training_pipeline


def test_chapman_header_parsing_and_snomed_classification(tmp_path: Path):
    chap_dir = create_synthetic_chapman_dataset(tmp_path / "chapman", n_records=14, fs=500, duration_sec=10)
    hea_files = sorted(chap_dir.rglob("*.hea"))
    assert len(hea_files) == 14

    meta = parse_wfdb_dx_header(hea_files[0])
    assert meta["n_leads"] == 12
    assert meta["fs"] == 500.0
    assert meta["dx_codes"] == ["164865005"]
    assert meta["age"] is not None

    assert classify_chapman_dx(["164865005"]) == ("MI", 1)
    assert classify_chapman_dx(["164931005"]) == ("EXCLUDED", -1)
    assert classify_chapman_dx([]) == ("EXCLUDED", -1)
    assert classify_chapman_dx(["164909002"]) == ("HARD_NEG_CD", 0)
    assert classify_chapman_dx(["164873001"]) == ("HARD_NEG_HYP", 0)
    assert classify_chapman_dx(["429622005"]) == ("HARD_NEG_STTC", 0)
    assert classify_chapman_dx(["164889003"]) == ("HARD_NEG_ARR", 0)
    assert classify_chapman_dx(["426783006"]) == ("NORM", 0)

    df = index_chapman_dataset(chap_dir)
    # 2 of the 14 synthetic records have ambiguous ST elevation (164931005) and must be excluded
    assert len(df) == 12
    assert set(df["group"].unique()).issuperset({"MI", "HARD_NEG_CD", "HARD_NEG_HYP", "HARD_NEG_STTC", "NORM"})

    sampled = sample_prioritized_negatives(df, max_negatives=4, random_seed=0)
    assert len(sampled) == 4
    assert (sampled["target"] == 0).all()
    assert "HARD_NEG_CD" in set(sampled["group"])


def test_chapman_signal_loading_resampling_and_dataset_shapes(tmp_path: Path):
    chap_dir = create_synthetic_chapman_dataset(tmp_path / "chapman", n_records=7, fs=500, duration_sec=10)
    df = index_chapman_dataset(chap_dir)
    assert len(df) > 0

    sig_3lead = load_chapman_signal(df.iloc[1]["record_stem"], target_fs=100, target_samples=1000, selected_leads=["I", "II", "V2"])
    assert sig_3lead.shape == (3, 1000)
    assert np.all(np.isfinite(sig_3lead))

    ds = ChapmanECGDataset(df, target_fs=100, target_samples=1000, selected_leads=["I", "II", "V2"])
    sig_t, tgt_t, info = ds[0]
    assert sig_t.shape == (3, 1000)
    assert tgt_t.shape == (1,)
    assert "patient_id" in info and info["patient_id"].startswith("chapman_")


def test_siamese_delta_ecg_forward_and_cached_embedding_parity():
    torch.manual_seed(0)
    model = SiameseDeltaECG(in_channels=3, seq_len=1000, base_channels=16, dropout=0.0)
    model.eval()

    x_curr = torch.randn(4, 3, 1000)
    x_base = torch.randn(4, 3, 1000)

    with torch.no_grad():
        direct_logits = model(x_curr, x_base)
        emb_curr = model.encode(x_curr)
        emb_base = model.encode(x_base)
        cached_logits = model.classify_from_embeddings(emb_curr, emb_base)
        fallback_logits, aux_logits = model(x_curr, x_base=None, return_aux=True)

    assert direct_logits.shape == (4, 1)
    assert emb_curr.shape == (4, model.emb_dim)
    assert torch.allclose(direct_logits, cached_logits, atol=1e-5)
    assert fallback_logits.shape == (4, 1)
    assert aux_logits.shape == (4, 1)


def test_siamese_pair_dataset_zero_leakage_and_augmentations():
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(6, 3, 1000)).astype(np.float32)
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    # p0 has 2 negative scans; p1 has 1 negative scan (triggers augment_resting_drift); p2/p3/p4 are MI
    pids = ["p0", "p0", "p1", "p2", "p3", "p4"]

    drifted = augment_resting_drift(X[2], np.random.default_rng(99), fs=100.0)
    assert drifted.shape == (3, 1000)
    assert np.all(np.isfinite(drifted))
    assert not np.allclose(drifted, X[2])

    ds_det = SiameseECGPairDataset(X, y, pids, deterministic=True, seed=123, fs=100.0)
    # Negative patient with 2 real scans uses the other real scan as baseline
    c0, b0, y0 = ds_det[0]
    assert y0.item() == 0.0
    assert np.allclose(b0.numpy(), X[1])

    # Negative patient with single scan receives non-identical drifted baseline
    c2, b2, y2 = ds_det[2]
    assert y2.item() == 0.0
    assert not np.allclose(b2.numpy(), X[2])

    # Deterministic mode returns identical pairs across repeated indexing
    _, b2_again, _ = ds_det[2]
    assert torch.allclose(b2, b2_again)

    # Positive record draws baseline strictly from negative pool inside this split
    _, b3, y3 = ds_det[3]
    assert y3.item() == 1.0
    assert any(np.allclose(b3.numpy(), X[neg_i]) for neg_i in ds_det.neg_pool)


def test_kaggle_siamese_pipeline_mock_end_to_end(tmp_path: Path):
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--mock",
            "--leads",
            "I,II,V2",
            "--sampling-rate",
            "100",
            "--base-channels",
            "8",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--output-dir",
            str(tmp_path),
        ]
    )
    summary = run_training_pipeline(args)

    assert Path(summary["checkpoint_path"]).exists()
    assert Path(summary["export"]["npz_path"]).exists()
    assert Path(summary["export"]["header_path"]).exists()
    assert summary["chapman_hard_negatives"]["used"] is True
    assert summary["chapman_hard_negatives"]["count"] > 0
    assert np.isfinite(summary["export"]["max_logit_diff"])
    assert summary["export"]["max_logit_diff"] < 1.0


def test_mega_ensemble_v2_mock_end_to_end(tmp_path: Path):
    from scripts.train_mega_ensemble_v2 import (
        build_arg_parser as build_mega_parser,
        run_mega_ensemble_pipeline,
    )

    parser = build_mega_parser()
    args = parser.parse_args(["--mock", "--output-dir", str(tmp_path)])
    summary = run_mega_ensemble_pipeline(args)

    assert Path(summary["stack_path"]).exists()
    assert (tmp_path / "reports" / "metrics" / "mega_ensemble_v2_metrics.json").exists()
    for cohort in ("ami_vs_norm", "mi_vs_all", "cardiac_only"):
        assert cohort in summary["results"]
    assert summary["feature_dim"] > summary["clinical_feature_count"]
    assert summary["clinical_feature_count"] > 0


def test_clinical_blend_v3_mock_end_to_end(tmp_path: Path):
    from scripts.train_clinical_blend_v3 import (
        build_arg_parser as build_v3_parser,
        run_clinical_blend_pipeline,
    )

    parser = build_v3_parser()
    args = parser.parse_args(["--mock", "--output-dir", str(tmp_path)])
    summary = run_clinical_blend_pipeline(args)

    assert Path(summary["artifact_path"]).exists()
    assert (tmp_path / "reports" / "metrics" / "clinical_blend_v3_metrics.json").exists()
    w = summary["simplex_weights"]
    assert abs((w["m1"] + w["m2"] + w["m3"] + w["clinical_xgb"]) - 1.0) < 1e-3
    assert w["clinical_xgb"] <= 0.40 + 1e-6
    for cohort in ("ami_vs_norm", "mi_vs_all", "cardiac_only"):
        assert cohort in summary["results"]


def test_4lead_resnet_chapman_mock_end_to_end(tmp_path: Path):
    from scripts.train_4lead_resnet_chapman_gpu import (
        build_arg_parser as build_rc_parser,
        run_resnet_chapman_pipeline,
    )

    parser = build_rc_parser()
    args = parser.parse_args(
        ["--mock", "--base-channels", "8", "--epochs", "1", "--batch-size", "8", "--output-dir", str(tmp_path)]
    )
    summary = run_resnet_chapman_pipeline(args)

    assert Path(summary["checkpoint_path"]).exists()
    assert (tmp_path / "reports" / "metrics" / f"{summary['run_tag']}_metrics.json").exists()
    assert summary["chapman_data"]["used"] is True
    assert summary["chapman_data"]["count"] > 0
    for cohort in ("ami_vs_norm", "mi_vs_all", "cardiac_only"):
        assert cohort in summary["results"]



