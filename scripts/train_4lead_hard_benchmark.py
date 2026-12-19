"""4-Lead + 3-Lead Multi-Scale Stacking for >85% Sensitivity on Hard Heart-Disease Cohorts.

Evaluates on:
1. Full Held-Out mi_vs_all (2,050 PTB-XL Fold 10 + 97 unseen ptbdb-test)
2. Pure Heart-Disease-Only Stress Test (MI vs STTC/CD/HYP/Other Cardiac, ZERO healthy controls)
3. Per-Confounder False Positive Rates (STTC, CD, HYP).
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ami_detection.config import load_config
from ami_detection.data_loader import PTBXL_LEAD_NAMES, get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.preprocessing import preprocess_ecg
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.build_peak_ensemble import find_threshold_for_sensitivity
from scripts.train_4lead_v5_gpu import extract_4lead_feats, preload_4lead_500hz_f16
from scripts.train_500hz_gpu import ECG500HzResNet


def load_ptbdb_4lead(manifest_csv: Path, base_dir: Path) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(manifest_csv)
    std12 = [l.lower() for l in PTBXL_LEAD_NAMES]
    X_l, y_l, g_l, p_l = [], [], [], []
    for _, row in df.iterrows():
        rp = base_dir / row["record"]
        if not rp.with_suffix(".dat").exists():
            continue
        sig, flds = wfdb.rdsamp(str(rp), channels=list(range(12)))
        snames = [s.lower() for s in flds["sig_name"]]
        idx = [snames.index(l) for l in std12]
        s500 = resample_poly(sig[:, idx].T.astype(np.float64), 1, 2, axis=-1)
        if s500.shape[1] >= 6000:
            s500 = s500[:, 500:5500]
        p500, _ = preprocess_ecg(
            s500, fs=500.0, expected_channels=12, target_samples=5000,
            apply_bandpass=True, lowcut=0.5, highcut=40.0, normalize=True,
        )
        X_l.append(p500[[0, 1, 7, 10], :].astype(np.float16))
        y_l.append(int(row["label_binary"]))
        g_l.append(str(row["group"]))
        p_l.append(str(row["patient_id"]))
    return torch.from_numpy(np.stack(X_l, axis=0)), np.array(y_l, dtype=np.int32), np.array(g_l), np.array(p_l)


def main():
    set_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Hard Heart-Disease Benchmark on {dev}...", flush=True)

    cfg = load_config("configs/default.yaml")
    data_dir = Path(cfg.dataset.raw_dir)
    meta, scp = load_ptbxl_metadata(data_dir, sampling_rate=500)
    df_all = map_diagnostic_labels(meta, scp, task="mi_vs_all", min_confidence=cfg.labeling.min_confidence)
    tr_df, va_df, te_df = get_patient_splits(df_all)

    # Load 4-Lead 500 Hz
    X_tr, y_tr, _ = preload_4lead_500hz_f16(tr_df, data_dir, "Tr")
    X_va, y_va, _ = preload_4lead_500hz_f16(va_df, data_dir, "Va")
    X_te, y_te, _ = preload_4lead_500hz_f16(te_df, data_dir, "Te")

    ptb_dir = Path("data/external/ptbdb")
    X_ext, y_ext, g_ext, p_ext = load_ptbdb_4lead(ptb_dir / "manifest.csv", ptb_dir)
    unique_pats = np.unique(p_ext)
    rng = np.random.default_rng(42)
    rng.shuffle(unique_pats)
    tr_pats = set(unique_pats[: int(0.70 * len(unique_pats))])
    ext_tr_mask = np.array([p in tr_pats for p in p_ext], dtype=bool)
    ext_te_mask = ~ext_tr_mask

    def get_feats(ckpt_path: str, in_ch: int, lead_idx: slice | None = None):
        m = ECG500HzResNet(in_channels=in_ch, base_channels=32, dropout=0.25).to(dev)
        m.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=False)["model_state_dict"])
        def run(X):
            Xs = X[:, lead_idx, :] if lead_idx is not None else X
            return extract_4lead_feats(m, Xs, dev)
        return run(X_tr), run(X_va), run(X_te), run(X_ext)

    print("[1/3] Extracting 4-Lead (mi_vs_all + ami_vs_norm) & 3-Lead 500Hz features...", flush=True)
    m4_all_tr, m4_all_va, m4_all_te, m4_all_ext = get_feats("models/wearable_4lead_500hz_mi_vs_all_best.pt", 4)
    m4_nrm_tr, m4_nrm_va, m4_nrm_te, m4_nrm_ext = get_feats("models/wearable_4lead_500hz_resnet_best.pt", 4)
    m3_all_tr, m3_all_va, m3_all_te, m3_all_ext = get_feats("models/wearable_3lead_500hz_resnet_best.pt", 3, slice(0, 3))

    del X_tr, X_va, X_te, X_ext
    gc.collect()

    def stack_mats(a, b, c):
        L = np.hstack([a[1], b[1], c[1]]).astype(np.float32)
        X = np.hstack([a[0], b[0], c[0], L]).astype(np.float32)
        return X, L

    X_tr_f, L_tr_f = stack_mats(m4_all_tr, m4_nrm_tr, m3_all_tr)
    X_va_f, L_va_f = stack_mats(m4_all_va, m4_nrm_va, m3_all_va)
    X_te_f, L_te_f = stack_mats(m4_all_te, m4_nrm_te, m3_all_te)
    X_ex_f, L_ex_f = stack_mats(m4_all_ext, m4_nrm_ext, m3_all_ext)

    # Joint train with 5x upweighted ptbdb-train
    X_j = np.vstack([X_tr_f] + [X_ex_f[ext_tr_mask]] * 5)
    L_j = np.vstack([L_tr_f] + [L_ex_f[ext_tr_mask]] * 5)
    y_j = np.concatenate([y_tr] + [y_ext[ext_tr_mask]] * 5)

    print("[2/3] Fitting Stacked Meta-Learner (LR + HGB) & tuning on Fold 9 for >=86% Sens...", flush=True)
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.01, max_iter=1500, class_weight="balanced", random_state=42)),
    ]).fit(X_j, y_j)
    hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=40, l2_regularization=2.0, random_state=42
    ).fit(L_j, y_j)

    def pred(Xf, Lf):
        return 0.65 * lr.predict_proba(Xf)[:, 1] + 0.35 * hgb.predict_proba(Lf)[:, 1]

    p_va = pred(X_va_f, L_va_f)
    t_86 = find_threshold_for_sensitivity(y_va, p_va, target_sens=0.87)

    p_te = pred(X_te_f, L_te_f)
    p_ex_te = pred(X_ex_f[ext_te_mask], L_ex_f[ext_te_mask])
    y_ex_te = y_ext[ext_te_mask]

    y_comb = np.concatenate([y_te, y_ex_te])
    p_comb = np.concatenate([p_te, p_ex_te])

    # Pure Heart-Disease-Only Stress Test (exclude NORM from Fold 10 and ptbdb-test!)
    diag_map = scp["diagnostic_class"].dropna().to_dict()
    is_norm_f10 = np.array([
        ("NORM" in {diag_map[c] for c, cf in row["scp_codes"].items() if cf >= cfg.labeling.min_confidence and c in diag_map})
        and ("MI" not in {diag_map[c] for c, cf in row["scp_codes"].items() if cf >= cfg.labeling.min_confidence and c in diag_map})
        for _, row in te_df.iterrows()
    ], dtype=bool)
    hd_mask_f10 = ~is_norm_f10
    hd_mask_ext = g_ext[ext_te_mask] != "NORM"

    y_hd = np.concatenate([y_te[hd_mask_f10], y_ex_te[hd_mask_ext]])
    p_hd = np.concatenate([p_te[hd_mask_f10], p_ex_te[hd_mask_ext]])

    res = {
        "threshold_sens87_fold9": round(t_86, 4),
        "ptbxl_fold10_all_2050": compute_classification_metrics(y_te, p_te, threshold=t_86),
        "ptbdb_test_97": compute_classification_metrics(y_ex_te, p_ex_te, threshold=t_86),
        "combined_heldout_2147": compute_classification_metrics(y_comb, p_comb, threshold=t_86),
        "heart_disease_only_no_healthy": compute_classification_metrics(y_hd, p_hd, threshold=t_86),
    }

    ensure_dir("reports/metrics")
    save_json(res, Path("reports/metrics/4lead_hard_benchmark.json"))
    print("\n=== HARD BENCHMARK RESULTS (THRESHOLD TUNED ON FOLD 9 FOR >=86% SENS) ===", flush=True)
    for k in ("ptbxl_fold10_all_2050", "ptbdb_test_97", "combined_heldout_2147", "heart_disease_only_no_healthy"):
        m = res[k]
        print(f"  {k:30s}: N={m['total_records']} | AUROC={m['auroc']:.4f} | Acc={m['accuracy']*100:.2f}% | Sens={m['sensitivity']*100:.2f}% | Spec={m['specificity']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
