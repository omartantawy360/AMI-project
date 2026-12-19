"""Test Non-Linear Meta-Learner (MLP + LR + HGB) on Mega-Hybrid 500Hz features."""

from __future__ import annotations

import gc
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.build_peak_ensemble import (
    extract_100hz_binary,
    extract_100hz_multilabel,
    extract_500hz_resnet,
    find_threshold_for_specificity,
    preload_f16,
)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    meta_500, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=500)
    df_norm = map_diagnostic_labels(meta_500, scp_df, task="ami_vs_norm", min_confidence=config.labeling.min_confidence)
    tr_df, va_df, te_df = get_patient_splits(df_norm)

    print("[1/3] Extracting 500Hz ResNet-SE...", flush=True)
    s500 = {k: preload_f16(d, data_dir, 500, k) for k, d in [("tr", tr_df), ("va", va_df), ("te", te_df)]}
    f500 = {k: extract_500hz_resnet(v[0], "models/wearable_3lead_500hz_resnet_best.pt", device) for k, v in s500.items()}
    y_map = {k: v[1] for k, v in s500.items()}
    id_map = {k: v[2] for k, v in s500.items()}
    del s500
    gc.collect()

    print("[2/3] Extracting 100Hz CNNs...", flush=True)
    s100 = {k: preload_f16(d, data_dir, 100, k) for k, d in [("tr", tr_df), ("va", va_df), ("te", te_df)]}
    f100_ml = {k: extract_100hz_multilabel(v[0], "models/wearable_3lead_multilabel_best.pt", device) for k, v in s100.items()}
    f100_hn = {k: extract_100hz_binary(v[0], "models/wearable_3lead_hardneg_best.pt", device) for k, v in s100.items()}
    f100_or = {k: extract_100hz_binary(v[0], "models/wearable_reduced_3lead_best.pt", device) for k, v in s100.items()}
    del s100
    gc.collect()

    cache = np.load("data/processed/ptbxl_500hz_median_features.npz", allow_pickle=True)
    cache_X, cache_ids = cache["X"], cache["ecg_ids"]
    id_to_row = {int(eid): idx for idx, eid in enumerate(cache_ids)}
    gbdt_bundle = joblib.load("models/gbdt_500hz_3lead.joblib")
    gbdt_clf, keep_idx = gbdt_bundle["model"], gbdt_bundle["keep_idx"]

    def build(k):
        e5, l5 = f500[k]
        em, lm = f100_ml[k]
        eh, lh = f100_hn[k]
        eo, lo = f100_or[k]
        ids, ys = id_map[k], y_map[k]
        mask = np.array([int(e) in id_to_row for e in ids], dtype=bool)
        rows = [id_to_row[int(e)] for e in ids[mask]]
        X5 = cache_X[rows][:, keep_idx].astype(np.float32)
        pg = gbdt_clf.predict_proba(X5)[:, 1].reshape(-1, 1).astype(np.float32)
        L = np.hstack([l5[mask], lm[mask], lh[mask], lo[mask], pg, X5[:, :30]]).astype(np.float32)
        X = np.hstack([e5[mask], em[mask], eh[mask], eo[mask], L]).astype(np.float32)
        return X, L, ys[mask]

    X_tr, L_tr, y_tr = build("tr")
    X_va, L_va, y_va = build("va")
    X_te, L_te, y_te = build("te")

    print("[3/3] Training MLP + LR + HGB non-linear stack...", flush=True)
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.01, max_iter=1500, class_weight="balanced", random_state=42)),
    ]).fit(X_tr, y_tr)

    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 32), alpha=1.0, max_iter=60,
            early_stopping=True, validation_fraction=0.1, random_state=42,
        )),
    ]).fit(X_tr, y_tr)

    hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=40, l2_regularization=2.0, random_state=42
    ).fit(L_tr, y_tr)

    p_lr_va, p_mlp_va, p_hgb_va = lr.predict_proba(X_va)[:, 1], mlp.predict_proba(X_va)[:, 1], hgb.predict_proba(L_va)[:, 1]
    p_lr_te, p_mlp_te, p_hgb_te = lr.predict_proba(X_te)[:, 1], mlp.predict_proba(X_te)[:, 1], hgb.predict_proba(L_te)[:, 1]

    best_w, best_auc = (0.5, 0.4, 0.1), -1.0
    for w1 in np.linspace(0.1, 0.8, 8):
        for w2 in np.linspace(0.1, 0.8, 8):
            w3 = 1.0 - w1 - w2
            if w3 < 0:
                continue
            pb = w1 * p_lr_va + w2 * p_mlp_va + w3 * p_hgb_va
            auc = compute_classification_metrics(y_va, pb, threshold=0.5)["auroc"]
            if auc > best_auc:
                best_auc, best_w = auc, (float(w1), float(w2), float(w3))

    p_va_b = best_w[0] * p_lr_va + best_w[1] * p_mlp_va + best_w[2] * p_hgb_va
    p_te_b = best_w[0] * p_lr_te + best_w[1] * p_mlp_te + best_w[2] * p_hgb_te
    t96 = find_threshold_for_specificity(y_va, p_va_b, 0.96)
    res96 = compute_classification_metrics(y_te, p_te_b, threshold=t96)

    print(f"Blend weights (LR, MLP, HGB): {[round(x, 2) for x in best_w]} | Val AUROC={best_auc:.4f} | t_spec96={t96:.4f}", flush=True)
    print(f"Fold 10 @Spec96: AUROC={res96['auroc']:.4f} | Acc={res96['accuracy']*100:.2f}% | Sens={res96['sensitivity']*100:.2f}% | Spec={res96['specificity']*100:.2f}% | FPR={(1-res96['specificity'])*100:.2f}%", flush=True)

    ensure_dir("reports/metrics")
    save_json({"weights": best_w, "t_spec96": t96, "fold10_spec96": res96}, Path("reports/metrics/nonlinear_stack_results.json"))


if __name__ == "__main__":
    main()
