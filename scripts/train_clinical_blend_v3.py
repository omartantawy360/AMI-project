"""Clinical Blend v3: Standalone 500 Hz Median-Beat XGBoost + T4 Neural Probability Blend.

Avoids in-sample neural embedding overfitting by:
1. Training a standalone XGBoost strictly on the 53 clinical 500 Hz Median-Beat features
   (Folds 1-8 train, Fold 9 early stopping).
2. Extracting strictly single-scan (zero shortcut) out-of-sample probabilities from the
   3 T4 neural backbones ONLY on Fold 9 (val) and Fold 10 (held-out test).
3. Searching convex simplex blend weights (w1, w2, w3, wc) with wc <= 0.40 strictly on
   Fold 9 mi_vs_all AUROC, then evaluating ONCE on Fold 10 (`ami_vs_norm`, `mi_vs_all`,
   and `cardiac_only` with zero healthy controls).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from xgboost import XGBClassifier

from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.siamese_delta import SiameseDeltaECG
from ami_detection.utils import check_patient_leakage, ensure_dir, save_json, set_seed

from scripts.kaggle_train_siamese_chapman import preload_ptbxl_arrays
from scripts.train_500hz_gpu import ECG500HzResNet
from scripts.train_mega_ensemble_v2 import (
    _build_subset_masks,
    _extract_clinical_matrix,
    _find_spec_threshold,
    _find_youden_threshold,
    _resolve_ptbxl_with_kagglehub,
    _safe_auroc,
)


@torch.no_grad()
def _predict_siamese_aux_probs(
    model: SiameseDeltaECG,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    outs: List[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[start : start + batch_size]).to(device=device, dtype=torch.float32)
        _, aux = model(bx, x_base=None, return_aux=True)
        outs.append(torch.sigmoid(aux.squeeze(1)).cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


@torch.no_grad()
def _predict_resnet_mi_probs(
    model: ECG500HzResNet,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    outs: List[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[start : start + batch_size]).to(device=device, dtype=torch.float32)
        outs.append(torch.sigmoid(model(bx)[:, 0]).cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def _search_simplex_weights(
    y_val: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    pc: np.ndarray,
    step: float = 0.05,
    max_wc: float = 0.40,
) -> Tuple[Tuple[float, float, float, float], float]:
    """Coarse simplex grid search (w1+w2+w3+wc=1, wc<=max_wc) maximizing Fold-9 AUROC."""
    if len(np.unique(y_val)) < 2:
        return (0.30, 0.30, 0.30, 0.10), float("nan")

    best_w = (0.30, 0.30, 0.30, 0.10)
    best_auc = -1.0
    n_steps = int(round(1.0 / step))
    max_c_idx = int(round(max_wc / step))

    for ic in range(0, max_c_idx + 1):
        wc = ic * step
        rem_after_c = n_steps - ic
        for i1 in range(0, rem_after_c + 1):
            w1 = i1 * step
            for i2 in range(0, rem_after_c - i1 + 1):
                i3 = rem_after_c - i1 - i2
                w2 = i2 * step
                w3 = i3 * step
                blend = w1 * p1 + w2 * p2 + w3 * p3 + wc * pc
                auc = float(roc_auc_score(y_val, blend))
                if auc > best_auc:
                    best_auc = auc
                    best_w = (round(w1, 4), round(w2, 4), round(w3, 4), round(wc, 4))

    return best_w, round(best_auc, 6)


def run_clinical_blend_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.output_dir)
    models_dir = ensure_dir(out_root / "models")
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")

    leads_3 = ["I", "II", "V2"]
    leads_4 = ["I", "II", "V2", "V5"]

    print("=" * 72, flush=True)
    print(f"  CLINICAL BLEND v3 (Standalone 53-Feat XGB + T4 Neural) | Device={device}", flush=True)
    print("=" * 72, flush=True)

    # 1. Data & model loading
    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_v3_data")
        ptbxl_dir = mock_dir / "ptbxl"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=500.0, n_samples=5000)
        base_ch = 8
        m1 = SiameseDeltaECG(in_channels=3, seq_len=1000, base_channels=base_ch, dropout=0.0).to(device)
        m2 = SiameseDeltaECG(in_channels=4, seq_len=5000, base_channels=base_ch, dropout=0.0).to(device)
        m3 = ECG500HzResNet(in_channels=3, base_channels=base_ch, dropout=0.0).to(device)
        n_estimators = 30
        early_stop = 10
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)
        base_ch = 32
        m1 = SiameseDeltaECG(in_channels=3, seq_len=1000, base_channels=base_ch, dropout=0.0).to(device)
        m1.load_state_dict(torch.load(args.m1_ckpt, map_location=device, weights_only=False)["model_state_dict"])
        m2 = SiameseDeltaECG(in_channels=4, seq_len=5000, base_channels=base_ch, dropout=0.0).to(device)
        m2.load_state_dict(torch.load(args.m2_ckpt, map_location=device, weights_only=False)["model_state_dict"])
        m3 = ECG500HzResNet(in_channels=3, base_channels=base_ch, dropout=0.0).to(device)
        m3.load_state_dict(torch.load(args.m3_ckpt, map_location=device, weights_only=False)["model_state_dict"])
        n_estimators = 500
        early_stop = 40

    meta_100, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=100)
    meta_500, _ = load_ptbxl_metadata(ptbxl_dir, sampling_rate=500)

    tr_100, va_100, te_100 = get_patient_splits(map_diagnostic_labels(meta_100, scp_df, task="mi_vs_all"))
    tr_500, va_500, te_500 = get_patient_splits(map_diagnostic_labels(meta_500, scp_df, task="mi_vs_all"))

    if args.mock:
        X500_tr, y_tr, pids_tr = preload_ptbxl_arrays(tr_500, ptbxl_dir, 500, 5000, leads_4, "Train-500Hz")
        X500_va, y_va, pids_va = preload_ptbxl_arrays(va_500, ptbxl_dir, 500, 5000, leads_4, "Val-500Hz")
        X500_te, y_te, pids_te = preload_ptbxl_arrays(te_500, ptbxl_dir, 500, 5000, leads_4, "Test-500Hz")
        X100_va = X500_va[:, :3, ::5].copy()
        X100_te = X500_te[:, :3, ::5].copy()
    else:
        # Note: Only load 500 Hz for Train (for clinical XGB); neural inference is ONLY on Val & Test!
        X500_tr, y_tr, pids_tr = preload_ptbxl_arrays(tr_500, ptbxl_dir, 500, 5000, leads_4, "Train-500Hz")
        X500_va, y_va, pids_va = preload_ptbxl_arrays(va_500, ptbxl_dir, 500, 5000, leads_4, "Val-500Hz")
        X500_te, y_te, pids_te = preload_ptbxl_arrays(te_500, ptbxl_dir, 500, 5000, leads_4, "Test-500Hz")
        X100_va, _, _ = preload_ptbxl_arrays(va_100, ptbxl_dir, 100, 1000, leads_3, "Val-100Hz")
        X100_te, _, _ = preload_ptbxl_arrays(te_100, ptbxl_dir, 100, 1000, leads_3, "Test-100Hz")

    check_patient_leakage(train_patients=pids_tr, val_patients=pids_va, test_patients=pids_te)

    # 2. Extract 53 clinical 500 Hz Median-Beat features & fit standalone XGBoost
    print("\n[+] Extracting 500 Hz Median-Beat clinical features...", flush=True)
    C_tr, clin_names = _extract_clinical_matrix(X500_tr, leads_4, "Train")
    C_va, _ = _extract_clinical_matrix(X500_va, leads_4, "Val-F9")
    C_te, _ = _extract_clinical_matrix(X500_te, leads_4, "Test-F10")
    print(f"[+] Clinical matrix shape: train={C_tr.shape}, val={C_va.shape}, test={C_te.shape}", flush=True)

    pos_count = max(1.0, float(np.sum(y_tr == 1)))
    neg_count = max(1.0, float(np.sum(y_tr == 0)))
    xgb_clin = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        min_child_weight=5,
        scale_pos_weight=neg_count / pos_count,
        eval_metric="logloss",
        early_stopping_rounds=early_stop,
        random_state=args.seed,
        n_jobs=-1,
    )
    xgb_clin.fit(C_tr, y_tr.astype(int), eval_set=[(C_va, y_va.astype(int))], verbose=False)
    p_clin_va = xgb_clin.predict_proba(C_va)[:, 1]
    p_clin_te = xgb_clin.predict_proba(C_te)[:, 1]

    # 3. Strictly out-of-sample single-scan neural probabilities on Fold 9 & Fold 10
    print("\n[+] Computing zero-shortcut neural probabilities on Fold 9 & Fold 10...", flush=True)
    p1_va = _predict_siamese_aux_probs(m1, X100_va, device)
    p2_va = _predict_siamese_aux_probs(m2, X500_va, device)
    p3_va = _predict_resnet_mi_probs(m3, X500_va[:, :3, :], device)
    p_nn_va = (p1_va + p2_va + p3_va) / 3.0

    p1_te = _predict_siamese_aux_probs(m1, X100_te, device)
    p2_te = _predict_siamese_aux_probs(m2, X500_te, device)
    p3_te = _predict_resnet_mi_probs(m3, X500_te[:, :3, :], device)
    p_nn_te = (p1_te + p2_te + p3_te) / 3.0

    # 4. Fold-9 simplex weight search (4 bounded params -> zero overfitting)
    best_w, best_val_auc = _search_simplex_weights(y_va, p1_va, p2_va, p3_va, p_clin_va, step=0.05, max_wc=0.40)
    w1, w2, w3, wc = best_w
    p_blend_va = w1 * p1_va + w2 * p2_va + w3 * p3_va + wc * p_clin_va
    p_blend_te = w1 * p1_te + w2 * p2_te + w3 * p3_te + wc * p_clin_te

    print(
        f"[+] Fold-9 optimal simplex weights: M1={w1:.2f}, M2={w2:.2f}, M3={w3:.2f}, Clinical_XGB={wc:.2f} "
        f"(Val AUROC={best_val_auc:.4f} vs NN_only={_safe_auroc(y_va, p_nn_va):.4f})",
        flush=True,
    )

    va_norm_mask, va_cardiac_mask = _build_subset_masks(va_500, scp_df)
    if np.sum(va_norm_mask & (y_va == 0)) > 0:
        thr_fpr4_norm = _find_spec_threshold(y_va[va_norm_mask], p_blend_va[va_norm_mask], min_spec=0.96)
    else:
        thr_fpr4_norm = _find_spec_threshold(y_va, p_blend_va, min_spec=0.96)
    if np.sum(va_cardiac_mask) > 0 and len(np.unique(y_va[va_cardiac_mask])) == 2:
        thr_youden_cardiac = _find_youden_threshold(y_va[va_cardiac_mask], p_blend_va[va_cardiac_mask])
    else:
        thr_youden_cardiac = _find_youden_threshold(y_va, p_blend_va)

    # 5. Evaluate ONCE on Held-Out Fold 10
    te_norm_mask, te_cardiac_mask = _build_subset_masks(te_500, scp_df)
    cohorts = {
        "ami_vs_norm": te_norm_mask,
        "mi_vs_all": np.ones(len(y_te), dtype=bool),
        "cardiac_only": te_cardiac_mask,
    }

    results: Dict[str, Any] = {}
    for cohort_name, mask in cohorts.items():
        if int(mask.sum()) == 0:
            results[cohort_name] = {"n": 0}
            continue
        yc = y_te[mask]
        c_res: Dict[str, Any] = {"n": int(mask.sum())}
        print(f"\n=== {cohort_name} (Fold 10, n={int(mask.sum())}) ===", flush=True)
        for model_name, probs in [
            ("nn_ensemble", p_nn_te[mask]),
            ("clinical_xgb", p_clin_te[mask]),
            ("v3_blend", p_blend_te[mask]),
        ]:
            entry = {
                "at_0_35": compute_classification_metrics(yc, probs, threshold=0.35),
                "at_0_50": compute_classification_metrics(yc, probs, threshold=0.50),
                "at_fpr4_norm": compute_classification_metrics(yc, probs, threshold=thr_fpr4_norm),
                "at_youden_cardiac": compute_classification_metrics(yc, probs, threshold=thr_youden_cardiac),
            }
            c_res[model_name] = entry
            m = entry["at_0_35"]
            print(
                f"  {model_name:14s} | AUROC={m['auroc']:.4f} | Sens@0.35={m['sensitivity']*100:.2f}% "
                f"| Spec@0.35={m['specificity']*100:.2f}% | FPR={(1-m['specificity'])*100:.2f}% | Acc={m['accuracy']*100:.2f}%",
                flush=True,
            )
            if model_name == "v3_blend":
                mf = entry["at_fpr4_norm"]
                my = entry["at_youden_cardiac"]
                print(
                    f"    -> @fpr4_norm ({thr_fpr4_norm:.3f}): Sens={mf['sensitivity']*100:.2f}% | Spec={mf['specificity']*100:.2f}% | FPR={(1-mf['specificity'])*100:.2f}% | Acc={mf['accuracy']*100:.2f}%",
                    flush=True,
                )
                print(
                    f"    -> @youden_card ({thr_youden_cardiac:.3f}): Sens={my['sensitivity']*100:.2f}% | Spec={my['specificity']*100:.2f}% | FPR={(1-my['specificity'])*100:.2f}% | Acc={my['accuracy']*100:.2f}%",
                    flush=True,
                )
        results[cohort_name] = c_res

    artifact_path = models_dir / "clinical_blend_v3.joblib"
    joblib.dump(
        {
            "xgb_clin": xgb_clin,
            "clinical_feature_names": clin_names,
            "simplex_weights": {"m1": w1, "m2": w2, "m3": w3, "clinical_xgb": wc},
            "thresholds": {"fpr4_norm": thr_fpr4_norm, "youden_cardiac": thr_youden_cardiac},
        },
        artifact_path,
    )

    summary = {
        "name": "Clinical Blend v3 (Standalone 53-Feat XGBoost + T4 Neural Simplex Blend)",
        "device": str(device),
        "clinical_feature_count": len(clin_names),
        "xgb_best_iteration": int(getattr(xgb_clin, "best_iteration", n_estimators - 1)),
        "simplex_weights": {"m1": w1, "m2": w2, "m3": w3, "clinical_xgb": wc},
        "val_mi_vs_all_auroc": {
            "nn_ensemble": round(_safe_auroc(y_va, p_nn_va), 6),
            "clinical_xgb": round(_safe_auroc(y_va, p_clin_va), 6),
            "v3_blend": best_val_auc,
        },
        "thresholds": {"fpr4_norm": thr_fpr4_norm, "youden_cardiac": thr_youden_cardiac},
        "artifact_path": str(artifact_path),
        "results": results,
    }
    report_path = metrics_dir / "clinical_blend_v3_metrics.json"
    save_json(summary, report_path)
    print(f"\n[+] Saved artifact: {artifact_path}", flush=True)
    print(f"[+] Saved metrics: {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train standalone 53-feature clinical XGBoost & blend with T4 neural models.")
    parser.add_argument("--mock", action="store_true", help="Run fast offline end-to-end test using synthetic data.")
    parser.add_argument("--ptbxl-dir", type=str, default=None, help="Path to PTB-XL dataset root.")
    parser.add_argument("--m1-ckpt", type=str, default="models/siamese_delta_I_II_V2_100hz_best.pt")
    parser.add_argument("--m2-ckpt", type=str, default="models/siamese_delta_I_II_V2_V5_500hz_best.pt")
    parser.add_argument("--m3-ckpt", type=str, default="models/wearable_3lead_500hz_resnet_best.pt")
    parser.add_argument("--output-dir", type=str, default=".")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    args = build_arg_parser().parse_args()
    run_clinical_blend_pipeline(args)


if __name__ == "__main__":
    main()
