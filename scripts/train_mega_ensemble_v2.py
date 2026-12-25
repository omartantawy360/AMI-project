"""Mega-Ensemble v2: 3 T4 Neural Backbones + 500 Hz Median-Beat Clinical Features.

Combines strictly single-scan (zero shortcut) representations across PTB-XL splits:
1. M1: SiameseDeltaECG 3-Lead (I, II, V2) @ 100 Hz -> 256-dim emb + 1-dim aux logit
2. M2: SiameseDeltaECG 4-Lead (I, II, V2, V5) @ 500 Hz -> 256-dim emb + 1-dim aux logit
3. M3: ECG500HzResNet 3-Lead (I, II, V2) @ 500 Hz -> 192-dim emb + 5-dim class logits
4. Clinical: 500 Hz 4-Lead Median-Beat features (J-point, ST40/60/80, ST slope/area,
   QRS energy, T/R ratio, RR variability -> 53 features)

Trains regularized LogisticRegression + XGBoost meta-learners strictly on Folds 1-8,
tunes blend weight & thresholds strictly on Fold 9, and evaluates once on Fold 10
(`ami_vs_norm`, `mi_vs_all`, and `cardiac_only` with zero healthy controls).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
from xgboost import XGBClassifier

from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.median_beat import extract_median_beat_features
from ami_detection.siamese_delta import SiameseDeltaECG
from ami_detection.utils import check_patient_leakage, ensure_dir, save_json, set_seed

from scripts.kaggle_train_siamese_chapman import preload_ptbxl_arrays, resolve_ptbxl_dir
from scripts.train_500hz_gpu import ECG500HzResNet


def _build_subset_masks(df: pd.DataFrame, scp_df: pd.DataFrame, min_confidence: float = 50.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for (ami_vs_norm, cardiac_only) aligned to df rows."""
    diag_map = scp_df["diagnostic_class"].dropna().to_dict()
    is_norm_or_mi: List[bool] = []
    is_cardiac_only: List[bool] = []
    for _, row in df.iterrows():
        cls = {
            diag_map[c]
            for c, conf in row["scp_codes"].items()
            if conf >= min_confidence and c in diag_map
        }
        has_mi = "MI" in cls
        is_norm_or_mi.append(has_mi or ("NORM" in cls))
        is_cardiac_only.append(has_mi or bool(cls & {"STTC", "CD", "HYP"}))
    return np.array(is_norm_or_mi, dtype=bool), np.array(is_cardiac_only, dtype=bool)


@torch.no_grad()
def _extract_siamese_features(
    model: SiameseDeltaECG,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract (emb, aux_logit) strictly single-scan (zero shortcut)."""
    model.eval()
    chunks: List[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[start : start + batch_size]).to(device=device, dtype=torch.float32)
        emb = model.encode(bx)
        aux = model.single_head(emb)
        chunks.append(torch.cat([emb, aux], dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.no_grad()
def _extract_resnet_features(
    model: ECG500HzResNet,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract (192-dim pooled emb, 5-dim multi-class logits) from ECG500HzResNet."""
    model.eval()
    chunks: List[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[start : start + batch_size]).to(device=device, dtype=torch.float32)
        h = model.layer4(model.layer3(model.layer2(model.layer1(model.stem(bx)))))
        pooled = model.pool(h).squeeze(-1)
        logits = model.head(pooled)
        chunks.append(torch.cat([pooled, logits], dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _extract_clinical_matrix(
    X_500hz_4lead: np.ndarray,
    lead_names: List[str],
    label: str,
) -> Tuple[np.ndarray, List[str]]:
    """Extract 500 Hz Median-Beat clinical J-point/ST/QRS/T/RR features per record."""
    n = len(X_500hz_4lead)
    feat_names: Optional[List[str]] = None
    rows: List[np.ndarray] = []
    for i in range(n):
        d = extract_median_beat_features(X_500hz_4lead[i], fs=500.0, lead_names=lead_names)
        if feat_names is None:
            feat_names = list(d.keys())
        rows.append(np.array([d[k] for k in feat_names], dtype=np.float32))
        if (i + 1) % 4000 == 0 or (i + 1) == n:
            print(f"  [{label}-Clinical] Extracted {i + 1}/{n} median-beat feature rows", flush=True)
    mat = np.stack(rows, axis=0)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return mat, feat_names or []


def _find_spec_threshold(y_true: np.ndarray, probs: np.ndarray, min_spec: float = 0.96) -> float:
    neg_probs = np.sort(probs[y_true == 0])
    if len(neg_probs) == 0:
        return 0.50
    idx = min(len(neg_probs) - 1, int(np.ceil(min_spec * len(neg_probs))))
    return round(float(neg_probs[idx]), 4)


def _find_youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_j = 0.50, -1.0
    for t in np.linspace(0.10, 0.85, 151):
        m = compute_classification_metrics(y_true, probs, threshold=float(t))
        j = m["sensitivity"] + m["specificity"] - 1.0
        if j > best_j:
            best_j = j
            best_t = float(t)
    return round(best_t, 4)


def _resolve_ptbxl_with_kagglehub(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit)
    cache_root = Path("/root/.cache/kagglehub/datasets/khyeh0719/ptb-xl-dataset")
    if cache_root.exists():
        found = list(cache_root.rglob("ptbxl_database.csv"))
        if found:
            return found[0].parent
    return resolve_ptbxl_dir(None)


def _safe_auroc(y_true: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, probs))


def run_mega_ensemble_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.output_dir)
    models_dir = ensure_dir(out_root / "models")
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")

    leads_3 = ["I", "II", "V2"]
    leads_4 = ["I", "II", "V2", "V5"]

    print("=" * 72, flush=True)
    print(f"  MEGA-ENSEMBLE v2 (3 Backbones + 500 Hz Median-Beat) | Device={device}", flush=True)
    print("=" * 72, flush=True)

    # 1. Data setup
    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_mega_data")
        ptbxl_dir = mock_dir / "ptbxl"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=500.0, n_samples=5000)
        base_ch = 8
        m1 = SiameseDeltaECG(in_channels=3, seq_len=1000, base_channels=base_ch, dropout=0.0).to(device)
        m2 = SiameseDeltaECG(in_channels=4, seq_len=5000, base_channels=base_ch, dropout=0.0).to(device)
        m3 = ECG500HzResNet(in_channels=3, base_channels=base_ch, dropout=0.0).to(device)
        n_estimators = 20
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)
        base_ch = 32
        m1 = SiameseDeltaECG(in_channels=3, seq_len=1000, base_channels=base_ch, dropout=0.0).to(device)
        m1.load_state_dict(torch.load(args.m1_ckpt, map_location=device, weights_only=False)["model_state_dict"])
        m2 = SiameseDeltaECG(in_channels=4, seq_len=5000, base_channels=base_ch, dropout=0.0).to(device)
        m2.load_state_dict(torch.load(args.m2_ckpt, map_location=device, weights_only=False)["model_state_dict"])
        m3 = ECG500HzResNet(in_channels=3, base_channels=base_ch, dropout=0.0).to(device)
        m3.load_state_dict(torch.load(args.m3_ckpt, map_location=device, weights_only=False)["model_state_dict"])
        n_estimators = 400

    meta_100, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=100)
    meta_500, _ = load_ptbxl_metadata(ptbxl_dir, sampling_rate=500)

    tr_100, va_100, te_100 = get_patient_splits(map_diagnostic_labels(meta_100, scp_df, task="mi_vs_all"))
    tr_500, va_500, te_500 = get_patient_splits(map_diagnostic_labels(meta_500, scp_df, task="mi_vs_all"))

    if args.mock:
        # In mock mode, reuse the synthetic 500 Hz files resampled to 100 Hz length by using stride 5
        def _load_pair(df500: pd.DataFrame, lbl: str):
            X500, y, pids = preload_ptbxl_arrays(df500, ptbxl_dir, 500, 5000, leads_4, lbl)
            X100 = X500[:, :3, ::5].copy()
            return X100, X500, y, pids

        X100_tr, X500_tr, y_tr, pids_tr = _load_pair(tr_500, "Train")
        X100_va, X500_va, y_va, pids_va = _load_pair(va_500, "Val-F9")
        X100_te, X500_te, y_te, pids_te = _load_pair(te_500, "Test-F10")
    else:
        X100_tr, y_tr, pids_tr = preload_ptbxl_arrays(tr_100, ptbxl_dir, 100, 1000, leads_3, "Train-100Hz")
        X100_va, y_va, pids_va = preload_ptbxl_arrays(va_100, ptbxl_dir, 100, 1000, leads_3, "Val-100Hz")
        X100_te, y_te, pids_te = preload_ptbxl_arrays(te_100, ptbxl_dir, 100, 1000, leads_3, "Test-100Hz")

        X500_tr, _, _ = preload_ptbxl_arrays(tr_500, ptbxl_dir, 500, 5000, leads_4, "Train-500Hz")
        X500_va, _, _ = preload_ptbxl_arrays(va_500, ptbxl_dir, 500, 5000, leads_4, "Val-500Hz")
        X500_te, _, _ = preload_ptbxl_arrays(te_500, ptbxl_dir, 500, 5000, leads_4, "Test-500Hz")

    check_patient_leakage(train_patients=pids_tr, val_patients=pids_va, test_patients=pids_te)

    # 2. Extract neural embeddings + logits + clinical median-beat features
    def _build_features(X100: np.ndarray, X500: np.ndarray, label: str) -> Tuple[np.ndarray, List[str]]:
        f_m1 = _extract_siamese_features(m1, X100, device)
        f_m2 = _extract_siamese_features(m2, X500, device)
        f_m3 = _extract_resnet_features(m3, X500[:, :3, :], device)
        f_clin, clin_names = _extract_clinical_matrix(X500, leads_4, label)
        fused = np.concatenate([f_m1, f_m2, f_m3, f_clin], axis=1)
        return np.nan_to_num(fused, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), clin_names

    print("\n[+] Extracting zero-shortcut features for Train / Val / Test...", flush=True)
    F_tr, clin_names = _build_features(X100_tr, X500_tr, "Train")
    F_va, _ = _build_features(X100_va, X500_va, "Val-F9")
    F_te, _ = _build_features(X100_te, X500_te, "Test-F10")
    print(f"[+] Fused feature matrix shape: train={F_tr.shape}, val={F_va.shape}, test={F_te.shape} ({len(clin_names)} clinical)", flush=True)

    # 3. Fit meta-learners strictly on Folds 1-8
    lr_meta = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=args.seed)),
        ]
    )
    lr_meta.fit(F_tr, y_tr.astype(int))

    pos_count = max(1.0, float(np.sum(y_tr == 1)))
    neg_count = max(1.0, float(np.sum(y_tr == 0)))
    xgb_meta = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=5.0,
        min_child_weight=5,
        scale_pos_weight=neg_count / pos_count,
        eval_metric="logloss",
        random_state=args.seed,
        n_jobs=-1,
    )
    xgb_meta.fit(F_tr, y_tr.astype(int))

    # 4. Tune blend weight & thresholds strictly on Validation Fold 9
    p_lr_va = lr_meta.predict_proba(F_va)[:, 1]
    p_xgb_va = xgb_meta.predict_proba(F_va)[:, 1]

    best_w = 0.5
    best_val_auc = -1.0
    for w in np.linspace(0.0, 1.0, 21):
        p_b = w * p_lr_va + (1.0 - w) * p_xgb_va
        auc = _safe_auroc(y_va, p_b)
        if np.isfinite(auc) and auc > best_val_auc:
            best_val_auc = auc
            best_w = float(w)
    p_blend_va = best_w * p_lr_va + (1.0 - best_w) * p_xgb_va

    va_norm_mask, _ = _build_subset_masks(va_500, scp_df)
    if np.sum(va_norm_mask & (y_va == 0)) > 0:
        thr_spec96 = _find_spec_threshold(y_va[va_norm_mask], p_blend_va[va_norm_mask], min_spec=0.96)
    else:
        thr_spec96 = _find_spec_threshold(y_va, p_blend_va, min_spec=0.96)
    thr_youden = _find_youden_threshold(y_va, p_blend_va)

    # 5. Evaluate once on Held-Out Fold 10 across all 3 cohorts
    p_lr_te = lr_meta.predict_proba(F_te)[:, 1]
    p_xgb_te = xgb_meta.predict_proba(F_te)[:, 1]
    p_blend_te = best_w * p_lr_te + (1.0 - best_w) * p_xgb_te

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
        for model_name, probs in [("lr_meta", p_lr_te[mask]), ("xgb_meta", p_xgb_te[mask]), ("mega_blend", p_blend_te[mask])]:
            entry: Dict[str, Any] = {}
            for t_name, thr in [("at_0_50", 0.50), ("at_0_35", 0.35), ("at_spec96", thr_spec96), ("at_youden", thr_youden)]:
                entry[t_name] = compute_classification_metrics(yc, probs, threshold=thr)
            c_res[model_name] = entry
            m = entry["at_0_35"]
            print(
                f"  {model_name:12s} | AUROC={m['auroc']:.4f} | Sens@0.35={m['sensitivity']*100:.2f}% "
                f"| Spec@0.35={m['specificity']*100:.2f}% | FPR={(1-m['specificity'])*100:.2f}% | Acc={m['accuracy']*100:.2f}%",
                flush=True,
            )
        results[cohort_name] = c_res

    stack_path = models_dir / "mega_ensemble_v2_stack.joblib"
    joblib.dump(
        {
            "lr_meta": lr_meta,
            "xgb_meta": xgb_meta,
            "blend_weight_lr": best_w,
            "clinical_feature_names": clin_names,
            "thresholds": {"spec96": thr_spec96, "youden": thr_youden},
            "feature_dim": int(F_tr.shape[1]),
        },
        stack_path,
    )

    summary = {
        "name": "Mega-Ensemble v2 (3 Backbones + 500 Hz Median-Beat Clinical Features)",
        "device": str(device),
        "feature_dim": int(F_tr.shape[1]),
        "clinical_feature_count": len(clin_names),
        "blend_weight_lr": round(best_w, 4),
        "val_best_auroc": round(best_val_auc, 4),
        "thresholds": {"spec96": thr_spec96, "youden": thr_youden},
        "stack_path": str(stack_path),
        "results": results,
    }
    report_path = metrics_dir / "mega_ensemble_v2_metrics.json"
    save_json(summary, report_path)
    print(f"\n[+] Saved stack: {stack_path}", flush=True)
    print(f"[+] Saved metrics: {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Mega-Ensemble v2 (3 T4 backbones + 500 Hz Median-Beat features).")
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
    run_mega_ensemble_pipeline(args)


if __name__ == "__main__":
    main()
