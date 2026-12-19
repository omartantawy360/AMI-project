"""Run Phase 6.5: Hybrid Fusion (1D-CNN Deep Embeddings + 500 Hz Median Beat GBDT).

Evaluates:
1. 12-Lead Hybrid Fusion
2. Wearable 3-Lead (I, II, V2) Hybrid Fusion
3. Smartwatch Single-Lead (I) Hybrid Fusion
"""

import json
from pathlib import Path
import joblib
import numpy as np
import torch

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import build_dataloaders
from ami_detection.evaluate import compute_classification_metrics, evaluate_and_save_report
from ami_detection.hybrid_fusion import HybridFusionClassifier, extract_cnn_embeddings_and_probs
from ami_detection.train_cnn import ECG1DCNN
from ami_detection.utils import ensure_dir, set_seed


def align_features_by_ecg_id(
    target_ids: np.ndarray,
    cache_ids: np.ndarray,
    X_cache: np.ndarray,
) -> np.ndarray:
    id_to_row = {int(eid): idx for idx, eid in enumerate(cache_ids)}
    rows = [id_to_row[int(eid)] for eid in target_ids]
    return X_cache[rows]


def run_fusion_experiment(
    name: str,
    exp_id: str,
    cnn_ckpt_path: str,
    gbdt_model_path: str,
    selected_leads: list[str] | None,
    in_channels: int,
    train_df, val_df, test_df,
    data_dir: Path,
    cache_X: np.ndarray,
    cache_ids: np.ndarray,
):
    dev = torch.device("cpu")
    train_loader, val_loader, test_loader = build_dataloaders(
        train_df, val_df, test_df, data_dir,
        batch_size=64, num_workers=0, sampling_rate=100,
        expected_channels=12, target_samples=1000,
        selected_leads=selected_leads,
    )

    model = ECG1DCNN(in_channels=in_channels, seq_len=1000, base_channels=32).to(dev)
    ckpt = torch.load(cnn_ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    emb_tr, p_cnn_tr, y_tr, ids_tr = extract_cnn_embeddings_and_probs(model, train_loader, dev)
    emb_va, p_cnn_va, y_va, ids_va = extract_cnn_embeddings_and_probs(model, val_loader, dev)
    emb_te, p_cnn_te, y_te, ids_te = extract_cnn_embeddings_and_probs(model, test_loader, dev)

    gbdt_bundle = joblib.load(gbdt_model_path)
    gbdt_clf = gbdt_bundle["model"]
    keep_idx = gbdt_bundle["keep_idx"]

    X_500_tr = align_features_by_ecg_id(ids_tr, cache_ids, cache_X)[:, keep_idx]
    X_500_va = align_features_by_ecg_id(ids_va, cache_ids, cache_X)[:, keep_idx]
    X_500_te = align_features_by_ecg_id(ids_te, cache_ids, cache_X)[:, keep_idx]

    p_gbdt_tr = gbdt_clf.predict_proba(X_500_tr)[:, 1]
    p_gbdt_va = gbdt_clf.predict_proba(X_500_va)[:, 1]
    p_gbdt_te = gbdt_clf.predict_proba(X_500_te)[:, 1]

    X_fus_tr = HybridFusionClassifier.build_fusion_matrix(emb_tr, p_cnn_tr, X_500_tr, p_gbdt_tr)
    X_fus_va = HybridFusionClassifier.build_fusion_matrix(emb_va, p_cnn_va, X_500_va, p_gbdt_va)
    X_fus_te = HybridFusionClassifier.build_fusion_matrix(emb_te, p_cnn_te, X_500_te, p_gbdt_te)

    # Tune regularization C on Validation Fold 9 only
    best_c = 0.01
    best_auroc = -1.0
    for c_val in [0.001, 0.01, 0.05, 0.1, 1.0]:
        fusion = HybridFusionClassifier(c_reg=c_val, random_state=42).fit(X_fus_tr, y_tr)
        val_prob = fusion.predict_proba(X_fus_va)
        val_m = compute_classification_metrics(y_va, val_prob, threshold=0.50)
        if val_m["auroc"] > best_auroc:
            best_auroc = val_m["auroc"]
            best_c = c_val

    best_fusion = HybridFusionClassifier(c_reg=best_c, random_state=42).fit(X_fus_tr, y_tr)
    y_prob_fus = best_fusion.predict_proba(X_fus_te)

    # Also compute Weighted Ensemble Blend (tuned on Val Fold 9)
    best_w = 0.5
    best_blend_auroc = -1.0
    for w in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        val_blend = w * p_cnn_va + (1.0 - w) * p_gbdt_va
        m_b = compute_classification_metrics(y_va, val_blend, threshold=0.50)
        if m_b["auroc"] > best_blend_auroc:
            best_blend_auroc = m_b["auroc"]
            best_w = w
    y_prob_blend = best_w * p_cnn_te + (1.0 - best_w) * p_gbdt_te

    m_cnn = compute_classification_metrics(y_te, p_cnn_te, threshold=0.50)
    m_gbdt = compute_classification_metrics(y_te, p_gbdt_te, threshold=0.50)
    m_fus_05 = evaluate_and_save_report(
        y_true=y_te, y_prob=y_prob_fus, experiment_name=exp_id,
        metrics_dir="reports/metrics", figures_dir="reports/figures", threshold=0.50,
    )
    m_fus_03 = compute_classification_metrics(y_te, y_prob_fus, threshold=0.30)
    m_blend_05 = compute_classification_metrics(y_te, y_prob_blend, threshold=0.50)
    m_blend_03 = compute_classification_metrics(y_te, y_prob_blend, threshold=0.30)

    joblib.dump(best_fusion, ensure_dir("models") / f"{exp_id}.joblib")

    print(f"\n[{name}] (Tuned C={best_c}, Blend w_cnn={best_w})")
    print(f"  CNN-Only   : AUROC={m_cnn['auroc']:.4f} | Sens(0.5)={m_cnn['sensitivity']*100:.1f}% | Spec(0.5)={m_cnn['specificity']*100:.1f}%")
    print(f"  GBDT-500Hz : AUROC={m_gbdt['auroc']:.4f} | Sens(0.5)={m_gbdt['sensitivity']*100:.1f}% | Spec(0.5)={m_gbdt['specificity']*100:.1f}%")
    print(f"  Meta-Fusion: AUROC={m_fus_05['auroc']:.4f} | Sens(0.5)={m_fus_05['sensitivity']*100:.1f}% | Spec(0.5)={m_fus_05['specificity']*100:.1f}% | Sens(0.3)={m_fus_03['sensitivity']*100:.1f}%")
    print(f"  Prob-Blend : AUROC={m_blend_05['auroc']:.4f} | Sens(0.5)={m_blend_05['sensitivity']*100:.1f}% | Spec(0.5)={m_blend_05['specificity']*100:.1f}% | Sens(0.3)={m_blend_03['sensitivity']*100:.1f}%")

    return {
        "cnn_only": m_cnn,
        "gbdt_500hz": m_gbdt,
        "meta_fusion_050": m_fus_05,
        "meta_fusion_030": m_fus_03,
        "prob_blend_050": m_blend_05,
        "prob_blend_030": m_blend_03,
        "best_c": best_c,
        "best_w_cnn": best_w,
    }


def main():
    set_seed(42)
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)

    print("=" * 75)
    print("  PHASE 6.5: HYBRID FUSION (1D-CNN EMBEDDINGS + 500Hz J-POINT GBDT)")
    print("=" * 75)

    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=100)
    labeled_df = map_diagnostic_labels(
        metadata_df, scp_df, task=config.labeling.task, min_confidence=config.labeling.min_confidence
    )
    train_df, val_df, test_df = get_patient_splits(labeled_df)

    cache = np.load("data/processed/ptbxl_500hz_median_features.npz", allow_pickle=True)
    cache_X, cache_ids = cache["X"], cache["ecg_ids"]

    results = {}
    results["12lead"] = run_fusion_experiment(
        "12-Lead Hospital", "hybrid_12lead",
        "models/cnn_1d_ptbxl_best.pt", "models/gbdt_500hz_12lead.joblib",
        None, 12, train_df, val_df, test_df, data_dir, cache_X, cache_ids,
    )
    results["3lead"] = run_fusion_experiment(
        "Wearable 3-Lead (I, II, V2)", "hybrid_3lead",
        "models/wearable_reduced_3lead_best.pt", "models/gbdt_500hz_3lead.joblib",
        ["I", "II", "V2"], 3, train_df, val_df, test_df, data_dir, cache_X, cache_ids,
    )
    results["lead1"] = run_fusion_experiment(
        "Smartwatch Lead I", "hybrid_lead1",
        "models/wearable_lead_I_best.pt", "models/gbdt_500hz_lead1.joblib",
        ["I"], 1, train_df, val_df, test_df, data_dir, cache_X, cache_ids,
    )

    with open("reports/metrics/phase6_5_hybrid_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n[+] Phase 6.5 Hybrid Fusion summary saved to reports/metrics/phase6_5_hybrid_summary.json")


if __name__ == "__main__":
    main()

