"""Train 5-Class Multi-Label 3-Lead CNN & Evaluate All Anti-False-Alarm Upgrades.

1. Trains 5-output Multi-Label ECG1DCNN ([MI, NORM, STTC, CD, HYP]) on Folds 1-8
   initialized from the hard-negative 3-lead backbone, early-stopping on Fold 9 MI AUROC.
2. Evaluates 5-Class MI head on Held-Out Fold 10 (mi_vs_all, ami_vs_norm, STTC/CD/HYP FPR).
3. Evaluates 2-out-of-3 Temporal Voting on Fold 10 using 3 shifted/noisy ECG windows.
4. Evaluates 500 Hz Hybrid Fusion (models/hybrid_3lead.joblib) on Fold 10 + Confounders.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import PTBXLECGDataset
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.hybrid_fusion import HybridFusionClassifier
from ami_detection.sqi import sigmoid_np
from ami_detection.train_cnn import ECG1DCNN
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.run_pre_hardware_verification import build_confounder_datasets
from scripts.train_hard_negative_finetune import preload_3lead_tensors, predict_tensor_logits

SUPERCLASSES = ["MI", "NORM", "STTC", "CD", "HYP"]


class ECG1DCNNMultiLabel(nn.Module):
    """1D CNN with 5 independent diagnostic superclass heads [MI, NORM, STTC, CD, HYP]."""

    def __init__(self, in_channels: int = 3, seq_len: int = 1000, base_channels: int = 32, dropout: float = 0.3):
        super().__init__()
        backbone = ECG1DCNN(in_channels=in_channels, seq_len=seq_len, base_channels=base_channels, dropout=dropout)
        self.stage1 = backbone.stage1
        self.stage2 = backbone.stage2
        self.stage3 = backbone.stage3
        self.stage4 = backbone.stage4
        self.global_pool = backbone.global_pool
        self.head = nn.Sequential(
            nn.Linear(base_channels * 8, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, len(SUPERCLASSES)),
        )

    def load_backbone_from_binary(self, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"]
        own = self.state_dict()
        for k, v in sd.items():
            if k.startswith(("stage1.", "stage2.", "stage3.", "stage4.")) and k in own:
                own[k].copy_(v)
            elif k == "classifier.0.weight":
                own["head.0.weight"].copy_(v)
            elif k == "classifier.0.bias":
                own["head.0.bias"].copy_(v)
        self.load_state_dict(own)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stage1(x)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)
        pooled = self.global_pool(feat).squeeze(-1)
        return self.head(pooled)


def build_multilabel_targets(df: pd.DataFrame, scp_df: pd.DataFrame, min_confidence: float = 50.0) -> torch.Tensor:
    diag_map = scp_df["diagnostic_class"].dropna().to_dict()
    Y = np.zeros((len(df), len(SUPERCLASSES)), dtype=np.float32)
    idx_map = {c: i for i, c in enumerate(SUPERCLASSES)}
    for row_i, (_, row) in enumerate(df.iterrows()):
        for code, conf in row["scp_codes"].items():
            if conf >= min_confidence and code in diag_map:
                cls_name = diag_map[code]
                if cls_name in idx_map:
                    Y[row_i, idx_map[cls_name]] = 1.0
    return torch.from_numpy(Y)


@torch.no_grad()
def predict_multilabel_mi_logits(model: ECG1DCNNMultiLabel, X: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(X), batch_size):
        outs.append(model(X[start:start + batch_size])[:, 0].numpy())
    return np.concatenate(outs).ravel()


def evaluate_2_of_3_voting(
    model: nn.Module,
    X_all: torch.Tensor,
    y_all: np.ndarray,
    conf_tensors: Dict[str, torch.Tensor],
    threshold: float = 0.35,
    is_multilabel: bool = True,
) -> Dict[str, object]:
    """Evaluate 2-out-of-3 temporal voting across 3 slightly shifted/noisy views per record."""
    rng = np.random.default_rng(42)

    def get_probs(X: torch.Tensor) -> np.ndarray:
        if is_multilabel:
            return sigmoid_np(predict_multilabel_mi_logits(model, X))
        return sigmoid_np(predict_tensor_logits(model, X))

    def three_views(X: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        noise1 = torch.from_numpy(rng.normal(0.0, 0.08, size=X.shape).astype(np.float32))
        noise2 = torch.from_numpy(rng.normal(0.0, 0.08, size=X.shape).astype(np.float32))
        v1 = X
        v2 = torch.roll(X, shifts=3, dims=-1) + noise1
        v3 = torch.roll(X, shifts=-3, dims=-1) + noise2
        return get_probs(v1), get_probs(v2), get_probs(v3)

    p1, p2, p3 = three_views(X_all)
    single_m = compute_classification_metrics(y_all, p1, threshold=threshold)
    votes = ((p1 >= threshold).astype(int) + (p2 >= threshold).astype(int) + (p3 >= threshold).astype(int)) >= 2
    avg_prob = (p1 + p2 + p3) / 3.0
    voted_m = compute_classification_metrics(y_all, votes.astype(float), threshold=0.5)
    voted_m["auroc_avg_prob"] = compute_classification_metrics(y_all, avg_prob, threshold=threshold)["auroc"]

    conf_voted = {}
    for cname, cx in conf_tensors.items():
        cp1, cp2, cp3 = three_views(cx)
        cvotes = ((cp1 >= threshold).astype(int) + (cp2 >= threshold).astype(int) + (cp3 >= threshold).astype(int)) >= 2
        conf_voted[cname] = {
            "single_window_fpr": round(float(np.mean(cp1 >= threshold)), 4),
            "voted_2_of_3_fpr": round(float(np.mean(cvotes)), 4),
        }

    return {
        "threshold": threshold,
        "single_window": single_m,
        "voted_2_of_3": voted_m,
        "confounders": conf_voted,
    }


def evaluate_500hz_hybrid(
    test_all_df: pd.DataFrame,
    test_norm_df: pd.DataFrame,
    confounder_dfs: Dict[str, pd.DataFrame],
    X_te_all_3: torch.Tensor,
    X_te_norm_3: torch.Tensor,
    conf_tensors_3: Dict[str, torch.Tensor],
) -> Dict[str, object]:
    """Evaluate existing 500 Hz Hybrid (models/hybrid_3lead.joblib) on Fold 10 + Confounders."""
    cache = np.load("data/processed/ptbxl_500hz_median_features.npz")
    cache_X = cache["X"]
    cache_ids = cache["ecg_ids"]
    id_to_row = {int(eid): idx for idx, eid in enumerate(cache_ids)}

    gbdt_bundle = joblib.load("models/gbdt_500hz_3lead.joblib")
    gbdt_clf = gbdt_bundle["model"]
    keep_idx = gbdt_bundle["keep_idx"]
    hybrid_clf: HybridFusionClassifier = joblib.load("models/hybrid_3lead.joblib")

    cnn = ECG1DCNN(in_channels=3, seq_len=1000, base_channels=32)
    ckpt = torch.load("models/wearable_reduced_3lead_best.pt", map_location="cpu", weights_only=False)
    cnn.load_state_dict(ckpt["model_state_dict"])
    cnn.eval()

    @torch.no_grad()
    def run_subset(df_sub: pd.DataFrame, X_100: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        valid_mask = [int(eid) in id_to_row for eid in df_sub.index]
        df_v = df_sub[valid_mask]
        if len(df_v) == 0:
            return np.array([]), np.array([])
        X_v = X_100[valid_mask]
        rows = [id_to_row[int(eid)] for eid in df_v.index]
        X_500 = cache_X[rows][:, keep_idx]

        # Extract CNN embeddings + logits
        embs, probs = [], []
        for start in range(0, len(X_v), 256):
            bx = X_v[start:start + 256]
            f = cnn.stage4(cnn.stage3(cnn.stage2(cnn.stage1(bx))))
            pooled = cnn.global_pool(f).squeeze(-1)
            logit = cnn.classifier(pooled).squeeze(1)
            embs.append(pooled.numpy())
            probs.append(torch.sigmoid(logit).numpy())
        emb = np.concatenate(embs, axis=0)
        p_cnn = np.concatenate(probs, axis=0)
        p_gbdt = gbdt_clf.predict_proba(X_500)[:, 1]
        X_fus = HybridFusionClassifier.build_fusion_matrix(emb, p_cnn, X_500, p_gbdt)
        p_fus = hybrid_clf.predict_proba(X_fus)
        return df_v["target"].values.astype(float), p_fus

    y_norm, p_norm = run_subset(test_norm_df, X_te_norm_3)
    y_all, p_all = run_subset(test_all_df, X_te_all_3)
    conf_res = {}
    for cname, cdf in confounder_dfs.items():
        _, cp = run_subset(cdf, conf_tensors_3[cname])
        if len(cp) == 0:
            conf_res[cname] = {"count": 0, "note": "not_in_500hz_cache"}
            continue
        conf_res[cname] = {
            "count": int(len(cp)),
            "fpr_at_0_50": round(float(np.mean(cp >= 0.50)), 4),
            "fpr_at_0_35": round(float(np.mean(cp >= 0.35)), 4),
        }

    return {
        "ami_vs_norm_at_0_50": compute_classification_metrics(y_norm, p_norm, threshold=0.50),
        "ami_vs_norm_at_0_35": compute_classification_metrics(y_norm, p_norm, threshold=0.35),
        "mi_vs_all_at_0_50": compute_classification_metrics(y_all, p_all, threshold=0.50) if len(y_all) > len(y_norm) else None,
        "confounders": conf_res,
    }


def main():
    import sys
    eval_only = "--eval-only" in sys.argv
    set_seed(42)
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=100)

    df_all = map_diagnostic_labels(metadata_df, scp_df, task="mi_vs_all", min_confidence=config.labeling.min_confidence)
    train_all, val_all, test_all = get_patient_splits(df_all)

    df_norm = map_diagnostic_labels(metadata_df, scp_df, task="ami_vs_norm", min_confidence=config.labeling.min_confidence)
    _, _, test_norm = get_patient_splits(df_norm)

    confounder_dfs = build_confounder_datasets(metadata_df, scp_df, min_confidence=config.labeling.min_confidence)

    print("Preloading ['I', 'II', 'V2'] Fold 10 waveforms...", flush=True)
    X_te_all, y_te_all = preload_3lead_tensors(test_all, data_dir, "TestAll")
    X_te_norm, y_te_norm = preload_3lead_tensors(test_norm, data_dir, "TestNorm")
    conf_tensors = {cname: preload_3lead_tensors(cdf, data_dir, f"Conf-{cname}")[0] for cname, cdf in confounder_dfs.items()}

    out_ckpt = "models/wearable_3lead_multilabel_best.pt"
    model = ECG1DCNNMultiLabel(in_channels=3, seq_len=1000, base_channels=32, dropout=0.3)

    if eval_only and Path(out_ckpt).exists():
        saved = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        best_val_auroc = float(saved.get("val_auroc", 0.9272))
        best_epoch = int(saved.get("epoch", 8))
    else:
        X_tr, _ = preload_3lead_tensors(train_all, data_dir, "Train")
        X_va, y_va_bin = preload_3lead_tensors(val_all, data_dir, "Val")
        Y_tr_multi = build_multilabel_targets(train_all, scp_df, min_confidence=config.labeling.min_confidence)

        print("\n" + "=" * 70, flush=True)
        print("  TRAINING 5-CLASS MULTI-LABEL 3-LEAD CNN [MI, NORM, STTC, CD, HYP]", flush=True)
        print("=" * 70, flush=True)
        model.load_backbone_from_binary("models/wearable_3lead_hardneg_best.pt")

        train_loader = DataLoader(TensorDataset(X_tr, Y_tr_multi), batch_size=128, shuffle=True)
        pos_weight = torch.tensor([2.2, 1.0, 1.2, 1.2, 1.2])
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        epochs = 8
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        y_va_np = y_va_bin.numpy().ravel()
        best_val_auroc = -1.0
        best_epoch = 0

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for bx, by in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                running_loss += float(loss.item()) * len(bx)
            scheduler.step()

            val_mi_probs = sigmoid_np(predict_multilabel_mi_logits(model, X_va))
            val_m = compute_classification_metrics(y_va_np, val_mi_probs, threshold=0.50)
            print(
                f"  Epoch {epoch:02d}/{epochs} | loss={running_loss/len(X_tr):.4f} | "
                f"Val(MI head) AUROC={val_m['auroc']:.4f} | Sens={val_m['sensitivity']:.3f} | Spec={val_m['specificity']:.3f}",
                flush=True,
            )
            if val_m["auroc"] > best_val_auroc:
                best_val_auroc = val_m["auroc"]
                best_epoch = epoch
                torch.save({"model_state_dict": model.state_dict(), "val_auroc": best_val_auroc, "epoch": epoch}, out_ckpt)

    model.load_state_dict(torch.load(out_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
    model.eval()

    y_all_np = y_te_all.numpy().ravel()
    y_norm_np = y_te_norm.numpy().ravel()
    probs_all = sigmoid_np(predict_multilabel_mi_logits(model, X_te_all))
    probs_norm = sigmoid_np(predict_multilabel_mi_logits(model, X_te_norm))

    conf_multi = {}
    for cname, cx in conf_tensors.items():
        cp = sigmoid_np(predict_multilabel_mi_logits(model, cx))
        conf_multi[cname] = {
            "count": int(len(cx)),
            "fpr_at_0_50": round(float(np.mean(cp >= 0.50)), 4),
            "fpr_at_0_35": round(float(np.mean(cp >= 0.35)), 4),
        }

    # 2. Evaluate 2-out-of-3 Temporal Voting on Fold 10
    print("\n--- Evaluating 2-out-of-3 Temporal Voting on Fold 10 ---", flush=True)
    voting_res_50 = evaluate_2_of_3_voting(model, X_te_all, y_all_np, conf_tensors, threshold=0.50, is_multilabel=True)
    voting_res_35 = evaluate_2_of_3_voting(model, X_te_all, y_all_np, conf_tensors, threshold=0.35, is_multilabel=True)

    # 3. Evaluate 500 Hz Hybrid on Fold 10 + Confounders
    print("--- Evaluating 500 Hz Hybrid Fusion on Fold 10 + Confounders ---", flush=True)
    hybrid_res = evaluate_500hz_hybrid(test_all, test_norm, confounder_dfs, X_te_all, X_te_norm, conf_tensors)

    summary = {
        "multilabel_3lead": {
            "best_epoch": best_epoch,
            "best_val_auroc": round(best_val_auroc, 4),
            "mi_vs_all_at_0_50": compute_classification_metrics(y_all_np, probs_all, threshold=0.50),
            "mi_vs_all_at_0_35": compute_classification_metrics(y_all_np, probs_all, threshold=0.35),
            "ami_vs_norm_at_0_50": compute_classification_metrics(y_norm_np, probs_norm, threshold=0.50),
            "ami_vs_norm_at_0_35": compute_classification_metrics(y_norm_np, probs_norm, threshold=0.35),
            "confounders": conf_multi,
        },
        "temporal_voting_2_of_3": {
            "at_0_50": voting_res_50,
            "at_0_35": voting_res_35,
        },
        "hybrid_500hz_3lead": hybrid_res,
    }

    ensure_dir("reports/metrics")
    save_json(summary, Path("reports/metrics/advanced_upgrades_results.json"))
    print("\n[+] Saved all results to reports/metrics/advanced_upgrades_results.json", flush=True)


if __name__ == "__main__":
    main()
