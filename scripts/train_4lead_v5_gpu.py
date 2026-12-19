"""Train 4-Lead (I, II, V2, V5) 500 Hz 1D-ResNet-SE + Hybrid on Quadro P1000 GPU."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import PTBXLECGDataset
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.sqi import sigmoid_np
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.build_peak_ensemble import find_threshold_for_specificity, find_youden_threshold
from scripts.train_500hz_gpu import ECG500HzResNet
from scripts.train_multilabel_and_eval_all import SUPERCLASSES, build_multilabel_targets


def preload_4lead_500hz_f16(df, data_dir: Path, label: str) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    ds = PTBXLECGDataset(
        df, data_dir, sampling_rate=500, expected_channels=12,
        target_samples=5000, selected_leads=["I", "II", "V2", "V5"], cache_in_memory=False,
    )
    n = len(ds)
    X = np.empty((n, 4, 5000), dtype=np.float16)
    y = np.empty(n, dtype=np.int32)
    ids = np.empty(n, dtype=np.int32)
    for i in range(n):
        sig, tgt, info = ds[i]
        X[i] = sig.numpy().astype(np.float16)
        y[i] = int(tgt.item())
        ids[i] = int(info["ecg_id"])
        if (i + 1) % 3000 == 0 or (i + 1) == n:
            print(f"  [{label}-4Lead-500Hz] Loaded {i + 1}/{n}", flush=True)
    return torch.from_numpy(X), y, ids


@torch.no_grad()
def extract_4lead_feats(model: ECG500HzResNet, X_f16: torch.Tensor, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    embs, logits = [], []
    for s in range(0, len(X_f16), 128):
        bx = X_f16[s:s + 128].to(device=device, dtype=torch.float32)
        h = model.layer4(model.layer3(model.layer2(model.layer1(model.stem(bx)))))
        pooled = model.pool(h).squeeze(-1)
        out = model.head(pooled)
        embs.append(pooled.cpu().numpy())
        logits.append(out.cpu().numpy())
    return np.concatenate(embs, axis=0), np.concatenate(logits, axis=0)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 4-Lead (I, II, V2, V5) on {device}...", flush=True)

    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    meta_500, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=500)
    df_norm = map_diagnostic_labels(meta_500, scp_df, task="ami_vs_norm", min_confidence=config.labeling.min_confidence)
    tr_df, va_df, te_df = get_patient_splits(df_norm)

    X_tr, y_tr, ids_tr = preload_4lead_500hz_f16(tr_df, data_dir, "Tr")
    X_va, y_va, ids_va = preload_4lead_500hz_f16(va_df, data_dir, "Va")
    X_te, y_te, ids_te = preload_4lead_500hz_f16(te_df, data_dir, "Te")

    Y_tr_multi = build_multilabel_targets(tr_df, scp_df, min_confidence=config.labeling.min_confidence)

    model = ECG500HzResNet(in_channels=4, base_channels=32, dropout=0.25).to(device)
    train_loader = DataLoader(TensorDataset(X_tr, Y_tr_multi), batch_size=64, shuffle=True)
    pos_weight = torch.tensor([2.5, 1.0, 1.2, 1.2, 1.2], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 12
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auroc, best_epoch = -1.0, 0
    out_ckpt = "models/wearable_4lead_500hz_resnet_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx = bx.to(device=device, dtype=torch.float32)
            by = by.to(device=device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
        scheduler.step()

        _, va_logits = extract_4lead_feats(model, X_va, device)
        val_m = compute_classification_metrics(y_va, sigmoid_np(va_logits[:, 0]), threshold=0.35)
        print(
            f"  Epoch {epoch:02d}/{epochs} | loss={running_loss/len(X_tr):.4f} | "
            f"Val AUROC={val_m['auroc']:.4f} | Sens@0.35={val_m['sensitivity']:.3f} | Spec@0.35={val_m['specificity']:.3f}",
            flush=True,
        )
        if val_m["auroc"] > best_val_auroc:
            best_val_auroc, best_epoch = val_m["auroc"], epoch
            torch.save({"model_state_dict": model.state_dict(), "val_auroc": best_val_auroc, "epoch": epoch}, out_ckpt)

    model.load_state_dict(torch.load(out_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    e_tr, l_tr = extract_4lead_feats(model, X_tr, device)
    e_va, l_va = extract_4lead_feats(model, X_va, device)
    e_te, l_te = extract_4lead_feats(model, X_te, device)

    # Fuse with 500 Hz Median Beat features
    cache = np.load("data/processed/ptbxl_500hz_median_features.npz", allow_pickle=True)
    cache_X, cache_ids = cache["X"], cache["ecg_ids"]
    id_to_row = {int(eid): idx for idx, eid in enumerate(cache_ids)}
    gbdt_bundle = joblib.load("models/gbdt_500hz_3lead.joblib")
    keep_idx = gbdt_bundle["keep_idx"]

    def align(e, l, ids, ys):
        mask = np.array([int(eid) in id_to_row for eid in ids], dtype=bool)
        rows = [id_to_row[int(eid)] for eid in ids[mask]]
        X5 = cache_X[rows][:, keep_idx].astype(np.float32)
        return np.hstack([e[mask], l[mask], X5]).astype(np.float32), np.hstack([l[mask], X5[:, :30]]).astype(np.float32), ys[mask]

    Xh_tr, Lh_tr, yh_tr = align(e_tr, l_tr, ids_tr, y_tr)
    Xh_va, Lh_va, yh_va = align(e_va, l_va, ids_va, y_va)
    Xh_te, Lh_te, yh_te = align(e_te, l_te, ids_te, y_te)

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.01, max_iter=1500, class_weight="balanced", random_state=42)),
    ]).fit(Xh_tr, yh_tr)
    hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=40, l2_regularization=2.0, random_state=42
    ).fit(Lh_tr, yh_tr)

    p_va = 0.85 * lr.predict_proba(Xh_va)[:, 1] + 0.15 * hgb.predict_proba(Lh_va)[:, 1]
    p_te = 0.85 * lr.predict_proba(Xh_te)[:, 1] + 0.15 * hgb.predict_proba(Lh_te)[:, 1]

    t_spec96 = find_threshold_for_specificity(yh_va, p_va, 0.96)
    t_youden = find_youden_threshold(yh_va, p_va)

    res_spec96 = compute_classification_metrics(yh_te, p_te, threshold=t_spec96)
    res_youden = compute_classification_metrics(yh_te, p_te, threshold=t_youden)
    res_cnn_only = compute_classification_metrics(y_te, sigmoid_np(l_te[:, 0]), threshold=0.25)

    print(f"\n4-Lead (I, II, V2, V5) Fold 10 Results:", flush=True)
    print(f"  CNN-Only @0.25: AUROC={res_cnn_only['auroc']:.4f} | Sens={res_cnn_only['sensitivity']*100:.2f}% | Spec={res_cnn_only['specificity']*100:.2f}%", flush=True)
    print(f"  4-Lead Hybrid @Spec96: AUROC={res_spec96['auroc']:.4f} | Acc={res_spec96['accuracy']*100:.2f}% | Sens={res_spec96['sensitivity']*100:.2f}% | Spec={res_spec96['specificity']*100:.2f}%", flush=True)
    print(f"  4-Lead Hybrid @Youden: Acc={res_youden['accuracy']*100:.2f}% | Sens={res_youden['sensitivity']*100:.2f}% | Spec={res_youden['specificity']*100:.2f}%", flush=True)

    ensure_dir("reports/metrics")
    save_json({
        "best_epoch": best_epoch,
        "best_val_auroc": round(best_val_auroc, 4),
        "cnn_only_at_0_25": res_cnn_only,
        "hybrid_spec96": res_spec96,
        "hybrid_youden": res_youden,
    }, Path("reports/metrics/4lead_v5_gpu_results.json"))


if __name__ == "__main__":
    main()
