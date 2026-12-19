"""Fine-tune 4-Lead (I, II, V2, V5) 500 Hz ResNet-SE on mi_vs_all (16,289 records) on GPU."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wfdb
from scipy.signal import resample_poly
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from ami_detection.config import load_config
from ami_detection.data_loader import PTBXL_LEAD_NAMES, get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.preprocessing import preprocess_ecg
from ami_detection.sqi import sigmoid_np
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.train_4lead_v5_gpu import extract_4lead_feats, preload_4lead_500hz_f16
from scripts.train_500hz_gpu import ECG500HzResNet
from scripts.train_multilabel_and_eval_all import build_multilabel_targets


def main():
    set_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 4-Lead (I, II, V2, V5) on mi_vs_all using {dev}...", flush=True)

    cfg = load_config("configs/default.yaml")
    data_dir = Path(cfg.dataset.raw_dir)
    meta, scp = load_ptbxl_metadata(data_dir, sampling_rate=500)
    df_all = map_diagnostic_labels(meta, scp, task="mi_vs_all", min_confidence=cfg.labeling.min_confidence)
    tr_df, va_df, te_df = get_patient_splits(df_all)

    X_tr, _, _ = preload_4lead_500hz_f16(tr_df, data_dir, "Tr")
    X_va, y_va, _ = preload_4lead_500hz_f16(va_df, data_dir, "Va")
    X_te, y_te, _ = preload_4lead_500hz_f16(te_df, data_dir, "Te")
    Y_tr_multi = build_multilabel_targets(tr_df, scp, min_confidence=cfg.labeling.min_confidence)

    model = ECG500HzResNet(in_channels=4, base_channels=32, dropout=0.25).to(dev)
    model.load_state_dict(torch.load("models/wearable_4lead_500hz_resnet_best.pt", map_location=dev, weights_only=False)["model_state_dict"])

    loader = DataLoader(TensorDataset(X_tr, Y_tr_multi), batch_size=64, shuffle=True)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.5, 1.0, 1.2, 1.2, 1.2], device=dev))
    optimizer = AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    epochs = 8
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auc, best_ep = -1.0, 0
    out_ckpt = "models/wearable_4lead_500hz_mi_vs_all_best.pt"
    for ep in range(1, epochs + 1):
        model.train()
        rloss = 0.0
        for bx, by in loader:
            bx = bx.to(device=dev, dtype=torch.float32)
            by = by.to(device=dev)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rloss += float(loss.item()) * len(bx)
        scheduler.step()
        _, vl = extract_4lead_feats(model, X_va, dev)
        vm = compute_classification_metrics(y_va, sigmoid_np(vl[:, 0]), threshold=0.35)
        print(f"  Epoch {ep:02d}/{epochs} | loss={rloss/len(X_tr):.4f} | Val AUROC={vm['auroc']:.4f} | Sens@0.35={vm['sensitivity']:.3f} | Spec@0.35={vm['specificity']:.3f}", flush=True)
        if vm["auroc"] > best_val_auc:
            best_val_auc, best_ep = vm["auroc"], ep
            torch.save({"model_state_dict": model.state_dict(), "val_auroc": best_val_auc, "epoch": ep}, out_ckpt)

    model.load_state_dict(torch.load(out_ckpt, map_location=dev, weights_only=False)["model_state_dict"])
    _, l_te = extract_4lead_feats(model, X_te, dev)
    p_ptbxl = sigmoid_np(l_te[:, 0])

    # External ptbdb
    df_ext = pd.read_csv("data/external/ptbdb/manifest.csv")
    std12 = [l.lower() for l in PTBXL_LEAD_NAMES]
    X_ext_l, y_ext_l = [], []
    for _, row in df_ext.iterrows():
        rp = Path("data/external/ptbdb") / row["record"]
        if not rp.with_suffix(".dat").exists():
            continue
        sig, flds = wfdb.rdsamp(str(rp), channels=list(range(12)))
        snames = [s.lower() for s in flds["sig_name"]]
        idx = [snames.index(l) for l in std12]
        s500 = resample_poly(sig[:, idx].T.astype(np.float64), 1, 2, axis=-1)
        if s500.shape[1] >= 6000:
            s500 = s500[:, 500:5500]
        p500, _ = preprocess_ecg(s500, fs=500.0, expected_channels=12, target_samples=5000, apply_bandpass=True, lowcut=0.5, highcut=40.0, normalize=True)
        X_ext_l.append(p500[[0, 1, 7, 10], :].astype(np.float16))
        y_ext_l.append(int(row["label_binary"]))
    X_ext = torch.from_numpy(np.stack(X_ext_l, axis=0))
    y_ext = np.array(y_ext_l, dtype=np.int32)
    _, l_ext = extract_4lead_feats(model, X_ext, dev)
    p_ext = sigmoid_np(l_ext[:, 0])

    y_comb = np.concatenate([y_te, y_ext])
    p_comb = np.concatenate([p_ptbxl, p_ext])

    res = {
        "best_epoch": best_ep,
        "best_val_auroc": round(best_val_auc, 4),
        "ptbxl_fold10_all_0_35": compute_classification_metrics(y_te, p_ptbxl, threshold=0.35),
        "ptbxl_fold10_all_0_50": compute_classification_metrics(y_te, p_ptbxl, threshold=0.50),
        "external_ptbdb_0_35": compute_classification_metrics(y_ext, p_ext, threshold=0.35),
        "combined_all_0_35": compute_classification_metrics(y_comb, p_comb, threshold=0.35),
        "combined_all_0_50": compute_classification_metrics(y_comb, p_comb, threshold=0.50),
    }
    ensure_dir("reports/metrics")
    save_json(res, Path("reports/metrics/4lead_mi_vs_all_results.json"))
    for k in ("ptbxl_fold10_all_0_35", "ptbxl_fold10_all_0_50", "external_ptbdb_0_35", "combined_all_0_35", "combined_all_0_50"):
        m = res[k]
        print(f"  {k}: AUROC={m['auroc']:.4f} | Acc={m['accuracy']*100:.2f}% | Sens={m['sensitivity']*100:.2f}% | Spec={m['specificity']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
