"""Hard-Negative Fine-Tuning (mi_vs_all: AMI vs NORM + STTC + CD + HYP).

Preloads `['I', 'II', 'V2']` waveforms once into memory, then fine-tunes both
`lead_I` (channel 0) and `reduced_3lead` (channels 0,1,2) from their pretrained
checkpoints using Binary Focal Loss on Folds 1-8, early-stopping on Fold 9,
evaluating on Held-Out Fold 10 + Confounders, and exporting INT8 C-headers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import PTBXLECGDataset
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.sqi import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature_scaler,
    sigmoid_np,
)
from ami_detection.train_cnn import ECG1DCNN
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.export_edge_model import export_model
from scripts.run_pre_hardware_verification import (
    build_confounder_datasets,
    export_esp32_c_header,
    load_dequantized_int8_model,
)


class BinaryFocalLoss(nn.Module):
    """Binary Focal Loss with positive class alpha weighting for hard negatives."""

    def __init__(self, alpha: float = 0.65, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce_loss
        return loss.mean()


def preload_3lead_tensors(
    df,
    data_dir: Path,
    label: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load and preprocess ['I', 'II', 'V2'] once into contiguous FloatTensors."""
    ds = PTBXLECGDataset(
        df,
        data_dir,
        sampling_rate=100,
        expected_channels=12,
        target_samples=1000,
        selected_leads=["I", "II", "V2"],
        cache_in_memory=False,
    )
    n = len(ds)
    X = np.empty((n, 3, 1000), dtype=np.float32)
    y = np.empty((n, 1), dtype=np.float32)
    for i in range(n):
        sig, tgt, _ = ds[i]
        X[i] = sig.numpy()
        y[i] = tgt.numpy()
        if (i + 1) % 2500 == 0 or (i + 1) == n:
            print(f"  [{label}] Loaded {i + 1}/{n} records", flush=True)
    return torch.from_numpy(X), torch.from_numpy(y)


@torch.no_grad()
def predict_tensor_logits(
    model: ECG1DCNN,
    X: torch.Tensor,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(X), batch_size):
        outs.append(model(X[start:start + batch_size]).squeeze(1).numpy())
    return np.concatenate(outs).ravel()


def finetune_from_tensors(
    name: str,
    pretrained_ckpt: str,
    out_ckpt: str,
    out_prefix: str,
    lead_slice: slice,
    in_channels: int,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    X_te_all: torch.Tensor,
    y_te_all: torch.Tensor,
    X_te_norm: torch.Tensor,
    y_te_norm: torch.Tensor,
    conf_tensors: Dict[str, torch.Tensor],
    epochs: int = 12,
    patience: int = 4,
    lr: float = 3e-4,
) -> Dict[str, object]:
    print(f"\n{'=' * 70}", flush=True)
    print(f"  FINE-TUNING {name} (in_channels={in_channels}) WITH HARD NEGATIVES", flush=True)
    print(f"{'=' * 70}", flush=True)

    dev = torch.device("cpu")
    X_tr_s = X_tr[:, lead_slice, :]
    X_va_s = X_va[:, lead_slice, :]
    X_all_s = X_te_all[:, lead_slice, :]
    X_norm_s = X_te_norm[:, lead_slice, :]

    train_loader = DataLoader(TensorDataset(X_tr_s, y_tr), batch_size=64, shuffle=True)

    model = ECG1DCNN(in_channels=in_channels, seq_len=1000, base_channels=32, dropout=0.3).to(dev)
    ckpt = torch.load(pretrained_ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = BinaryFocalLoss(alpha=0.65, gamma=2.0)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    y_va_np = y_va.numpy().ravel()
    y_all_np = y_te_all.numpy().ravel()
    y_norm_np = y_te_norm.numpy().ravel()

    best_val_auroc = -1.0
    wait = 0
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

        val_logits = predict_tensor_logits(model, X_va_s)
        val_m = compute_classification_metrics(y_va_np, sigmoid_np(val_logits), threshold=0.50)
        avg_loss = running_loss / len(X_tr_s)
        print(
            f"  Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"Val(mi_vs_all) AUROC={val_m['auroc']:.4f} | "
            f"Sens={val_m['sensitivity']:.3f} | Spec={val_m['specificity']:.3f}",
            flush=True,
        )

        if val_m["auroc"] > best_val_auroc:
            best_val_auroc = val_m["auroc"]
            best_epoch = epoch
            wait = 0
            torch.save({"model_state_dict": model.state_dict(), "val_auroc": best_val_auroc, "epoch": epoch}, out_ckpt)
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch} (best={best_epoch}, Val AUROC={best_val_auroc:.4f})", flush=True)
                break

    best_ckpt = torch.load(out_ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    val_logits = predict_tensor_logits(model, X_va_s)
    temp = fit_temperature_scaler(val_logits, y_va_np)

    logits_all = predict_tensor_logits(model, X_all_s)
    probs_all = sigmoid_np(logits_all)
    probs_all_cal = apply_temperature_scaling(logits_all, temp)

    probs_norm = sigmoid_np(predict_tensor_logits(model, X_norm_s))

    conf_res = {}
    for cname, cx in conf_tensors.items():
        cprobs = sigmoid_np(predict_tensor_logits(model, cx[:, lead_slice, :]))
        conf_res[cname] = {
            "count": int(len(cx)),
            "fpr_at_0_50": round(float(np.mean(cprobs >= 0.50)), 4),
            "fpr_at_0_30": round(float(np.mean(cprobs >= 0.30)), 4),
            "mean_prob": round(float(np.mean(cprobs)), 4),
        }

    export_info = export_model(out_ckpt, in_channels, out_prefix)
    int8_model = load_dequantized_int8_model(export_info["int8_weights_path"], in_channels, dev)
    probs_all_int8 = sigmoid_np(predict_tensor_logits(int8_model, X_all_s))

    c_info = export_esp32_c_header(
        export_info["int8_weights_path"],
        Path(f"exports/esp32_s3/cardioguard_{name}_hardneg_int8.h"),
        prefix=f"cg_{name}_hn",
        temperature=temp,
    )

    m_all_50 = compute_classification_metrics(y_all_np, probs_all, threshold=0.50)
    m_all_35 = compute_classification_metrics(y_all_np, probs_all, threshold=0.35)
    m_norm_50 = compute_classification_metrics(y_norm_np, probs_norm, threshold=0.50)
    m_norm_35 = compute_classification_metrics(y_norm_np, probs_norm, threshold=0.35)
    m_all_int8_50 = compute_classification_metrics(y_all_np, probs_all_int8, threshold=0.50)

    print(f"\n  [{name}] Fold 10 Results:", flush=True)
    print(f"    mi_vs_all @0.50: AUROC={m_all_50['auroc']:.4f} | Sens={m_all_50['sensitivity']:.3f} | Spec={m_all_50['specificity']:.3f}", flush=True)
    print(f"    mi_vs_all @0.35: Sens={m_all_35['sensitivity']:.3f} | Spec={m_all_35['specificity']:.3f}", flush=True)
    print(f"    ami_vs_norm @0.50: AUROC={m_norm_50['auroc']:.4f} | Sens={m_norm_50['sensitivity']:.3f} | Spec={m_norm_50['specificity']:.3f}", flush=True)
    print(f"    Confounders FPR@0.50: { {k: v['fpr_at_0_50'] for k, v in conf_res.items()} }", flush=True)
    print(f"    INT8 parity AUROC={m_all_int8_50['auroc']:.4f} | C header: {c_info['header_path']}", flush=True)

    return {
        "best_epoch": best_epoch,
        "best_val_auroc": round(best_val_auroc, 4),
        "mi_vs_all_at_0_50": m_all_50,
        "mi_vs_all_at_0_35": m_all_35,
        "ami_vs_norm_at_0_50": m_norm_50,
        "ami_vs_norm_at_0_35": m_norm_35,
        "int8_mi_vs_all_at_0_50": m_all_int8_50,
        "confounders": conf_res,
        "calibration": {
            "fitted_temperature_fold9": round(temp, 4),
            "before_fold10": compute_calibration_metrics(y_all_np, probs_all),
            "after_fold10": compute_calibration_metrics(y_all_np, probs_all_cal),
        },
        "esp32_export": c_info,
    }


def main():
    set_seed(42)
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=100)

    df_all = map_diagnostic_labels(metadata_df, scp_df, task="mi_vs_all", min_confidence=config.labeling.min_confidence)
    train_all, val_all, test_all = get_patient_splits(df_all)

    df_norm = map_diagnostic_labels(metadata_df, scp_df, task="ami_vs_norm", min_confidence=config.labeling.min_confidence)
    _, _, test_norm = get_patient_splits(df_norm)

    confounder_dfs = build_confounder_datasets(metadata_df, scp_df, min_confidence=config.labeling.min_confidence)

    print("Preloading ['I', 'II', 'V2'] waveforms once into RAM...", flush=True)
    X_tr, y_tr = preload_3lead_tensors(train_all, data_dir, "Train")
    X_va, y_va = preload_3lead_tensors(val_all, data_dir, "Val")
    X_te_all, y_te_all = preload_3lead_tensors(test_all, data_dir, "TestAll")
    X_te_norm, y_te_norm = preload_3lead_tensors(test_norm, data_dir, "TestNorm")
    conf_tensors = {
        cname: preload_3lead_tensors(cdf, data_dir, f"Conf-{cname}")[0]
        for cname, cdf in confounder_dfs.items()
    }

    results = {
        "cohort": {
            "train_total": int(len(train_all)),
            "val_total": int(len(val_all)),
            "test_all_total": int(len(test_all)),
            "test_all_mi": int((test_all["target"] == 1).sum()),
            "test_all_non_mi": int((test_all["target"] == 0).sum()),
        },
        "lead_I": finetune_from_tensors(
            name="lead_I",
            pretrained_ckpt="models/wearable_lead_I_best.pt",
            out_ckpt="models/wearable_lead_I_hardneg_best.pt",
            out_prefix="wearable_lead_I_hardneg",
            lead_slice=slice(0, 1),
            in_channels=1,
            X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va,
            X_te_all=X_te_all, y_te_all=y_te_all,
            X_te_norm=X_te_norm, y_te_norm=y_te_norm,
            conf_tensors=conf_tensors,
        ),
        "reduced_3lead": finetune_from_tensors(
            name="reduced_3lead",
            pretrained_ckpt="models/wearable_reduced_3lead_best.pt",
            out_ckpt="models/wearable_3lead_hardneg_best.pt",
            out_prefix="wearable_3lead_hardneg",
            lead_slice=slice(0, 3),
            in_channels=3,
            X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va,
            X_te_all=X_te_all, y_te_all=y_te_all,
            X_te_norm=X_te_norm, y_te_norm=y_te_norm,
            conf_tensors=conf_tensors,
        ),
    }

    ensure_dir("reports/metrics")
    save_json(results, Path("reports/metrics/hard_negative_finetune_results.json"))
    print("\n[+] Saved hard-negative results to reports/metrics/hard_negative_finetune_results.json", flush=True)


if __name__ == "__main__":
    main()
