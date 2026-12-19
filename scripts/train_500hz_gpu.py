"""500 Hz 1D-ResNet + Squeeze-and-Excitation (5-Class Multi-Label) on NVIDIA GPU.

Memory-safe for 16 GB RAM / 4 GB VRAM (Quadro P1000):
- Preloads 500 Hz ['I', 'II', 'V2'] waveforms as float16 (~610 MB total).
- Trains 1D-ResNet-SE on CUDA with mixed precision and evaluates on Fold 10.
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
from ami_detection.sqi import sigmoid_np
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.run_pre_hardware_verification import build_confounder_datasets
from scripts.train_multilabel_and_eval_all import SUPERCLASSES, build_multilabel_targets


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, max(4, channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(4, channels // reduction), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    """1D Residual block with downsampling and SE attention."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 2, dropout: float = 0.2):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.se(self.bn2(self.conv2(out)))
        return self.relu(out + self.shortcut(x))


class ECG500HzResNet(nn.Module):
    """Compact 500 Hz 1D-ResNet-SE for 5-class diagnostic classification."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = ResBlock1D(base_channels, base_channels, kernel_size=7, stride=2, dropout=dropout * 0.5)
        self.layer2 = ResBlock1D(base_channels, base_channels * 2, kernel_size=7, stride=2, dropout=dropout * 0.7)
        self.layer3 = ResBlock1D(base_channels * 2, base_channels * 4, kernel_size=5, stride=2, dropout=dropout)
        self.layer4 = ResBlock1D(base_channels * 4, base_channels * 6, kernel_size=5, stride=2, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(base_channels * 6, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, len(SUPERCLASSES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        pooled = self.pool(h).squeeze(-1)
        return self.head(pooled)


def preload_500hz_f16(df, data_dir: Path, label: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load 500 Hz ['I', 'II', 'V2'] signals into float16 tensors to save RAM."""
    ds = PTBXLECGDataset(
        df, data_dir, sampling_rate=500, expected_channels=12,
        target_samples=5000, selected_leads=["I", "II", "V2"], cache_in_memory=False,
    )
    n = len(ds)
    X = np.empty((n, 3, 5000), dtype=np.float16)
    y = np.empty((n, 1), dtype=np.float32)
    for i in range(n):
        sig, tgt, _ = ds[i]
        X[i] = sig.numpy().astype(np.float16)
        y[i] = tgt.numpy()
        if (i + 1) % 2500 == 0 or (i + 1) == n:
            print(f"  [{label}-500Hz] Loaded {i + 1}/{n} records", flush=True)
    return torch.from_numpy(X), torch.from_numpy(y)


@torch.no_grad()
def predict_gpu_mi_logits(model: nn.Module, X_f16: torch.Tensor, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(X_f16), batch_size):
        bx = X_f16[start:start + batch_size].to(device=device, dtype=torch.float32)
        outs.append(model(bx)[:, 0].cpu().numpy())
    return np.concatenate(outs).ravel()


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=500)

    df_all = map_diagnostic_labels(metadata_df, scp_df, task="mi_vs_all", min_confidence=config.labeling.min_confidence)
    train_all, val_all, test_all = get_patient_splits(df_all)

    df_norm = map_diagnostic_labels(metadata_df, scp_df, task="ami_vs_norm", min_confidence=config.labeling.min_confidence)
    _, _, test_norm = get_patient_splits(df_norm)
    confounder_dfs = build_confounder_datasets(metadata_df, scp_df, min_confidence=config.labeling.min_confidence)

    print("Preloading 500 Hz ['I', 'II', 'V2'] in float16 (~610 MB RAM)...", flush=True)
    X_tr, _ = preload_500hz_f16(train_all, data_dir, "Train")
    X_va, y_va_bin = preload_500hz_f16(val_all, data_dir, "Val")
    X_te_all, y_te_all = preload_500hz_f16(test_all, data_dir, "TestAll")
    X_te_norm, y_te_norm = preload_500hz_f16(test_norm, data_dir, "TestNorm")
    conf_tensors = {cname: preload_500hz_f16(cdf, data_dir, f"Conf-{cname}")[0] for cname, cdf in confounder_dfs.items()}

    Y_tr_multi = build_multilabel_targets(train_all, scp_df, min_confidence=config.labeling.min_confidence)
    y_va_np = y_va_bin.numpy().ravel()

    model = ECG500HzResNet(in_channels=3, base_channels=32, dropout=0.25).to(device)
    train_loader = DataLoader(TensorDataset(X_tr, Y_tr_multi), batch_size=64, shuffle=True)

    pos_weight = torch.tensor([2.5, 1.0, 1.2, 1.2, 1.2], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 14
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auroc = -1.0
    best_epoch = 0
    out_ckpt = "models/wearable_3lead_500hz_resnet_best.pt"

    print("\n" + "=" * 70, flush=True)
    print("  TRAINING 500 Hz 1D-ResNet-SE (5-CLASS MULTI-LABEL) ON GPU", flush=True)
    print("=" * 70, flush=True)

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

        val_probs = sigmoid_np(predict_gpu_mi_logits(model, X_va, device))
        val_m = compute_classification_metrics(y_va_np, val_probs, threshold=0.35)
        print(
            f"  Epoch {epoch:02d}/{epochs} | loss={running_loss/len(X_tr):.4f} | "
            f"Val(MI) AUROC={val_m['auroc']:.4f} | Sens@0.35={val_m['sensitivity']:.3f} | Spec@0.35={val_m['specificity']:.3f}",
            flush=True,
        )
        if val_m["auroc"] > best_val_auroc:
            best_val_auroc = val_m["auroc"]
            best_epoch = epoch
            torch.save({"model_state_dict": model.state_dict(), "val_auroc": best_val_auroc, "epoch": epoch}, out_ckpt)

    model.load_state_dict(torch.load(out_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    y_all_np = y_te_all.numpy().ravel()
    y_norm_np = y_te_norm.numpy().ravel()
    probs_all = sigmoid_np(predict_gpu_mi_logits(model, X_te_all, device))
    probs_norm = sigmoid_np(predict_gpu_mi_logits(model, X_te_norm, device))

    conf_res = {}
    for cname, cx in conf_tensors.items():
        cp = sigmoid_np(predict_gpu_mi_logits(model, cx, device))
        conf_res[cname] = {
            "count": int(len(cx)),
            "fpr_at_0_50": round(float(np.mean(cp >= 0.50)), 4),
            "fpr_at_0_35": round(float(np.mean(cp >= 0.35)), 4),
            "fpr_at_0_25": round(float(np.mean(cp >= 0.25)), 4),
        }

    results = {
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_auroc": round(best_val_auroc, 4),
        "mi_vs_all_at_0_50": compute_classification_metrics(y_all_np, probs_all, threshold=0.50),
        "mi_vs_all_at_0_35": compute_classification_metrics(y_all_np, probs_all, threshold=0.35),
        "mi_vs_all_at_0_25": compute_classification_metrics(y_all_np, probs_all, threshold=0.25),
        "ami_vs_norm_at_0_50": compute_classification_metrics(y_norm_np, probs_norm, threshold=0.50),
        "ami_vs_norm_at_0_35": compute_classification_metrics(y_norm_np, probs_norm, threshold=0.35),
        "ami_vs_norm_at_0_25": compute_classification_metrics(y_norm_np, probs_norm, threshold=0.25),
        "confounders": conf_res,
    }

    ensure_dir("reports/metrics")
    save_json(results, Path("reports/metrics/500hz_gpu_resnet_results.json"))
    print("\n[+] Saved 500 Hz GPU ResNet results to reports/metrics/500hz_gpu_resnet_results.json", flush=True)


if __name__ == "__main__":
    main()
