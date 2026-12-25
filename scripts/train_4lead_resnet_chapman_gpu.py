"""4-Lead (I, II, V2, V5) 500 Hz 1D-ResNet-SE trained on PTB-XL + Chapman-Shaoxing/Ningbo.

Zero-shortcut, strictly single-scan training pipeline designed for Google Colab T4 GPU:
- Train: PTB-XL Folds 1-8 (mi_vs_all) + prioritized Chapman-Shaoxing/Ningbo hard negatives
  (LBBB/RBBB, LVH, STTC, Arrhythmias, NORM) + any Chapman MI positives.
- Val:   PTB-XL Fold 9 (early stopping, Temperature Scaling, threshold tuning).
- Test:  PTB-XL Fold 10 untouched (`ami_vs_norm`, `mi_vs_all`, `cardiac_only`, confounders).

Memory-safe float16 preloading (~1.25 GB RAM for ~31k 4-lead 500 Hz records).
Supports `--mock` for fast offline end-to-end verification on CPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from ami_detection.chapman_loader import (
    ChapmanECGDataset,
    create_synthetic_chapman_dataset,
    index_chapman_dataset,
    sample_prioritized_negatives,
)
from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.dataset import PTBXLECGDataset
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.sqi import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature_scaler,
    sigmoid_np,
)
from ami_detection.utils import check_patient_leakage, ensure_dir, save_json, set_seed

from scripts.kaggle_train_siamese_chapman import BinaryFocalLoss, resolve_chapman_dir
from scripts.train_500hz_gpu import ResBlock1D
from scripts.train_mega_ensemble_v2 import (
    _build_subset_masks,
    _find_spec_threshold,
    _find_youden_threshold,
    _resolve_ptbxl_with_kagglehub,
    _safe_auroc,
)


class ECG4Lead500HzResNetSE(nn.Module):
    """Compact 4-Lead 500 Hz 1D-ResNet-SE for binary AMI screening (zero shortcut)."""

    def __init__(self, in_channels: int = 4, base_channels: int = 32, dropout: float = 0.25):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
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
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        pooled = self.pool(h).squeeze(-1)
        return self.head(pooled)


class Float16ECGDataset(Dataset):
    """Memory-efficient float16 tensor dataset with optional light train-time augmentation."""

    def __init__(self, X_f16: np.ndarray, y: np.ndarray, augment: bool = False):
        self.X = X_f16
        self.y = y.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].astype(np.float32, copy=True)
        if self.augment:
            # Mild scale jitter + tiny Gaussian floor noise (preserves ST morphology)
            scale = float(np.random.uniform(0.92, 1.08))
            x = x * scale + np.random.normal(0.0, 0.02, size=x.shape).astype(np.float32)
        return torch.from_numpy(x), torch.tensor([self.y[idx]], dtype=torch.float32)


def preload_ptbxl_f16(
    df: pd.DataFrame,
    data_dir: Path,
    selected_leads: List[str],
    label: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    ds = PTBXLECGDataset(
        df,
        data_dir,
        sampling_rate=500,
        expected_channels=12,
        target_samples=5000,
        selected_leads=selected_leads,
        cache_in_memory=False,
    )
    n = len(ds)
    c = len(selected_leads)
    X = np.empty((n, c, 5000), dtype=np.float16)
    y = np.empty(n, dtype=np.float32)
    pids: List[str] = []
    for i in range(n):
        sig, tgt, info = ds[i]
        X[i] = sig.numpy().astype(np.float16)
        y[i] = float(tgt.item())
        pids.append(str(info["patient_id"]))
        if (i + 1) % 3000 == 0 or (i + 1) == n:
            print(f"  [{label}] Loaded {i + 1}/{n} PTB-XL 500 Hz records", flush=True)
    return X, y, pids


def preload_chapman_f16(
    df: pd.DataFrame,
    selected_leads: List[str],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    ds = ChapmanECGDataset(
        df,
        target_fs=500,
        target_samples=5000,
        selected_leads=selected_leads,
        cache_in_memory=False,
    )
    n = len(ds)
    c = len(selected_leads)
    X = np.empty((n, c, 5000), dtype=np.float16)
    y = np.empty(n, dtype=np.float32)
    pids: List[str] = []
    kept = 0
    for i in range(n):
        try:
            sig, tgt, info = ds[i]
            X[kept] = sig.numpy().astype(np.float16)
            y[kept] = float(tgt.item())
            pids.append(str(info["patient_id"]))
            kept += 1
        except Exception:
            continue
        if (i + 1) % 3000 == 0 or (i + 1) == n:
            print(f"  [Chapman-500Hz] Loaded {kept}/{i + 1} (of {n}) records", flush=True)
    return X[:kept], y[:kept], pids


@torch.no_grad()
def predict_f16_logits(
    model: nn.Module,
    X_f16: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    outs: List[np.ndarray] = []
    for start in range(0, len(X_f16), batch_size):
        bx = torch.from_numpy(X_f16[start : start + batch_size].astype(np.float32)).to(device)
        outs.append(model(bx).squeeze(1).cpu().numpy())
    return np.concatenate(outs).ravel()


def run_resnet_chapman_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    out_root = Path(args.output_dir)
    models_dir = ensure_dir(out_root / "models")
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")

    selected_leads = [s.strip() for s in args.leads.split(",") if s.strip()]
    run_tag = f"resnet_se_{'_'.join(selected_leads)}_500hz_chapman"

    print("=" * 72, flush=True)
    print(f"  4-LEAD 500 Hz ResNet-SE + CHAPMAN HARD NEGATIVES | Device={device}", flush=True)
    print("=" * 72, flush=True)

    # 1. Resolve datasets
    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_resnet_chapman")
        ptbxl_dir = mock_dir / "ptbxl"
        chapman_dir = mock_dir / "chapman"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=500.0, n_samples=5000)
        create_synthetic_chapman_dataset(chapman_dir, n_records=21, fs=500, duration_sec=10)
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)
        chapman_dir = resolve_chapman_dir(args.chapman_dir)

    meta_500, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=500)
    tr_df, va_df, te_df = get_patient_splits(map_diagnostic_labels(meta_500, scp_df, task="mi_vs_all"))

    X_tr, y_tr, pids_tr = preload_ptbxl_f16(tr_df, ptbxl_dir, selected_leads, "Train")
    X_va, y_va, pids_va = preload_ptbxl_f16(va_df, ptbxl_dir, selected_leads, "Val-F9")
    X_te, y_te, pids_te = preload_ptbxl_f16(te_df, ptbxl_dir, selected_leads, "Test-F10")

    # 2. Add Chapman-Shaoxing + Ningbo hard negatives (+ MI positives if any) to TRAIN ONLY
    chapman_info: Dict[str, Any] = {"used": False, "count": 0, "group_counts": {}}
    if chapman_dir is not None and chapman_dir.exists():
        print(f"\n[+] Indexing Chapman-Shaoxing/Ningbo from: {chapman_dir}", flush=True)
        chap_df = index_chapman_dataset(chapman_dir)
        neg_df = sample_prioritized_negatives(chap_df, max_negatives=args.chapman_max_negatives, random_seed=args.seed)
        mi_df = chap_df[chap_df["target"] == 1].copy()
        comb_chap = pd.concat([neg_df, mi_df], axis=0, ignore_index=True)
        if len(comb_chap) > 0:
            X_ch, y_ch, pids_ch = preload_chapman_f16(comb_chap, selected_leads)
            X_tr = np.concatenate([X_tr, X_ch], axis=0)
            y_tr = np.concatenate([y_tr, y_ch], axis=0)
            pids_tr = pids_tr + pids_ch
            chapman_info = {
                "used": True,
                "count": int(len(y_ch)),
                "mi_added": int(np.sum(y_ch == 1)),
                "neg_added": int(np.sum(y_ch == 0)),
                "group_counts": {str(k): int(v) for k, v in comb_chap["group"].value_counts().to_dict().items()},
            }
            print(f"[+] Added {len(y_ch)} Chapman records: {chapman_info['group_counts']}", flush=True)
    else:
        print("[!] Chapman directory not found; training on PTB-XL only.", flush=True)

    check_patient_leakage(train_patients=pids_tr, val_patients=pids_va, test_patients=pids_te)

    # 3. Train 4-Lead 500 Hz ResNet-SE
    train_loader = DataLoader(Float16ECGDataset(X_tr, y_tr, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = ECG4Lead500HzResNetSE(in_channels=len(selected_leads), base_channels=args.base_channels, dropout=0.25).to(device)

    criterion = BinaryFocalLoss(alpha=0.70, gamma=2.0)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = models_dir / f"{run_tag}_best.pt"
    best_auroc = -1.0
    best_epoch = 0
    wait = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(bx), by)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(bx)
        scheduler.step()
        avg_loss = running_loss / max(1, len(X_tr))

        val_logits = predict_f16_logits(model, X_va, device)
        val_probs = sigmoid_np(val_logits)
        val_auc = _safe_auroc(y_va, val_probs)
        val_m = compute_classification_metrics(y_va, val_probs, threshold=0.35)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 5), "val_auroc": round(val_auc if np.isfinite(val_auc) else 0.0, 4)})
        print(
            f"  Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | Val(MI) AUROC={val_auc:.4f} "
            f"| Sens@0.35={val_m['sensitivity']:.3f} | Spec@0.35={val_m['specificity']:.3f}",
            flush=True,
        )

        if (np.isfinite(val_auc) and val_auc > best_auroc) or epoch == 1:
            best_auroc = val_auc if np.isfinite(val_auc) else 0.0
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_channels": len(selected_leads),
                    "base_channels": args.base_channels,
                    "selected_leads": selected_leads,
                    "sampling_rate": 500,
                    "best_epoch": best_epoch,
                    "val_auroc": best_auroc,
                },
                ckpt_path,
            )
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    # 4. Calibrate & tune thresholds strictly on Fold 9
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    val_logits = predict_f16_logits(model, X_va, device)
    temperature = fit_temperature_scaler(val_logits, y_va)
    val_cal_probs = apply_temperature_scaling(val_logits, temperature)

    va_norm_mask, va_cardiac_mask = _build_subset_masks(va_df, scp_df)
    thr_fpr4_norm = (
        _find_spec_threshold(y_va[va_norm_mask], val_cal_probs[va_norm_mask], min_spec=0.96)
        if np.sum(va_norm_mask & (y_va == 0)) > 0
        else _find_spec_threshold(y_va, val_cal_probs, min_spec=0.96)
    )
    thr_youden_card = (
        _find_youden_threshold(y_va[va_cardiac_mask], val_cal_probs[va_cardiac_mask])
        if np.sum(va_cardiac_mask) > 0 and len(np.unique(y_va[va_cardiac_mask])) == 2
        else _find_youden_threshold(y_va, val_cal_probs)
    )

    # 5. Final evaluation on untouched Fold 10
    te_logits = predict_f16_logits(model, X_te, device)
    te_probs = apply_temperature_scaling(te_logits, temperature)
    te_norm_mask, te_cardiac_mask = _build_subset_masks(te_df, scp_df)

    cohorts = {
        "ami_vs_norm": te_norm_mask,
        "mi_vs_all": np.ones(len(y_te), dtype=bool),
        "cardiac_only": te_cardiac_mask,
    }
    results: Dict[str, Any] = {}
    for cname, mask in cohorts.items():
        if int(mask.sum()) == 0:
            results[cname] = {"n": 0}
            continue
        yc, pc = y_te[mask], te_probs[mask]
        entry = {
            "n": int(mask.sum()),
            "at_0_35": compute_classification_metrics(yc, pc, threshold=0.35),
            "at_0_50": compute_classification_metrics(yc, pc, threshold=0.50),
            "at_fpr4_norm": compute_classification_metrics(yc, pc, threshold=thr_fpr4_norm),
            "at_youden_cardiac": compute_classification_metrics(yc, pc, threshold=thr_youden_card),
            "calibration": compute_calibration_metrics(yc, pc),
        }
        results[cname] = entry
        m = entry["at_0_35"]
        print(
            f"  [F10 {cname:12s}] AUROC={m['auroc']:.4f} | Sens@0.35={m['sensitivity']*100:.2f}% "
            f"| Spec@0.35={m['specificity']*100:.2f}% | FPR={(1-m['specificity'])*100:.2f}% | Acc={m['accuracy']*100:.2f}%",
            flush=True,
        )

    summary = {
        "run_tag": run_tag,
        "device": str(device),
        "selected_leads": selected_leads,
        "sampling_rate": 500,
        "best_epoch": best_epoch,
        "best_val_auroc": round(best_auroc, 4),
        "chapman_data": chapman_info,
        "temperature": round(float(temperature), 6),
        "thresholds": {"fpr4_norm": thr_fpr4_norm, "youden_cardiac": thr_youden_card},
        "checkpoint_path": str(ckpt_path),
        "results": results,
        "history": history,
    }
    report_path = metrics_dir / f"{run_tag}_metrics.json"
    save_json(summary, report_path)
    print(f"\n[+] Saved checkpoint: {ckpt_path}", flush=True)
    print(f"[+] Saved metrics:    {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train 4-Lead 500 Hz ResNet-SE on PTB-XL + Chapman-Shaoxing/Ningbo.")
    parser.add_argument("--mock", action="store_true", help="Fast offline synthetic end-to-end test.")
    parser.add_argument("--ptbxl-dir", type=str, default=None)
    parser.add_argument("--chapman-dir", type=str, default=None)
    parser.add_argument("--leads", type=str, default="I,II,V2,V5")
    parser.add_argument("--chapman-max-negatives", type=int, default=15000)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=".")
    return parser


def main():
    args = build_arg_parser().parse_args()
    run_resnet_chapman_pipeline(args)


if __name__ == "__main__":
    main()
