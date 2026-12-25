"""Kaggle GPU Training Pipeline: Siamese Delta-ECG + Chapman-Shaoxing Hard Negatives.

Designed for free Kaggle T4/P100 GPUs (no PhysioNet Credentialed Access required):
- Trains on PTB-XL Folds 1-8 + prioritized Chapman-Shaoxing/Ningbo hard negatives
  (LBBB/RBBB, LVH, STTC, arrhythmias, NORM).
- Validates, fits Temperature Scaling, and tunes operating thresholds on Fold 9.
- Evaluates strictly once on untouched held-out Fold 10 (ami_vs_norm & mi_vs_all).
- Exports .pt checkpoint, INT8 .npz weights, and ESP32-S3 C99 header (.h).

Run locally in seconds with `--mock` to verify the full pipeline offline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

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
from ami_detection.siamese_delta import (
    SiameseDeltaECG,
    SiameseECGPairDataset,
    export_siamese_int8,
)
from ami_detection.sqi import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature_scaler,
    sigmoid_np,
)
from ami_detection.utils import check_patient_leakage, ensure_dir, save_json, set_seed


class BinaryFocalLoss(nn.Module):
    """Binary Focal Loss with positive class alpha weighting for hard negatives."""

    def __init__(self, alpha: float = 0.65, gamma: float = 2.0):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        return (alpha_t * ((1.0 - pt) ** self.gamma) * bce_loss).mean()


def _auto_detect_dir(candidates: Sequence[str], marker_glob: str) -> Optional[Path]:
    for cand in candidates:
        p = Path(cand)
        if not p.exists():
            continue
        if any(p.glob(marker_glob)):
            return p
        for sub in p.rglob(marker_glob):
            return sub.parent
    return None


def resolve_ptbxl_dir(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit)
    found = _auto_detect_dir(
        [
            "data/raw/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
            "data/raw",
            "/kaggle/input",
        ],
        "ptbxl_database.csv",
    )
    if found is None:
        raise FileNotFoundError("Could not locate PTB-XL (ptbxl_database.csv). Pass --ptbxl-dir explicitly.")
    return found


def resolve_chapman_dir(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    candidates = [
        "data/external/chapman",
        "data/raw/chapman",
        "/kaggle/input",
    ]
    for cand in candidates:
        p = Path(cand)
        if not p.exists():
            continue
        # Match typical Chapman-Shaoxing/Ningbo directory names on Kaggle
        for child in ([p] if "chapman" in p.name.lower() or "arrhythmia" in p.name.lower() else list(p.iterdir())):
            low = child.name.lower()
            if child.is_dir() and any(k in low for k in ("chapman", "ningbo", "ecg-arrhythmia", "shaoxing")):
                return child
    return None


def preload_ptbxl_arrays(
    df: pd.DataFrame,
    data_dir: Path,
    sampling_rate: int,
    target_samples: int,
    selected_leads: List[str],
    label: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    ds = PTBXLECGDataset(
        df,
        data_dir,
        sampling_rate=sampling_rate,
        expected_channels=12,
        target_samples=target_samples,
        selected_leads=selected_leads,
        cache_in_memory=False,
    )
    n = len(ds)
    c = len(selected_leads)
    X = np.empty((n, c, target_samples), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    pids: List[str] = []
    for i in range(n):
        sig, tgt, info = ds[i]
        X[i] = sig.numpy()
        y[i] = float(tgt.item())
        pids.append(str(info["patient_id"]))
        if (i + 1) % 2500 == 0 or (i + 1) == n:
            print(f"  [{label}] Loaded {i + 1}/{n} PTB-XL records", flush=True)
    return X, y, pids


def preload_chapman_arrays(
    df: pd.DataFrame,
    sampling_rate: int,
    target_samples: int,
    selected_leads: List[str],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    ds = ChapmanECGDataset(
        df,
        target_fs=sampling_rate,
        target_samples=target_samples,
        selected_leads=selected_leads,
        cache_in_memory=False,
    )
    n = len(ds)
    c = len(selected_leads)
    X = np.empty((n, c, target_samples), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    pids: List[str] = []
    for i in range(n):
        sig, tgt, info = ds[i]
        X[i] = sig.numpy()
        y[i] = float(tgt.item())
        pids.append(str(info["patient_id"]))
        if (i + 1) % 2500 == 0 or (i + 1) == n:
            print(f"  [Chapman] Loaded {i + 1}/{n} hard-negative records", flush=True)
    return X, y, pids


@torch.no_grad()
def predict_pair_logits(
    model: SiameseDeltaECG,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    for bx_curr, bx_base, by in loader:
        bx_curr = bx_curr.to(device)
        bx_base = bx_base.to(device)
        logits = model(bx_curr, bx_base).squeeze(1).cpu().numpy()
        all_logits.append(logits)
        all_targets.append(by.squeeze(1).numpy())
    return np.concatenate(all_targets).ravel(), np.concatenate(all_logits).ravel()


def find_threshold_for_specificity(y_true: np.ndarray, probs: np.ndarray, min_spec: float = 0.97) -> float:
    best_thresh = 0.50
    for thr in np.linspace(0.05, 0.95, 181):
        preds = (probs >= thr).astype(int)
        tn = int(np.sum((y_true == 0) & (preds == 0)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        spec = tn / max(1, tn + fp)
        if spec >= min_spec:
            best_thresh = float(thr)
            break
    return round(best_thresh, 4)


def find_threshold_for_sensitivity(y_true: np.ndarray, probs: np.ndarray, min_sens: float = 0.95) -> float:
    best_thresh = 0.50
    for thr in np.linspace(0.95, 0.05, 181):
        preds = (probs >= thr).astype(int)
        tp = int(np.sum((y_true == 1) & (preds == 1)))
        fn = int(np.sum((y_true == 1) & (preds == 0)))
        sens = tp / max(1, tp + fn)
        if sens >= min_sens:
            best_thresh = float(thr)
            break
    return round(best_thresh, 4)


def run_training_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    output_root = Path(args.output_dir)
    models_dir = ensure_dir(output_root / "models")
    exports_dir = ensure_dir(output_root / "exports" / "esp32_s3")
    metrics_dir = ensure_dir(output_root / "reports" / "metrics")

    selected_leads = [s.strip() for s in args.leads.split(",") if s.strip()]
    sampling_rate = int(args.sampling_rate)
    target_samples = int(sampling_rate * 10)
    lead_tag = "_".join(selected_leads)
    run_tag = f"siamese_delta_{lead_tag}_{sampling_rate}hz"

    print("=" * 72, flush=True)
    print(f"  SIAMESE DELTA-ECG TRAINING | Leads={selected_leads} | {sampling_rate} Hz | Device={device}", flush=True)
    print("=" * 72, flush=True)

    # 1. Resolve or generate datasets
    if args.mock:
        mock_root = ensure_dir(output_root / "_mock_data")
        ptbxl_dir = mock_root / "ptbxl"
        chapman_dir = mock_root / "chapman"
        print("[MOCK] Generating synthetic PTB-XL and Chapman-Shaoxing datasets...", flush=True)
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=float(sampling_rate), n_samples=target_samples)
        create_synthetic_chapman_dataset(chapman_dir, n_records=21, fs=500, duration_sec=10)
    else:
        ptbxl_dir = resolve_ptbxl_dir(args.ptbxl_dir)
        chapman_dir = resolve_chapman_dir(args.chapman_dir)

    # 2. Load PTB-XL & strict patient-level splits
    meta_df, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=sampling_rate)
    df_all = map_diagnostic_labels(meta_df, scp_df, task="mi_vs_all")
    train_all, val_all, test_all = get_patient_splits(df_all)

    df_norm_task = map_diagnostic_labels(meta_df, scp_df, task="ami_vs_norm")
    _, _, test_norm = get_patient_splits(df_norm_task)

    X_tr, y_tr, pids_tr = preload_ptbxl_arrays(train_all, ptbxl_dir, sampling_rate, target_samples, selected_leads, "Train")
    X_va, y_va, pids_va = preload_ptbxl_arrays(val_all, ptbxl_dir, sampling_rate, target_samples, selected_leads, "Val-F9")
    X_te_all, y_te_all, pids_te_all = preload_ptbxl_arrays(test_all, ptbxl_dir, sampling_rate, target_samples, selected_leads, "Test-F10-All")
    X_te_norm, y_te_norm, pids_te_norm = preload_ptbxl_arrays(test_norm, ptbxl_dir, sampling_rate, target_samples, selected_leads, "Test-F10-Norm")

    # 3. Integrate Chapman-Shaoxing + Ningbo hard negatives into TRAIN split ONLY
    chapman_stats: Dict[str, Any] = {"used": False, "count": 0, "group_counts": {}}
    if chapman_dir is not None and chapman_dir.exists():
        print(f"\n[+] Indexing Chapman-Shaoxing/Ningbo from: {chapman_dir}", flush=True)
        chap_df = index_chapman_dataset(chapman_dir)
        neg_df = sample_prioritized_negatives(chap_df, max_negatives=args.chapman_max_negatives, random_seed=args.seed)
        if len(neg_df) > 0:
            X_ch, y_ch, pids_ch = preload_chapman_arrays(neg_df, sampling_rate, target_samples, selected_leads)
            X_tr = np.concatenate([X_tr, X_ch], axis=0)
            y_tr = np.concatenate([y_tr, y_ch], axis=0)
            pids_tr = pids_tr + pids_ch
            chapman_stats = {
                "used": True,
                "count": int(len(neg_df)),
                "group_counts": {str(k): int(v) for k, v in neg_df["group"].value_counts().to_dict().items()},
            }
            print(f"[+] Added {len(neg_df)} Chapman hard negatives: {chapman_stats['group_counts']}", flush=True)
    else:
        print("[!] Chapman-Shaoxing directory not found; training on PTB-XL only.", flush=True)

    # Double-check zero patient leakage across splits
    check_patient_leakage(train_patients=pids_tr, val_patients=pids_va, test_patients=pids_te_all)

    # 4. Build zero-leakage paired datasets
    train_ds = SiameseECGPairDataset(X_tr, y_tr, pids_tr, deterministic=False, seed=args.seed, fs=float(sampling_rate))
    val_ds = SiameseECGPairDataset(X_va, y_va, pids_va, deterministic=True, seed=args.seed + 1, fs=float(sampling_rate))
    test_all_ds = SiameseECGPairDataset(X_te_all, y_te_all, pids_te_all, deterministic=True, seed=args.seed + 2, fs=float(sampling_rate))
    test_norm_ds = SiameseECGPairDataset(X_te_norm, y_te_norm, pids_te_norm, deterministic=True, seed=args.seed + 3, fs=float(sampling_rate))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_all_loader = DataLoader(test_all_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_norm_loader = DataLoader(test_norm_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 5. Model & training loop
    model = SiameseDeltaECG(
        in_channels=len(selected_leads),
        seq_len=target_samples,
        base_channels=args.base_channels,
        dropout=0.3,
    ).to(device)

    focal_loss = BinaryFocalLoss(alpha=0.65, gamma=2.0)
    aux_bce = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auroc = -1.0
    best_epoch = 0
    wait = 0
    ckpt_path = models_dir / f"{run_tag}_best.pt"
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for bx_curr, bx_base, by in train_loader:
            bx_curr = bx_curr.to(device)
            bx_base = bx_base.to(device)
            by = by.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                delta_logits, aux_logits = model(bx_curr, bx_base, return_aux=True)
                loss = focal_loss(delta_logits, by) + 0.3 * aux_bce(aux_logits, by)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(bx_curr)

        scheduler.step()
        avg_loss = running_loss / max(1, len(train_ds))

        y_va_np, val_logits = predict_pair_logits(model, val_loader, device)
        val_metrics = compute_classification_metrics(y_va_np, sigmoid_np(val_logits), threshold=0.50)
        val_auroc = float(val_metrics["auroc"]) if np.isfinite(val_metrics["auroc"]) else 0.0
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 5), "val_auroc": round(val_auroc, 4)})
        print(
            f"  Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_auroc={val_auroc:.4f} "
            f"| sens={val_metrics['sensitivity']:.3f} | spec={val_metrics['specificity']:.3f}",
            flush=True,
        )

        if val_auroc > best_auroc or epoch == 1:
            best_auroc = val_auroc
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_channels": len(selected_leads),
                    "seq_len": target_samples,
                    "base_channels": args.base_channels,
                    "selected_leads": selected_leads,
                    "sampling_rate": sampling_rate,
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

    # Load best checkpoint for calibration & held-out evaluation
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    # 6. Temperature scaling & threshold tuning on Fold 9 ONLY
    y_va_np, val_logits = predict_pair_logits(model, val_loader, device)
    temperature = fit_temperature_scaler(val_logits, y_va_np)
    val_cal_probs = apply_temperature_scaling(val_logits, temperature)
    val_cal_metrics = compute_calibration_metrics(y_va_np, val_cal_probs)

    thr_spec97 = find_threshold_for_specificity(y_va_np, val_cal_probs, min_spec=0.97)
    thr_sens95 = find_threshold_for_sensitivity(y_va_np, val_cal_probs, min_sens=0.95)

    # 7. Final held-out Fold 10 evaluation
    def _eval_loader(loader: DataLoader) -> Dict[str, Any]:
        y_np, logits = predict_pair_logits(model, loader, device)
        probs = apply_temperature_scaling(logits, temperature)
        m_50 = compute_classification_metrics(y_np, probs, threshold=0.50)
        m_spec97 = compute_classification_metrics(y_np, probs, threshold=thr_spec97)
        m_sens95 = compute_classification_metrics(y_np, probs, threshold=thr_sens95)
        return {
            "at_0_50": m_50,
            "at_spec97": m_spec97,
            "at_sens95": m_sens95,
            "calibration": compute_calibration_metrics(y_np, probs),
        }

    test_all_eval = _eval_loader(test_all_loader)
    test_norm_eval = _eval_loader(test_norm_loader)

    # 8. Export INT8 weights + C99 header
    export_npz = models_dir / f"{run_tag}_int8_weights.npz"
    export_hdr = exports_dir / f"cardioguard_{run_tag}_int8.h"
    export_meta = export_siamese_int8(
        model,
        out_npz=export_npz,
        out_header=export_hdr,
        symbol_prefix=f"cg_{run_tag}",
        temperature=temperature,
        threshold_medical=thr_spec97,
    )

    if args.update_manifest:
        manifest_path = exports_dir / "firmware_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        manifest[run_tag] = export_meta
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "run_tag": run_tag,
        "device": str(device),
        "selected_leads": selected_leads,
        "sampling_rate": sampling_rate,
        "best_epoch": best_epoch,
        "chapman_hard_negatives": chapman_stats,
        "temperature": round(float(temperature), 6),
        "val_calibration": val_cal_metrics,
        "thresholds": {
            "spec97_fpr3": thr_spec97,
            "sens95": thr_sens95,
        },
        "test_fold10_mi_vs_all": test_all_eval,
        "test_fold10_ami_vs_norm": test_norm_eval,
        "checkpoint_path": str(ckpt_path),
        "export": export_meta,
        "history": history,
    }
    report_path = metrics_dir / f"{run_tag}_metrics.json"
    save_json(summary, report_path)
    print(f"\n[+] Saved metrics report: {report_path}", flush=True)
    print(f"[+] Exported INT8 header: {export_hdr} (max_logit_diff={export_meta['max_logit_diff']})", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Siamese Delta-ECG with Chapman-Shaoxing hard negatives.")
    parser.add_argument("--mock", action="store_true", help="Run fast offline end-to-end test using synthetic data.")
    parser.add_argument("--ptbxl-dir", type=str, default=None, help="Path to PTB-XL dataset root.")
    parser.add_argument("--chapman-dir", type=str, default=None, help="Path to Chapman-Shaoxing/Ningbo WFDB root.")
    parser.add_argument("--leads", type=str, default="I,II,V2", help="Comma-separated ECG leads (e.g., I,II,V2).")
    parser.add_argument("--sampling-rate", type=int, default=100, choices=[100, 500], help="Target sampling rate (Hz).")
    parser.add_argument("--chapman-max-negatives", type=int, default=15000, help="Max Chapman hard negatives to add.")
    parser.add_argument("--base-channels", type=int, default=32, help="Base conv channel width.")
    parser.add_argument("--epochs", type=int, default=25, help="Max training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=5e-4, help="Initial learning rate.")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", type=str, default=".", help="Root directory for saved models/exports/metrics.")
    parser.add_argument("--update-manifest", action="store_true", help="Register exported header in firmware_manifest.json.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    run_training_pipeline(args)


if __name__ == "__main__":
    main()
