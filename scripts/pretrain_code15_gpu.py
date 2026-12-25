"""Multi-label encoder pre-training on CODE-15% (HDF5 streaming) for Google Colab T4.

Pre-trains the `ECG4Lead500HzResNetSE` backbone (`stem`, `layer1`..`layer4`) on
CODE-15%'s 7 clinical labels: ['1dAVb', 'RBBB', 'LBBB', 'SB', 'AF', 'ST', 'normal_ecg'].
Saves a reusable backbone checkpoint whose keys match `ECG4Lead500HzResNetSE` 1:1.

Supports `--mock` for fast offline end-to-end verification on CPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from ami_detection.code15_loader import (
    CODE15_LABEL_COLS,
    CODE15StreamingDataset,
    create_synthetic_code15_dataset,
    index_code15_dataset,
    split_code15_by_patient,
)
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.train_4lead_resnet_chapman_gpu import ECG4Lead500HzResNetSE


BACKBONE_PREFIXES = ("stem.", "layer1.", "layer2.", "layer3.", "layer4.")


class CODE15PretrainResNetSE(nn.Module):
    """Wraps ECG4Lead500HzResNetSE backbone blocks with a 7-class multi-label head."""

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 32,
        num_labels: int = len(CODE15_LABEL_COLS),
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        base = ECG4Lead500HzResNetSE(
            in_channels=in_channels,
            base_channels=base_channels,
            dropout=dropout,
        )
        # Keep exact layer names so backbone_state_dict loads 1:1 into ECG4Lead500HzResNetSE
        self.stem = base.stem
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.pool = base.pool
        self.head = nn.Sequential(
            nn.Linear(base_channels * 6, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        pooled = self.pool(h).squeeze(-1)
        return self.head(pooled)

    def extract_backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if k.startswith(BACKBONE_PREFIXES)
        }


def _compute_macro_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, Dict[str, float]]:
    per_label: Dict[str, float] = {}
    valid: List[float] = []
    for idx, name in enumerate(CODE15_LABEL_COLS):
        yt = y_true[:, idx]
        if len(np.unique(yt)) < 2:
            per_label[name] = float("nan")
            continue
        auc = float(roc_auc_score(yt, y_prob[:, idx]))
        per_label[name] = round(auc, 4)
        valid.append(auc)
    macro = float(np.mean(valid)) if valid else float("nan")
    return macro, per_label


def run_code15_pretrain(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    out_root = Path(args.output_dir)
    models_dir = ensure_dir(out_root / "models")
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")

    selected_leads = [s.strip() for s in args.leads.split(",") if s.strip()]
    lead_tag = "_".join(selected_leads)
    print("=" * 72, flush=True)
    print(f"  CODE-15% MULTI-LABEL PRE-TRAINING | Leads={selected_leads} | Device={device}", flush=True)
    print("=" * 72, flush=True)

    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_code15")
        code15_dir = create_synthetic_code15_dataset(mock_dir, n_records=24, n_parts=2)
    else:
        if not args.code15_dir:
            raise ValueError("--code15-dir is required unless --mock is set.")
        code15_dir = Path(args.code15_dir)

    meta_df = index_code15_dataset(
        code15_dir,
        max_parts=args.max_parts,
        max_records=args.max_records,
    )
    if len(meta_df) == 0:
        raise ValueError(f"No CODE-15% records indexed from {code15_dir}")

    tr_df, va_df = split_code15_by_patient(meta_df, val_ratio=0.10, seed=args.seed)
    print(f"[+] Indexed {len(meta_df)} CODE-15% records (train={len(tr_df)}, val={len(va_df)})", flush=True)

    tr_ds = CODE15StreamingDataset(tr_df, target_fs=args.sampling_rate, target_samples=args.sampling_rate * 10, selected_leads=selected_leads)
    va_ds = CODE15StreamingDataset(va_df, target_fs=args.sampling_rate, target_samples=args.sampling_rate * 10, selected_leads=selected_leads)

    # num_workers=0 keeps lazy HDF5 file handles safe across Windows and Colab
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CODE15PretrainResNetSE(
        in_channels=len(selected_leads),
        base_channels=args.base_channels,
        num_labels=len(CODE15_LABEL_COLS),
        dropout=0.25,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = models_dir / f"code15_pretrained_backbone_{lead_tag}.pt"
    best_macro = -1.0
    best_epoch = 0
    best_per_label: Dict[str, float] = {}
    history: List[Dict[str, Any]] = []

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            n_seen = 0
            for bx, by, _ in tr_loader:
                bx = bx.to(device)
                by = by.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(bx)
                    loss = criterion(logits, by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item()) * len(bx)
                n_seen += len(bx)
            scheduler.step()
            avg_loss = running_loss / max(1, n_seen)

            model.eval()
            all_y: List[np.ndarray] = []
            all_p: List[np.ndarray] = []
            with torch.no_grad():
                for bx, by, _ in va_loader:
                    bx = bx.to(device)
                    probs = torch.sigmoid(model(bx)).cpu().numpy()
                    all_y.append(by.numpy())
                    all_p.append(probs)
            y_val = np.concatenate(all_y, axis=0) if all_y else np.zeros((0, len(CODE15_LABEL_COLS)))
            p_val = np.concatenate(all_p, axis=0) if all_p else np.zeros((0, len(CODE15_LABEL_COLS)))
            macro_auc, per_label = _compute_macro_auroc(y_val, p_val)
            score = macro_auc if np.isfinite(macro_auc) else 0.0
            history.append({"epoch": epoch, "train_loss": round(avg_loss, 5), "val_macro_auroc": round(score, 4)})
            print(f"  Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_macro_auroc={macro_auc:.4f}", flush=True)

            if score > best_macro or epoch == 1:
                best_macro = score
                best_epoch = epoch
                best_per_label = per_label
                torch.save(
                    {
                        "backbone_state_dict": model.extract_backbone_state_dict(),
                        "in_channels": len(selected_leads),
                        "base_channels": args.base_channels,
                        "selected_leads": selected_leads,
                        "sampling_rate": args.sampling_rate,
                        "label_cols": CODE15_LABEL_COLS,
                        "best_epoch": best_epoch,
                        "val_macro_auroc": best_macro,
                        "val_per_label_auroc": best_per_label,
                    },
                    ckpt_path,
                )
    finally:
        tr_ds.close()
        va_ds.close()

    summary = {
        "device": str(device),
        "selected_leads": selected_leads,
        "sampling_rate": args.sampling_rate,
        "n_train": int(len(tr_df)),
        "n_val": int(len(va_df)),
        "best_epoch": int(best_epoch),
        "best_val_macro_auroc": round(float(best_macro), 4),
        "best_val_per_label_auroc": best_per_label,
        "backbone_checkpoint": str(ckpt_path),
        "history": history,
    }
    report_path = metrics_dir / f"code15_pretrain_{lead_tag}_metrics.json"
    save_json(summary, report_path)
    print(f"\n[+] Saved CODE-15% backbone: {ckpt_path}", flush=True)
    print(f"[+] Saved pretrain metrics:   {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-label CODE-15% pre-training for ResNet-SE backbone.")
    parser.add_argument("--mock", action="store_true", help="Fast offline synthetic end-to-end test.")
    parser.add_argument("--code15-dir", type=str, default=None, help="Directory with exams.csv & exams_part*.hdf5.")
    parser.add_argument("--leads", type=str, default="I,II,V2,V5")
    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--max-parts", type=int, default=2, help="Limit HDF5 parts to keep Colab disk/time fast.")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=".")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_code15_pretrain(args)


if __name__ == "__main__":
    main()
