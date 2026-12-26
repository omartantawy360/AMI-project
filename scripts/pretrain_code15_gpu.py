"""Multi-label encoder pre-training on CODE-15% + optional SPHDB (Shandong).

Pre-trains either `resnet_se` or `inception1d` backbone blocks (`stem`, `layer1`..`layer4`)
on the 7 aligned clinical labels: ['1dAVb', 'RBBB', 'LBBB', 'SB', 'AF', 'ST', 'normal_ecg'].
Defaults to 6 CODE-15% HDF5 parts (~115k ECGs) + full SPHDB (25,770 ECGs) = ~140k ECGs.

Supports `--mock` for fast offline end-to-end verification on CPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import ConcatDataset, DataLoader

from ami_detection.architectures import BACKBONE_PREFIXES, build_backbone_model
from ami_detection.code15_loader import (
    CODE15_LABEL_COLS,
    CODE15StreamingDataset,
    create_synthetic_code15_dataset,
    index_code15_dataset,
    split_code15_by_patient,
)
from ami_detection.sphdb_loader import (
    SPHDBDataset,
    create_synthetic_sphdb_dataset,
    index_sphdb_dataset,
)
from ami_detection.utils import ensure_dir, save_json, set_seed


class MultiLabelPretrainWrapper(nn.Module):
    """Wraps a backbone architecture (`resnet_se` or `inception1d`) with a 7-class head."""

    def __init__(
        self,
        arch: str = "resnet_se",
        in_channels: int = 4,
        base_channels: int = 32,
        num_labels: int = len(CODE15_LABEL_COLS),
        dropout: float = 0.25,
    ):
        super().__init__()
        self.arch = str(arch).strip().lower()
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        base = build_backbone_model(
            arch=self.arch,
            in_channels=in_channels,
            base_channels=base_channels,
            num_classes=num_labels,
            dropout=dropout,
        )
        # Keep exact layer names so backbone_state_dict loads 1:1 into Stage 2 fine-tuning
        self.stem = base.stem
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.pool = base.pool
        self.head = base.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(self.pool(h).squeeze(-1))

    def extract_backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if k.startswith(BACKBONE_PREFIXES)
        }


# Backwards-compatible alias
CODE15PretrainResNetSE = MultiLabelPretrainWrapper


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

    arch = str(args.arch).strip().lower()
    selected_leads = [s.strip() for s in args.leads.split(",") if s.strip()]
    lead_tag = "_".join(selected_leads)
    seq_len = int(args.sampling_rate) * 10
    print("=" * 72, flush=True)
    print(f"  STAGE 1 PRE-TRAINING | arch={arch} | Leads={selected_leads} | Device={device}", flush=True)
    print("=" * 72, flush=True)

    sphdb_dir: Optional[Path] = Path(args.sphdb_dir) if args.sphdb_dir else None
    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_code15_pretrain")
        code15_dir = create_synthetic_code15_dataset(mock_dir / "code15", n_records=24, n_parts=2)
        if sphdb_dir is None:
            sphdb_dir = create_synthetic_sphdb_dataset(mock_dir / "sphdb", n_records=18, fs=args.sampling_rate, duration_sec=10)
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
    tr_code_ds = CODE15StreamingDataset(tr_df, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads)
    va_code_ds = CODE15StreamingDataset(va_df, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads)
    print(f"[+] CODE-15%: train={len(tr_df)}, val={len(va_df)}", flush=True)

    train_parts: List[Any] = [tr_code_ds]
    val_parts: List[Any] = [va_code_ds]
    sphdb_info: Dict[str, Any] = {"used": False, "train": 0, "val": 0}

    if sphdb_dir is not None and sphdb_dir.exists():
        sph_df = index_sphdb_dataset(sphdb_dir, max_records=args.sphdb_max_records, include_excluded=True)
        if len(sph_df) > 0:
            sph_tr, sph_va = split_code15_by_patient(sph_df, val_ratio=0.10, seed=args.seed)
            train_parts.append(SPHDBDataset(sph_tr, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads, mode="multilabel"))
            val_parts.append(SPHDBDataset(sph_va, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads, mode="multilabel"))
            sphdb_info = {"used": True, "train": int(len(sph_tr)), "val": int(len(sph_va))}
            print(f"[+] SPHDB Shandong: train={len(sph_tr)}, val={len(sph_va)}", flush=True)

    tr_ds = ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
    va_ds = ConcatDataset(val_parts) if len(val_parts) > 1 else val_parts[0]

    def _pretrain_collate(batch: List[Any]) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
        xs = torch.stack([b[0] for b in batch], dim=0)
        ys = torch.stack([b[1] for b in batch], dim=0)
        infos = [b[2] for b in batch]
        return xs, ys, infos

    # num_workers=0 keeps lazy HDF5 file handles safe across Windows and Kaggle/Colab
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=_pretrain_collate)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=_pretrain_collate)

    model = MultiLabelPretrainWrapper(
        arch=arch,
        in_channels=len(selected_leads),
        base_channels=args.base_channels,
        num_labels=len(CODE15_LABEL_COLS),
        dropout=0.25,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_name = (
        f"code15_pretrained_backbone_{lead_tag}.pt"
        if arch == "resnet_se"
        else f"code15_pretrained_backbone_{arch}_{lead_tag}.pt"
    )
    ckpt_path = models_dir / ckpt_name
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
                        "arch": arch,
                        "backbone_state_dict": model.extract_backbone_state_dict(),
                        "in_channels": len(selected_leads),
                        "base_channels": args.base_channels,
                        "selected_leads": selected_leads,
                        "sampling_rate": args.sampling_rate,
                        "label_cols": CODE15_LABEL_COLS,
                        "sphdb_used": sphdb_info["used"],
                        "best_epoch": best_epoch,
                        "val_macro_auroc": best_macro,
                        "val_per_label_auroc": best_per_label,
                    },
                    ckpt_path,
                )
    finally:
        tr_code_ds.close()
        va_code_ds.close()

    summary = {
        "arch": arch,
        "device": str(device),
        "selected_leads": selected_leads,
        "sampling_rate": args.sampling_rate,
        "code15_train": int(len(tr_df)),
        "code15_val": int(len(va_df)),
        "sphdb": sphdb_info,
        "best_epoch": int(best_epoch),
        "best_val_macro_auroc": round(float(best_macro), 4),
        "best_val_per_label_auroc": best_per_label,
        "backbone_checkpoint": str(ckpt_path),
        "history": history,
    }
    report_path = metrics_dir / f"code15_pretrain_{arch}_{lead_tag}_metrics.json"
    save_json(summary, report_path)
    print(f"\n[+] Saved pretrained backbone ({arch}): {ckpt_path}", flush=True)
    print(f"[+] Saved pretrain metrics:              {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-label CODE-15% + SPHDB pre-training.")
    parser.add_argument("--mock", action="store_true", help="Fast offline synthetic end-to-end test.")
    parser.add_argument("--arch", type=str, default="resnet_se", choices=["resnet_se", "inception1d"])
    parser.add_argument("--code15-dir", type=str, default=None, help="Directory with exams.csv & exams_part*.hdf5.")
    parser.add_argument("--sphdb-dir", type=str, default=None, help="Optional SPHDB Shandong directory.")
    parser.add_argument("--sphdb-max-records", type=int, default=None)
    parser.add_argument("--leads", type=str, default="I,II,V2,V5")
    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--max-parts", type=int, default=6, help="CODE-15% HDF5 parts (default 6 ≈ 115k ECGs).")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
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
