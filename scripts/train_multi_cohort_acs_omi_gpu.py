"""Balanced multi-cohort 500 Hz trainer (PTB-XL + ACS/OMI + Chapman + CinC 2021 + SPHDB).

Upgrades over v1 (`M5`):
  1. Multi-architecture support (`--arch resnet_se|inception1d`).
  2. Soft domain-balanced sampling (`--sampling-mode soft_balanced`, w = count^-0.5)
     preventing the harsh oversampling domain shift seen on PTB-XL Fold 10.
  3. Two-Stage Transfer Learning (`--stage2-finetune-epochs 5 --stage2-lr 1e-4`):
     after joint convergence across all cohorts, performs a gentle low-LR
     calibration pass on clean PTB-XL + ACS/OMI.
  4. Optional CODE-15% + SPHDB pretrained backbone (`--init-backbone`).
  5. Optional SPHDB Shandong cohort (`--sphdb-dir`).
  6. Unified INT8 C99 header export (`--export-int8`) for ESP32-S3.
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
from torch.utils.data import DataLoader, WeightedRandomSampler

from ami_detection.architectures import build_backbone_model, export_model_int8
from ami_detection.chapman_loader import (
    ChapmanECGDataset,
    create_synthetic_chapman_dataset,
    index_chapman_dataset,
    sample_prioritized_negatives,
)
from ami_detection.cinc2021_loader import (
    CinC2021ECGDataset,
    create_synthetic_cinc2021_dataset,
    index_cinc2021_dataset,
)
from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.dataset import PTBXLECGDataset
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.figshare_acs_omi_loader import (
    ACSOMIECGDataset,
    create_synthetic_acs_omi_dataset,
    index_acs_omi_dataset,
    split_acs_omi_by_patient,
)
from ami_detection.sphdb_loader import (
    SPHDBDataset,
    create_synthetic_sphdb_dataset,
    index_sphdb_dataset,
)
from ami_detection.sqi import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature_scaler,
    sigmoid_np,
)
from ami_detection.utils import check_patient_leakage, ensure_dir, save_json, set_seed

from scripts.kaggle_train_siamese_chapman import BinaryFocalLoss, resolve_chapman_dir
from scripts.train_4lead_resnet_chapman_gpu import Float16ECGDataset, predict_f16_logits
from scripts.train_mega_ensemble_v2 import (
    _build_subset_masks,
    _find_spec_threshold,
    _find_youden_threshold,
    _resolve_ptbxl_with_kagglehub,
    _safe_auroc,
)


def _preload_dataset_f16(
    ds: Any,
    n_channels: int,
    seq_len: int,
    label: str,
    subtype_key: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    n = len(ds)
    X = np.empty((n, n_channels, seq_len), dtype=np.float16)
    y = np.empty(n, dtype=np.float32)
    pids: List[str] = []
    subtypes: List[str] = []
    kept = 0
    for i in range(n):
        try:
            sig, tgt, info = ds[i]
            X[kept] = sig.numpy().astype(np.float16)
            y[kept] = float(tgt.item())
            pids.append(str(info["patient_id"]))
            subtypes.append(str(info.get(subtype_key, "")) if subtype_key else "")
            kept += 1
        except Exception:
            continue
        if (i + 1) % 3000 == 0 or (i + 1) == n:
            print(f"  [{label}] Loaded {kept}/{i + 1} (of {n}) records", flush=True)
    return X[:kept], y[:kept], pids, subtypes


def _make_sampler(
    y: np.ndarray,
    cohort_tags: List[str],
    mode: str = "soft_balanced",
) -> Optional[WeightedRandomSampler]:
    """Return sampler based on mode: `soft_balanced` (count^-0.5), `weighted` (1/count), or `uniform`."""
    mode_l = str(mode).strip().lower()
    if mode_l == "uniform":
        return None
    power = 0.5 if mode_l == "soft_balanced" else 1.0
    keys = [(str(c), int(lbl)) for c, lbl in zip(cohort_tags, y)]
    counts: Dict[Tuple[str, int], int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    weights = np.array([(1.0 / max(1, counts[k])) ** power for k in keys], dtype=np.float64)
    return WeightedRandomSampler(weights=torch.from_numpy(weights), num_samples=len(y), replacement=True)


def _cap_negatives_by_ratio(
    df: pd.DataFrame,
    pos_count: int,
    max_neg_hard: int,
    max_neg_to_pos_ratio: float,
    seed: int,
    use_prioritized: bool = True,
) -> pd.DataFrame:
    neg_cap = int(max_neg_hard)
    if pos_count > 0 and max_neg_to_pos_ratio > 0:
        ratio_cap = int(round(pos_count * max_neg_to_pos_ratio))
        neg_cap = min(neg_cap, max(1, ratio_cap))
    neg_df = df[df["target"] == 0]
    if len(neg_df) <= neg_cap:
        return neg_df.reset_index(drop=True)
    if use_prioritized and "group" in df.columns:
        return sample_prioritized_negatives(df, max_negatives=neg_cap, random_seed=seed)
    return neg_df.sample(n=neg_cap, random_state=seed).reset_index(drop=True)


def _load_init_backbone(model: nn.Module, backbone_ckpt: str, device: torch.device) -> int:
    payload = torch.load(backbone_ckpt, map_location=device, weights_only=False)
    state = payload.get("backbone_state_dict", payload.get("model_state_dict", payload))
    filtered = {k: v for k, v in state.items() if not k.startswith("head.")}
    model_state = model.state_dict()
    matched = {k: v for k, v in filtered.items() if k in model_state and model_state[k].shape == v.shape}
    model.load_state_dict(matched, strict=False)
    print(f"[+] Loaded {len(matched)}/{len(model_state)} tensors from backbone: {backbone_ckpt}", flush=True)
    return len(matched)


def _evaluate_acs_omi_subtypes(
    y_true: np.ndarray,
    probs: np.ndarray,
    subtypes: List[str],
    threshold: float,
) -> Dict[str, Any]:
    sub_arr = np.array(subtypes, dtype=object)
    preds = (probs >= threshold).astype(np.int64)
    breakdown: Dict[str, Any] = {}
    for st in sorted(set(subtypes)):
        if not st:
            continue
        mask = sub_arr == st
        n = int(mask.sum())
        y_st = y_true[mask]
        p_st = preds[mask]
        is_pos_group = bool(np.mean(y_st) >= 0.5)
        if is_pos_group:
            recall = float(np.mean(p_st == 1))
            breakdown[st] = {"n": n, "is_positive": True, "recall": round(recall, 4), "mean_prob": round(float(np.mean(probs[mask])), 4)}
        else:
            fpr = float(np.mean(p_st == 1))
            breakdown[st] = {"n": n, "is_positive": False, "fpr": round(fpr, 4), "spec": round(1.0 - fpr, 4), "mean_prob": round(float(np.mean(probs[mask])), 4)}
    return breakdown


def _run_training_epochs(
    model: nn.Module,
    loader: DataLoader,
    X_ptb_va: np.ndarray,
    y_ptb_va: np.ndarray,
    X_acs_va: Optional[np.ndarray],
    y_acs_va: Optional[np.ndarray],
    device: torch.device,
    use_amp: bool,
    criterion: nn.Module,
    epochs: int,
    lr: float,
    patience: int,
    ckpt_path: Path,
    meta_payload: Dict[str, Any],
    best_val_score: float,
    best_epoch_offset: int = 0,
    phase_label: str = "S1",
) -> Tuple[float, int, List[Dict[str, Any]]]:
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=max(1e-6, lr * 0.05))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_epoch = best_epoch_offset
    wait = 0
    history: List[Dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for bx, by in loader:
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
            n_seen += len(bx)
        scheduler.step()
        avg_loss = running_loss / max(1, n_seen)

        va_ptb_logits = predict_f16_logits(model, X_ptb_va, device)
        va_ptb_probs = sigmoid_np(va_ptb_logits)
        va_ptb_auc = _safe_auroc(y_ptb_va, va_ptb_probs)
        va_m = compute_classification_metrics(y_ptb_va, va_ptb_probs, threshold=0.35)

        val_msg = (
            f"  [{phase_label}] Ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | PTB-F9 AUROC={va_ptb_auc:.4f} "
            f"| Sens@0.35={va_m['sensitivity']:.3f} | Spec@0.35={va_m['specificity']:.3f}"
        )
        score = va_ptb_auc if np.isfinite(va_ptb_auc) else 0.0
        acs_va_auc = float("nan")
        if X_acs_va is not None and y_acs_va is not None and len(y_acs_va) > 0:
            acs_va_probs = sigmoid_np(predict_f16_logits(model, X_acs_va, device))
            acs_va_auc = _safe_auroc(y_acs_va, acs_va_probs)
            val_msg += f" | ACS-Val AUROC={acs_va_auc:.4f}"
            if np.isfinite(acs_va_auc):
                score = 0.65 * score + 0.35 * acs_va_auc
        print(val_msg, flush=True)

        history.append(
            {
                "phase": phase_label,
                "epoch": ep,
                "train_loss": round(avg_loss, 5),
                "ptb_val_auroc": round(va_ptb_auc if np.isfinite(va_ptb_auc) else 0.0, 4),
                "acs_val_auroc": round(acs_va_auc, 4) if np.isfinite(acs_va_auc) else None,
            }
        )

        if score > best_val_score or (best_epoch == 0 and ep == 1):
            best_val_score = score
            best_epoch = best_epoch_offset + ep
            wait = 0
            payload = dict(meta_payload)
            payload.update(
                {
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_score": best_val_score,
                }
            )
            torch.save(payload, ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"  [{phase_label}] Early stopping at ep {ep} (best_val_score={best_val_score:.4f})", flush=True)
                break

    return best_val_score, best_epoch, history


def run_multi_cohort_training(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    out_root = Path(args.output_dir)
    models_dir = ensure_dir(out_root / "models")
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")
    export_dir = ensure_dir(out_root / "exports" / "esp32_s3")

    arch = str(args.arch).strip().lower()
    selected_leads = [s.strip() for s in args.leads.split(",") if s.strip()]
    seq_len = int(args.sampling_rate) * 10
    lead_tag = "_".join(selected_leads)
    run_tag = f"{arch}_multicohort_{lead_tag}_{args.sampling_rate}hz"

    print("=" * 72, flush=True)
    print(
        f"  MULTI-COHORT TRAINING | arch={arch} | mode={args.sampling_mode} "
        f"| Leads={selected_leads} | {args.sampling_rate} Hz | Device={device}",
        flush=True,
    )
    print("=" * 72, flush=True)

    acs_dir: Optional[Path] = Path(args.acs_omi_dir) if args.acs_omi_dir else None
    chap_dir: Optional[Path] = None
    cinc_dir: Optional[Path] = Path(args.cinc_dir) if args.cinc_dir else None
    sphdb_dir: Optional[Path] = Path(args.sphdb_dir) if args.sphdb_dir else None

    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_multicohort")
        ptbxl_dir = mock_dir / "ptbxl"
        acs_dir = mock_dir / "acs_omi"
        chap_dir = mock_dir / "chapman"
        cinc_dir = mock_dir / "cinc2021"
        sphdb_dir = mock_dir / "sphdb"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=float(args.sampling_rate), n_samples=seq_len)
        create_synthetic_acs_omi_dataset(acs_dir, n_patients=25, records_per_patient=1, fs=int(args.sampling_rate), duration_sec=10)
        create_synthetic_chapman_dataset(chap_dir, n_records=21, fs=int(args.sampling_rate), duration_sec=10)
        create_synthetic_cinc2021_dataset(cinc_dir, n_records=15, fs=int(args.sampling_rate), duration_sec=10)
        create_synthetic_sphdb_dataset(sphdb_dir, n_records=15, fs=int(args.sampling_rate), duration_sec=10)
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)
        chap_dir = resolve_chapman_dir(args.chapman_dir) if args.chapman_dir else None

    # 1. Load PTB-XL anchor
    meta_ptb, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=args.sampling_rate)
    tr_ptb_df, va_ptb_df, te_ptb_df = get_patient_splits(map_diagnostic_labels(meta_ptb, scp_df, task="mi_vs_all"))

    ptb_tr_ds = PTBXLECGDataset(tr_ptb_df, ptbxl_dir, sampling_rate=args.sampling_rate, expected_channels=12, target_samples=seq_len, selected_leads=selected_leads)
    ptb_va_ds = PTBXLECGDataset(va_ptb_df, ptbxl_dir, sampling_rate=args.sampling_rate, expected_channels=12, target_samples=seq_len, selected_leads=selected_leads)
    ptb_te_ds = PTBXLECGDataset(te_ptb_df, ptbxl_dir, sampling_rate=args.sampling_rate, expected_channels=12, target_samples=seq_len, selected_leads=selected_leads)

    X_ptb_tr, y_ptb_tr, pids_ptb_tr, _ = _preload_dataset_f16(ptb_tr_ds, len(selected_leads), seq_len, "PTB-XL Train")
    X_ptb_va, y_ptb_va, pids_ptb_va, _ = _preload_dataset_f16(ptb_va_ds, len(selected_leads), seq_len, "PTB-XL Val-F9")
    X_ptb_te, y_ptb_te, pids_ptb_te, _ = _preload_dataset_f16(ptb_te_ds, len(selected_leads), seq_len, "PTB-XL Test-F10")

    X_tr_parts: List[np.ndarray] = [X_ptb_tr]
    y_tr_parts: List[np.ndarray] = [y_ptb_tr]
    pids_tr: List[str] = list(pids_ptb_tr)
    cohort_tags_tr: List[str] = ["ptbxl"] * len(y_ptb_tr)

    # Clean anchors for Stage 2 fine-tuning (PTB-XL + ACS/OMI only)
    s2_X_parts: List[np.ndarray] = [X_ptb_tr]
    s2_y_parts: List[np.ndarray] = [y_ptb_tr]
    s2_tags: List[str] = ["ptbxl"] * len(y_ptb_tr)

    pids_va = list(pids_ptb_va)
    pids_te = list(pids_ptb_te)
    cohort_summary: Dict[str, Any] = {
        "ptbxl": {"train": int(len(y_ptb_tr)), "train_pos": int(y_ptb_tr.sum()), "val": int(len(y_ptb_va)), "test": int(len(y_ptb_te))}
    }

    # 2. ACS/OMI (angiography-verified)
    X_acs_va: Optional[np.ndarray] = None
    y_acs_va: Optional[np.ndarray] = None
    X_acs_te: Optional[np.ndarray] = None
    y_acs_te: Optional[np.ndarray] = None
    sub_acs_te: List[str] = []
    if acs_dir is not None and acs_dir.exists():
        acs_df = index_acs_omi_dataset(acs_dir, prefer_raw=True, max_records=args.acs_max_records)
        if len(acs_df) > 0:
            acs_tr_df, acs_va_df, acs_te_df = split_acs_omi_by_patient(acs_df, seed=args.seed)
            Xa_tr, ya_tr, pa_tr, _ = _preload_dataset_f16(
                ACSOMIECGDataset(acs_tr_df, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads),
                len(selected_leads), seq_len, "ACS/OMI Train", subtype_key="subtype",
            )
            X_tr_parts.append(Xa_tr)
            y_tr_parts.append(ya_tr)
            pids_tr.extend(pa_tr)
            cohort_tags_tr.extend(["acs_omi"] * len(ya_tr))
            s2_X_parts.append(Xa_tr)
            s2_y_parts.append(ya_tr)
            s2_tags.extend(["acs_omi"] * len(ya_tr))

            if len(acs_va_df) > 0:
                X_acs_va, y_acs_va, pa_va, _ = _preload_dataset_f16(
                    ACSOMIECGDataset(acs_va_df, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads),
                    len(selected_leads), seq_len, "ACS/OMI Val", subtype_key="subtype",
                )
                pids_va.extend(pa_va)

            if len(acs_te_df) > 0:
                X_acs_te, y_acs_te, pa_te, sub_acs_te = _preload_dataset_f16(
                    ACSOMIECGDataset(acs_te_df, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads),
                    len(selected_leads), seq_len, "ACS/OMI Test", subtype_key="subtype",
                )
                pids_te.extend(pa_te)

            cohort_summary["acs_omi"] = {
                "train": int(len(ya_tr)),
                "train_pos": int(ya_tr.sum()),
                "val": int(len(y_acs_va)) if y_acs_va is not None else 0,
                "test": int(len(y_acs_te)) if y_acs_te is not None else 0,
                "subtype_counts_total": {str(k): int(v) for k, v in acs_df["subtype"].value_counts().to_dict().items()},
            }
            print(f"[+] ACS/OMI loaded: {cohort_summary['acs_omi']}", flush=True)

    total_pos_so_far = int(sum(int(np.sum(yp == 1)) for yp in y_tr_parts))

    # 3. Balanced Chapman-Shaoxing/Ningbo
    if chap_dir is not None and chap_dir.exists():
        chap_df = index_chapman_dataset(chap_dir)
        chap_mi = chap_df[chap_df["target"] == 1].copy()
        chap_neg = _cap_negatives_by_ratio(
            chap_df, pos_count=total_pos_so_far + len(chap_mi),
            max_neg_hard=args.chapman_max_negatives,
            max_neg_to_pos_ratio=args.max_neg_to_pos_ratio,
            seed=args.seed, use_prioritized=True,
        )
        comb_chap = pd.concat([chap_mi, chap_neg], axis=0, ignore_index=True)
        if len(comb_chap) > 0:
            Xc, yc, pc, _ = _preload_dataset_f16(
                ChapmanECGDataset(comb_chap, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads),
                len(selected_leads), seq_len, "Chapman Balanced",
            )
            X_tr_parts.append(Xc)
            y_tr_parts.append(yc)
            pids_tr.extend(pc)
            cohort_tags_tr.extend(["chapman"] * len(yc))
            cohort_summary["chapman"] = {"train": int(len(yc)), "train_pos": int(yc.sum()), "train_neg": int(np.sum(yc == 0))}
            print(f"[+] Chapman (balanced): {cohort_summary['chapman']}", flush=True)

    # 4. Balanced CinC 2021 (exclude_ptbxl=True strictly enforced!)
    if cinc_dir is not None and cinc_dir.exists():
        cinc_df = index_cinc2021_dataset(cinc_dir, cohorts=["georgia", "cpsc"], exclude_ptbxl=True, max_records=args.cinc_max_records)
        if len(cinc_df) > 0:
            cinc_mi = cinc_df[cinc_df["target"] == 1].copy()
            cinc_neg = _cap_negatives_by_ratio(
                cinc_df, pos_count=total_pos_so_far + len(cinc_mi),
                max_neg_hard=args.cinc_max_negatives,
                max_neg_to_pos_ratio=args.max_neg_to_pos_ratio,
                seed=args.seed, use_prioritized=True,
            )
            comb_cinc = pd.concat([cinc_mi, cinc_neg], axis=0, ignore_index=True)
            Xg, yg, pg, _ = _preload_dataset_f16(
                CinC2021ECGDataset(comb_cinc, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads),
                len(selected_leads), seq_len, "CinC2021 Balanced",
            )
            X_tr_parts.append(Xg)
            y_tr_parts.append(yg)
            pids_tr.extend(pg)
            cohort_tags_tr.extend(["cinc2021"] * len(yg))
            cohort_summary["cinc2021"] = {"train": int(len(yg)), "train_pos": int(yg.sum()), "train_neg": int(np.sum(yg == 0))}
            print(f"[+] CinC 2021 (balanced, no PTB-XL): {cohort_summary['cinc2021']}", flush=True)

    # 5. Balanced SPHDB (Shandong)
    if sphdb_dir is not None and sphdb_dir.exists():
        sph_df = index_sphdb_dataset(sphdb_dir, max_records=args.sphdb_max_records)
        if len(sph_df) > 0:
            sph_mi = sph_df[sph_df["target"] == 1].copy()
            sph_neg = _cap_negatives_by_ratio(
                sph_df, pos_count=total_pos_so_far + len(sph_mi),
                max_neg_hard=args.sphdb_max_negatives,
                max_neg_to_pos_ratio=args.max_neg_to_pos_ratio,
                seed=args.seed, use_prioritized=True,
            )
            comb_sph = pd.concat([sph_mi, sph_neg], axis=0, ignore_index=True)
            Xs, ys, ps, _ = _preload_dataset_f16(
                SPHDBDataset(comb_sph, target_fs=args.sampling_rate, target_samples=seq_len, selected_leads=selected_leads, mode="binary"),
                len(selected_leads), seq_len, "SPHDB Balanced",
            )
            X_tr_parts.append(Xs)
            y_tr_parts.append(ys)
            pids_tr.extend(ps)
            cohort_tags_tr.extend(["sphdb"] * len(ys))
            cohort_summary["sphdb"] = {"train": int(len(ys)), "train_pos": int(ys.sum()), "train_neg": int(np.sum(ys == 0))}
            print(f"[+] SPHDB (balanced): {cohort_summary['sphdb']}", flush=True)

    check_patient_leakage(train_patients=pids_tr, val_patients=pids_va, test_patients=pids_te)

    X_tr = np.concatenate(X_tr_parts, axis=0)
    y_tr = np.concatenate(y_tr_parts, axis=0)
    sampler = _make_sampler(y_tr, cohort_tags_tr, mode=args.sampling_mode)
    s1_loader = DataLoader(
        Float16ECGDataset(X_tr, y_tr, augment=True),
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=0,
    )
    print(f"\n[+] Stage 1 Combined Train: n={len(y_tr)} | pos={int(y_tr.sum())} | neg={int(np.sum(y_tr == 0))} (mode={args.sampling_mode})", flush=True)

    # 6. Build model (+ optional pretrained backbone)
    model = build_backbone_model(arch=arch, in_channels=len(selected_leads), base_channels=args.base_channels, num_classes=1, dropout=0.25).to(device)
    init_matched = _load_init_backbone(model, args.init_backbone, device) if args.init_backbone else 0

    criterion = BinaryFocalLoss(alpha=0.65, gamma=2.0)
    ckpt_path = models_dir / f"{run_tag}_best.pt"
    meta_payload = {
        "arch": arch,
        "in_channels": len(selected_leads),
        "base_channels": args.base_channels,
        "selected_leads": selected_leads,
        "sampling_rate": args.sampling_rate,
        "init_backbone": args.init_backbone,
        "sampling_mode": args.sampling_mode,
    }

    best_score, best_epoch, hist_s1 = _run_training_epochs(
        model=model, loader=s1_loader,
        X_ptb_va=X_ptb_va, y_ptb_va=y_ptb_va, X_acs_va=X_acs_va, y_acs_va=y_acs_va,
        device=device, use_amp=use_amp, criterion=criterion,
        epochs=args.epochs, lr=args.lr, patience=args.patience,
        ckpt_path=ckpt_path, meta_payload=meta_payload,
        best_val_score=-1.0, best_epoch_offset=0, phase_label="S1",
    )
    history = list(hist_s1)

    # Stage 2 gentle low-LR calibration fine-tuning on clean PTB-XL + ACS/OMI
    if args.stage2_finetune_epochs > 0:
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
        X_s2 = np.concatenate(s2_X_parts, axis=0)
        y_s2 = np.concatenate(s2_y_parts, axis=0)
        s2_sampler = _make_sampler(y_s2, s2_tags, mode="soft_balanced")
        s2_loader = DataLoader(
            Float16ECGDataset(X_s2, y_s2, augment=False),
            batch_size=args.batch_size,
            sampler=s2_sampler,
            shuffle=(s2_sampler is None),
            num_workers=0,
        )
        print(f"\n[+] Stage 2 Fine-Tune (clean PTB-XL + ACS/OMI): n={len(y_s2)} | lr={args.stage2_lr}", flush=True)
        best_score, best_epoch, hist_s2 = _run_training_epochs(
            model=model, loader=s2_loader,
            X_ptb_va=X_ptb_va, y_ptb_va=y_ptb_va, X_acs_va=X_acs_va, y_acs_va=y_acs_va,
            device=device, use_amp=use_amp, criterion=criterion,
            epochs=args.stage2_finetune_epochs, lr=args.stage2_lr, patience=max(3, args.stage2_finetune_epochs),
            ckpt_path=ckpt_path, meta_payload=meta_payload,
            best_val_score=best_score, best_epoch_offset=args.epochs, phase_label="S2",
        )
        history.extend(hist_s2)

    # 7. Calibrate & tune thresholds strictly on PTB-XL Fold 9
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    va_logits = predict_f16_logits(model, X_ptb_va, device)
    temperature = fit_temperature_scaler(va_logits, y_ptb_va)
    va_cal_probs = apply_temperature_scaling(va_logits, temperature)
    va_norm_mask, va_card_mask = _build_subset_masks(va_ptb_df, scp_df)
    thr_fpr4_norm = (
        _find_spec_threshold(y_ptb_va[va_norm_mask], va_cal_probs[va_norm_mask], min_spec=0.96)
        if np.sum(va_norm_mask & (y_ptb_va == 0)) > 0
        else _find_spec_threshold(y_ptb_va, va_cal_probs, min_spec=0.96)
    )
    thr_youden_card = (
        _find_youden_threshold(y_ptb_va[va_card_mask], va_cal_probs[va_card_mask])
        if np.sum(va_card_mask) > 0 and len(np.unique(y_ptb_va[va_card_mask])) == 2
        else _find_youden_threshold(y_ptb_va, va_cal_probs)
    )

    # 8. Dual untouched test evaluation
    te_ptb_logits = predict_f16_logits(model, X_ptb_te, device)
    te_ptb_probs = apply_temperature_scaling(te_ptb_logits, temperature)
    te_norm_mask, te_card_mask = _build_subset_masks(te_ptb_df, scp_df)

    ptb_results: Dict[str, Any] = {}
    print(f"\n=== PTB-XL Fold 10 ({arch}, Untouched Test) ===", flush=True)
    for cname, mask in [("ami_vs_norm", te_norm_mask), ("mi_vs_all", np.ones(len(y_ptb_te), dtype=bool)), ("cardiac_only", te_card_mask)]:
        if int(mask.sum()) == 0:
            ptb_results[cname] = {"n": 0}
            continue
        yc, pc = y_ptb_te[mask], te_ptb_probs[mask]
        entry = {
            "n": int(mask.sum()),
            "at_0_35": compute_classification_metrics(yc, pc, threshold=0.35),
            "at_0_50": compute_classification_metrics(yc, pc, threshold=0.50),
            "at_fpr4_norm": compute_classification_metrics(yc, pc, threshold=thr_fpr4_norm),
            "at_youden_cardiac": compute_classification_metrics(yc, pc, threshold=thr_youden_card),
            "calibration": compute_calibration_metrics(yc, pc),
        }
        ptb_results[cname] = entry
        m = entry["at_0_35"]
        print(
            f"  [{cname:12s}] AUROC={m['auroc']:.4f} | Sens@0.35={m['sensitivity']*100:.2f}% "
            f"| Spec@0.35={m['specificity']*100:.2f}% | FPR={(1-m['specificity'])*100:.2f}% | Acc={m['accuracy']*100:.2f}%",
            flush=True,
        )

    acs_test_results: Dict[str, Any] = {"evaluated": False}
    if X_acs_te is not None and y_acs_te is not None and len(y_acs_te) > 0:
        te_acs_probs = apply_temperature_scaling(predict_f16_logits(model, X_acs_te, device), temperature)
        overall_035 = compute_classification_metrics(y_acs_te, te_acs_probs, threshold=0.35)
        sub_035 = _evaluate_acs_omi_subtypes(y_acs_te, te_acs_probs, sub_acs_te, threshold=0.35)
        acs_test_results = {
            "evaluated": True,
            "n": int(len(y_acs_te)),
            "at_0_35": overall_035,
            "at_0_50": compute_classification_metrics(y_acs_te, te_acs_probs, threshold=0.50),
            "subtypes_at_0_35": sub_035,
        }
        print(f"\n=== ACS/OMI Held-Out Angiography Test (n={len(y_acs_te)}) ===", flush=True)
        print(
            f"  [overall     ] AUROC={overall_035['auroc']:.4f} | Sens@0.35={overall_035['sensitivity']*100:.2f}% "
            f"| Spec@0.35={overall_035['specificity']*100:.2f}% | FPR={(1-overall_035['specificity'])*100:.2f}%",
            flush=True,
        )

    export_info: Optional[Dict[str, Any]] = None
    if args.export_int8:
        export_info = export_model_int8(
            model=model, arch=arch, in_channels=len(selected_leads), seq_len=seq_len,
            base_channels=args.base_channels,
            out_npz=models_dir / f"{run_tag}_int8.npz",
            out_header=export_dir / f"cardioguard_{run_tag}_int8.h",
            symbol_prefix=f"cg_{arch}_{lead_tag}_{args.sampling_rate}hz",
            temperature=temperature, threshold_medical=thr_fpr4_norm, num_classes=1,
        )
        print(f"\n[+] Exported INT8 header: {export_info['header_path']} ({export_info['header_file_kb']} KB, max_logit_diff={export_info['max_logit_diff']})", flush=True)

    summary = {
        "run_tag": run_tag,
        "arch": arch,
        "sampling_mode": args.sampling_mode,
        "stage2_finetune_epochs": int(args.stage2_finetune_epochs),
        "device": str(device),
        "selected_leads": selected_leads,
        "sampling_rate": args.sampling_rate,
        "init_backbone": args.init_backbone,
        "init_backbone_tensors_loaded": init_matched,
        "best_epoch": int(best_epoch),
        "best_val_score": round(float(best_score), 4),
        "cohorts": cohort_summary,
        "temperature": round(float(temperature), 6),
        "thresholds": {"fpr4_norm": thr_fpr4_norm, "youden_cardiac": thr_youden_card},
        "checkpoint_path": str(ckpt_path),
        "ptbxl_fold10": ptb_results,
        "acs_omi_test": acs_test_results,
        "int8_export": export_info,
        "history": history,
    }
    report_path = metrics_dir / f"{run_tag}_metrics.json"
    save_json(summary, report_path)
    print(f"[+] Saved checkpoint: {ckpt_path}", flush=True)
    print(f"[+] Saved metrics:    {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Two-stage balanced multi-cohort 500 Hz trainer.")
    parser.add_argument("--mock", action="store_true", help="Fast offline synthetic end-to-end test.")
    parser.add_argument("--arch", type=str, default="resnet_se", choices=["resnet_se", "inception1d", "xresnet1d101", "code_resnet1d"])
    parser.add_argument("--sampling-mode", type=str, default="soft_balanced", choices=["soft_balanced", "uniform", "weighted"])
    parser.add_argument("--stage2-finetune-epochs", type=int, default=5)
    parser.add_argument("--stage2-lr", type=float, default=1e-4)
    parser.add_argument("--ptbxl-dir", type=str, default=None)
    parser.add_argument("--acs-omi-dir", type=str, default=None)
    parser.add_argument("--acs-max-records", type=int, default=None)
    parser.add_argument("--chapman-dir", type=str, default=None)
    parser.add_argument("--chapman-max-negatives", type=int, default=4500)
    parser.add_argument("--cinc-dir", type=str, default=None)
    parser.add_argument("--cinc-max-records", type=int, default=None)
    parser.add_argument("--cinc-max-negatives", type=int, default=3500)
    parser.add_argument("--sphdb-dir", type=str, default=None)
    parser.add_argument("--sphdb-max-records", type=int, default=None)
    parser.add_argument("--sphdb-max-negatives", type=int, default=3500)
    parser.add_argument("--max-neg-to-pos-ratio", type=float, default=2.5)
    parser.add_argument("--leads", type=str, default="I,II,V2,V5")
    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--init-backbone", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-int8", action="store_true")
    parser.add_argument("--output-dir", type=str, default=".")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_multi_cohort_training(args)


if __name__ == "__main__":
    main()
