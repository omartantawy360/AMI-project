"""Extract 12-Lead `wanglab/ecg-fm` (MIMIC-IV-ECG + PhysioNet 2021) Teacher Predictions.

Runs in pure PyTorch (Python 3.12/3.13 native, zero `fairseq_signals` dependency).
Produces `ecgfm_teacher_predictions.npz` to plug directly into
`scripts/build_super_ensemble_and_distill.py --ecgfm-npz ...` for Cross-Lead
Privileged Knowledge Distillation (12-Lead Foundation Teacher -> 4-Lead / 1-Lead ESP32-S3).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.dataset import PTBXLECGDataset
from ami_detection.ecg_fm_adapter import (
    ECG_FM_INFARCTION_IDX,
    ECG_FM_LEAD_ORDER,
    ECGFMBackbone,
    ECGFMClassifier,
    extract_ecgfm_features,
    load_ecg_fm_checkpoint,
)
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.figshare_acs_omi_loader import (
    ACSOMIECGDataset,
    create_synthetic_acs_omi_dataset,
    index_acs_omi_dataset,
    split_acs_omi_by_patient,
)
from ami_detection.utils import ensure_dir, save_json, set_seed
from scripts.train_mega_ensemble_v2 import _build_subset_masks, _resolve_ptbxl_with_kagglehub

HF_ECGFM_FINETUNED_URL = "https://huggingface.co/wanglab/ecg-fm/resolve/main/mimic_iv_ecg_finetuned.pt"


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _preload_12lead_ptbxl(df: Any, ptbxl_dir: Path, fs: int, seq_len: int, tag: str) -> np.ndarray:
    ds = PTBXLECGDataset(
        df, ptbxl_dir, sampling_rate=fs, expected_channels=12,
        target_samples=seq_len, selected_leads=ECG_FM_LEAD_ORDER,
    )
    arr = np.empty((len(ds), 12, seq_len), dtype=np.float16)
    bad = 0
    for i in range(len(ds)):
        try:
            sig, _, _ = ds[i]
            arr[i] = sig.numpy().astype(np.float16)
        except Exception:
            arr[i] = 0.0
            bad += 1
        if (i + 1) % 3000 == 0 or (i + 1) == len(ds):
            print(f"  [{tag}] Loaded {i + 1}/{len(ds)} records", flush=True)
    if bad > 0:
        print(f"  [!] [{tag}] Zero-filled {bad}/{len(ds)} unreadable/corrupted records", flush=True)
    return arr


def _preload_12lead_acs(df: Any, fs: int, seq_len: int, tag: str) -> np.ndarray:
    ds = ACSOMIECGDataset(df, target_fs=fs, target_samples=seq_len, selected_leads=ECG_FM_LEAD_ORDER)
    arr = np.empty((len(ds), 12, seq_len), dtype=np.float16)
    bad = 0
    for i in range(len(ds)):
        try:
            sig, _, _ = ds[i]
            arr[i] = sig.numpy().astype(np.float16)
        except Exception:
            arr[i] = 0.0
            bad += 1
        if (i + 1) % 3000 == 0 or (i + 1) == len(ds):
            print(f"  [{tag}] Loaded {i + 1}/{len(ds)} records", flush=True)
    if bad > 0:
        print(f"  [!] [{tag}] Zero-filled {bad}/{len(ds)} unreadable/corrupted records", flush=True)
    return arr


def _download_ecgfm_ckpt(dest_dir: Path) -> Path:
    dest = dest_dir / "mimic_iv_ecg_finetuned.pt"
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"[+] Using cached ECG-FM checkpoint: {dest}", flush=True)
        return dest
    print(f"[+] Downloading wanglab/ecg-fm finetuned checkpoint -> {dest}...", flush=True)
    try:
        from huggingface_hub import hf_hub_download

        path_str = hf_hub_download(repo_id="wanglab/ecg-fm", filename="mimic_iv_ecg_finetuned.pt")
        return Path(path_str)
    except Exception as exc:
        print(f"[!] huggingface_hub unavailable ({exc}); downloading via urllib...", flush=True)
        urllib.request.urlretrieve(HF_ECGFM_FINETUNED_URL, dest)
        return dest


def _train_mlp_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    epochs: int = 20,
    seed: int = 42,
) -> Tuple[nn.Module, float]:
    set_seed(seed)
    in_dim = int(X_tr.shape[1])
    net = nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(256, 64),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(64, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    pos = max(1.0, float(np.sum(y_tr == 1)))
    neg = max(1.0, float(np.sum(y_tr == 0)))
    pos_w = torch.tensor([min(8.0, neg / pos)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).unsqueeze(1)),
        batch_size=256,
        shuffle=True,
    )
    best_auc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    va_t = torch.from_numpy(X_va).to(device)

    for _ in range(epochs):
        net.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(net(bx), by)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vp = torch.sigmoid(net(va_t).squeeze(1)).cpu().numpy()
        auc = _safe_auc(y_va, vp)
        if np.isfinite(auc) and auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    return net, float(best_auc)


def _concat_feats(feat_dict: Dict[str, np.ndarray]) -> np.ndarray:
    if "probs" in feat_dict:
        return np.concatenate([feat_dict["embeddings"], feat_dict["probs"]], axis=1).astype(np.float32)
    return feat_dict["embeddings"].astype(np.float32)


def run_extract_ecgfm_teacher(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = ensure_dir(Path(args.output_dir))
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")
    fs = int(args.sampling_rate)
    seq_len = fs * 10

    print("=" * 72, flush=True)
    print(f"  12-LEAD ECG-FM TEACHER EXTRACTION | Device={device}", flush=True)
    print("=" * 72, flush=True)

    acs_dir: Optional[Path] = Path(args.acs_omi_dir) if args.acs_omi_dir else None
    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_ecgfm")
        ptbxl_dir = mock_dir / "ptbxl"
        acs_dir = mock_dir / "acs_omi"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=float(fs), n_samples=seq_len)
        create_synthetic_acs_omi_dataset(acs_dir, n_patients=25, records_per_patient=1, fs=fs, duration_sec=10)
        backbone = ECGFMBackbone(
            in_d=12, conv_layers=[(16, 4, 4), (32, 4, 4)],
            embed_dim=32, ffn_dim=64, n_layers=2, n_heads=2,
            conv_pos=8, conv_pos_groups=4,
        )
        model = ECGFMClassifier(backbone, num_labels=17).to(device)
        model.eval()
        ckpt_info: Dict[str, Any] = {"mode": "mock", "embed_dim": 32, "num_labels": 17}
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)
        ckpt_path = Path(args.ckpt_path) if args.ckpt_path else _download_ecgfm_ckpt(out_root)
        model, ckpt_info = load_ecg_fm_checkpoint(ckpt_path, device)
        print(f"[+] Loaded ECG-FM: matched={ckpt_info['matched_keys']}/{ckpt_info['total_model_keys']} keys | embed={ckpt_info['embed_dim']} | labels={ckpt_info['num_labels']}", flush=True)

    meta_ptb, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=fs)
    tr_df, va_df, te_df = get_patient_splits(map_diagnostic_labels(meta_ptb, scp_df, task="mi_vs_all"))
    y_ptb_tr = tr_df["target"].to_numpy(dtype=np.float32)
    y_ptb_va = va_df["target"].to_numpy(dtype=np.float32)
    y_ptb_te = te_df["target"].to_numpy(dtype=np.float32)

    X_ptb_tr = _preload_12lead_ptbxl(tr_df, ptbxl_dir, fs, seq_len, "PTB-XL 12L Train")
    X_ptb_va = _preload_12lead_ptbxl(va_df, ptbxl_dir, fs, seq_len, "PTB-XL 12L Val-F9")
    X_ptb_te = _preload_12lead_ptbxl(te_df, ptbxl_dir, fs, seq_len, "PTB-XL 12L Test-F10")

    f_ptb_tr = extract_ecgfm_features(model, X_ptb_tr, device, batch_size=args.batch_size, label="ECG-FM PTB-Tr")
    f_ptb_va = extract_ecgfm_features(model, X_ptb_va, device, batch_size=args.batch_size, label="ECG-FM PTB-Va")
    f_ptb_te = extract_ecgfm_features(model, X_ptb_te, device, batch_size=args.batch_size, label="ECG-FM PTB-Te")

    has_acs = False
    f_acs_tr = f_acs_va = f_acs_te = None
    y_acs_tr = y_acs_va = y_acs_te = None
    if acs_dir is not None and acs_dir.exists():
        acs_df = index_acs_omi_dataset(acs_dir)
        acs_tr_df, acs_va_df, acs_te_df = split_acs_omi_by_patient(acs_df, seed=args.seed)
        if len(acs_tr_df) > 0 and len(acs_va_df) > 0 and len(acs_te_df) > 0:
            has_acs = True
            y_acs_tr = acs_tr_df["target"].to_numpy(dtype=np.float32)
            y_acs_va = acs_va_df["target"].to_numpy(dtype=np.float32)
            y_acs_te = acs_te_df["target"].to_numpy(dtype=np.float32)
            X_acs_tr = _preload_12lead_acs(acs_tr_df, fs, seq_len, "ACS/OMI 12L Train")
            X_acs_va = _preload_12lead_acs(acs_va_df, fs, seq_len, "ACS/OMI 12L Val")
            X_acs_te = _preload_12lead_acs(acs_te_df, fs, seq_len, "ACS/OMI 12L Test")
            f_acs_tr = extract_ecgfm_features(model, X_acs_tr, device, batch_size=args.batch_size, label="ECG-FM ACS-Tr")
            f_acs_va = extract_ecgfm_features(model, X_acs_va, device, batch_size=args.batch_size, label="ECG-FM ACS-Va")
            f_acs_te = extract_ecgfm_features(model, X_acs_te, device, batch_size=args.batch_size, label="ECG-FM ACS-Te")

    # Fit StandardScaler + LogisticRegression + 2-Layer MLP Probe
    M_ptb_tr = _concat_feats(f_ptb_tr)
    M_ptb_va = _concat_feats(f_ptb_va)
    M_ptb_te = _concat_feats(f_ptb_te)

    if has_acs and f_acs_tr is not None and f_acs_va is not None and f_acs_te is not None:
        M_tr_fit = np.concatenate([M_ptb_tr, _concat_feats(f_acs_tr)], axis=0)
        y_tr_fit = np.concatenate([y_ptb_tr, y_acs_tr], axis=0)
    else:
        M_tr_fit, y_tr_fit = M_ptb_tr, y_ptb_tr

    scaler = StandardScaler()
    M_tr_s = scaler.fit_transform(M_tr_fit).astype(np.float32)
    M_ptb_tr_s = scaler.transform(M_ptb_tr).astype(np.float32)
    M_ptb_va_s = scaler.transform(M_ptb_va).astype(np.float32)
    M_ptb_te_s = scaler.transform(M_ptb_te).astype(np.float32)

    lr = LogisticRegression(C=0.25, max_iter=500, class_weight="balanced", random_state=args.seed)
    lr.fit(M_tr_s, y_tr_fit)
    lr_ptb_tr = lr.predict_proba(M_ptb_tr_s)[:, 1].astype(np.float32)
    lr_ptb_va = lr.predict_proba(M_ptb_va_s)[:, 1].astype(np.float32)
    lr_ptb_te = lr.predict_proba(M_ptb_te_s)[:, 1].astype(np.float32)

    mlp, mlp_va_auc = _train_mlp_probe(M_tr_s, y_tr_fit, M_ptb_va_s, y_ptb_va, device=device, epochs=args.probe_epochs, seed=args.seed)
    with torch.no_grad():
        mlp_ptb_tr = torch.sigmoid(mlp(torch.from_numpy(M_ptb_tr_s).to(device)).squeeze(1)).cpu().numpy().astype(np.float32)
        mlp_ptb_va = torch.sigmoid(mlp(torch.from_numpy(M_ptb_va_s).to(device)).squeeze(1)).cpu().numpy().astype(np.float32)
        mlp_ptb_te = torch.sigmoid(mlp(torch.from_numpy(M_ptb_te_s).to(device)).squeeze(1)).cpu().numpy().astype(np.float32)

    # Blend LR + MLP (+ zero-shot Infarction head if available) strictly on Val Fold 9
    has_zs = "probs" in f_ptb_tr and f_ptb_tr["probs"].shape[1] > ECG_FM_INFARCTION_IDX
    zs_ptb_va = f_ptb_va["probs"][:, ECG_FM_INFARCTION_IDX] if has_zs else None
    zs_ptb_te = f_ptb_te["probs"][:, ECG_FM_INFARCTION_IDX] if has_zs else None

    best_alpha, best_va_auc = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        vp = alpha * mlp_ptb_va + (1.0 - alpha) * lr_ptb_va
        auc = _safe_auc(y_ptb_va, vp)
        if np.isfinite(auc) and auc > best_va_auc:
            best_va_auc = auc
            best_alpha = float(alpha)

    ptb_tr_p = (best_alpha * mlp_ptb_tr + (1.0 - best_alpha) * lr_ptb_tr).astype(np.float32)
    ptb_va_p = (best_alpha * mlp_ptb_va + (1.0 - best_alpha) * lr_ptb_va).astype(np.float32)
    ptb_te_p = (best_alpha * mlp_ptb_te + (1.0 - best_alpha) * lr_ptb_te).astype(np.float32)

    save_payload: Dict[str, np.ndarray] = {
        "ptb_tr_p": ptb_tr_p,
        "ptb_va_p": ptb_va_p,
        "ptb_te_p": ptb_te_p,
    }
    acs_metrics: Dict[str, Any] = {"evaluated": False}
    if has_acs and f_acs_tr is not None and f_acs_va is not None and f_acs_te is not None:
        M_acs_tr_s = scaler.transform(_concat_feats(f_acs_tr)).astype(np.float32)
        M_acs_va_s = scaler.transform(_concat_feats(f_acs_va)).astype(np.float32)
        M_acs_te_s = scaler.transform(_concat_feats(f_acs_te)).astype(np.float32)
        with torch.no_grad():
            acs_tr_p = (
                best_alpha * torch.sigmoid(mlp(torch.from_numpy(M_acs_tr_s).to(device)).squeeze(1)).cpu().numpy()
                + (1.0 - best_alpha) * lr.predict_proba(M_acs_tr_s)[:, 1]
            ).astype(np.float32)
            acs_va_p = (
                best_alpha * torch.sigmoid(mlp(torch.from_numpy(M_acs_va_s).to(device)).squeeze(1)).cpu().numpy()
                + (1.0 - best_alpha) * lr.predict_proba(M_acs_va_s)[:, 1]
            ).astype(np.float32)
            acs_te_p = (
                best_alpha * torch.sigmoid(mlp(torch.from_numpy(M_acs_te_s).to(device)).squeeze(1)).cpu().numpy()
                + (1.0 - best_alpha) * lr.predict_proba(M_acs_te_s)[:, 1]
            ).astype(np.float32)
        save_payload["acs_tr_p"] = acs_tr_p
        save_payload["acs_va_p"] = acs_va_p
        save_payload["acs_te_p"] = acs_te_p
        acs_metrics = {
            "evaluated": True,
            "n": int(len(y_acs_te)),
            "probed": compute_classification_metrics(y_acs_te, acs_te_p, threshold=0.35),
        }

    # Evaluate on PTB-XL Fold 10 subsets
    te_norm_mask, te_card_mask = _build_subset_masks(te_df, scp_df)
    masks = {
        "ami_vs_norm": te_norm_mask,
        "mi_vs_all": np.ones(len(y_ptb_te), dtype=bool),
        "cardiac_only": te_card_mask,
    }
    ptb_metrics: Dict[str, Any] = {}
    print("\n=== 12-Lead ECG-FM Teacher (PTB-XL Fold 10) ===", flush=True)
    for mname, mask in masks.items():
        if int(mask.sum()) == 0 or len(np.unique(y_ptb_te[mask])) < 2:
            continue
        pm = compute_classification_metrics(y_ptb_te[mask], ptb_te_p[mask], threshold=0.35)
        entry: Dict[str, Any] = {"n": int(mask.sum()), "probed_at_0_35": pm}
        zs_str = ""
        if zs_ptb_te is not None:
            z_auc = _safe_auc(y_ptb_te[mask], zs_ptb_te[mask])
            entry["zero_shot_infarction_auroc"] = round(z_auc, 4) if np.isfinite(z_auc) else None
            zs_str = f" | ZeroShot AUC={z_auc:.4f}"
        ptb_metrics[mname] = entry
        print(
            f"  [{mname:12s}] Probed AUC={pm['auroc']:.4f} | Sens={pm['sensitivity']*100:.2f}% "
            f"| Spec={pm['specificity']*100:.2f}%{zs_str}",
            flush=True,
        )

    if acs_metrics.get("evaluated"):
        am = acs_metrics["probed"]
        print(f"  [ACS/OMI Test] Probed AUC={am['auroc']:.4f} | Sens={am['sensitivity']*100:.2f}% | Spec={am['specificity']*100:.2f}%", flush=True)

    npz_path = out_root / "ecgfm_teacher_predictions.npz"
    np.savez_compressed(npz_path, **save_payload)
    report = {
        "device": str(device),
        "checkpoint_info": ckpt_info,
        "mlp_val_auroc": round(mlp_va_auc, 4),
        "probe_blend_mlp_alpha": round(best_alpha, 4),
        "val_fold9_auroc": round(best_va_auc, 4),
        "ptbxl_fold10": ptb_metrics,
        "acs_omi_test": acs_metrics,
        "predictions_npz": str(npz_path),
    }
    report_path = metrics_dir / "ecgfm_teacher_metrics.json"
    save_json(report, report_path)
    print(f"[+] Saved ECG-FM teacher predictions: {npz_path}", flush=True)
    print(f"[+] Saved ECG-FM metrics:             {report_path}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract 12-Lead wanglab/ecg-fm Teacher predictions.")
    p.add_argument("--ptbxl-dir", type=str, default=None)
    p.add_argument("--acs-omi-dir", type=str, default=None)
    p.add_argument("--ckpt-path", type=str, default=None)
    p.add_argument("--sampling-rate", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--probe-epochs", type=int, default=20)
    p.add_argument("--output-dir", type=str, default=".")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true")
    return p


if __name__ == "__main__":
    run_extract_ecgfm_teacher(build_arg_parser().parse_args())
