"""Extract 12-Lead & 1-Lead `PKUDigitalHealth/ECGFounder` (10M+ ECGs) Teacher Predictions.

Runs in pure PyTorch with zero external repo dependencies. Reuses the exact
PTB-XL & ACS/OMI patient splits and loads 12-lead waveforms ONLY ONCE (slicing
Lead I for `1_lead_ECGFounder`). Outputs `ecgfounder_teacher_predictions.npz`
and `ecgfounder_teacher_metrics.json`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from ami_detection.ecgfounder_adapter import (
    ECGFOUNDER_12L_FILE,
    ECGFOUNDER_1L_FILE,
    ECGFOUNDER_HF_REPO,
    ECGFOUNDER_LEAD_ORDER,
    build_ecgfounder_net1d,
    extract_ecgfounder_features,
    load_ecgfounder_backbone,
)
from ami_detection.figshare_acs_omi_loader import (
    ACSOMIECGDataset,
    create_synthetic_acs_omi_dataset,
    index_acs_omi_dataset,
    split_acs_omi_by_patient,
)
from ami_detection.sqi import apply_temperature_scaling, fit_temperature_scaler, sigmoid_np
from ami_detection.utils import ensure_dir, save_json, set_seed
from scripts.train_mega_ensemble_v2 import _build_subset_masks, _resolve_ptbxl_with_kagglehub
from scripts.train_multi_cohort_acs_omi_gpu import _evaluate_acs_omi_subtypes


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    yb = (np.asarray(y) > 0.5).astype(np.int64)
    if len(np.unique(yb)) < 2:
        return float("nan")
    return float(roc_auc_score(yb, p))


def _preload_12l_ptbxl(df: Any, ptbxl_dir: Path, fs: int, seq_len: int, tag: str) -> np.ndarray:
    ds = PTBXLECGDataset(
        df,
        ptbxl_dir,
        sampling_rate=fs,
        expected_channels=12,
        target_samples=seq_len,
        selected_leads=ECGFOUNDER_LEAD_ORDER,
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
        print(f"  [!] [{tag}] Zero-filled {bad}/{len(ds)} unreadable records", flush=True)
    return arr


def _preload_12l_acs(df: Any, fs: int, seq_len: int, tag: str) -> np.ndarray:
    ds = ACSOMIECGDataset(df, target_fs=fs, target_samples=seq_len, selected_leads=ECGFOUNDER_LEAD_ORDER)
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
        print(f"  [!] [{tag}] Zero-filled {bad}/{len(ds)} unreadable records", flush=True)
    return arr


def _download_ckpt(filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    print(f"[+] Downloading {ECGFOUNDER_HF_REPO}/{filename}...", flush=True)
    return Path(hf_hub_download(repo_id=ECGFOUNDER_HF_REPO, filename=filename))


def _train_and_blend_probes(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_va: np.ndarray,
    y_va: np.ndarray,
    F_te: np.ndarray,
    F_acs_tr: Optional[np.ndarray],
    y_acs_tr: Optional[np.ndarray],
    F_acs_va: Optional[np.ndarray],
    y_acs_va: Optional[np.ndarray],
    F_acs_te: Optional[np.ndarray],
    device: torch.device,
    probe_epochs: int = 20,
    seed: int = 42,
    tag: str = "12L",
) -> Dict[str, Any]:
    """Fit LogisticRegression + MLP probes on joint PTB-XL+ACS train features, select strictly on Val."""
    set_seed(seed)
    if F_acs_tr is not None and y_acs_tr is not None and len(F_acs_tr) > 0:
        X_jtr = np.concatenate([F_tr, F_acs_tr], axis=0)
        y_jtr = np.concatenate([y_tr, y_acs_tr], axis=0)
    else:
        X_jtr, y_jtr = F_tr, y_tr

    scaler = StandardScaler()
    Xs_jtr = np.nan_to_num(scaler.fit_transform(X_jtr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Xs_ptb_tr = np.nan_to_num(scaler.transform(F_tr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Xs_ptb_va = np.nan_to_num(scaler.transform(F_va), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Xs_ptb_te = np.nan_to_num(scaler.transform(F_te), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    has_acs = F_acs_tr is not None and F_acs_va is not None and F_acs_te is not None and len(F_acs_te) > 0
    Xs_acs_tr = np.nan_to_num(scaler.transform(F_acs_tr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) if has_acs else None
    Xs_acs_va = np.nan_to_num(scaler.transform(F_acs_va), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) if has_acs else None
    Xs_acs_te = np.nan_to_num(scaler.transform(F_acs_te), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) if has_acs else None

    y_jtr_bin = (y_jtr > 0.5).astype(np.int64)
    y_va_bin = (y_va > 0.5).astype(np.int64)

    def _val_comp(p_ptb_va: np.ndarray, p_acs_va: Optional[np.ndarray]) -> float:
        a1 = _safe_auc(y_va_bin, p_ptb_va)
        if has_acs and y_acs_va is not None and p_acs_va is not None:
            a2 = _safe_auc(y_acs_va, p_acs_va)
            if np.isfinite(a1) and np.isfinite(a2):
                return 0.60 * a1 + 0.40 * a2
        return a1 if np.isfinite(a1) else 0.0

    # Probe 1: L2 LogisticRegression tuned strictly on Val
    best_lr_score = -1.0
    best_lr: Optional[LogisticRegression] = None
    best_c = 0.25
    for c_val in (0.05, 0.25, 1.0):
        clf = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", random_state=seed)
        clf.fit(Xs_jtr, y_jtr_bin)
        pva = clf.decision_function(Xs_ptb_va)
        ava = clf.decision_function(Xs_acs_va) if has_acs else None
        sc = _val_comp(sigmoid_np(pva), sigmoid_np(ava) if ava is not None else None)
        if sc > best_lr_score:
            best_lr_score = sc
            best_lr = clf
            best_c = c_val

    assert best_lr is not None
    lr_ptb_tr = best_lr.decision_function(Xs_ptb_tr).astype(np.float32)
    lr_ptb_va = best_lr.decision_function(Xs_ptb_va).astype(np.float32)
    lr_ptb_te = best_lr.decision_function(Xs_ptb_te).astype(np.float32)
    lr_acs_tr = best_lr.decision_function(Xs_acs_tr).astype(np.float32) if has_acs else None
    lr_acs_va = best_lr.decision_function(Xs_acs_va).astype(np.float32) if has_acs else None
    lr_acs_te = best_lr.decision_function(Xs_acs_te).astype(np.float32) if has_acs else None

    # Probe 2: Compact 2-layer MLP
    in_dim = int(Xs_jtr.shape[1])
    mlp = nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(256, 64),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(64, 1),
    ).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=1e-2)
    pos = max(1.0, float(np.sum(y_jtr_bin == 1)))
    neg = max(1.0, float(np.sum(y_jtr_bin == 0)))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(8.0, neg / pos)], device=device))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xs_jtr), torch.from_numpy(y_jtr_bin.astype(np.float32)).unsqueeze(1)),
        batch_size=256,
        shuffle=True,
    )
    best_mlp_sc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
    va_t = torch.from_numpy(Xs_ptb_va).to(device)
    ava_t = torch.from_numpy(Xs_acs_va).to(device) if has_acs else None

    for _ in range(probe_epochs):
        mlp.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(mlp(bx), by)
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            vp = torch.sigmoid(mlp(va_t).squeeze(1)).cpu().numpy()
            ap = torch.sigmoid(mlp(ava_t).squeeze(1)).cpu().numpy() if ava_t is not None else None
        sc = _val_comp(vp, ap)
        if sc > best_mlp_sc:
            best_mlp_sc = sc
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}

    mlp.load_state_dict(best_state)
    mlp.eval()

    def _mlp_logits(arr: np.ndarray) -> np.ndarray:
        outs: List[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, len(arr), 512):
                bx = torch.from_numpy(arr[s : s + 512]).to(device)
                outs.append(mlp(bx).squeeze(1).cpu().numpy())
        return np.concatenate(outs).astype(np.float32)

    m_ptb_tr = _mlp_logits(Xs_ptb_tr)
    m_ptb_va = _mlp_logits(Xs_ptb_va)
    m_ptb_te = _mlp_logits(Xs_ptb_te)
    m_acs_tr = _mlp_logits(Xs_acs_tr) if has_acs else None
    m_acs_va = _mlp_logits(Xs_acs_va) if has_acs else None
    m_acs_te = _mlp_logits(Xs_acs_te) if has_acs else None

    # Val-tuned blend between LR and MLP
    best_w = 0.5
    best_sc = -1.0
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        vl = w * m_ptb_va + (1.0 - w) * lr_ptb_va
        al = (w * m_acs_va + (1.0 - w) * lr_acs_va) if (has_acs and m_acs_va is not None and lr_acs_va is not None) else None
        sc = _val_comp(sigmoid_np(vl), sigmoid_np(al) if al is not None else None)
        if sc > best_sc:
            best_sc = sc
            best_w = float(w)

    va_blend_l = best_w * m_ptb_va + (1.0 - best_w) * lr_ptb_va
    temp = float(fit_temperature_scaler(va_blend_l, y_va_bin.astype(np.float32)))

    out: Dict[str, Any] = {
        "tag": tag,
        "best_lr_c": best_c,
        "mlp_weight": best_w,
        "val_composite": round(best_sc, 4),
        "temperature": round(temp, 6),
        "ptb_tr_p": apply_temperature_scaling(best_w * m_ptb_tr + (1.0 - best_w) * lr_ptb_tr, temp).astype(np.float32),
        "ptb_va_p": apply_temperature_scaling(va_blend_l, temp).astype(np.float32),
        "ptb_te_p": apply_temperature_scaling(best_w * m_ptb_te + (1.0 - best_w) * lr_ptb_te, temp).astype(np.float32),
    }
    if has_acs and m_acs_tr is not None and lr_acs_tr is not None:
        out["acs_tr_p"] = apply_temperature_scaling(best_w * m_acs_tr + (1.0 - best_w) * lr_acs_tr, temp).astype(np.float32)
        out["acs_va_p"] = apply_temperature_scaling(best_w * m_acs_va + (1.0 - best_w) * lr_acs_va, temp).astype(np.float32)
        out["acs_te_p"] = apply_temperature_scaling(best_w * m_acs_te + (1.0 - best_w) * lr_acs_te, temp).astype(np.float32)
    return out


def extract_ecgfounder_teachers(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ensure_dir(Path(args.output_dir))
    fs = 500
    seq_len = 5000

    print("=" * 72, flush=True)
    print(f"  ECGFOUNDER (10M+ ECGs, 12L + 1L) TEACHER EXTRACTION | Device={device}", flush=True)
    print("=" * 72, flush=True)

    acs_dir: Optional[Path] = Path(args.acs_omi_dir) if args.acs_omi_dir else None
    if args.mock:
        mock_dir = ensure_dir(out_dir / "_mock_ecgfounder")
        ptbxl_dir = mock_dir / "ptbxl"
        acs_dir = mock_dir / "acs_omi"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=36, records_per_patient=2, fs=float(fs), n_samples=seq_len)
        create_synthetic_acs_omi_dataset(acs_dir, n_patients=25, records_per_patient=1, fs=fs, duration_sec=10)
        ckpt_12 = mock_dir / "mock_12l.pth"
        ckpt_1 = mock_dir / "mock_1l.pth"
        torch.save({"state_dict": build_ecgfounder_net1d(12, 150, True, compact_mock=True).state_dict()}, ckpt_12)
        torch.save({"state_dict": build_ecgfounder_net1d(1, 150, True, compact_mock=True).state_dict()}, ckpt_1)
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)
        ckpt_12 = Path(args.ckpt_12l) if args.ckpt_12l and Path(args.ckpt_12l).exists() else _download_ckpt(ECGFOUNDER_12L_FILE)
        ckpt_1 = Path(args.ckpt_1l) if args.ckpt_1l and Path(args.ckpt_1l).exists() else _download_ckpt(ECGFOUNDER_1L_FILE)

    meta_ptb, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=fs)
    tr_ptb_df, va_ptb_df, te_ptb_df = get_patient_splits(map_diagnostic_labels(meta_ptb, scp_df, task="mi_vs_all"))
    y_tr_ptb = tr_ptb_df["target"].to_numpy(dtype=np.float32)
    y_va_ptb = va_ptb_df["target"].to_numpy(dtype=np.float32)
    y_te_ptb = te_ptb_df["target"].to_numpy(dtype=np.float32)
    te_norm_mask, te_card_mask = _build_subset_masks(te_ptb_df, scp_df)

    has_acs = False
    acs_tr_df = acs_va_df = acs_te_df = None
    y_acs_tr = y_acs_va = y_acs_te = sub_acs_te = None
    if acs_dir is not None and acs_dir.exists():
        acs_df = index_acs_omi_dataset(acs_dir)
        acs_tr_df, acs_va_df, acs_te_df = split_acs_omi_by_patient(acs_df, seed=args.seed)
        if len(acs_tr_df) > 0 and len(acs_va_df) > 0 and len(acs_te_df) > 0:
            has_acs = True
            y_acs_tr = acs_tr_df["target"].to_numpy(dtype=np.float32)
            y_acs_va = acs_va_df["target"].to_numpy(dtype=np.float32)
            y_acs_te = acs_te_df["target"].to_numpy(dtype=np.float32)
            sub_acs_te = acs_te_df["subtype"].to_numpy()

    # Load 12-lead waveforms ONCE for both 12L and 1L models
    X_ptb_tr_12 = _preload_12l_ptbxl(tr_ptb_df, ptbxl_dir, fs, seq_len, "PTB-Tr 12L")
    X_ptb_va_12 = _preload_12l_ptbxl(va_ptb_df, ptbxl_dir, fs, seq_len, "PTB-Va 12L")
    X_ptb_te_12 = _preload_12l_ptbxl(te_ptb_df, ptbxl_dir, fs, seq_len, "PTB-Te 12L")
    if has_acs and acs_tr_df is not None and acs_va_df is not None and acs_te_df is not None:
        X_acs_tr_12 = _preload_12l_acs(acs_tr_df, fs, seq_len, "ACS-Tr 12L")
        X_acs_va_12 = _preload_12l_acs(acs_va_df, fs, seq_len, "ACS-Va 12L")
        X_acs_te_12 = _preload_12l_acs(acs_te_df, fs, seq_len, "ACS-Te 12L")
    else:
        X_acs_tr_12 = X_acs_va_12 = X_acs_te_12 = None

    def _run_variant(tag: str, ckpt: Path, in_ch: int, Xtr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray,
                     Xatr: Optional[np.ndarray], Xava: Optional[np.ndarray], Xate: Optional[np.ndarray]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        model, info = load_ecgfounder_backbone(ckpt, in_channels=in_ch, device=device, compact_mock=args.mock)
        print(f"[+] Loaded ECGFounder-{tag}: matched={info['matched']}/{info['total']} | embed={info['embed_dim']} | classes={info['n_classes']}", flush=True)
        F_tr = extract_ecgfounder_features(model, Xtr, device, batch_size=args.batch_size)
        F_va = extract_ecgfounder_features(model, Xva, device, batch_size=args.batch_size)
        F_te = extract_ecgfounder_features(model, Xte, device, batch_size=args.batch_size)
        F_atr = extract_ecgfounder_features(model, Xatr, device, batch_size=args.batch_size) if Xatr is not None else None
        F_ava = extract_ecgfounder_features(model, Xava, device, batch_size=args.batch_size) if Xava is not None else None
        F_ate = extract_ecgfounder_features(model, Xate, device, batch_size=args.batch_size) if Xate is not None else None
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        probe_out = _train_and_blend_probes(
            F_tr, y_tr_ptb, F_va, y_va_ptb, F_te,
            F_atr, y_acs_tr, F_ava, y_acs_va, F_ate,
            device=device, probe_epochs=args.probe_epochs, seed=args.seed, tag=tag,
        )
        y_te_bin = (y_te_ptb > 0.5).astype(np.int64)
        metrics: Dict[str, Any] = {
            "backbone_info": info,
            "best_lr_c": probe_out["best_lr_c"],
            "mlp_weight": probe_out["mlp_weight"],
            "val_composite": probe_out["val_composite"],
            "ptbxl_ami_vs_norm_auroc": round(_safe_auc(y_te_bin[te_norm_mask], probe_out["ptb_te_p"][te_norm_mask]), 4) if int(te_norm_mask.sum()) > 0 else None,
            "ptbxl_mi_vs_all_auroc": round(_safe_auc(y_te_bin, probe_out["ptb_te_p"]), 4),
            "ptbxl_cardiac_only_auroc": round(_safe_auc(y_te_bin[te_card_mask], probe_out["ptb_te_p"][te_card_mask]), 4) if int(te_card_mask.sum()) > 0 else None,
        }
        if has_acs and y_acs_te is not None and "acs_te_p" in probe_out:
            ay = (y_acs_te > 0.5).astype(np.int64)
            metrics["acs_omi_auroc"] = round(_safe_auc(ay, probe_out["acs_te_p"]), 4)
            if sub_acs_te is not None:
                metrics["acs_omi_subtypes_at_0_35"] = _evaluate_acs_omi_subtypes(ay, probe_out["acs_te_p"], list(sub_acs_te), 0.35)
        print(
            f"  [ECGFounder-{tag}] PTB AMI/Norm={metrics['ptbxl_ami_vs_norm_auroc']} | "
            f"MI/All={metrics['ptbxl_mi_vs_all_auroc']} | ACS={metrics.get('acs_omi_auroc')}",
            flush=True,
        )
        return probe_out, metrics

    p12, m12 = _run_variant("12L", ckpt_12, 12, X_ptb_tr_12, X_ptb_va_12, X_ptb_te_12, X_acs_tr_12, X_acs_va_12, X_acs_te_12)
    p1, m1 = _run_variant(
        "1L", ckpt_1, 1,
        X_ptb_tr_12[:, 0:1, :], X_ptb_va_12[:, 0:1, :], X_ptb_te_12[:, 0:1, :],
        X_acs_tr_12[:, 0:1, :] if X_acs_tr_12 is not None else None,
        X_acs_va_12[:, 0:1, :] if X_acs_va_12 is not None else None,
        X_acs_te_12[:, 0:1, :] if X_acs_te_12 is not None else None,
    )

    npz_payload: Dict[str, np.ndarray] = {
        "ptb_tr_p_12l": p12["ptb_tr_p"],
        "ptb_va_p_12l": p12["ptb_va_p"],
        "ptb_te_p_12l": p12["ptb_te_p"],
        "ptb_tr_p_1l": p1["ptb_tr_p"],
        "ptb_va_p_1l": p1["ptb_va_p"],
        "ptb_te_p_1l": p1["ptb_te_p"],
    }
    if "acs_tr_p" in p12:
        npz_payload.update({
            "acs_tr_p_12l": p12["acs_tr_p"],
            "acs_va_p_12l": p12["acs_va_p"],
            "acs_te_p_12l": p12["acs_te_p"],
            "acs_tr_p_1l": p1["acs_tr_p"],
            "acs_va_p_1l": p1["acs_va_p"],
            "acs_te_p_1l": p1["acs_te_p"],
        })

    npz_path = out_dir / "ecgfounder_teacher_predictions.npz"
    np.savez_compressed(npz_path, **npz_payload)

    metrics_out = {"ecgfounder_12l": m12, "ecgfounder_1l": m1, "npz_path": str(npz_path)}
    save_json(metrics_out, out_dir / "ecgfounder_teacher_metrics.json")
    print(f"[+] Saved ECGFounder predictions: {npz_path}", flush=True)
    return metrics_out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract 12-Lead & 1-Lead ECGFounder teacher predictions.")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--ptbxl-dir", type=str, default=None)
    p.add_argument("--acs-omi-dir", type=str, default=None)
    p.add_argument("--ckpt-12l", type=str, default=None)
    p.add_argument("--ckpt-1l", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--probe-epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="v4_ecgfounder_out")
    return p


if __name__ == "__main__":
    extract_ecgfounder_teachers(build_arg_parser().parse_args())
