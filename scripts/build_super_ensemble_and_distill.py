"""Super-Ensemble Teacher v2 (M1..M9 + ECG-FM 12L + Clinical XGBoost) -> Distilled ESP32-S3 Students.

Upgrades over v1:
1. Supports all backbones (`siamese`, `resnet500_ml`, `resnet_se`, `inception1d`, `xresnet1d101`, `code_resnet1d`).
2. Ingests `12-Lead wanglab/ecg-fm` teacher predictions via `--ecgfm-npz`.
3. Continuous Dirichlet + coordinate-ascent simplex optimizer (fixes coarse-grid uniform tie at 0.1429!).
4. Joint multi-cohort distillation (`PTB-XL Train + ACS/OMI Train`, soft-balanced sampler) so the
   compact `EdgeStudentResNetSE` learns BOTH European PTB-XL AND Chinese angiography ACS/OMI.
5. Optional `--distill-wrist` flag distills a compact `1-Lead I` Wrist Student from the same Teacher.
6. Progress prints every 3,000 records so Kaggle never appears frozen.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ami_detection.architectures import (
    EdgeStudentResNetSE,
    build_backbone_model,
    export_model_int8,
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
from ami_detection.median_beat import extract_median_beat_features
from ami_detection.siamese_delta import SiameseDeltaECG
from ami_detection.sqi import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature_scaler,
    sigmoid_np,
)
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.kaggle_train_siamese_chapman import BinaryFocalLoss
from scripts.train_500hz_gpu import ECG500HzResNet
from scripts.train_mega_ensemble_v2 import (
    _build_subset_masks,
    _find_spec_threshold,
    _find_youden_threshold,
    _resolve_ptbxl_with_kagglehub,
    _safe_auroc,
)
from scripts.train_multi_cohort_acs_omi_gpu import _evaluate_acs_omi_subtypes


def load_universal_checkpoint(name: str, ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    """Load any Ischa neural checkpoint (M1..M9, EdgeStudent, or M_wrist)."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = payload.get("model_state_dict", payload)

    if name in ("M1", "M2") or ("backbone.stem.0.weight" in state):
        in_ch = int(payload.get("in_channels", 3 if name == "M1" else 4))
        seq_len = int(payload.get("seq_len", 1000 if name == "M1" else 5000))
        leads = list(payload.get("selected_leads", ["I", "II", "V2"] if in_ch == 3 else ["I", "II", "V2", "V5"]))
        fs = int(payload.get("sampling_rate", 100 if seq_len == 1000 else 500))
        model = SiameseDeltaECG(in_channels=in_ch, seq_len=seq_len, base_channels=int(payload.get("base_channels", 32)), dropout=0.0).to(device)
        model.load_state_dict(state)
        model.eval()
        return {"name": name, "kind": "siamese_aux", "arch": "siamese", "model": model, "leads": leads, "fs": fs, "seq_len": seq_len, "base_channels": int(payload.get("base_channels", 32))}

    if name == "M3" or (isinstance(state.get("head.3.weight"), torch.Tensor) and state["head.3.weight"].shape[0] == 5):
        in_ch = int(payload.get("in_channels", 3))
        leads = list(payload.get("selected_leads", ["I", "II", "V2"]))
        fs = int(payload.get("sampling_rate", 500))
        bc = int(payload.get("base_channels", 32))
        model = ECG500HzResNet(in_channels=in_ch, base_channels=bc, dropout=0.0).to(device)
        model.load_state_dict(state)
        model.eval()
        return {"name": name, "kind": "resnet_multilabel", "arch": "resnet500_ml", "model": model, "leads": leads, "fs": fs, "seq_len": fs * 10, "base_channels": bc}

    # Auto-detect architecture
    arch = str(payload.get("arch", "")).strip().lower()
    if arch not in ("resnet_se", "inception1d", "edge_student", "xresnet1d101", "code_resnet1d"):
        if any(k.startswith("layer1.b5.") for k in state):
            arch = "inception1d"
        elif any("layer3.22." in k for k in state):
            arch = "xresnet1d101"
        elif any(k.startswith("layer1.skip_conv.") or k.startswith("layer1.skip_pool.") for k in state):
            arch = "code_resnet1d"
        else:
            arch = "resnet_se"

    leads = list(payload.get("selected_leads", ["I", "II", "V2", "V5"]))
    in_ch = int(payload.get("in_channels", len(leads)))
    fs = int(payload.get("sampling_rate", 500))
    bc = int(payload.get("base_channels", 24 if arch == "edge_student" else 32))
    model = build_backbone_model(arch=arch, in_channels=in_ch, base_channels=bc, num_classes=1, dropout=0.0).to(device)
    model.load_state_dict(state)
    model.eval()
    return {"name": name, "kind": "binary_logits", "arch": arch, "model": model, "leads": leads, "fs": fs, "seq_len": fs * 10, "base_channels": bc}


@torch.no_grad()
def predict_spec_logits(spec: Dict[str, Any], X_f16: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model = spec["model"]
    kind = spec["kind"]
    outs: List[np.ndarray] = []
    for s in range(0, len(X_f16), batch_size):
        bx = torch.from_numpy(X_f16[s : s + batch_size].astype(np.float32)).to(device)
        if kind == "siamese_aux":
            _, aux = model(bx, x_base=None, return_aux=True)
            outs.append(aux.squeeze(1).cpu().numpy())
        elif kind == "resnet_multilabel":
            outs.append(model(bx)[:, 0].cpu().numpy())
        else:
            outs.append(model(bx).squeeze(1).cpu().numpy())
    return np.concatenate(outs).ravel()


def _preload_ptbxl(df: Any, ptbxl_dir: Path, leads: List[str], fs: int, seq_len: int, tag: str = "PTB-XL") -> np.ndarray:
    ds = PTBXLECGDataset(df, ptbxl_dir, sampling_rate=fs, expected_channels=12, target_samples=seq_len, selected_leads=leads)
    arr = np.empty((len(ds), len(leads), seq_len), dtype=np.float16)
    bad = 0
    for i in range(len(ds)):
        try:
            sig, _, _ = ds[i]
            arr[i] = sig.numpy().astype(np.float16)
        except Exception:
            arr[i] = 0.0
            bad += 1
        if (i + 1) % 3000 == 0 or (i + 1) == len(ds):
            print(f"  [{tag} {len(leads)}L {fs}Hz] Loaded {i + 1}/{len(ds)} records", flush=True)
    if bad > 0:
        print(f"  [!] [{tag} {len(leads)}L {fs}Hz] Zero-filled {bad}/{len(ds)} unreadable/corrupted records", flush=True)
    return arr


def _preload_acs(df: Any, leads: List[str], fs: int, seq_len: int, tag: str = "ACS/OMI") -> np.ndarray:
    ds = ACSOMIECGDataset(df, target_fs=fs, target_samples=seq_len, selected_leads=leads)
    arr = np.empty((len(ds), len(leads), seq_len), dtype=np.float16)
    bad = 0
    for i in range(len(ds)):
        try:
            sig, _, _ = ds[i]
            arr[i] = sig.numpy().astype(np.float16)
        except Exception:
            arr[i] = 0.0
            bad += 1
        if (i + 1) % 3000 == 0 or (i + 1) == len(ds):
            print(f"  [{tag} {len(leads)}L {fs}Hz] Loaded {i + 1}/{len(ds)} records", flush=True)
    if bad > 0:
        print(f"  [!] [{tag} {len(leads)}L {fs}Hz] Zero-filled {bad}/{len(ds)} unreadable/corrupted records", flush=True)
    return arr


def _extract_clinical_matrix(X_f16: np.ndarray, fs: int, tag: str = "Clinical") -> np.ndarray:
    rows: List[np.ndarray] = []
    for i in range(len(X_f16)):
        try:
            feats = extract_median_beat_features(X_f16[i].astype(np.float32), fs=float(fs))
            vals = np.array([float(v) for v in feats.values()], dtype=np.float32)
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            vals = np.zeros(1, dtype=np.float32)
        rows.append(vals)
        if (i + 1) % 3000 == 0 or (i + 1) == len(X_f16):
            print(f"  [{tag}] Extracted {i + 1}/{len(X_f16)} median-beat rows", flush=True)
    max_len = max(len(r) for r in rows)
    mat = np.zeros((len(rows), max_len), dtype=np.float32)
    for i, r in enumerate(rows):
        mat[i, : len(r)] = r
    return mat


def _score_weights(
    w: np.ndarray,
    y_ptb_val: np.ndarray,
    ptb_stack: np.ndarray,
    y_acs_val: Optional[np.ndarray] = None,
    acs_stack: Optional[np.ndarray] = None,
    acs_indices: Optional[List[int]] = None,
) -> float:
    p_ptb = np.dot(w, ptb_stack)
    auc_ptb = _safe_auroc(y_ptb_val, p_ptb)
    if not np.isfinite(auc_ptb):
        return -1.0
    if y_acs_val is not None and acs_stack is not None and acs_indices:
        wa = w[acs_indices]
        ws = float(np.sum(wa))
        if ws > 1e-8:
            wa = wa / ws
            auc_acs = _safe_auroc(y_acs_val, np.dot(wa, acs_stack))
            if np.isfinite(auc_acs):
                return float(0.65 * auc_ptb + 0.35 * auc_acs)
    return float(auc_ptb)


def _optimize_simplex_weights(
    y_val: np.ndarray,
    val_probs: List[np.ndarray],
    y_acs_val: Optional[np.ndarray] = None,
    acs_val_probs: Optional[List[np.ndarray]] = None,
    acs_indices: Optional[List[int]] = None,
    step: float = 0.02,
    n_dirichlet: int = 2500,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Continuous simplex optimizer: uniform + corners + Dirichlet random search + coordinate ascent."""
    k = len(val_probs)
    if k == 1:
        return np.array([1.0], dtype=np.float64), _safe_auroc(y_val, val_probs[0])

    ptb_stack = np.vstack(val_probs).astype(np.float64)
    acs_stack = np.vstack(acs_val_probs).astype(np.float64) if (acs_val_probs and len(acs_val_probs) > 0) else None
    rng = np.random.default_rng(seed)

    def _eval(w: np.ndarray) -> float:
        return _score_weights(w, y_val, ptb_stack, y_acs_val, acs_stack, acs_indices)

    # 1. Seed with uniform + every single member corner
    best_w = np.full(k, 1.0 / k, dtype=np.float64)
    best_score = _eval(best_w)
    for i in range(k):
        wc = np.zeros(k, dtype=np.float64)
        wc[i] = 1.0
        sc = _eval(wc)
        if sc > best_score:
            best_score = sc
            best_w = wc

    # 2. Dirichlet random search (half sparse alpha=0.7, half balanced alpha=2.0)
    half = max(1, n_dirichlet // 2)
    cand_sparse = rng.dirichlet(np.full(k, 0.7), size=half)
    cand_bal = rng.dirichlet(np.full(k, 2.0), size=n_dirichlet - half)
    for w in np.vstack([cand_sparse, cand_bal]):
        sc = _eval(w)
        if sc > best_score:
            best_score = sc
            best_w = w.copy()

    # 3. Greedy coordinate-ascent polishing
    cur_step = max(0.01, float(step))
    for _ in range(20):
        improved = False
        for i in range(k):
            for j in range(k):
                if i == j or best_w[j] < cur_step:
                    continue
                wc = best_w.copy()
                wc[i] += cur_step
                wc[j] -= cur_step
                sc = _eval(wc)
                if sc > best_score + 1e-6:
                    best_score = sc
                    best_w = wc
                    improved = True
        if not improved:
            if cur_step <= 0.005:
                break
            cur_step *= 0.5

    best_w = np.clip(best_w, 0.0, 1.0)
    best_w = best_w / max(1e-12, float(np.sum(best_w)))
    return best_w, float(best_score)


def _make_soft_balanced_sampler(y: np.ndarray, tags: List[str]) -> WeightedRandomSampler:
    """Soft balanced sampler (count^-0.5) across (cohort, label) groups."""
    keys = [f"{t}_{int(yi)}" for t, yi in zip(tags, y)]
    counts: Dict[str, int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    weights = np.array([counts[k] ** -0.5 for k in keys], dtype=np.float64)
    return WeightedRandomSampler(weights=torch.from_numpy(weights), num_samples=len(y), replacement=True)


def _distill_one_student(
    name: str,
    symbol_prefix: str,
    out_header_name: str,
    student_leads: List[str],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    tags_tr: List[str],
    teacher_tr_p: np.ndarray,
    X_ptb_va: np.ndarray,
    y_ptb_va: np.ndarray,
    X_ptb_te: np.ndarray,
    y_ptb_te: np.ndarray,
    va_df: Any,
    te_df: Any,
    scp_df: Any,
    teacher_te_p: np.ndarray,
    X_acs_te: Optional[np.ndarray],
    y_acs_te: Optional[np.ndarray],
    sub_acs_te: Optional[List[str]],
    fs: int,
    seq_len: int,
    args: argparse.Namespace,
    device: torch.device,
    models_dir: Path,
    export_dir: Path,
    member_names: List[str],
    weight_dict: Dict[str, float],
) -> Dict[str, Any]:
    use_amp = device.type == "cuda"
    print(
        f"\n[+] Distilling Teacher -> {name} EdgeStudentResNetSE "
        f"(leads={student_leads}, base_channels={args.student_base_channels}, n_train={len(X_tr)}, T={args.distill_temp})...",
        flush=True,
    )
    distill_ds = TensorDataset(
        torch.from_numpy(X_tr.astype(np.float32)),
        torch.from_numpy(y_tr).unsqueeze(1),
        torch.from_numpy(teacher_tr_p).unsqueeze(1),
    )
    sampler = _make_soft_balanced_sampler(y_tr, tags_tr)
    distill_loader = DataLoader(distill_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)

    student = EdgeStudentResNetSE(
        in_channels=len(student_leads),
        base_channels=args.student_base_channels,
        num_classes=1,
        dropout=0.15,
    ).to(device)
    optimizer = AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.distill_epochs), eta_min=1e-5)
    focal = BinaryFocalLoss(alpha=0.65, gamma=2.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    stu_ckpt = models_dir / f"edge_student_distilled_{'_'.join(student_leads)}_{fs}hz_best.pt"
    best_stu_auc = -1.0
    T = float(args.distill_temp)
    alpha = float(args.distill_alpha)

    for ep in range(1, args.distill_epochs + 1):
        student.train()
        tot_loss = 0.0
        for bx, by, bt in distill_loader:
            bx, by, bt = bx.to(device), by.to(device), bt.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = student(bx)
                soft_loss = F.binary_cross_entropy_with_logits(logits / T, bt) * (T * T)
                hard_loss = focal(logits, by)
                loss = alpha * soft_loss + (1.0 - alpha) * hard_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            tot_loss += float(loss.item()) * len(bx)
        scheduler.step()

        student.eval()
        va_logits_l: List[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, len(X_ptb_va), 64):
                bx = torch.from_numpy(X_ptb_va[s : s + 64].astype(np.float32)).to(device)
                va_logits_l.append(student(bx).squeeze(1).cpu().numpy())
        va_stu_p = sigmoid_np(np.concatenate(va_logits_l).ravel())
        va_auc = _safe_auroc(y_ptb_va, va_stu_p)
        print(f"  [{name}] Ep {ep:02d}/{args.distill_epochs} | loss={tot_loss/max(1,len(X_tr)):.4f} | F9 AUROC={va_auc:.4f}", flush=True)

        if (np.isfinite(va_auc) and va_auc > best_stu_auc) or ep == 1:
            best_stu_auc = va_auc if np.isfinite(va_auc) else 0.0
            torch.save(
                {
                    "arch": "edge_student",
                    "model_state_dict": student.state_dict(),
                    "in_channels": len(student_leads),
                    "base_channels": args.student_base_channels,
                    "selected_leads": student_leads,
                    "sampling_rate": fs,
                    "distilled_from": member_names,
                    "teacher_weights": weight_dict,
                },
                stu_ckpt,
            )

    student.load_state_dict(torch.load(stu_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    student.eval()
    with torch.no_grad():
        stu_va_logits = np.concatenate([student(torch.from_numpy(X_ptb_va[s : s + 64].astype(np.float32)).to(device)).squeeze(1).cpu().numpy() for s in range(0, len(X_ptb_va), 64)]).ravel()
        stu_te_logits = np.concatenate([student(torch.from_numpy(X_ptb_te[s : s + 64].astype(np.float32)).to(device)).squeeze(1).cpu().numpy() for s in range(0, len(X_ptb_te), 64)]).ravel()
    temperature = fit_temperature_scaler(stu_va_logits, y_ptb_va)
    stu_va_p = apply_temperature_scaling(stu_va_logits, temperature)
    stu_te_p = apply_temperature_scaling(stu_te_logits, temperature)

    va_norm_mask, va_card_mask = _build_subset_masks(va_df, scp_df)
    thr_fpr4 = _find_spec_threshold(y_ptb_va[va_norm_mask], stu_va_p[va_norm_mask], min_spec=0.96) if np.sum(va_norm_mask & (y_ptb_va == 0)) > 0 else _find_spec_threshold(y_ptb_va, stu_va_p, min_spec=0.96)
    thr_youden = _find_youden_threshold(y_ptb_va[va_card_mask], stu_va_p[va_card_mask]) if np.sum(va_card_mask) > 0 and len(np.unique(y_ptb_va[va_card_mask])) == 2 else _find_youden_threshold(y_ptb_va, stu_va_p)

    te_norm_mask, te_card_mask = _build_subset_masks(te_df, scp_df)
    ptb_summary: Dict[str, Any] = {}
    print(f"\n=== PTB-XL Fold 10: Teacher vs {name} Student ===", flush=True)
    for cname, mask in [("ami_vs_norm", te_norm_mask), ("mi_vs_all", np.ones(len(y_ptb_te), dtype=bool)), ("cardiac_only", te_card_mask)]:
        if int(mask.sum()) == 0:
            ptb_summary[cname] = {"n": 0}
            continue
        yc = y_ptb_te[mask]
        tm = compute_classification_metrics(yc, teacher_te_p[mask], threshold=0.35)
        sm = compute_classification_metrics(yc, stu_te_p[mask], threshold=0.35)
        sm_fpr4 = compute_classification_metrics(yc, stu_te_p[mask], threshold=thr_fpr4)
        print(f"  [{cname:12s}] TEACHER AUROC={tm['auroc']:.4f} | Sens={tm['sensitivity']*100:.2f}% | Spec={tm['specificity']*100:.2f}%", flush=True)
        print(f"  [{cname:12s}] STUDENT AUROC={sm['auroc']:.4f} | Sens={sm['sensitivity']*100:.2f}% | Spec={sm['specificity']*100:.2f}%", flush=True)
        ptb_summary[cname] = {
            "n": int(mask.sum()),
            "teacher_at_0_35": tm,
            "student_at_0_35": sm,
            "student_at_fpr4": sm_fpr4,
            "student_calibration": compute_calibration_metrics(yc, stu_te_p[mask]),
        }

    acs_summary: Dict[str, Any] = {"evaluated": False}
    if X_acs_te is not None and y_acs_te is not None and len(y_acs_te) > 0:
        with torch.no_grad():
            sa_logits = np.concatenate([student(torch.from_numpy(X_acs_te[s : s + 64].astype(np.float32)).to(device)).squeeze(1).cpu().numpy() for s in range(0, len(X_acs_te), 64)]).ravel()
        sa_p = apply_temperature_scaling(sa_logits, temperature)
        am = compute_classification_metrics(y_acs_te, sa_p, threshold=0.35)
        print(f"  [ACS/OMI Test] STUDENT AUROC={am['auroc']:.4f} | Sens={am['sensitivity']*100:.2f}% | Spec={am['specificity']*100:.2f}%", flush=True)
        acs_summary = {
            "evaluated": True,
            "n": int(len(y_acs_te)),
            "student_at_0_35": am,
            "student_subtypes_at_0_35": _evaluate_acs_omi_subtypes(y_acs_te, sa_p, sub_acs_te or [], threshold=0.35),
        }

    export_info = export_model_int8(
        model=student,
        arch="edge_student",
        in_channels=len(student_leads),
        seq_len=seq_len,
        base_channels=args.student_base_channels,
        out_npz=models_dir / f"edge_student_distilled_{'_'.join(student_leads)}_{fs}hz_int8.npz",
        out_header=export_dir / out_header_name,
        symbol_prefix=symbol_prefix,
        temperature=temperature,
        threshold_medical=thr_fpr4,
        num_classes=1,
    )
    print(f"[+] Exported {name} INT8 Header: {export_info['header_path']} ({export_info['header_file_kb']} KB, max_logit_diff={export_info['max_logit_diff']})", flush=True)

    return {
        "student_arch": "edge_student",
        "student_leads": student_leads,
        "student_base_channels": int(args.student_base_channels),
        "student_checkpoint": str(stu_ckpt),
        "student_temperature": round(float(temperature), 6),
        "student_thresholds": {"fpr4_norm": thr_fpr4, "youden_cardiac": thr_youden},
        "ptbxl_fold10": ptb_summary,
        "acs_omi_test": acs_summary,
        "int8_export": export_info,
    }


def run_super_ensemble_and_distill(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_root = Path(args.output_dir)
    models_dir = ensure_dir(out_root / "models")
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")
    export_dir = ensure_dir(out_root / "exports" / "esp32_s3")

    student_leads = [s.strip() for s in args.student_leads.split(",") if s.strip()]
    fs = int(args.sampling_rate)
    seq_len = fs * 10

    print("=" * 72, flush=True)
    print(f"  SUPER-ENSEMBLE TEACHER v2 -> JOINT DISTILLED ESP32-S3 STUDENTS | Device={device}", flush=True)
    print("=" * 72, flush=True)

    ckpt_map: Dict[str, Optional[str]] = {
        "M1": args.m1_ckpt,
        "M2": args.m2_ckpt,
        "M3": args.m3_ckpt,
        "M4": args.m4_ckpt,
        "M5": args.m5_ckpt,
        "M6": args.m6_ckpt,
        "M7": args.m7_ckpt,
        "M8": args.m8_ckpt,
        "M9": args.m9_ckpt,
    }
    acs_dir: Optional[Path] = Path(args.acs_omi_dir) if args.acs_omi_dir else None

    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_distill")
        ptbxl_dir = mock_dir / "ptbxl"
        acs_dir = mock_dir / "acs_omi"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=float(fs), n_samples=seq_len)
        create_synthetic_acs_omi_dataset(acs_dir, n_patients=25, records_per_patient=1, fs=fs, duration_sec=10)
        for tag, arch, seed_val in (("M6", "resnet_se", 101), ("M7", "inception1d", 202)):
            set_seed(seed_val)
            m = build_backbone_model(arch=arch, in_channels=len(student_leads), base_channels=8, num_classes=1, dropout=0.0)
            cp = mock_dir / f"{tag}.pt"
            torch.save(
                {"arch": arch, "model_state_dict": m.state_dict(), "in_channels": len(student_leads), "base_channels": 8, "selected_leads": student_leads, "sampling_rate": fs},
                cp,
            )
            ckpt_map[tag] = str(cp)
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)

    specs: List[Dict[str, Any]] = []
    for name in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"):
        cp_str = ckpt_map[name]
        if not cp_str:
            continue
        cp = Path(cp_str)
        if not cp.exists():
            print(f"[!] Skipping {name}: not found at {cp}", flush=True)
            continue
        spec = load_universal_checkpoint(name, cp, device)
        specs.append(spec)
        print(f"[+] Loaded {name} ({spec['arch']}): {cp.name} (leads={spec['leads']}, {spec['fs']} Hz)", flush=True)

    if not specs and not args.ecgfm_npz:
        raise ValueError("No valid teacher checkpoints or --ecgfm-npz provided. Pass --m*-ckpt or --mock.")

    # Load PTB-XL splits
    meta_ptb, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=fs)
    tr_df, va_df, te_df = get_patient_splits(map_diagnostic_labels(meta_ptb, scp_df, task="mi_vs_all"))
    y_tr_ptb = tr_df["target"].to_numpy(dtype=np.float32)
    y_va_ptb = va_df["target"].to_numpy(dtype=np.float32)
    y_te_ptb = te_df["target"].to_numpy(dtype=np.float32)

    # Load optional ACS/OMI splits
    acs_tr_df = acs_va_df = acs_te_df = None
    y_acs_tr = y_acs_va = y_acs_te = None
    sub_acs_te: Optional[List[str]] = None
    has_acs = False
    if acs_dir is not None and acs_dir.exists():
        acs_df = index_acs_omi_dataset(acs_dir, prefer_raw=True)
        if len(acs_df) > 0:
            acs_tr_df, acs_va_df, acs_te_df = split_acs_omi_by_patient(acs_df, seed=args.seed)
            if len(acs_tr_df) > 0 and len(acs_va_df) > 0 and len(acs_te_df) > 0:
                has_acs = True
                y_acs_tr = acs_tr_df["target"].to_numpy(dtype=np.float32)
                y_acs_va = acs_va_df["target"].to_numpy(dtype=np.float32)
                y_acs_te = acs_te_df["target"].to_numpy(dtype=np.float32)
                sub_acs_te = acs_te_df["subtype"].astype(str).tolist()
                print(f"[+] ACS/OMI joint distillation enabled: train={len(acs_tr_df)}, val={len(acs_va_df)}, test={len(acs_te_df)}", flush=True)

    # Cache data for each unique (leads, fs) teacher/student input spec
    ptb_tr_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    ptb_va_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    ptb_te_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    acs_tr_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    acs_va_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    acs_te_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}

    student_key = (tuple(student_leads), fs)
    ptb_tr_cache[student_key] = _preload_ptbxl(tr_df, ptbxl_dir, student_leads, fs, seq_len, "PTB-Tr")
    ptb_va_cache[student_key] = _preload_ptbxl(va_df, ptbxl_dir, student_leads, fs, seq_len, "PTB-Va")
    ptb_te_cache[student_key] = _preload_ptbxl(te_df, ptbxl_dir, student_leads, fs, seq_len, "PTB-Te")
    if has_acs and acs_tr_df is not None and acs_va_df is not None and acs_te_df is not None:
        acs_tr_cache[student_key] = _preload_acs(acs_tr_df, student_leads, fs, seq_len, "ACS-Tr")
        acs_va_cache[student_key] = _preload_acs(acs_va_df, student_leads, fs, seq_len, "ACS-Va")
        acs_te_cache[student_key] = _preload_acs(acs_te_df, student_leads, fs, seq_len, "ACS-Te")

    tr_probs_list: List[np.ndarray] = []
    va_probs_list: List[np.ndarray] = []
    te_probs_list: List[np.ndarray] = []
    acs_tr_probs_list: List[Optional[np.ndarray]] = []
    acs_va_probs_list: List[Optional[np.ndarray]] = []
    acs_te_probs_list: List[Optional[np.ndarray]] = []
    member_names: List[str] = []

    for spec in specs:
        ck = (tuple(spec["leads"]), int(spec["fs"]))
        if ck not in ptb_tr_cache:
            ptb_tr_cache[ck] = _preload_ptbxl(tr_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"], f"PTB-Tr-{spec['name']}")
            ptb_va_cache[ck] = _preload_ptbxl(va_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"], f"PTB-Va-{spec['name']}")
            ptb_te_cache[ck] = _preload_ptbxl(te_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"], f"PTB-Te-{spec['name']}")
        tr_probs_list.append(sigmoid_np(predict_spec_logits(spec, ptb_tr_cache[ck], device)))
        va_probs_list.append(sigmoid_np(predict_spec_logits(spec, ptb_va_cache[ck], device)))
        te_probs_list.append(sigmoid_np(predict_spec_logits(spec, ptb_te_cache[ck], device)))

        if has_acs and acs_tr_df is not None and acs_va_df is not None and acs_te_df is not None:
            if ck not in acs_tr_cache:
                acs_tr_cache[ck] = _preload_acs(acs_tr_df, spec["leads"], spec["fs"], spec["seq_len"], f"ACS-Tr-{spec['name']}")
                acs_va_cache[ck] = _preload_acs(acs_va_df, spec["leads"], spec["fs"], spec["seq_len"], f"ACS-Va-{spec['name']}")
                acs_te_cache[ck] = _preload_acs(acs_te_df, spec["leads"], spec["fs"], spec["seq_len"], f"ACS-Te-{spec['name']}")
            acs_tr_probs_list.append(sigmoid_np(predict_spec_logits(spec, acs_tr_cache[ck], device)))
            acs_va_probs_list.append(sigmoid_np(predict_spec_logits(spec, acs_va_cache[ck], device)))
            acs_te_probs_list.append(sigmoid_np(predict_spec_logits(spec, acs_te_cache[ck], device)))
        else:
            acs_tr_probs_list.append(None)
            acs_va_probs_list.append(None)
            acs_te_probs_list.append(None)
        member_names.append(spec["name"])

    # Optional 12-Lead `wanglab/ecg-fm` Foundation Teacher NPZ
    if args.ecgfm_npz:
        ecgfm_path = Path(args.ecgfm_npz)
        if ecgfm_path.exists():
            data = np.load(ecgfm_path)
            if (
                "ptb_tr_p" in data
                and "ptb_va_p" in data
                and "ptb_te_p" in data
                and len(data["ptb_tr_p"]) == len(y_tr_ptb)
                and len(data["ptb_va_p"]) == len(y_va_ptb)
                and len(data["ptb_te_p"]) == len(y_te_ptb)
            ):
                tr_probs_list.append(data["ptb_tr_p"].astype(np.float32))
                va_probs_list.append(data["ptb_va_p"].astype(np.float32))
                te_probs_list.append(data["ptb_te_p"].astype(np.float32))
                if (
                    has_acs
                    and y_acs_tr is not None
                    and y_acs_va is not None
                    and y_acs_te is not None
                    and "acs_tr_p" in data
                    and len(data["acs_tr_p"]) == len(y_acs_tr)
                    and len(data["acs_va_p"]) == len(y_acs_va)
                    and len(data["acs_te_p"]) == len(y_acs_te)
                ):
                    acs_tr_probs_list.append(data["acs_tr_p"].astype(np.float32))
                    acs_va_probs_list.append(data["acs_va_p"].astype(np.float32))
                    acs_te_probs_list.append(data["acs_te_p"].astype(np.float32))
                else:
                    acs_tr_probs_list.append(None)
                    acs_va_probs_list.append(None)
                    acs_te_probs_list.append(None)
                member_names.append("ECG_FM_12L")
                print(f"[+] Added ECG_FM_12L teacher from {ecgfm_path.name}", flush=True)
            else:
                print(f"[!] ECG-FM NPZ shape mismatch or missing keys in {ecgfm_path}; skipping.", flush=True)
        else:
            print(f"[!] ECG-FM NPZ not found at {ecgfm_path}; skipping.", flush=True)

    # Optional standalone 500 Hz Median-Beat Clinical XGBoost
    if args.include_clinical_xgb:
        try:
            import xgboost as xgb

            print("[+] Extracting Median-Beat features for standalone Clinical XGBoost...", flush=True)
            F_tr = _extract_clinical_matrix(ptb_tr_cache[student_key], fs=fs, tag="PTB-Tr-Clinical")
            F_va = _extract_clinical_matrix(ptb_va_cache[student_key], fs=fs, tag="PTB-Va-Clinical")
            F_te = _extract_clinical_matrix(ptb_te_cache[student_key], fs=fs, tag="PTB-Te-Clinical")
            clf = xgb.XGBClassifier(
                n_estimators=250, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                random_state=args.seed, n_jobs=2,
            )
            clf.fit(F_tr, y_tr_ptb)
            tr_probs_list.append(clf.predict_proba(F_tr)[:, 1].astype(np.float32))
            va_probs_list.append(clf.predict_proba(F_va)[:, 1].astype(np.float32))
            te_probs_list.append(clf.predict_proba(F_te)[:, 1].astype(np.float32))

            if has_acs and student_key in acs_tr_cache:
                Fa_tr = _extract_clinical_matrix(acs_tr_cache[student_key], fs=fs, tag="ACS-Tr-Clinical")
                Fa_va = _extract_clinical_matrix(acs_va_cache[student_key], fs=fs, tag="ACS-Va-Clinical")
                Fa_te = _extract_clinical_matrix(acs_te_cache[student_key], fs=fs, tag="ACS-Te-Clinical")
                acs_tr_probs_list.append(clf.predict_proba(Fa_tr)[:, 1].astype(np.float32))
                acs_va_probs_list.append(clf.predict_proba(Fa_va)[:, 1].astype(np.float32))
                acs_te_probs_list.append(clf.predict_proba(Fa_te)[:, 1].astype(np.float32))
            else:
                acs_tr_probs_list.append(None)
                acs_va_probs_list.append(None)
                acs_te_probs_list.append(None)
            member_names.append("Clinical_XGB")
            print("[+] Added Clinical_XGB to Super-Ensemble Teacher.", flush=True)
        except Exception as exc:
            print(f"[!] Clinical XGBoost skipped: {exc}", flush=True)

    if not member_names:
        raise RuntimeError("No active teacher members loaded.")

    # Optimize Teacher simplex weights continuously on Validation
    acs_active_idx = [i for i, arr in enumerate(acs_va_probs_list) if arr is not None]
    acs_va_active = [acs_va_probs_list[i] for i in acs_active_idx if acs_va_probs_list[i] is not None]
    weights, val_teacher_score = _optimize_simplex_weights(
        y_val=y_va_ptb,
        val_probs=va_probs_list,
        y_acs_val=y_acs_va if acs_active_idx else None,
        acs_val_probs=acs_va_active if acs_active_idx else None,
        acs_indices=acs_active_idx if acs_active_idx else None,
        step=0.02,
        n_dirichlet=args.dirichlet_samples,
        seed=args.seed,
    )
    weight_dict = {nm: round(float(w), 4) for nm, w in zip(member_names, weights)}
    print(f"\n[+] Super-Ensemble Teacher v2 Weights: {weight_dict} | Val Score={val_teacher_score:.4f}", flush=True)

    teacher_ptb_tr_p = np.clip(np.dot(weights, np.vstack(tr_probs_list)), 1e-5, 1.0 - 1e-5).astype(np.float32)
    teacher_ptb_te_p = np.clip(np.dot(weights, np.vstack(te_probs_list)), 1e-5, 1.0 - 1e-5).astype(np.float32)

    # Joint Multi-Cohort Teacher targets (PTB-XL Train + ACS/OMI Train)
    if has_acs and acs_active_idx and y_acs_tr is not None and student_key in acs_tr_cache:
        wa = weights[acs_active_idx]
        wa = wa / max(1e-12, float(np.sum(wa)))
        teacher_acs_tr_p = np.clip(
            np.dot(wa, np.vstack([acs_tr_probs_list[i] for i in acs_active_idx])),
            1e-5,
            1.0 - 1e-5,
        ).astype(np.float32)
        X_joint_tr = np.concatenate([ptb_tr_cache[student_key], acs_tr_cache[student_key]], axis=0)
        y_joint_tr = np.concatenate([y_tr_ptb, y_acs_tr], axis=0)
        t_joint_tr = np.concatenate([teacher_ptb_tr_p, teacher_acs_tr_p], axis=0)
        tags_joint_tr = ["ptbxl"] * len(y_tr_ptb) + ["acs_omi"] * len(y_acs_tr)
    else:
        X_joint_tr = ptb_tr_cache[student_key]
        y_joint_tr = y_tr_ptb
        t_joint_tr = teacher_ptb_tr_p
        tags_joint_tr = ["ptbxl"] * len(y_tr_ptb)

    # Distill Stage 2 Chest Student (4-Lead default)
    stage2_res = _distill_one_student(
        name="Stage2-4L",
        symbol_prefix="cg_stage2_chest_4lead_distilled",
        out_header_name="cardioguard_stage2_chest_4lead_distilled_int8.h",
        student_leads=student_leads,
        X_tr=X_joint_tr,
        y_tr=y_joint_tr,
        tags_tr=tags_joint_tr,
        teacher_tr_p=t_joint_tr,
        X_ptb_va=ptb_va_cache[student_key],
        y_ptb_va=y_va_ptb,
        X_ptb_te=ptb_te_cache[student_key],
        y_ptb_te=y_te_ptb,
        va_df=va_df,
        te_df=te_df,
        scp_df=scp_df,
        teacher_te_p=teacher_ptb_te_p,
        X_acs_te=acs_te_cache.get(student_key),
        y_acs_te=y_acs_te,
        sub_acs_te=sub_acs_te,
        fs=fs,
        seq_len=seq_len,
        args=args,
        device=device,
        models_dir=models_dir,
        export_dir=export_dir,
        member_names=member_names,
        weight_dict=weight_dict,
    )

    # Optional Stage 1 Wrist Student (1-Lead I, cross-lead distilled from the same Teacher!)
    wrist_res: Optional[Dict[str, Any]] = None
    if args.distill_wrist and "I" in student_leads:
        i_idx = student_leads.index("I")
        X_w_tr = X_joint_tr[:, i_idx : i_idx + 1, :]
        X_w_va = ptb_va_cache[student_key][:, i_idx : i_idx + 1, :]
        X_w_te = ptb_te_cache[student_key][:, i_idx : i_idx + 1, :]
        X_w_acs_te = acs_te_cache[student_key][:, i_idx : i_idx + 1, :] if student_key in acs_te_cache else None
        wrist_res = _distill_one_student(
            name="Stage1-Wrist-1L",
            symbol_prefix="cg_stage1_wrist_1lead_distilled",
            out_header_name="cardioguard_stage1_wrist_1lead_distilled_int8.h",
            student_leads=["I"],
            X_tr=X_w_tr,
            y_tr=y_joint_tr,
            tags_tr=tags_joint_tr,
            teacher_tr_p=t_joint_tr,
            X_ptb_va=X_w_va,
            y_ptb_va=y_va_ptb,
            X_ptb_te=X_w_te,
            y_ptb_te=y_te_ptb,
            va_df=va_df,
            te_df=te_df,
            scp_df=scp_df,
            teacher_te_p=teacher_ptb_te_p,
            X_acs_te=X_w_acs_te,
            y_acs_te=y_acs_te,
            sub_acs_te=sub_acs_te,
            fs=fs,
            seq_len=seq_len,
            args=args,
            device=device,
            models_dir=models_dir,
            export_dir=export_dir,
            member_names=member_names,
            weight_dict=weight_dict,
        )

    summary = {
        "device": str(device),
        "teacher_members": member_names,
        "teacher_weights": weight_dict,
        "val_teacher_auroc": round(float(val_teacher_score), 4),
        "joint_acs_omi_distillation": bool(has_acs and acs_active_idx),
        "student_arch": stage2_res["student_arch"],
        "student_base_channels": stage2_res["student_base_channels"],
        "student_checkpoint": stage2_res["student_checkpoint"],
        "student_temperature": stage2_res["student_temperature"],
        "student_thresholds": stage2_res["student_thresholds"],
        "ptbxl_fold10": stage2_res["ptbxl_fold10"],
        "acs_omi_test": stage2_res["acs_omi_test"],
        "int8_export": stage2_res["int8_export"],
        "wrist_student": wrist_res,
    }
    report_path = metrics_dir / "super_ensemble_and_distill_metrics.json"
    save_json(summary, report_path)
    print(f"[+] Saved distillation report: {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Super-Ensemble Teacher v2 & distill to ESP32-S3 INT8 Students.")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--ptbxl-dir", type=str, default=None)
    parser.add_argument("--acs-omi-dir", type=str, default=None)
    parser.add_argument("--m1-ckpt", type=str, default=None)
    parser.add_argument("--m2-ckpt", type=str, default=None)
    parser.add_argument("--m3-ckpt", type=str, default=None)
    parser.add_argument("--m4-ckpt", type=str, default=None)
    parser.add_argument("--m5-ckpt", type=str, default=None)
    parser.add_argument("--m6-ckpt", type=str, default=None)
    parser.add_argument("--m7-ckpt", type=str, default=None)
    parser.add_argument("--m8-ckpt", type=str, default=None)
    parser.add_argument("--m9-ckpt", type=str, default=None)
    parser.add_argument("--ecgfm-npz", type=str, default=None)
    parser.add_argument("--include-clinical-xgb", action="store_true")
    parser.add_argument("--distill-wrist", action="store_true")
    parser.add_argument("--student-leads", type=str, default="I,II,V2,V5")
    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--student-base-channels", type=int, default=24)
    parser.add_argument("--distill-epochs", type=int, default=15)
    parser.add_argument("--distill-temp", type=float, default=2.5)
    parser.add_argument("--distill-alpha", type=float, default=0.6)
    parser.add_argument("--dirichlet-samples", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grid-step", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=".")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_super_ensemble_and_distill(args)


if __name__ == "__main__":
    main()
