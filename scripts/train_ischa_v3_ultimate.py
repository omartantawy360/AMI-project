"""Ischa v3 Ultimate Pipeline: Higher-Capacity Distilled Student + Multimodal Fusion
+ Personal Baseline (Siamese Delta v3) + Clinical Explainability + 7-Benchmark Suite.

Stages:
  A. Super-Ensemble v3 -> Joint PTB-XL + ACS/OMI distillation into upgraded
     `EdgeStudentResNetSE(base_channels=32)` (4-Lead Chest + 1-Lead Wrist)
     with mild ECG-safe augmentation, Cosine LR, and composite Val selection.
  B. Multimodal Context Late Fusion (< 1 KB C99 header): Age + Sex + HR + RMSSD
     + SDNN + 6 Median-Beat ST/T summaries, L2 C tuned strictly on Val.
  C. Personal Baseline (Siamese Delta v3, ~35 KB INT8 C99 header): suppresses
     chronic cardiac confounders (STTC / CD / HYP) & reports REAL same-patient
     longitudinal metrics separately from simulated resting-drift pairs.
  D. Calibrated 7-Benchmark Hardware Readiness Report (`ischa_v3_master_report.json`):
     FP32 vs INT8 parity at BOTH calibrated @fpr4_norm and @0.35, Val-tuned
     Adaptive 2-Tier gray-zone, 100% SQI/IMU/2-of-3 gates & ClinicalExplainer samples.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ami_detection.architectures import (
    EdgeStudentResNetSE,
    build_dequantized_int8_model,
    export_model_int8,
)
from ami_detection.clinical_explainer import explain_ami_prediction
from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.figshare_acs_omi_loader import (
    create_synthetic_acs_omi_dataset,
    index_acs_omi_dataset,
    split_acs_omi_by_patient,
)
from ami_detection.multimodal_fusion import MultimodalContextFusion, extract_context_matrix
from ami_detection.personal_baseline_v3 import train_and_eval_personal_baseline_v3
from ami_detection.sqi import apply_temperature_scaling, fit_temperature_scaler, sigmoid_np
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.build_super_ensemble_and_distill import (
    _extract_clinical_matrix,
    _make_soft_balanced_sampler,
    _optimize_simplex_weights,
    _preload_acs,
    _preload_ptbxl,
    load_universal_checkpoint,
    predict_spec_logits,
)
from scripts.kaggle_train_siamese_chapman import BinaryFocalLoss
from scripts.run_hardware_readiness_stress_test import (
    _build_confounder_masks,
    _run_noise_and_safety_stress_test,
)
from scripts.train_mega_ensemble_v2 import (
    _build_subset_masks,
    _find_spec_threshold,
    _resolve_ptbxl_with_kagglehub,
)
from scripts.train_multi_cohort_acs_omi_gpu import _evaluate_acs_omi_subtypes


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


class _AugmentedDistillDataset(Dataset):
    """ECG-safe mild augmentation dataset for soft-target knowledge distillation."""

    def __init__(
        self,
        X_f16: np.ndarray,
        y: np.ndarray,
        teacher_p: np.ndarray,
        augment: bool = True,
        seed: int = 42,
    ):
        self.X = X_f16
        self.y = np.asarray(y, dtype=np.float32)
        self.t = np.clip(np.asarray(teacher_p, dtype=np.float32), 1e-5, 1.0 - 1e-5)
        self.augment = bool(augment)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(len(self.X))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sig = self.X[idx].astype(np.float32).copy()
        if self.augment:
            # Mild gain scaling (0.94..1.06)
            sig *= float(self.rng.uniform(0.94, 1.06))
            # Mild circular shift (±15 samples @ 500 Hz = ±30 ms)
            if sig.shape[1] > 40:
                shift = int(self.rng.integers(-15, 16))
                if shift != 0:
                    sig = np.roll(sig, shift=shift, axis=-1)
            # Light EMG noise
            if self.rng.random() < 0.5:
                sig += self.rng.normal(0.0, 0.02, size=sig.shape).astype(np.float32)
        return (
            torch.from_numpy(sig),
            torch.tensor([self.y[idx]], dtype=torch.float32),
            torch.tensor([self.t[idx]], dtype=torch.float32),
        )


def _predict_logits(model: torch.nn.Module, X_f16: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    outs: List[np.ndarray] = []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for s in range(0, len(X_f16), batch_size):
            bx = torch.from_numpy(X_f16[s : s + batch_size].astype(np.float32)).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outs.append(model(bx).squeeze(1).float().cpu().numpy())
    return np.concatenate(outs).ravel().astype(np.float32)


def _distill_v3_student(
    name: str,
    symbol_prefix: str,
    out_header_name: str,
    leads: List[str],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    tags_tr: List[str],
    teacher_tr_p: np.ndarray,
    X_ptb_va: np.ndarray,
    y_ptb_va: np.ndarray,
    X_ptb_te: np.ndarray,
    y_ptb_te: np.ndarray,
    va_norm_mask: np.ndarray,
    te_norm_mask: np.ndarray,
    te_card_mask: np.ndarray,
    conf_masks: Dict[str, np.ndarray],
    X_acs_va: Optional[np.ndarray],
    y_acs_va: Optional[np.ndarray],
    X_acs_te: Optional[np.ndarray],
    y_acs_te: Optional[np.ndarray],
    sub_acs_te: Optional[np.ndarray],
    fs: int,
    base_channels: int,
    epochs: int,
    distill_temp: float,
    distill_alpha: float,
    batch_size: int,
    lr: float,
    device: torch.device,
    models_dir: Path,
    export_dir: Path,
    seed: int,
) -> Dict[str, Any]:
    set_seed(seed)
    use_amp = device.type == "cuda"
    ds = _AugmentedDistillDataset(X_tr, y_tr, teacher_tr_p, augment=True, seed=seed)
    sampler = _make_soft_balanced_sampler(y_tr, tags_tr)
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0)

    student = EdgeStudentResNetSE(
        in_channels=len(leads),
        base_channels=base_channels,
        num_classes=1,
        dropout=0.18,
    ).to(device)
    optimizer = AdamW(student.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    focal = BinaryFocalLoss(alpha=0.65, gamma=2.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = models_dir / f"edge_student_v3_{'_'.join(leads)}_{fs}hz_best.pt"
    best_score = -1.0
    T = float(distill_temp)
    alpha = float(distill_alpha)

    print(f"\n[+] Distilling v3 {name} (leads={leads}, base_ch={base_channels}, n={len(X_tr)}, ep={epochs})...", flush=True)
    for ep in range(1, epochs + 1):
        student.train()
        tot_loss = 0.0
        for bx, by, bt in loader:
            bx, by, bt = bx.to(device), by.to(device), bt.to(device)
            optimizer.zero_grad(set_to_none=True)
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

        va_l = _predict_logits(student, X_ptb_va, device)
        ptb_auc = _safe_auc((y_ptb_va > 0.5).astype(np.int64), sigmoid_np(va_l))
        if X_acs_va is not None and y_acs_va is not None and len(X_acs_va) > 0:
            al = _predict_logits(student, X_acs_va, device)
            acs_auc = _safe_auc((y_acs_va > 0.5).astype(np.int64), sigmoid_np(al))
            comp = 0.60 * (ptb_auc if np.isfinite(ptb_auc) else 0.0) + 0.40 * (acs_auc if np.isfinite(acs_auc) else 0.0)
            acs_str = f" | ACS-Val={acs_auc:.4f}" if np.isfinite(acs_auc) else ""
        else:
            comp = ptb_auc if np.isfinite(ptb_auc) else 0.0
            acs_str = ""

        if comp > best_score:
            best_score = comp
            torch.save(
                {
                    "arch": "edge_student",
                    "version": "v3",
                    "in_channels": len(leads),
                    "base_channels": base_channels,
                    "selected_leads": leads,
                    "sampling_rate": fs,
                    "model_state_dict": student.state_dict(),
                },
                ckpt_path,
            )
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [{name}] Ep {ep:02d}/{epochs} | loss={tot_loss/max(1,len(X_tr)):.4f} "
                f"| PTB-F9={ptb_auc:.4f}{acs_str} | comp={comp:.4f}",
                flush=True,
            )

    student.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    student.eval()

    va_logits = _predict_logits(student, X_ptb_va, device)
    te_logits = _predict_logits(student, X_ptb_te, device)
    temp = float(fit_temperature_scaler(va_logits, (y_ptb_va > 0.5).astype(np.float32)))
    va_probs = apply_temperature_scaling(va_logits, temp)
    te_probs = apply_temperature_scaling(te_logits, temp)

    y_va_bin = (y_ptb_va > 0.5).astype(np.int64)
    y_te_bin = (y_ptb_te > 0.5).astype(np.int64)
    thr_fpr4 = _find_spec_threshold(y_va_bin[va_norm_mask], va_probs[va_norm_mask], min_spec=0.96) if int(va_norm_mask.sum()) > 0 else 0.45

    # INT8 parity check
    deq_model, _, raw_bytes = build_dequantized_int8_model(
        model=student, arch="edge_student", in_channels=len(leads), base_channels=base_channels, num_classes=1
    )
    deq_model = deq_model.to(device)
    te_logits_int8 = _predict_logits(deq_model, X_ptb_te, device)
    te_probs_int8 = apply_temperature_scaling(te_logits_int8, temp)

    ptb_metrics: Dict[str, Any] = {}
    for cname, mask in [("ami_vs_norm", te_norm_mask), ("mi_vs_all", np.ones(len(y_te_bin), dtype=bool)), ("cardiac_only", te_card_mask)]:
        if int(mask.sum()) == 0 or len(np.unique(y_te_bin[mask])) < 2:
            ptb_metrics[cname] = {"n": int(mask.sum())}
            continue
        mf32 = compute_classification_metrics(y_te_bin[mask], te_probs[mask], threshold=thr_fpr4)
        mi8 = compute_classification_metrics(y_te_bin[mask], te_probs_int8[mask], threshold=thr_fpr4)
        mi8_035 = compute_classification_metrics(y_te_bin[mask], te_probs_int8[mask], threshold=0.35)
        ptb_metrics[cname] = {
            "n": int(mask.sum()),
            "fp32_at_fpr4": mf32,
            "int8_at_fpr4": mi8,
            "int8_at_0_35": mi8_035,
            "delta_auroc_int8": round(abs(float(mf32["auroc"]) - float(mi8["auroc"])), 6),
        }

    conf_fpr: Dict[str, Any] = {}
    for k, cm in conf_masks.items():
        if int(cm.sum()) > 0:
            fv = float(np.mean(te_probs_int8[cm] >= thr_fpr4))
            conf_fpr[k] = {"n": int(cm.sum()), "fpr_at_fpr4": round(fv, 4), "spec_at_fpr4": round(1.0 - fv, 4)}

    acs_metrics: Dict[str, Any] = {"evaluated": False}
    acs_tr_logits: Optional[np.ndarray] = None
    acs_va_logits: Optional[np.ndarray] = None
    acs_te_logits: Optional[np.ndarray] = None
    if X_acs_te is not None and y_acs_te is not None and len(X_acs_te) > 0:
        acs_te_logits = _predict_logits(student, X_acs_te, device)
        acs_te_i8_logits = _predict_logits(deq_model, X_acs_te, device)
        ap_i8 = apply_temperature_scaling(acs_te_i8_logits, temp)
        ay = (y_acs_te > 0.5).astype(np.int64)
        if len(np.unique(ay)) >= 2:
            acs_metrics = {
                "evaluated": True,
                "n": int(len(ay)),
                "int8_at_fpr4": compute_classification_metrics(ay, ap_i8, threshold=thr_fpr4),
                "int8_at_0_35": compute_classification_metrics(ay, ap_i8, threshold=0.35),
                "subtypes_at_fpr4": _evaluate_acs_omi_subtypes(ay, ap_i8, list(sub_acs_te), thr_fpr4) if sub_acs_te is not None else {},
                "subtypes_at_0_35": _evaluate_acs_omi_subtypes(ay, ap_i8, list(sub_acs_te), 0.35) if sub_acs_te is not None else {},
            }
        if X_acs_va is not None and len(X_acs_va) > 0:
            acs_va_logits = _predict_logits(student, X_acs_va, device)

    header_path = export_dir / out_header_name
    npz_path = models_dir / f"edge_student_v3_{'_'.join(leads)}_{fs}hz_int8.npz"
    export_info = export_model_int8(
        model=student,
        arch="edge_student",
        in_channels=len(leads),
        seq_len=fs * 10,
        base_channels=base_channels,
        out_npz=npz_path,
        out_header=header_path,
        symbol_prefix=symbol_prefix,
        temperature=temp,
        threshold_medical=thr_fpr4,
        num_classes=1,
    )

    return {
        "student": student,
        "checkpoint_path": str(ckpt_path),
        "int8_export": export_info,
        "raw_weight_kb": round(raw_bytes / 1024.0, 2),
        "temperature": round(temp, 6),
        "threshold_fpr4": thr_fpr4,
        "best_val_composite": round(best_score, 4),
        "ptbxl_fold10": ptb_metrics,
        "confounder_fpr_at_fpr4": conf_fpr,
        "acs_omi_test": acs_metrics,
        "va_logits": va_logits,
        "te_logits": te_logits,
        "va_probs": va_probs,
        "te_probs": te_probs,
        "te_probs_int8": te_probs_int8,
        "acs_va_logits": acs_va_logits,
        "acs_te_logits": acs_te_logits,
        "acs_tr_logits": acs_tr_logits,
    }


def _tune_adaptive_2tier_window(
    wrist_va_p: np.ndarray,
    chest_va_p: np.ndarray,
    y_va: np.ndarray,
    max_escalation: float = 0.45,
) -> Tuple[float, float, float]:
    """Tune [wrist_low, wrist_high] strictly on Val Fold 9."""
    best_lo, best_hi, best_auc = 0.15, 0.70, -1.0
    for lo in (0.10, 0.15, 0.20, 0.25):
        for hi in (0.55, 0.65, 0.75, 0.85):
            if hi <= lo:
                continue
            esc = (wrist_va_p >= lo) & (wrist_va_p <= hi)
            if float(np.mean(esc)) > max_escalation:
                continue
            comb = np.where(esc, chest_va_p, wrist_va_p)
            auc = _safe_auc(y_va, comb)
            if np.isfinite(auc) and auc > best_auc:
                best_auc = auc
                best_lo, best_hi = float(lo), float(hi)
    return best_lo, best_hi, float(best_auc)


def run_ischa_v3_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = ensure_dir(Path(args.output_dir))
    models_dir = ensure_dir(out_root / "models")
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")
    export_dir = ensure_dir(out_root / "exports" / "esp32_s3")
    fs = int(args.sampling_rate)
    seq_len = fs * 10
    student_leads = [s.strip() for s in args.student_leads.split(",") if s.strip()]

    print("=" * 72, flush=True)
    print(f"  ISCHA v3 ULTIMATE PIPELINE | base_ch={args.student_base_channels} | Device={device}", flush=True)
    print("=" * 72, flush=True)

    acs_dir: Optional[Path] = Path(args.acs_omi_dir) if args.acs_omi_dir else None
    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_v3")
        ptbxl_dir = mock_dir / "ptbxl"
        acs_dir = mock_dir / "acs_omi"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=36, records_per_patient=2, fs=float(fs), n_samples=seq_len)
        create_synthetic_acs_omi_dataset(acs_dir, n_patients=25, records_per_patient=1, fs=fs, duration_sec=10)
        # Create a tiny mock teacher checkpoint
        m_mock = EdgeStudentResNetSE(in_channels=4, base_channels=8, dropout=0.0)
        m_ckpt = mock_dir / "mock_m5.pt"
        torch.save(
            {
                "arch": "edge_student",
                "in_channels": 4,
                "base_channels": 8,
                "selected_leads": student_leads,
                "sampling_rate": fs,
                "model_state_dict": m_mock.state_dict(),
            },
            m_ckpt,
        )
        args.m5_ckpt = str(m_ckpt)
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)

    meta_ptb, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=fs)
    tr_ptb_df, va_ptb_df, te_ptb_df = get_patient_splits(map_diagnostic_labels(meta_ptb, scp_df, task="mi_vs_all"))
    y_tr_ptb = tr_ptb_df["target"].to_numpy(dtype=np.float32)
    y_va_ptb = va_ptb_df["target"].to_numpy(dtype=np.float32)
    y_te_ptb = te_ptb_df["target"].to_numpy(dtype=np.float32)

    va_norm_mask, _ = _build_subset_masks(va_ptb_df, scp_df)
    te_norm_mask, te_card_mask = _build_subset_masks(te_ptb_df, scp_df)
    conf_masks = _build_confounder_masks(te_ptb_df, scp_df)

    # Load ACS/OMI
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

    # Load neural teacher checkpoints
    ckpt_map = [
        ("M1", args.m1_ckpt),
        ("M2", args.m2_ckpt),
        ("M3", args.m3_ckpt),
        ("M4", args.m4_ckpt),
        ("M5", args.m5_ckpt),
        ("M6", args.m6_ckpt),
        ("M7", args.m7_ckpt),
        ("M8", args.m8_ckpt),
        ("M9", args.m9_ckpt),
    ]
    specs = [load_universal_checkpoint(n, Path(p), device) for n, p in ckpt_map if p and Path(p).exists()]

    # Cache data arrays by (leads_tuple, fs)
    ptb_tr_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    ptb_va_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    ptb_te_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    acs_tr_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    acs_va_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    acs_te_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}

    student_key = (tuple(student_leads), fs)
    ptb_tr_cache[student_key] = _preload_ptbxl(tr_ptb_df, ptbxl_dir, student_leads, fs, seq_len, "PTB-Tr")
    ptb_va_cache[student_key] = _preload_ptbxl(va_ptb_df, ptbxl_dir, student_leads, fs, seq_len, "PTB-Va")
    ptb_te_cache[student_key] = _preload_ptbxl(te_ptb_df, ptbxl_dir, student_leads, fs, seq_len, "PTB-Te")
    if has_acs and acs_tr_df is not None and acs_va_df is not None and acs_te_df is not None:
        acs_tr_cache[student_key] = _preload_acs(acs_tr_df, student_leads, fs, seq_len, "ACS-Tr")
        acs_va_cache[student_key] = _preload_acs(acs_va_df, student_leads, fs, seq_len, "ACS-Va")
        acs_te_cache[student_key] = _preload_acs(acs_te_df, student_leads, fs, seq_len, "ACS-Te")

    # Gather teacher probabilities
    member_names: List[str] = []
    ptb_tr_p_l: List[np.ndarray] = []
    ptb_va_p_l: List[np.ndarray] = []
    ptb_te_p_l: List[np.ndarray] = []
    acs_tr_p_l: List[Optional[np.ndarray]] = []
    acs_va_p_l: List[Optional[np.ndarray]] = []
    acs_te_p_l: List[Optional[np.ndarray]] = []

    for spec in specs:
        key = (tuple(spec["leads"]), int(spec["fs"]))
        if key not in ptb_tr_cache:
            ptb_tr_cache[key] = _preload_ptbxl(tr_ptb_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"], f"PTB-Tr-{spec['name']}")
            ptb_va_cache[key] = _preload_ptbxl(va_ptb_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"], f"PTB-Va-{spec['name']}")
            ptb_te_cache[key] = _preload_ptbxl(te_ptb_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"], f"PTB-Te-{spec['name']}")
        if has_acs and key not in acs_tr_cache and acs_tr_df is not None and acs_va_df is not None and acs_te_df is not None:
            acs_tr_cache[key] = _preload_acs(acs_tr_df, spec["leads"], spec["fs"], spec["seq_len"], f"ACS-Tr-{spec['name']}")
            acs_va_cache[key] = _preload_acs(acs_va_df, spec["leads"], spec["fs"], spec["seq_len"], f"ACS-Va-{spec['name']}")
            acs_te_cache[key] = _preload_acs(acs_te_df, spec["leads"], spec["fs"], spec["seq_len"], f"ACS-Te-{spec['name']}")

        vl = predict_spec_logits(spec, ptb_va_cache[key], device)
        temp = float(fit_temperature_scaler(vl, y_va_ptb))
        member_names.append(spec["name"])
        ptb_tr_p_l.append(apply_temperature_scaling(predict_spec_logits(spec, ptb_tr_cache[key], device), temp))
        ptb_va_p_l.append(apply_temperature_scaling(vl, temp))
        ptb_te_p_l.append(apply_temperature_scaling(predict_spec_logits(spec, ptb_te_cache[key], device), temp))
        if has_acs:
            acs_tr_p_l.append(apply_temperature_scaling(predict_spec_logits(spec, acs_tr_cache[key], device), temp))
            acs_va_p_l.append(apply_temperature_scaling(predict_spec_logits(spec, acs_va_cache[key], device), temp))
            acs_te_p_l.append(apply_temperature_scaling(predict_spec_logits(spec, acs_te_cache[key], device), temp))
        else:
            acs_tr_p_l.append(None)
            acs_va_p_l.append(None)
            acs_te_p_l.append(None)

    # Optional pre-extracted wanglab/ecg-fm 12-Lead teacher
    if args.ecgfm_npz and Path(args.ecgfm_npz).exists():
        ep = np.load(args.ecgfm_npz)
        if "ptb_tr_p" in ep and "ptb_va_p" in ep and "ptb_te_p" in ep:
            member_names.append("ECG_FM_12L")
            ptb_tr_p_l.append(ep["ptb_tr_p"].astype(np.float32))
            ptb_va_p_l.append(ep["ptb_va_p"].astype(np.float32))
            ptb_te_p_l.append(ep["ptb_te_p"].astype(np.float32))
            if has_acs and "acs_tr_p" in ep and "acs_va_p" in ep and "acs_te_p" in ep:
                acs_tr_p_l.append(ep["acs_tr_p"].astype(np.float32))
                acs_va_p_l.append(ep["acs_va_p"].astype(np.float32))
                acs_te_p_l.append(ep["acs_te_p"].astype(np.float32))
            else:
                acs_tr_p_l.append(None)
                acs_va_p_l.append(None)
                acs_te_p_l.append(None)
            print(f"[+] Added ECG_FM_12L teacher from {Path(args.ecgfm_npz).name}", flush=True)

    # Optional standalone Clinical XGBoost teacher
    if args.include_clinical_xgb:
        try:
            import xgboost as xgb

            X_c_tr = _extract_clinical_matrix(ptb_tr_cache[student_key], fs, "PTB-Tr-Clinical")
            X_c_va = _extract_clinical_matrix(ptb_va_cache[student_key], fs, "PTB-Va-Clinical")
            X_c_te = _extract_clinical_matrix(ptb_te_cache[student_key], fs, "PTB-Te-Clinical")
            clf = xgb.XGBClassifier(
                n_estimators=220, max_depth=4, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85, random_state=args.seed,
                eval_metric="logloss",
            )
            clf.fit(X_c_tr, y_tr_ptb)
            member_names.append("Clinical_XGB")
            ptb_tr_p_l.append(clf.predict_proba(X_c_tr)[:, 1].astype(np.float32))
            ptb_va_p_l.append(clf.predict_proba(X_c_va)[:, 1].astype(np.float32))
            ptb_te_p_l.append(clf.predict_proba(X_c_te)[:, 1].astype(np.float32))
            if has_acs:
                X_ca_tr = _extract_clinical_matrix(acs_tr_cache[student_key], fs, "ACS-Tr-Clinical")
                X_ca_va = _extract_clinical_matrix(acs_va_cache[student_key], fs, "ACS-Va-Clinical")
                X_ca_te = _extract_clinical_matrix(acs_te_cache[student_key], fs, "ACS-Te-Clinical")
                acs_tr_p_l.append(clf.predict_proba(X_ca_tr)[:, 1].astype(np.float32))
                acs_va_p_l.append(clf.predict_proba(X_ca_va)[:, 1].astype(np.float32))
                acs_te_p_l.append(clf.predict_proba(X_ca_te)[:, 1].astype(np.float32))
            else:
                acs_tr_p_l.append(None)
                acs_va_p_l.append(None)
                acs_te_p_l.append(None)
            print("[+] Added Clinical_XGB teacher.", flush=True)
        except Exception as exc:
            print(f"[!] Skipping Clinical_XGB ({exc})", flush=True)

    if not member_names:
        raise RuntimeError("No teachers found! Pass at least one checkpoint or --ecgfm-npz or --mock.")

    # Optimize simplex teacher weights on Val Fold 9 (+ ACS Val when present)
    acs_va_idx = [i for i, p in enumerate(acs_va_p_l) if p is not None]
    acs_va_probs = [acs_va_p_l[i] for i in acs_va_idx] if has_acs else None
    weights, val_t_score = _optimize_simplex_weights(
        y_val=y_va_ptb,
        val_probs=ptb_va_p_l,
        y_acs_val=y_acs_va if has_acs else None,
        acs_val_probs=acs_va_probs,
        acs_indices=acs_va_idx if (has_acs and acs_va_idx) else None,
        n_dirichlet=2500,
        seed=args.seed,
    )
    weight_dict = {n: round(float(w), 4) for n, w in zip(member_names, weights)}
    print(f"\n[+] Super-Ensemble v3 Weights: {weight_dict} | Val Score={val_t_score:.4f}", flush=True)

    teacher_ptb_tr_p = np.clip(np.dot(weights, np.vstack(ptb_tr_p_l)), 1e-5, 1.0 - 1e-5).astype(np.float32)
    teacher_ptb_va_p = np.clip(np.dot(weights, np.vstack(ptb_va_p_l)), 1e-5, 1.0 - 1e-5).astype(np.float32)
    teacher_ptb_te_p = np.clip(np.dot(weights, np.vstack(ptb_te_p_l)), 1e-5, 1.0 - 1e-5).astype(np.float32)

    acs_active_idx = [i for i, p in enumerate(acs_tr_p_l) if p is not None]
    if has_acs and acs_active_idx and y_acs_tr is not None:
        wa = weights[acs_active_idx]
        wa = wa / max(1e-12, float(np.sum(wa)))
        teacher_acs_tr_p = np.clip(np.dot(wa, np.vstack([acs_tr_p_l[i] for i in acs_active_idx])), 1e-5, 1.0 - 1e-5).astype(np.float32)
        X_joint_tr = np.concatenate([ptb_tr_cache[student_key], acs_tr_cache[student_key]], axis=0)
        y_joint_tr = np.concatenate([y_tr_ptb, y_acs_tr], axis=0)
        t_joint_tr = np.concatenate([teacher_ptb_tr_p, teacher_acs_tr_p], axis=0)
        tags_joint_tr = ["ptbxl"] * len(y_tr_ptb) + ["acs_omi"] * len(y_acs_tr)
    else:
        X_joint_tr = ptb_tr_cache[student_key]
        y_joint_tr = y_tr_ptb
        t_joint_tr = teacher_ptb_tr_p
        tags_joint_tr = ["ptbxl"] * len(y_tr_ptb)

    # STAGE A: Distill Stage2-4L v3 & Stage1-Wrist-1L v3
    stage2_res = _distill_v3_student(
        name="Stage2-4L-v3",
        symbol_prefix="cg_stage2_chest_4lead_v3",
        out_header_name="cardioguard_stage2_chest_4lead_v3_int8.h",
        leads=student_leads,
        X_tr=X_joint_tr,
        y_tr=y_joint_tr,
        tags_tr=tags_joint_tr,
        teacher_tr_p=t_joint_tr,
        X_ptb_va=ptb_va_cache[student_key],
        y_ptb_va=y_va_ptb,
        X_ptb_te=ptb_te_cache[student_key],
        y_ptb_te=y_te_ptb,
        va_norm_mask=va_norm_mask,
        te_norm_mask=te_norm_mask,
        te_card_mask=te_card_mask,
        conf_masks=conf_masks,
        X_acs_va=acs_va_cache.get(student_key),
        y_acs_va=y_acs_va,
        X_acs_te=acs_te_cache.get(student_key),
        y_acs_te=y_acs_te,
        sub_acs_te=sub_acs_te,
        fs=fs,
        base_channels=args.student_base_channels,
        epochs=args.distill_epochs,
        distill_temp=args.distill_temp,
        distill_alpha=args.distill_alpha,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        models_dir=models_dir,
        export_dir=export_dir,
        seed=args.seed,
    )
    stage2_student = stage2_res["student"]

    wrist_res: Optional[Dict[str, Any]] = None
    adaptive_res: Dict[str, Any] = {"evaluated": False}
    if "I" in student_leads:
        i_idx = student_leads.index("I")
        wrist_res = _distill_v3_student(
            name="Stage1-Wrist-1L-v3",
            symbol_prefix="cg_stage1_wrist_1lead_v3",
            out_header_name="cardioguard_stage1_wrist_1lead_v3_int8.h",
            leads=["I"],
            X_tr=X_joint_tr[:, i_idx : i_idx + 1, :],
            y_tr=y_joint_tr,
            tags_tr=tags_joint_tr,
            teacher_tr_p=t_joint_tr,
            X_ptb_va=ptb_va_cache[student_key][:, i_idx : i_idx + 1, :],
            y_ptb_va=y_va_ptb,
            X_ptb_te=ptb_te_cache[student_key][:, i_idx : i_idx + 1, :],
            y_ptb_te=y_te_ptb,
            va_norm_mask=va_norm_mask,
            te_norm_mask=te_norm_mask,
            te_card_mask=te_card_mask,
            conf_masks=conf_masks,
            X_acs_va=acs_va_cache[student_key][:, i_idx : i_idx + 1, :] if student_key in acs_va_cache else None,
            y_acs_va=y_acs_va,
            X_acs_te=acs_te_cache[student_key][:, i_idx : i_idx + 1, :] if student_key in acs_te_cache else None,
            y_acs_te=y_acs_te,
            sub_acs_te=sub_acs_te,
            fs=fs,
            base_channels=args.student_base_channels,
            epochs=args.distill_epochs,
            distill_temp=args.distill_temp,
            distill_alpha=args.distill_alpha,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            models_dir=models_dir,
            export_dir=export_dir,
            seed=args.seed + 100,
        )
        lo, hi, va_2t_auc = _tune_adaptive_2tier_window(
            wrist_va_p=wrist_res["va_probs"],
            chest_va_p=stage2_res["va_probs"],
            y_va=(y_va_ptb > 0.5).astype(np.int64),
            max_escalation=0.45,
        )
        esc_mask = (wrist_res["te_probs_int8"] >= lo) & (wrist_res["te_probs_int8"] <= hi)
        comb_te = np.where(esc_mask, stage2_res["te_probs_int8"], wrist_res["te_probs_int8"])
        y_te_bin = (y_te_ptb > 0.5).astype(np.int64)
        if len(np.unique(y_te_bin)) >= 2:
            adaptive_res = {
                "evaluated": True,
                "wrist_low": lo,
                "wrist_high": hi,
                "val_2tier_auroc": round(va_2t_auc, 4) if np.isfinite(va_2t_auc) else None,
                "escalation_rate": round(float(np.mean(esc_mask)), 4),
                "wrist_only": compute_classification_metrics(y_te_bin, wrist_res["te_probs_int8"], threshold=wrist_res["threshold_fpr4"]),
                "adaptive_2tier": compute_classification_metrics(y_te_bin, comb_te, threshold=stage2_res["threshold_fpr4"]),
            }
            print(
                f"  [Adaptive 2-Tier v3] window=[{lo:.2f}, {hi:.2f}] | "
                f"Wrist={adaptive_res['wrist_only']['auroc']:.4f} -> 2-Tier={adaptive_res['adaptive_2tier']['auroc']:.4f} "
                f"| Escalated={adaptive_res['escalation_rate']*100:.1f}%",
                flush=True,
            )

    # STAGE B: Multimodal Context Late Fusion (< 1 KB C99 header)
    print("\n[+] Stage B: Multimodal Context Late Fusion (Age/Sex + HR/RMSSD + Median-Beat ST/T)...", flush=True)
    tr_s2_logits = _predict_logits(stage2_student, ptb_tr_cache[student_key], device)
    X_ctx_tr = extract_context_matrix(ptb_tr_cache[student_key], tr_s2_logits, tr_ptb_df, fs=fs, lead_names=student_leads, tag="Ctx-PTB-Tr")
    age_med = float(np.median(X_ctx_tr[:, 1]))
    X_ctx_va = extract_context_matrix(ptb_va_cache[student_key], stage2_res["va_logits"], va_ptb_df, fs=fs, lead_names=student_leads, tag="Ctx-PTB-Va", age_median=age_med)
    X_ctx_te = extract_context_matrix(ptb_te_cache[student_key], stage2_res["te_logits"], te_ptb_df, fs=fs, lead_names=student_leads, tag="Ctx-PTB-Te", age_median=age_med)

    mm = MultimodalContextFusion()
    mm_fit_info = mm.fit(X_ctx_tr, y_tr_ptb, X_ctx_va, y_va_ptb, seed=args.seed)
    mm_header = mm.export_c99_header(export_dir / "ischa_multimodal_fusion_v3.h")
    mm_te_p = mm.predict_proba(X_ctx_te)
    y_te_bin = (y_te_ptb > 0.5).astype(np.int64)
    mm_ptb_eval: Dict[str, Any] = {}
    for cname, mask in [("ami_vs_norm", te_norm_mask), ("mi_vs_all", np.ones(len(y_te_bin), dtype=bool)), ("cardiac_only", te_card_mask)]:
        if int(mask.sum()) > 0 and len(np.unique(y_te_bin[mask])) >= 2:
            mm_ptb_eval[cname] = {
                "n": int(mask.sum()),
                "at_fpr4": compute_classification_metrics(y_te_bin[mask], mm_te_p[mask], threshold=mm.threshold_fpr4),
            }
    mm_acs_eval: Dict[str, Any] = {"evaluated": False}
    if has_acs and student_key in acs_te_cache and stage2_res["acs_te_logits"] is not None and y_acs_te is not None:
        X_ctx_acs_te = extract_context_matrix(acs_te_cache[student_key], stage2_res["acs_te_logits"], acs_te_df, fs=fs, lead_names=student_leads, tag="Ctx-ACS-Te", age_median=age_med)
        mm_acs_p = mm.predict_proba(X_ctx_acs_te)
        ay = (y_acs_te > 0.5).astype(np.int64)
        if len(np.unique(ay)) >= 2:
            mm_acs_eval = {
                "evaluated": True,
                "n": int(len(ay)),
                "at_fpr4": compute_classification_metrics(ay, mm_acs_p, threshold=mm.threshold_fpr4),
                "subtypes_at_fpr4": _evaluate_acs_omi_subtypes(ay, mm_acs_p, list(sub_acs_te), mm.threshold_fpr4) if sub_acs_te is not None else {},
            }

    # STAGE C: Personal Baseline (Siamese Delta v3)
    print("\n[+] Stage C: Personal Baseline (Siamese Delta v3)...", flush=True)
    delta_res = train_and_eval_personal_baseline_v3(
        student=stage2_student,
        X_ptb_tr=ptb_tr_cache[student_key],
        y_ptb_tr=y_tr_ptb,
        tr_ptb_df=tr_ptb_df,
        X_ptb_va=ptb_va_cache[student_key],
        y_ptb_va=y_va_ptb,
        va_ptb_df=va_ptb_df,
        X_ptb_te=ptb_te_cache[student_key],
        y_ptb_te=y_te_ptb,
        te_ptb_df=te_ptb_df,
        va_norm_mask=va_norm_mask,
        te_norm_mask=te_norm_mask,
        te_card_mask=te_card_mask,
        conf_masks=conf_masks,
        device=device,
        export_dir=export_dir,
        models_dir=models_dir,
        epochs=args.delta_epochs,
        batch_size=max(64, args.batch_size),
        lr=1e-3,
        fs=float(fs),
        seed=args.seed,
        X_acs_te=acs_te_cache.get(student_key),
        y_acs_te=y_acs_te,
        te_acs_df=acs_te_df,
    )
    delta_summary = {k: v for k, v in delta_res.items() if k != "te_probs"}

    # STAGE D: Safety gates + ClinicalExplainer sample outputs
    safety = _run_noise_and_safety_stress_test(ptb_te_cache[student_key], fs=fs)
    explainer_samples: List[Dict[str, Any]] = []
    pos_indices = np.where(y_te_bin == 1)[0][:3]
    for idx in pos_indices:
        explainer_samples.append(
            explain_ami_prediction(
                ptb_te_cache[student_key][idx],
                model_prob=float(stage2_res["te_probs_int8"][idx]),
                fs=float(fs),
                lead_names=student_leads,
                threshold=stage2_res["threshold_fpr4"],
            )
        )

    master_report = {
        "version": "v3",
        "device": str(device),
        "teacher_members": member_names,
        "teacher_weights": weight_dict,
        "val_teacher_score": round(float(val_t_score), 4),
        "stage2_chest_4lead_v3": {
            k: v
            for k, v in stage2_res.items()
            if k not in ("student", "va_logits", "te_logits", "va_probs", "te_probs", "te_probs_int8", "acs_va_logits", "acs_te_logits", "acs_tr_logits")
        },
        "stage1_wrist_1lead_v3": (
            {
                k: v
                for k, v in wrist_res.items()
                if k not in ("student", "va_logits", "te_logits", "va_probs", "te_probs", "te_probs_int8", "acs_va_logits", "acs_te_logits", "acs_tr_logits")
            }
            if wrist_res is not None
            else None
        ),
        "adaptive_2tier_v3": adaptive_res,
        "multimodal_fusion_v3": {
            "fit": mm_fit_info,
            "c99_export": mm_header,
            "ptbxl_fold10": mm_ptb_eval,
            "acs_omi_test": mm_acs_eval,
        },
        "personal_baseline_v3": delta_summary,
        "noise_and_edge_safety": safety,
        "clinical_explainer_samples": explainer_samples,
    }
    report_path = metrics_dir / "ischa_v3_master_report.json"
    save_json(master_report, report_path)
    print(f"\n[+] Saved Ischa v3 master report: {report_path}", flush=True)
    return master_report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ischa v3 Ultimate Training & Evaluation Pipeline.")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--ptbxl-dir", type=str, default=None)
    p.add_argument("--acs-omi-dir", type=str, default=None)
    p.add_argument("--ecgfm-npz", type=str, default=None)
    p.add_argument("--m1-ckpt", type=str, default=None)
    p.add_argument("--m2-ckpt", type=str, default=None)
    p.add_argument("--m3-ckpt", type=str, default=None)
    p.add_argument("--m4-ckpt", type=str, default=None)
    p.add_argument("--m5-ckpt", type=str, default=None)
    p.add_argument("--m6-ckpt", type=str, default=None)
    p.add_argument("--m7-ckpt", type=str, default=None)
    p.add_argument("--m8-ckpt", type=str, default=None)
    p.add_argument("--m9-ckpt", type=str, default=None)
    p.add_argument("--include-clinical-xgb", action="store_true")
    p.add_argument("--student-leads", type=str, default="I,II,V2,V5")
    p.add_argument("--sampling-rate", type=int, default=500)
    p.add_argument("--student-base-channels", type=int, default=32)
    p.add_argument("--distill-epochs", type=int, default=25)
    p.add_argument("--delta-epochs", type=int, default=20)
    p.add_argument("--distill-temp", type=float, default=2.5)
    p.add_argument("--distill-alpha", type=float, default=0.6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default=".")
    return p


if __name__ == "__main__":
    run_ischa_v3_pipeline(build_arg_parser().parse_args())
