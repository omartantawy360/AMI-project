"""Super-Ensemble Teacher (M1..M7 + Clinical XGBoost) -> Knowledge-Distilled ESP32-S3 Student.

1. Loads any subset of saved zero-shortcut checkpoints (`M1`..`M7`):
     - M1: SiameseDeltaECG (3L 100 Hz aux)
     - M2: SiameseDeltaECG (4L 500 Hz aux)
     - M3: ECG500HzResNet  (3L 500 Hz MI head)
     - M4: ResNet-SE       (4L 500 Hz + Chapman)
     - M5: ResNet-SE       (4L 500 Hz Multi-Cohort v1)
     - M6: ResNet-SE       (4L 500 Hz CODE-15%+SPHDB Pretrained Two-Stage)
     - M7: Inception1D     (4L 500 Hz CODE-15%+SPHDB Pretrained Two-Stage)
2. Optionally trains a standalone 500 Hz Median-Beat Clinical XGBoost strictly on PTB-XL Folds 1-8.
3. Tunes simplex weights & dual thresholds strictly on Validation (Fold 9).
4. Distills the Super-Ensemble Teacher into a single compact `EdgeStudentResNetSE`
   (`base_channels=24`, ~500-700 KB INT8) and exports its C99 `.h` header for ESP32-S3.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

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
    """Load any Ischa neural checkpoint (M1..M7, EdgeStudent, or M_wrist)."""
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

    # Auto-detect inception1d / edge_student / resnet_se
    arch = str(payload.get("arch", "")).strip().lower()
    if arch not in ("resnet_se", "inception1d", "edge_student"):
        if any(k.startswith("layer1.b5.") for k in state):
            arch = "inception1d"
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


def _preload_ptbxl(df: Any, ptbxl_dir: Path, leads: List[str], fs: int, seq_len: int) -> np.ndarray:
    ds = PTBXLECGDataset(df, ptbxl_dir, sampling_rate=fs, expected_channels=12, target_samples=seq_len, selected_leads=leads)
    arr = np.empty((len(ds), len(leads), seq_len), dtype=np.float16)
    for i in range(len(ds)):
        sig, _, _ = ds[i]
        arr[i] = sig.numpy().astype(np.float16)
    return arr


def _preload_acs(df: Any, leads: List[str], fs: int, seq_len: int) -> np.ndarray:
    ds = ACSOMIECGDataset(df, target_fs=fs, target_samples=seq_len, selected_leads=leads)
    arr = np.empty((len(ds), len(leads), seq_len), dtype=np.float16)
    for i in range(len(ds)):
        sig, _, _ = ds[i]
        arr[i] = sig.numpy().astype(np.float16)
    return arr


def _extract_clinical_matrix(X_f16: np.ndarray, fs: int) -> np.ndarray:
    rows: List[np.ndarray] = []
    for i in range(len(X_f16)):
        try:
            feats = extract_median_beat_features(X_f16[i].astype(np.float32), fs=float(fs))
            vals = np.array([float(v) for v in feats.values()], dtype=np.float32)
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            vals = np.zeros(1, dtype=np.float32)
        rows.append(vals)
    # Pad/trim consistently if any single record failed
    max_len = max(len(r) for r in rows)
    mat = np.zeros((len(rows), max_len), dtype=np.float32)
    for i, r in enumerate(rows):
        mat[i, : len(r)] = r
    return mat


def _optimize_simplex_weights(y_val: np.ndarray, val_probs: List[np.ndarray], step: float = 0.05) -> Tuple[np.ndarray, float]:
    k = len(val_probs)
    if k == 1:
        return np.array([1.0], dtype=np.float64), _safe_auroc(y_val, val_probs[0])
    if k >= 6:
        step = max(step, 0.25)
    elif k >= 4:
        step = max(step, 0.20)
    levels = int(round(1.0 / step))
    stack = np.vstack(val_probs)
    best_w = np.full(k, 1.0 / k, dtype=np.float64)
    best_auc = _safe_auroc(y_val, np.dot(best_w, stack))
    for combo in product(range(levels + 1), repeat=k - 1):
        s = sum(combo)
        if s > levels:
            continue
        w = np.array((*combo, levels - s), dtype=np.float64) / float(levels)
        auc = _safe_auroc(y_val, np.dot(w, stack))
        if np.isfinite(auc) and auc > best_auc:
            best_auc = auc
            best_w = w
    return best_w, float(best_auc)


def run_super_ensemble_and_distill(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    out_root = Path(args.output_dir)
    models_dir = ensure_dir(out_root / "models")
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")
    export_dir = ensure_dir(out_root / "exports" / "esp32_s3")

    student_leads = [s.strip() for s in args.student_leads.split(",") if s.strip()]
    fs = int(args.sampling_rate)
    seq_len = fs * 10

    print("=" * 72, flush=True)
    print(f"  SUPER-ENSEMBLE TEACHER -> DISTILLED ESP32-S3 STUDENT | Device={device}", flush=True)
    print("=" * 72, flush=True)

    ckpt_map: Dict[str, Optional[str]] = {
        "M1": args.m1_ckpt,
        "M2": args.m2_ckpt,
        "M3": args.m3_ckpt,
        "M4": args.m4_ckpt,
        "M5": args.m5_ckpt,
        "M6": args.m6_ckpt,
        "M7": args.m7_ckpt,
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
    for name in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"):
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

    if not specs:
        raise ValueError("No valid teacher checkpoints provided. Pass --m*-ckpt or --mock.")

    # Load PTB-XL splits
    meta_ptb, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=fs)
    tr_df, va_df, te_df = get_patient_splits(map_diagnostic_labels(meta_ptb, scp_df, task="mi_vs_all"))
    y_tr_ptb = tr_df["target"].to_numpy(dtype=np.float32)
    y_va_ptb = va_df["target"].to_numpy(dtype=np.float32)
    y_te_ptb = te_df["target"].to_numpy(dtype=np.float32)

    # Preload data for each unique (leads, fs) teacher input spec
    tr_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    va_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    te_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    student_key = (tuple(student_leads), fs)
    tr_cache[student_key] = _preload_ptbxl(tr_df, ptbxl_dir, student_leads, fs, seq_len)
    va_cache[student_key] = _preload_ptbxl(va_df, ptbxl_dir, student_leads, fs, seq_len)
    te_cache[student_key] = _preload_ptbxl(te_df, ptbxl_dir, student_leads, fs, seq_len)

    tr_probs_list: List[np.ndarray] = []
    va_probs_list: List[np.ndarray] = []
    te_probs_list: List[np.ndarray] = []
    member_names: List[str] = []

    for spec in specs:
        ck = (tuple(spec["leads"]), int(spec["fs"]))
        if ck not in tr_cache:
            tr_cache[ck] = _preload_ptbxl(tr_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"])
            va_cache[ck] = _preload_ptbxl(va_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"])
            te_cache[ck] = _preload_ptbxl(te_df, ptbxl_dir, spec["leads"], spec["fs"], spec["seq_len"])
        tr_probs_list.append(sigmoid_np(predict_spec_logits(spec, tr_cache[ck], device)))
        va_probs_list.append(sigmoid_np(predict_spec_logits(spec, va_cache[ck], device)))
        te_probs_list.append(sigmoid_np(predict_spec_logits(spec, te_cache[ck], device)))
        member_names.append(spec["name"])

    # Optional standalone 500 Hz Median-Beat Clinical XGBoost
    if args.include_clinical_xgb:
        try:
            import xgboost as xgb

            print("[+] Extracting Median-Beat features for standalone Clinical XGBoost...", flush=True)
            F_tr = _extract_clinical_matrix(tr_cache[student_key], fs=fs)
            F_va = _extract_clinical_matrix(va_cache[student_key], fs=fs)
            F_te = _extract_clinical_matrix(te_cache[student_key], fs=fs)
            clf = xgb.XGBClassifier(
                n_estimators=250, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                random_state=args.seed, n_jobs=2,
            )
            clf.fit(F_tr, y_tr_ptb)
            tr_probs_list.append(clf.predict_proba(F_tr)[:, 1].astype(np.float32))
            va_probs_list.append(clf.predict_proba(F_va)[:, 1].astype(np.float32))
            te_probs_list.append(clf.predict_proba(F_te)[:, 1].astype(np.float32))
            member_names.append("Clinical_XGB")
            print("[+] Added Clinical_XGB to Super-Ensemble Teacher.", flush=True)
        except Exception as exc:
            print(f"[!] Clinical XGBoost skipped: {exc}", flush=True)

    # Tune Teacher simplex weights strictly on Fold 9
    weights, val_teacher_auc = _optimize_simplex_weights(y_va_ptb, va_probs_list, step=args.grid_step)
    weight_dict = {nm: round(float(w), 4) for nm, w in zip(member_names, weights)}
    print(f"\n[+] Super-Ensemble Teacher Weights (Fold 9): {weight_dict} | Val AUROC={val_teacher_auc:.4f}", flush=True)

    teacher_tr_p = np.clip(np.dot(weights, np.vstack(tr_probs_list)), 1e-5, 1.0 - 1e-5).astype(np.float32)
    teacher_va_p = np.clip(np.dot(weights, np.vstack(va_probs_list)), 1e-5, 1.0 - 1e-5).astype(np.float32)
    teacher_te_p = np.clip(np.dot(weights, np.vstack(te_probs_list)), 1e-5, 1.0 - 1e-5).astype(np.float32)

    # Knowledge Distillation -> Compact EdgeStudentResNetSE (ESP32-S3)
    print(f"\n[+] Distilling Teacher -> EdgeStudentResNetSE (base_channels={args.student_base_channels}, T={args.distill_temp})...", flush=True)
    X_stu_tr = tr_cache[student_key]
    X_stu_va = va_cache[student_key]
    X_stu_te = te_cache[student_key]

    distill_ds = TensorDataset(
        torch.from_numpy(X_stu_tr.astype(np.float32)),
        torch.from_numpy(y_tr_ptb).unsqueeze(1),
        torch.from_numpy(teacher_tr_p).unsqueeze(1),
    )
    distill_loader = DataLoader(distill_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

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
            for s in range(0, len(X_stu_va), 64):
                bx = torch.from_numpy(X_stu_va[s : s + 64].astype(np.float32)).to(device)
                va_logits_l.append(student(bx).squeeze(1).cpu().numpy())
        va_stu_p = sigmoid_np(np.concatenate(va_logits_l).ravel())
        va_auc = _safe_auroc(y_va_ptb, va_stu_p)
        print(f"  [Distill] Ep {ep:02d}/{args.distill_epochs} | loss={tot_loss/max(1,len(X_stu_tr)):.4f} | F9 Student AUROC={va_auc:.4f}", flush=True)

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

    # Calibrate Student on Fold 9
    student.load_state_dict(torch.load(stu_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    student.eval()
    with torch.no_grad():
        stu_va_logits = np.concatenate([student(torch.from_numpy(X_stu_va[s : s + 64].astype(np.float32)).to(device)).squeeze(1).cpu().numpy() for s in range(0, len(X_stu_va), 64)]).ravel()
        stu_te_logits = np.concatenate([student(torch.from_numpy(X_stu_te[s : s + 64].astype(np.float32)).to(device)).squeeze(1).cpu().numpy() for s in range(0, len(X_stu_te), 64)]).ravel()
    temperature = fit_temperature_scaler(stu_va_logits, y_va_ptb)
    stu_va_p = apply_temperature_scaling(stu_va_logits, temperature)
    stu_te_p = apply_temperature_scaling(stu_te_logits, temperature)

    va_norm_mask, va_card_mask = _build_subset_masks(va_df, scp_df)
    thr_fpr4 = _find_spec_threshold(y_va_ptb[va_norm_mask], stu_va_p[va_norm_mask], min_spec=0.96) if np.sum(va_norm_mask & (y_va_ptb == 0)) > 0 else _find_spec_threshold(y_va_ptb, stu_va_p, min_spec=0.96)
    thr_youden = _find_youden_threshold(y_va_ptb[va_card_mask], stu_va_p[va_card_mask]) if np.sum(va_card_mask) > 0 and len(np.unique(y_va_ptb[va_card_mask])) == 2 else _find_youden_threshold(y_va_ptb, stu_va_p)

    te_norm_mask, te_card_mask = _build_subset_masks(te_df, scp_df)
    ptb_summary: Dict[str, Any] = {}
    print("\n=== PTB-XL Fold 10: Teacher vs Distilled ESP32-S3 Student ===", flush=True)
    for cname, mask in [("ami_vs_norm", te_norm_mask), ("mi_vs_all", np.ones(len(y_te_ptb), dtype=bool)), ("cardiac_only", te_card_mask)]:
        if int(mask.sum()) == 0:
            ptb_summary[cname] = {"n": 0}
            continue
        yc = y_te_ptb[mask]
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

    # Optional ACS/OMI held-out test check
    acs_summary: Dict[str, Any] = {"evaluated": False}
    if acs_dir is not None and acs_dir.exists():
        acs_df = index_acs_omi_dataset(acs_dir, prefer_raw=True)
        if len(acs_df) > 0:
            _, _, acs_te_df = split_acs_omi_by_patient(acs_df, seed=args.seed)
            if len(acs_te_df) > 0:
                y_acs_te = acs_te_df["target"].to_numpy(dtype=np.float32)
                sub_acs_te = acs_te_df["subtype"].astype(str).tolist()
                Xa_stu = _preload_acs(acs_te_df, student_leads, fs, seq_len)
                with torch.no_grad():
                    sa_logits = np.concatenate([student(torch.from_numpy(Xa_stu[s : s + 64].astype(np.float32)).to(device)).squeeze(1).cpu().numpy() for s in range(0, len(Xa_stu), 64)]).ravel()
                sa_p = apply_temperature_scaling(sa_logits, temperature)
                acs_summary = {
                    "evaluated": True,
                    "n": int(len(y_acs_te)),
                    "student_at_0_35": compute_classification_metrics(y_acs_te, sa_p, threshold=0.35),
                    "student_subtypes_at_0_35": _evaluate_acs_omi_subtypes(y_acs_te, sa_p, sub_acs_te, threshold=0.35),
                }

    # Export ESP32-S3 INT8 C99 header
    export_info = export_model_int8(
        model=student,
        arch="edge_student",
        in_channels=len(student_leads),
        seq_len=seq_len,
        base_channels=args.student_base_channels,
        out_npz=models_dir / f"edge_student_distilled_{'_'.join(student_leads)}_{fs}hz_int8.npz",
        out_header=export_dir / "cardioguard_stage2_chest_4lead_distilled_int8.h",
        symbol_prefix="cg_stage2_chest_4lead_distilled",
        temperature=temperature,
        threshold_medical=thr_fpr4,
        num_classes=1,
    )
    print(f"\n[+] Exported Distilled ESP32-S3 Header: {export_info['header_path']} ({export_info['header_file_kb']} KB, max_logit_diff={export_info['max_logit_diff']})", flush=True)

    summary = {
        "device": str(device),
        "teacher_members": member_names,
        "teacher_weights": weight_dict,
        "val_teacher_auroc": round(float(val_teacher_auc), 4),
        "student_arch": "edge_student",
        "student_base_channels": int(args.student_base_channels),
        "student_checkpoint": str(stu_ckpt),
        "student_temperature": round(float(temperature), 6),
        "student_thresholds": {"fpr4_norm": thr_fpr4, "youden_cardiac": thr_youden},
        "ptbxl_fold10": ptb_summary,
        "acs_omi_test": acs_summary,
        "int8_export": export_info,
    }
    report_path = metrics_dir / "super_ensemble_and_distill_metrics.json"
    save_json(summary, report_path)
    print(f"[+] Saved distillation report: {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Super-Ensemble Teacher & distill to ESP32-S3 INT8 Student.")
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
    parser.add_argument("--include-clinical-xgb", action="store_true")
    parser.add_argument("--student-leads", type=str, default="I,II,V2,V5")
    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--student-base-channels", type=int, default=24)
    parser.add_argument("--distill-epochs", type=int, default=15)
    parser.add_argument("--distill-temp", type=float, default=2.5)
    parser.add_argument("--distill-alpha", type=float, default=0.6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grid-step", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=".")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_super_ensemble_and_distill(args)


if __name__ == "__main__":
    main()
