"""Pillar 3 Kaggle Script: Fix PTB-XL Rhythm Codes (AFib/Tachy/Brady) + Real Same-Patient Retake Sweep.

Runs fast (~60-90s on Kaggle GPU) using the frozen Ischa v4 checkpoints:
  Part A: Retrains the 9.5 KB INT8 Arrhythmia Co-Screen head with the fixed
          `build_arrhythmia_targets` (recognizing PTB-XL rhythm codes stored
          with confidence=0.0: AFIB/AFLT/STACH/SVTAC/PSVT/SBRAD).
  Part B: Sweeps asymmetric Mondrian Conformal (alpha_pos, alpha_neg) AND
          real-same-patient-only Fold-9 calibration on ORIGINAL Personal
          Baseline v4 to measure the lowest honest Retake% / FPR trade-off on
          PTB-XL Fold 10 Real Same-Patient (n=355).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ami_detection.architectures import EdgeStudentResNetSE
from ami_detection.conformal_gate import ConformalUncertaintyGate
from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.multitask_heads_v4 import (
    ARRHYTHMIA_CLASSES,
    build_arrhythmia_targets,
    train_and_eval_arrhythmia_head,
)
from ami_detection.personal_baseline_v3 import (
    PersonalBaselineDeltaHead,
    build_longitudinal_patient_pairs,
    extract_student_embeddings,
)
from ami_detection.sqi import apply_temperature_scaling, fit_temperature_scaler
from ami_detection.utils import save_json, set_seed

from scripts.build_super_ensemble_and_distill import _preload_ptbxl
from scripts.run_hardware_readiness_stress_test import _build_confounder_masks
from scripts.sweep_baseline_fpr_v4 import (
    _compute_confounder_conformal,
    _fmt_pct,
    _fmt_raw_pct,
    _resolve_checkpoints,
)
from scripts.train_mega_ensemble_v2 import _build_subset_masks, _resolve_ptbxl_with_kagglehub


ASYMMETRIC_ALPHAS: List[Tuple[float, float]] = [
    (0.02, 0.02),
    (0.02, 0.03),
    (0.02, 0.04),
    (0.02, 0.05),
    (0.03, 0.03),
    (0.03, 0.05),
]
REAL_ONLY_ALPHAS: List[float] = [0.05, 0.08, 0.10]


def _load_models(student_path: Path, delta_path: Path, device: torch.device):
    s_ckpt = torch.load(student_path, map_location=device, weights_only=False)
    d_ckpt = torch.load(delta_path, map_location=device, weights_only=False)
    leads = list(s_ckpt.get("selected_leads", ["I", "II", "V2", "V5"]))
    fs = int(s_ckpt.get("sampling_rate", 500))
    student = EdgeStudentResNetSE(in_channels=int(s_ckpt["in_channels"]), base_channels=int(s_ckpt["base_channels"])).to(device)
    student.load_state_dict(s_ckpt["model_state_dict"])
    student.eval()
    delta = PersonalBaselineDeltaHead(emb_dim=int(d_ckpt["emb_dim"]), hidden_dim=int(d_ckpt["hidden_dim"]), dropout=0.0).to(device)
    delta.load_state_dict(d_ckpt["model_state_dict"])
    delta.eval()
    return student, delta, leads, fs


def run_pillar3(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[+] Device: {device}", flush=True)

    with tempfile.TemporaryDirectory(prefix="ischa_pillar3_") as td:
        tmp_dir = Path(td)
        student_path, delta_path, src_label = _resolve_checkpoints(args.v4_dir, args.v4_zip, tmp_dir)
        student, delta, leads, ckpt_fs = _load_models(student_path, delta_path, device)
        print(f"[+] Loaded v4 checkpoints from: {src_label}", flush=True)

        if args.mock:
            fs = 100
            seq_len = 10 * fs
            synth_dir = tmp_dir / "synth_ptbxl"
            create_synthetic_test_dataset(output_dir=synth_dir, n_patients=120, records_per_patient=2, fs=float(fs), n_samples=seq_len)
            df_meta, scp_df = load_ptbxl_metadata(synth_dir)
            df_meta = map_diagnostic_labels(df_meta, scp_df, task="mi_vs_all")
            tr_df, va_df, te_df = get_patient_splits(df_meta, train_folds=list(range(1, 9)), val_folds=[9], test_folds=[10])
            ptbxl_dir = synth_dir
        else:
            fs = ckpt_fs
            seq_len = 10 * fs
            ptbxl_dir = Path(_resolve_ptbxl_with_kagglehub(args.ptbxl_dir))
            df_meta, scp_df = load_ptbxl_metadata(ptbxl_dir)
            df_meta = map_diagnostic_labels(df_meta, scp_df, task="mi_vs_all")
            tr_df, va_df, te_df = get_patient_splits(df_meta, train_folds=list(range(1, 9)), val_folds=[9], test_folds=[10])
        print(f"[+] PTB-XL ({ptbxl_dir}): tr={len(tr_df)}, va={len(va_df)}, te={len(te_df)} @ {fs} Hz", flush=True)

        X_tr = _preload_ptbxl(tr_df, ptbxl_dir, leads, fs, seq_len, "PTB-Train-F1-8")
        X_va = _preload_ptbxl(va_df, ptbxl_dir, leads, fs, seq_len, "PTB-Val-F9")
        X_te = _preload_ptbxl(te_df, ptbxl_dir, leads, fs, seq_len, "PTB-Test-F10")

        # -------- Part A: Arrhythmia Co-Screen with Fixed Rhythm Codes --------
        print("\n=== PART A: Arrhythmia Co-Screen (Fixed PTB-XL conf=0.0 Rhythm Codes) ===", flush=True)
        tr_counts = build_arrhythmia_targets(tr_df).sum(axis=0).astype(int).tolist()
        va_counts = build_arrhythmia_targets(va_df).sum(axis=0).astype(int).tolist()
        te_counts = build_arrhythmia_targets(te_df).sum(axis=0).astype(int).tolist()
        print(f"  Train pos counts {ARRHYTHMIA_CLASSES}: {tr_counts}", flush=True)
        print(f"  Val   pos counts {ARRHYTHMIA_CLASSES}: {va_counts}", flush=True)
        print(f"  Test  pos counts {ARRHYTHMIA_CLASSES}: {te_counts}", flush=True)

        arr_res = train_and_eval_arrhythmia_head(
            student=student,
            X_ptb_tr=X_tr, tr_ptb_df=tr_df,
            X_ptb_va=X_va, va_ptb_df=va_df,
            X_ptb_te=X_te, te_ptb_df=te_df,
            device=device,
            export_dir=out_dir,
            models_dir=out_dir,
            epochs=args.epochs,
            seed=args.seed,
        )
        arr_summary = {k: v for k, v in arr_res.items() if k != "te_probs_int8"}
        print("\n  [Held-Out Fold 10 Arrhythmia Co-Screen Results]", flush=True)
        for cls_name, info in arr_summary["per_class"].items():
            print(
                f"    {cls_name:<12} | n_pos={info['n_pos_test']:>4} | "
                f"INT8 AUC={info['auroc_int8']} | Sens={info['sens']} | Spec={info['spec']}",
                flush=True,
            )

        # -------- Part B: Real Same-Patient Retake-Reduction Sweep --------
        print("\n=== PART B: Real Same-Patient Retake-Reduction Sweep (Zero Retraining) ===", flush=True)
        y_va = va_df["target"].values.astype(np.float32)
        y_te = te_df["target"].values.astype(np.float32)
        y_va_bin = (y_va > 0.5).astype(np.int64)
        y_te_bin = (y_te > 0.5).astype(np.int64)

        va_pairs = build_longitudinal_patient_pairs(va_df, X_va, y_va, split_name="PTB-Val-F9", fs=float(fs), seed=args.seed + 1)
        te_pairs = build_longitudinal_patient_pairs(te_df, X_te, y_te, split_name="PTB-Test-F10", fs=float(fs), seed=args.seed + 2)

        emb_va_c = extract_student_embeddings(student, X_va, device)
        emb_va_b = extract_student_embeddings(student, va_pairs["X_base_f16"], device)
        emb_te_c = extract_student_embeddings(student, X_te, device)
        emb_te_b = extract_student_embeddings(student, te_pairs["X_base_f16"], device)

        with torch.no_grad():
            va_logits = delta(torch.from_numpy(emb_va_c).to(device), torch.from_numpy(emb_va_b).to(device)).squeeze(1).cpu().numpy()
            te_logits = delta(torch.from_numpy(emb_te_c).to(device), torch.from_numpy(emb_te_b).to(device)).squeeze(1).cpu().numpy()

        temp = float(fit_temperature_scaler(va_logits, y_va_bin.astype(np.float32)))
        va_probs = apply_temperature_scaling(va_logits, temp)
        te_probs = apply_temperature_scaling(te_logits, temp)

        te_norm_mask, te_card_mask = _build_subset_masks(te_df, scp_df)
        conf_masks = _build_confounder_masks(te_df, scp_df)
        va_real = va_pairs["is_real_same_patient"]
        te_real = te_pairs["is_real_same_patient"]

        def _eval_gate(label: str, cal_p: np.ndarray, cal_y: np.ndarray, ap: float, an: float) -> Dict[str, Any]:
            if len(np.unique(cal_y)) < 2:
                return {"label": label, "skipped": True, "reason": "single class in cal set"}
            cg = ConformalUncertaintyGate()
            fit = cg.fit(cal_p, cal_y, alpha_pos=ap, alpha_neg=an)
            ami_c = cg.evaluate(y_te_bin[te_norm_mask], te_probs[te_norm_mask]) if int(te_norm_mask.sum()) > 0 else {"n_total": 0}
            all_c = cg.evaluate(y_te_bin, te_probs)
            card_c = cg.evaluate(y_te_bin[te_card_mask], te_probs[te_card_mask]) if int(te_card_mask.sum()) > 0 else {"n_total": 0}
            real_c = cg.evaluate(y_te_bin[te_real], te_probs[te_real]) if int(te_real.sum()) > 0 else {"n_total": 0}
            conf_c = {k: _compute_confounder_conformal(te_probs, conf_masks[k], cg) for k in ("STTC", "CD", "HYP")}
            print(
                f"  {label:<28} [{fit['p_low']:.4f},{fit['p_high']:.4f}] | "
                f"AMI/N: ret={_fmt_raw_pct(ami_c.get('retake_rate_pct'))} S={_fmt_pct(ami_c.get('selective_sensitivity'))} FPR={_fmt_pct(ami_c.get('selective_fpr'))} | "
                f"Real: ret={_fmt_raw_pct(real_c.get('retake_rate_pct'))} S={_fmt_pct(real_c.get('selective_sensitivity'))} FPR={_fmt_pct(real_c.get('selective_fpr'))}",
                flush=True,
            )
            return {
                "label": label,
                "fit": fit,
                "ami_vs_norm": ami_c,
                "mi_vs_all": all_c,
                "cardiac_only": card_c,
                "real_same_patient": real_c,
                "confounders": conf_c,
            }

        print("\n  [Asymmetric Mondrian Conformal — Full Fold-9 Calibration]", flush=True)
        asym_results = [_eval_gate(f"All-F9 (ap={ap:.2f},an={an:.2f})", va_probs, y_va_bin, ap, an) for ap, an in ASYMMETRIC_ALPHAS]

        print("\n  [Real-Same-Patient-Only Fold-9 Calibration]", flush=True)
        real_cal_results = [_eval_gate(f"Real-F9 (a={a:.2f})", va_probs[va_real], y_va_bin[va_real], a, a) for a in REAL_ONLY_ALPHAS]

        report = {
            "source_checkpoints": src_label,
            "mock_mode": bool(args.mock),
            "device": str(device),
            "temperature": round(temp, 6),
            "arrhythmia_rhythmfix": {
                "train_pos_counts": dict(zip(ARRHYTHMIA_CLASSES, tr_counts)),
                "val_pos_counts": dict(zip(ARRHYTHMIA_CLASSES, va_counts)),
                "test_pos_counts": dict(zip(ARRHYTHMIA_CLASSES, te_counts)),
                "results": arr_summary,
            },
            "retake_sweep": {
                "fold9_real_n": int(va_real.sum()),
                "fold10_real_n": int(te_real.sum()),
                "asymmetric_all_f9": asym_results,
                "real_only_f9": real_cal_results,
            },
        }
        out_json = out_dir / "pillar3_rhythm_and_retake_report_v4.json"
        save_json(report, out_json)
        print(f"\n[+] Saved report: {out_json}", flush=True)
        return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pillar 3: Rhythm-code fix + Real Same-Patient retake sweep.")
    p.add_argument("--v4-dir", type=str, default=None)
    p.add_argument("--v4-zip", type=str, default=None)
    p.add_argument("--ptbxl-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="/kaggle/working/pillar3_out")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true")
    return p


if __name__ == "__main__":
    run_pillar3(build_arg_parser().parse_args())
