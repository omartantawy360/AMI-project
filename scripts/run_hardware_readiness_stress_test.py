"""6-Benchmark Hardware-Readiness Stress Test for Ischa (CardioGuard).

Evaluates:
  1. PTB-XL Fold 10 — AMI vs Normal
  2. PTB-XL Fold 10 — MI vs All
  3. PTB-XL Fold 10 — Cardiac-Only (zero healthy controls)
  4. PTB-XL Fold 10 — Per-Confounder FPR (STTC, CD/LBBB/RBBB, HYP/LVH)
  5. ACS/OMI Held-Out Angiography Test (STEMI, NSTEMI, OMI, UA, NON_ACS)
  6. Dry-Electrode Noise, SQI/IMU/2-of-3 Edge Safety Gates & Full-Cohort INT8 vs FP32 Parity
Plus optional dedicated Adaptive 2-Tier (Stage 1 Wrist Lead I -> Stage 2 Chest 4-Lead).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ami_detection.architectures import (
    EdgeStudentResNetSE,
    build_dequantized_int8_model,
)
from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.decision_engine import EdgeDecisionEngine
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.figshare_acs_omi_loader import (
    create_synthetic_acs_omi_dataset,
    index_acs_omi_dataset,
    split_acs_omi_by_patient,
)
from ami_detection.sqi import apply_temperature_scaling, assess_signal_quality, sigmoid_np
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.build_super_ensemble_and_distill import (
    _preload_acs,
    _preload_ptbxl,
    load_universal_checkpoint,
    predict_spec_logits,
)
from scripts.train_mega_ensemble_v2 import _build_subset_masks, _resolve_ptbxl_with_kagglehub
from scripts.train_multi_cohort_acs_omi_gpu import _evaluate_acs_omi_subtypes


def _build_confounder_masks(df: Any, scp_df: Any) -> Dict[str, np.ndarray]:
    diag_map = scp_df["diagnostic_class"].dropna().to_dict()
    masks = {"STTC": [], "CD": [], "HYP": []}
    for _, row in df.iterrows():
        cls = {diag_map[c] for c, conf in row["scp_codes"].items() if conf >= 50 and c in diag_map}
        is_mi = "MI" in cls
        for k in masks:
            masks[k].append((k in cls) and (not is_mi))
    return {k: np.array(v, dtype=bool) for k, v in masks.items()}


def _run_noise_and_safety_stress_test(clean_X: np.ndarray, fs: int) -> Dict[str, Any]:
    """Verify SQI + IMU + 2-of-3 EdgeDecisionEngine on realistic dry-electrode failure modes."""
    n_check = min(50, len(clean_X))
    rng = np.random.default_rng(42)
    t = np.arange(clean_X.shape[2], dtype=np.float32) / float(fs)

    clean_pass = 0
    drift_rej = 0
    mains_rej = 0
    emg_rej = 0
    flat_rej = 0

    for i in range(n_check):
        sig = clean_X[i].astype(np.float32)
        if assess_signal_quality(sig, fs=fs)["is_acceptable"]:
            clean_pass += 1

        # 1. Severe baseline drift (0.3 Hz)
        drift = sig + (6.0 * np.sin(2.0 * np.pi * 0.3 * t))[None, :]
        if not assess_signal_quality(drift, fs=fs)["is_acceptable"]:
            drift_rej += 1

        # 2. High-freq EMG noise
        emg = sig + rng.normal(0.0, 2.5, size=sig.shape).astype(np.float32)
        if not assess_signal_quality(emg, fs=fs)["is_acceptable"]:
            emg_rej += 1

        # 3. 50 Hz mains interference
        if fs > 100:
            mains = sig + (4.0 * np.sin(2.0 * np.pi * 50.0 * t))[None, :]
            if not assess_signal_quality(mains, fs=fs)["is_acceptable"]:
                mains_rej += 1

        # 4. Lead-off flatline
        flat = np.zeros_like(sig)
        if not assess_signal_quality(flat, fs=fs)["is_acceptable"]:
            flat_rej += 1

    # Verify IMU motion gate + 2-of-3 temporal voting
    eng = EdgeDecisionEngine(window_size=3, required_votes=2, critical_override_prob=0.92, fs=fs)
    ref_sig = clean_X[0].astype(np.float32)
    still_imu = np.zeros((30, 3), dtype=np.float32)
    still_imu[:, 2] = 1.0
    walk_imu = rng.normal(0.0, 0.35, size=(30, 3)).astype(np.float32)

    r_motion = eng.step(ref_sig, model_prob=0.80, accel_xyz=walk_imu)
    r_w1 = eng.step(ref_sig, model_prob=0.80, accel_xyz=still_imu, update_baseline_if_safe=False)
    r_w2 = eng.step(ref_sig, model_prob=0.80, accel_xyz=still_imu, update_baseline_if_safe=False)

    return {
        "n_tested": n_check,
        "sqi_clean_pass_rate": round(clean_pass / max(1, n_check), 4),
        "sqi_reject_flatline_rate": round(flat_rej / max(1, n_check), 4),
        "sqi_reject_emg_rate": round(emg_rej / max(1, n_check), 4),
        "sqi_reject_drift_rate": round(drift_rej / max(1, n_check), 4),
        "sqi_reject_50hz_rate": round(mains_rej / max(1, n_check), 4) if fs > 100 else None,
        "imu_motion_rejected": bool(r_motion["status"] == "REJECTED_MOTION"),
        "temporal_2of3_single_spike_held": bool(not r_w1["final_alert"]),
        "temporal_2of3_confirmed_alert": bool(r_w2["final_alert"]),
    }


def run_stress_test(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.output_dir)
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")

    fs = int(args.sampling_rate)
    seq_len = fs * 10
    acs_dir: Optional[Path] = Path(args.acs_omi_dir) if args.acs_omi_dir else None

    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_stress")
        ptbxl_dir = mock_dir / "ptbxl"
        acs_dir = mock_dir / "acs_omi"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=float(fs), n_samples=seq_len)
        create_synthetic_acs_omi_dataset(acs_dir, n_patients=25, records_per_patient=1, fs=fs, duration_sec=10)

        m_stu = EdgeStudentResNetSE(in_channels=4, base_channels=8, dropout=0.0)
        stu_path = mock_dir / "student.pt"
        torch.save({"arch": "edge_student", "model_state_dict": m_stu.state_dict(), "in_channels": 4, "base_channels": 8, "selected_leads": ["I", "II", "V2", "V5"], "sampling_rate": fs}, stu_path)

        m_wrist = EdgeStudentResNetSE(in_channels=1, base_channels=8, dropout=0.0)
        wrist_path = mock_dir / "wrist.pt"
        torch.save({"arch": "edge_student", "model_state_dict": m_wrist.state_dict(), "in_channels": 1, "base_channels": 8, "selected_leads": ["I"], "sampling_rate": fs}, wrist_path)
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)
        stu_path = Path(args.student_ckpt)
        wrist_path = Path(args.wrist_ckpt) if args.wrist_ckpt else None

    print("=" * 72, flush=True)
    print(f"  6-BENCHMARK HARDWARE READINESS STRESS TEST | Device={device}", flush=True)
    print("=" * 72, flush=True)

    stu_spec = load_universal_checkpoint("STUDENT", stu_path, device)
    meta_ptb, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=fs)
    _, _, te_df = get_patient_splits(map_diagnostic_labels(meta_ptb, scp_df, task="mi_vs_all"))
    y_te = te_df["target"].to_numpy(dtype=np.float32)

    X_te_4l = _preload_ptbxl(te_df, ptbxl_dir, stu_spec["leads"], fs, seq_len)

    # Full-cohort FP32 vs dequantized INT8 parity
    fp32_logits = predict_spec_logits(stu_spec, X_te_4l, device)
    fp32_probs = apply_temperature_scaling(fp32_logits, float(args.temperature))

    deq_model, _, raw_bytes = build_dequantized_int8_model(
        model=stu_spec["model"],
        arch=stu_spec["arch"],
        in_channels=len(stu_spec["leads"]),
        base_channels=stu_spec["base_channels"],
        num_classes=1,
    )
    deq_model = deq_model.to(device)
    int8_spec = dict(stu_spec)
    int8_spec["model"] = deq_model
    int8_logits = predict_spec_logits(int8_spec, X_te_4l, device)
    int8_probs = apply_temperature_scaling(int8_logits, float(args.temperature))

    norm_mask, card_mask = _build_subset_masks(te_df, scp_df)
    conf_masks = _build_confounder_masks(te_df, scp_df)

    # Benchmarks 1-3: PTB-XL Fold 10
    ptb_benchmarks: Dict[str, Any] = {}
    for cname, mask in [("ami_vs_norm", norm_mask), ("mi_vs_all", np.ones(len(y_te), dtype=bool)), ("cardiac_only", card_mask)]:
        if int(mask.sum()) == 0:
            ptb_benchmarks[cname] = {"n": 0}
            continue
        yc = y_te[mask]
        m_fp32 = compute_classification_metrics(yc, fp32_probs[mask], threshold=args.threshold)
        m_int8 = compute_classification_metrics(yc, int8_probs[mask], threshold=args.threshold)
        delta_auc = abs(float(m_fp32["auroc"] - m_int8["auroc"])) if (np.isfinite(m_fp32["auroc"]) and np.isfinite(m_int8["auroc"])) else 0.0
        ptb_benchmarks[cname] = {
            "n": int(mask.sum()),
            "fp32": m_fp32,
            "int8": m_int8,
            "delta_auroc_int8": round(delta_auc, 6),
        }
        print(
            f"  [F10 {cname:12s}] FP32 AUC={m_fp32['auroc']:.4f} | INT8 AUC={m_int8['auroc']:.4f} "
            f"| Δ={delta_auc:.5f} | Sens={m_int8['sensitivity']*100:.2f}% | Spec={m_int8['specificity']*100:.2f}%",
            flush=True,
        )

    # Benchmark 4: Per-confounder FPR
    conf_fpr: Dict[str, Any] = {}
    for cname, cmask in conf_masks.items():
        n = int(cmask.sum())
        if n == 0:
            conf_fpr[cname] = {"n": 0, "fpr": None}
            continue
        fpr = float(np.mean(int8_probs[cmask] >= args.threshold))
        conf_fpr[cname] = {"n": n, "fpr": round(fpr, 4), "spec": round(1.0 - fpr, 4)}
        print(f"  [Confounder {cname:4s}] n={n:3d} | INT8 FPR={fpr*100:.2f}%", flush=True)

    # Benchmark 5: ACS/OMI held-out angiography test
    acs_bench: Dict[str, Any] = {"evaluated": False}
    if acs_dir is not None and acs_dir.exists():
        acs_df = index_acs_omi_dataset(acs_dir, prefer_raw=True)
        if len(acs_df) > 0:
            _, _, acs_te_df = split_acs_omi_by_patient(acs_df, seed=args.seed)
            if len(acs_te_df) > 0:
                y_acs = acs_te_df["target"].to_numpy(dtype=np.float32)
                sub_acs = acs_te_df["subtype"].astype(str).tolist()
                Xa = _preload_acs(acs_te_df, stu_spec["leads"], fs, seq_len)
                pa_int8 = apply_temperature_scaling(predict_spec_logits(int8_spec, Xa, device), float(args.temperature))
                overall = compute_classification_metrics(y_acs, pa_int8, threshold=args.threshold)
                acs_bench = {
                    "evaluated": True,
                    "n": int(len(y_acs)),
                    "int8_overall": overall,
                    "int8_subtypes": _evaluate_acs_omi_subtypes(y_acs, pa_int8, sub_acs, threshold=args.threshold),
                }
                print(f"  [ACS/OMI Test   ] INT8 AUC={overall['auroc']:.4f} | Sens={overall['sensitivity']*100:.2f}% | Spec={overall['specificity']*100:.2f}%", flush=True)

    # Benchmark 6: Noise, SQI, IMU, 2-of-3 Edge Safety Gates
    safety = _run_noise_and_safety_stress_test(X_te_4l, fs=fs)
    print(f"  [Noise & Safety ] clean_pass={safety['sqi_clean_pass_rate']*100:.1f}% | flat_rej={safety['sqi_reject_flatline_rate']*100:.1f}% | IMU_rej={safety['imu_motion_rejected']} | 2of3_ok={safety['temporal_2of3_confirmed_alert']}", flush=True)

    # Optional Dedicated Adaptive 2-Tier (Wrist Lead I -> Chest 4-Lead)
    adaptive_bench: Dict[str, Any] = {"evaluated": False}
    if wrist_path is not None and wrist_path.exists():
        wrist_spec = load_universal_checkpoint("WRIST", wrist_path, device)
        X_te_1l = _preload_ptbxl(te_df, ptbxl_dir, ["I"], fs, seq_len)
        w_probs = sigmoid_np(predict_spec_logits(wrist_spec, X_te_1l, device))
        escalate_mask = (w_probs >= args.wrist_low) & (w_probs <= args.wrist_high)
        adaptive_probs = np.where(escalate_mask, int8_probs, w_probs)
        m_w = compute_classification_metrics(y_te, w_probs, threshold=args.threshold)
        m_ad = compute_classification_metrics(y_te, adaptive_probs, threshold=args.threshold)
        adaptive_bench = {
            "evaluated": True,
            "wrist_only": m_w,
            "adaptive_2tier": m_ad,
            "escalation_rate": round(float(np.mean(escalate_mask)), 4),
        }
        print(f"  [Adaptive 2-Tier] Wrist AUC={m_w['auroc']:.4f} -> 2-Tier AUC={m_ad['auroc']:.4f} | Escalated={adaptive_bench['escalation_rate']*100:.1f}%", flush=True)

    report = {
        "device": str(device),
        "student_arch": stu_spec["arch"],
        "student_int8_raw_kb": round(raw_bytes / 1024.0, 2),
        "threshold": float(args.threshold),
        "temperature": float(args.temperature),
        "benchmarks": {
            "ptbxl_fold10": ptb_benchmarks,
            "confounder_fpr": conf_fpr,
            "acs_omi_test": acs_bench,
            "noise_and_edge_safety": safety,
            "adaptive_2tier": adaptive_bench,
        },
    }
    report_path = metrics_dir / "master_hardware_readiness_report.json"
    save_json(report, report_path)
    print(f"\n[+] Saved 6-benchmark readiness report: {report_path}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="6-benchmark clinical, noise & INT8 parity stress test.")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--ptbxl-dir", type=str, default=None)
    parser.add_argument("--acs-omi-dir", type=str, default=None)
    parser.add_argument("--student-ckpt", type=str, default=None)
    parser.add_argument("--wrist-ckpt", type=str, default=None)
    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--wrist-low", type=float, default=0.20)
    parser.add_argument("--wrist-high", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=".")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_stress_test(args)


if __name__ == "__main__":
    main()
