"""Dry-electrode noise robustness benchmark for Ischa v4 (PTB-XL Fold 10).

Evaluates the frozen Stage2-4L + Personal Baseline v4 checkpoints across
SNR = [clean (None), 24, 18, 12, 6, 0] dB using real MIT-BIH NSTDB records
when `--nstdb-dir` contains `bw/ma/em` or physiologically matched synthetic
dry-electrode noise otherwise.

Temperature scaling and Conformal (alpha=0.02) are fit STRICTLY on clean
PTB-XL Val Fold 9 to measure honest runtime robustness when dry-electrode
artifacts degrade the incoming test signal.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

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
from ami_detection.dry_electrode_noise import (
    VALID_MODES,
    inject_noise_at_snr,
    load_nstdb_or_synthetic_noise,
)
from ami_detection.personal_baseline_v3 import (
    PersonalBaselineDeltaHead,
    build_longitudinal_patient_pairs,
    extract_student_embeddings,
)
from ami_detection.sqi import (
    apply_temperature_scaling,
    assess_signal_quality,
    fit_temperature_scaler,
)
from ami_detection.utils import save_json, set_seed

from scripts.build_super_ensemble_and_distill import _preload_ptbxl
from scripts.sweep_baseline_fpr_v4 import _resolve_checkpoints
from scripts.train_mega_ensemble_v2 import _build_subset_masks, _resolve_ptbxl_with_kagglehub

SNR_DB_LEVELS: List[Optional[float]] = [None, 24.0, 18.0, 12.0, 6.0, 0.0]
CONFORMAL_ALPHA = 0.02


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray, mask: Optional[np.ndarray] = None) -> Optional[float]:
    if mask is not None:
        if int(np.sum(mask)) == 0:
            return None
        y = y_true[mask]
        s = scores[mask]
    else:
        y = y_true
        s = scores
    if len(np.unique(y)) < 2:
        return None
    return round(float(roc_auc_score(y, s)), 4)


def _predict_stage2_logits(model: EdgeStudentResNetSE, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size].astype(np.float32)).to(device)
            outs.append(model(xb).squeeze(1).cpu().numpy())
    return np.concatenate(outs, axis=0) if outs else np.empty((0,), dtype=np.float32)


def _fmt(val: Optional[float]) -> str:
    return f"{val:.4f}" if val is not None else "—"


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val:.2f}%" if val is not None else "—"


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Device: {device}", flush=True)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        if args.mock:
            fs = 100
            seq_len = 10 * fs
            leads = ["I", "II", "V2", "V5"]
            student = EdgeStudentResNetSE(in_channels=4, base_channels=32).to(device).eval()
            delta_head = PersonalBaselineDeltaHead(emb_dim=student.emb_dim, hidden_dim=64, dropout=0.0).to(device).eval()
            source_label = "mock_random_weights"

            synth_dir = tmp_dir / "mock_ptbxl"
            create_synthetic_test_dataset(
                output_dir=synth_dir,
                n_patients=60,
                records_per_patient=2,
                fs=float(fs),
                n_samples=seq_len,
            )
            ptbxl_dir = synth_dir
            print(f"[+] Mock mode enabled: synthetic PTB-XL @ {fs} Hz", flush=True)
        else:
            student_path, delta_path, source_label = _resolve_checkpoints(args.v4_dir, args.v4_zip, tmp_dir)
            print(f"[+] Loaded v4 checkpoints from: {source_label}", flush=True)

            s_ckpt = torch.load(student_path, map_location=device, weights_only=False)
            d_ckpt = torch.load(delta_path, map_location=device, weights_only=False)

            in_channels = int(s_ckpt["in_channels"])
            base_channels = int(s_ckpt["base_channels"])
            leads = list(s_ckpt.get("selected_leads", ["I", "II", "V2", "V5"]))
            fs = int(s_ckpt.get("sampling_rate", 500))
            seq_len = 10 * fs

            student = EdgeStudentResNetSE(in_channels=in_channels, base_channels=base_channels).to(device)
            student.load_state_dict(s_ckpt["model_state_dict"])
            student.eval()

            delta_head = PersonalBaselineDeltaHead(
                emb_dim=int(d_ckpt["emb_dim"]),
                hidden_dim=int(d_ckpt["hidden_dim"]),
                dropout=0.0,
            ).to(device)
            delta_head.load_state_dict(d_ckpt["model_state_dict"])
            delta_head.eval()

            ptbxl_dir = Path(_resolve_ptbxl_with_kagglehub(args.ptbxl_dir))

        df_meta, scp_df = load_ptbxl_metadata(ptbxl_dir)
        df_meta = map_diagnostic_labels(df_meta, scp_df, task="mi_vs_all")
        _, va_df, te_df = get_patient_splits(df_meta, train_folds=list(range(1, 9)), val_folds=[9], test_folds=[10])

        X_va = _preload_ptbxl(va_df, ptbxl_dir, leads, fs, seq_len, "PTB-Val-F9")
        X_te = _preload_ptbxl(te_df, ptbxl_dir, leads, fs, seq_len, "PTB-Test-F10")
        y_va = va_df["target"].values.astype(np.float32)
        y_te = te_df["target"].values.astype(np.float32)
        y_va_bin = (y_va > 0.5).astype(np.int64)
        y_te_bin = (y_te > 0.5).astype(np.int64)

        va_pairs = build_longitudinal_patient_pairs(va_df, X_va, y_va, split_name="PTB-Val-F9", fs=float(fs), seed=args.seed + 1)
        te_pairs = build_longitudinal_patient_pairs(te_df, X_te, y_te, split_name="PTB-Test-F10", fs=float(fs), seed=args.seed + 2)

        # Fit temperature + conformal STRICTLY on clean Fold 9
        emb_va_c = extract_student_embeddings(student, X_va, device)
        emb_va_b = extract_student_embeddings(student, va_pairs["X_base_f16"], device)
        with torch.no_grad():
            va_logits = delta_head(
                torch.from_numpy(emb_va_c).to(device),
                torch.from_numpy(emb_va_b).to(device),
            ).squeeze(1).cpu().numpy()

        temp = float(fit_temperature_scaler(va_logits, y_va_bin.astype(np.float32)))
        va_probs = apply_temperature_scaling(va_logits, temp)
        cgate = ConformalUncertaintyGate()
        if np.sum(y_va_bin == 1) >= 2 and np.sum(y_va_bin == 0) >= 2:
            fit_info = cgate.fit(va_probs, y_va_bin, alpha_pos=CONFORMAL_ALPHA, alpha_neg=CONFORMAL_ALPHA)
            conformal_ready = True
        else:
            fit_info = {"p_low": 0.25, "p_high": 0.75}
            conformal_ready = False

        # Baseline clean embeddings for Test Fold 10 (kept clean — represents prior resting ECG)
        emb_te_b_clean = extract_student_embeddings(student, te_pairs["X_base_f16"], device)

        te_norm_mask, te_card_mask = _build_subset_masks(te_df, scp_df)
        real_mask = te_pairs["is_real_same_patient"]

        # Pre-generate one deterministic noise bank per test record
        rng = np.random.default_rng(args.seed + 100)
        noise_bank = np.zeros_like(X_te, dtype=np.float32)
        noise_sources = set()
        for i in range(len(X_te)):
            n_arr, src = load_nstdb_or_synthetic_noise(
                args.nstdb_dir,
                length=X_te.shape[2],
                fs=float(fs),
                mode=args.mode,
                n_channels=X_te.shape[1],
                rng=rng,
            )
            noise_bank[i] = n_arr
            noise_sources.add(src)
        noise_source_label = "+".join(sorted(noise_sources))
        print(f"[+] Noise mode={args.mode}, source={noise_source_label}, Fold10 n={len(X_te)}", flush=True)

        results: List[Dict[str, Any]] = []
        hdr = (
            f"{'SNR(dB)':>7} | {'SQI Pass%':>9} | {'S2 AMI/N':>8} | {'S2 MI/All':>9} | "
            f"{'PB MI/All':>9} | {'PB Real':>8} | {'Conf Ret%':>9} | {'Conf FPR':>8}"
        )
        print("\n=== Dry-Electrode Noise Robustness (PTB-XL Fold 10) ===", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)

        for snr_db in SNR_DB_LEVELS:
            if snr_db is None:
                X_eval = X_te
            else:
                X_eval = np.stack(
                    [inject_noise_at_snr(X_te[i], noise_bank[i], snr_db) for i in range(len(X_te))],
                    axis=0,
                ).astype(np.float32)

            sqi_pass = [bool(assess_signal_quality(X_eval[i], fs=fs)["is_acceptable"]) for i in range(len(X_eval))]
            sqi_pass_rate = 100.0 * float(np.mean(sqi_pass)) if sqi_pass else 0.0

            s2_logits = _predict_stage2_logits(student, X_eval, device)
            s2_ami_n = _safe_auroc(y_te_bin, s2_logits, te_norm_mask)
            s2_mi_all = _safe_auroc(y_te_bin, s2_logits)
            s2_card = _safe_auroc(y_te_bin, s2_logits, te_card_mask)

            emb_te_c = extract_student_embeddings(student, X_eval, device)
            with torch.no_grad():
                pb_logits = delta_head(
                    torch.from_numpy(emb_te_c).to(device),
                    torch.from_numpy(emb_te_b_clean).to(device),
                ).squeeze(1).cpu().numpy()
            pb_probs = apply_temperature_scaling(pb_logits, temp)
            pb_ami_n = _safe_auroc(y_te_bin, pb_probs, te_norm_mask)
            pb_mi_all = _safe_auroc(y_te_bin, pb_probs)
            pb_real = _safe_auroc(y_te_bin, pb_probs, real_mask)

            conf_info: Dict[str, Any] = {}
            ret_pct: Optional[float] = None
            dec_fpr: Optional[float] = None
            if conformal_ready:
                conf_info = cgate.evaluate(y_te_bin, pb_probs)
                ret_pct = conf_info.get("retake_rate_pct")
                dec_fpr = conf_info.get("selective_fpr")

            row = {
                "snr_db": snr_db,
                "label": "clean" if snr_db is None else f"{int(snr_db)}dB",
                "sqi_pass_rate_pct": round(sqi_pass_rate, 2),
                "sqi_reject_rate_pct": round(100.0 - sqi_pass_rate, 2),
                "stage2_auroc": {
                    "ami_vs_norm": s2_ami_n,
                    "mi_vs_all": s2_mi_all,
                    "cardiac_only": s2_card,
                },
                "personal_baseline_auroc": {
                    "ami_vs_norm": pb_ami_n,
                    "mi_vs_all": pb_mi_all,
                    "real_same_patient": pb_real,
                },
                "conformal_alpha_0_02": conf_info,
            }
            results.append(row)
            print(
                f"{row['label']:>7} | {_fmt_pct(sqi_pass_rate):>9} | {_fmt(s2_ami_n):>8} | "
                f"{_fmt(s2_mi_all):>9} | {_fmt(pb_mi_all):>9} | {_fmt(pb_real):>8} | "
                f"{_fmt_pct(ret_pct):>9} | {_fmt(dec_fpr):>8}",
                flush=True,
            )

        report = {
            "source_checkpoints": source_label,
            "mock_mode": bool(args.mock),
            "noise_mode": args.mode,
            "noise_source": noise_source_label,
            "sampling_rate_hz": fs,
            "leads": leads,
            "temperature_fit_clean_f9": round(temp, 6),
            "conformal_alpha": CONFORMAL_ALPHA,
            "conformal_fit_clean_f9": fit_info,
            "fold10_test_n": int(len(te_df)),
            "snr_levels": results,
        }
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(report, out_path)
        print(f"\n[+] Saved dry-electrode robustness report: {out_path.resolve()}", flush=True)
        return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dry-electrode noise robustness evaluation for Ischa v4.")
    p.add_argument("--v4-dir", type=str, default=None, help="Dir containing v4 .pt checkpoints.")
    p.add_argument("--v4-zip", type=str, default=None, help="Path to ISCHA_ULTIMATE_V4.zip.")
    p.add_argument("--ptbxl-dir", type=str, default=None, help="Path to PTB-XL root directory.")
    p.add_argument("--nstdb-dir", type=str, default=None, help="Optional dir with MIT-BIH NSTDB bw/ma/em records.")
    p.add_argument("--mode", type=str, default="mixed", choices=list(VALID_MODES))
    p.add_argument("--out-json", type=str, default="dry_electrode_robustness_v4.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true", help="Run smoke test on synthetic PTB-XL data.")
    return p


if __name__ == "__main__":
    run_benchmark(build_arg_parser().parse_args())
