"""Fast evaluation-only FPR sweep for Ischa v4 Personal Baseline + Conformal Gate.

Loads the already-trained v4 checkpoints (`edge_student_v4_I_II_V2_V5_500hz_best.pt`
and `personal_baseline_delta_v3_best.pt`) and evaluates ONLY PTB-XL Val Fold 9
(temperature + conformal calibration) and Test Fold 10 (zero leakage, zero training).

Outputs:
  1. Threshold sweep [0.14, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75] across:
     AMI vs Norm, MI vs All, Cardiac-Only, STTC / CD / HYP confounders, and
     Real Same-Patient longitudinal pairs (n=355 on PTB-XL Fold 10).
  2. Mondrian Split Conformal Uncertainty Gate stacked on Personal Baseline v4
     at alpha in [0.05, 0.08] with decisive Sens/FPR and retake rate per subset.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ami_detection.architectures import EdgeStudentResNetSE
from ami_detection.conformal_gate import ConformalUncertaintyGate, STATUS_AMI, STATUS_RETAKE
from ami_detection.data_loader import (
    create_synthetic_test_dataset,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.personal_baseline_v3 import (
    PersonalBaselineDeltaHead,
    build_longitudinal_patient_pairs,
    extract_student_embeddings,
)
from ami_detection.sqi import apply_temperature_scaling, fit_temperature_scaler
from ami_detection.utils import save_json, set_seed

from scripts.build_super_ensemble_and_distill import _preload_ptbxl
from scripts.run_hardware_readiness_stress_test import _build_confounder_masks
from scripts.train_mega_ensemble_v2 import _build_subset_masks, _resolve_ptbxl_with_kagglehub


STUDENT_NAME = "edge_student_v4_I_II_V2_V5_500hz_best.pt"
DELTA_NAME = "personal_baseline_delta_v3_best.pt"
DEFAULT_THRESHOLDS = [0.14, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
DEFAULT_ALPHAS = [0.05, 0.08]


def _resolve_checkpoints(
    v4_dir: Optional[str],
    v4_zip: Optional[str],
    tmp_dir: Path,
) -> Tuple[Path, Path, str]:
    """Locate or extract student + personal baseline v4 checkpoints."""
    def _from_dir(d: Path) -> Optional[Tuple[Path, Path, str]]:
        s = d / STUDENT_NAME
        p = d / DELTA_NAME
        if s.exists() and p.exists():
            return s, p, str(d)
        # Also allow recursive hit inside unpacked v4_out/
        s_hits = list(d.rglob(STUDENT_NAME))
        p_hits = list(d.rglob(DELTA_NAME))
        if s_hits and p_hits:
            return s_hits[0], p_hits[0], str(s_hits[0].parent)
        return None

    def _from_zip(zp: Path) -> Optional[Tuple[Path, Path, str]]:
        if not zp.exists():
            return None
        extract_root = tmp_dir / "v4_unzipped"
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            s_members = [n for n in names if n.endswith(STUDENT_NAME)]
            p_members = [n for n in names if n.endswith(DELTA_NAME)]
            if not s_members or not p_members:
                return None
            s_out = Path(zf.extract(s_members[0], extract_root))
            p_out = Path(zf.extract(p_members[0], extract_root))
            return s_out, p_out, str(zp)

    if v4_dir:
        found = _from_dir(Path(v4_dir))
        if found:
            return found
        raise FileNotFoundError(f"Could not find {STUDENT_NAME} and {DELTA_NAME} in --v4-dir={v4_dir}")

    if v4_zip:
        found = _from_zip(Path(v4_zip))
        if found:
            return found
        raise FileNotFoundError(f"Could not find {STUDENT_NAME} and {DELTA_NAME} in --v4-zip={v4_zip}")

    # Auto-search common Kaggle and local paths
    for cand_dir in (
        Path("/kaggle/working/v4_out/models"),
        ROOT_DIR / "v4_out" / "models",
    ):
        if cand_dir.exists():
            found = _from_dir(cand_dir)
            if found:
                return found

    zip_candidates: List[Path] = [
        Path("/kaggle/working/ISCHA_ULTIMATE_V4.zip"),
        Path.cwd() / "ISCHA_ULTIMATE_V4.zip",
        ROOT_DIR / "ISCHA_ULTIMATE_V4.zip",
    ]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        zip_candidates.extend(sorted(kaggle_input.rglob("ISCHA_ULTIMATE_V4.zip")))
        for s_hit in sorted(kaggle_input.rglob(STUDENT_NAME)):
            found = _from_dir(s_hit.parent)
            if found:
                return found

    for zp in zip_candidates:
        found = _from_zip(zp)
        if found:
            return found

    raise FileNotFoundError(
        f"Auto-search failed. Pass --v4-dir or --v4-zip containing {STUDENT_NAME} and {DELTA_NAME}."
    )


def _fmt_pct(val: Optional[float]) -> str:
    return f"{100.0 * val:.2f}%" if val is not None else "—"


def _fmt_raw_pct(val: Optional[float]) -> str:
    return f"{val:.2f}%" if val is not None else "—"


def _compute_subset_metrics(
    y_bin: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    n = int(np.sum(mask))
    if n == 0:
        return {"n": 0, "sens": None, "spec": None, "fpr": None}
    ym = y_bin[mask]
    pm = probs[mask]
    if len(np.unique(ym)) >= 2:
        m = compute_classification_metrics(ym, pm, threshold=threshold)
        return {
            "n": n,
            "sens": round(float(m["sensitivity"]), 4),
            "spec": round(float(m["specificity"]), 4),
            "fpr": round(1.0 - float(m["specificity"]), 4),
            "acc": round(float(m["accuracy"]), 4),
            "precision": round(float(m["precision"]), 4),
            "f1": round(float(m["f1_score"]), 4),
        }
    pos_n = int(np.sum(ym == 1))
    neg_n = int(np.sum(ym == 0))
    sens = float(np.mean(pm[ym == 1] >= threshold)) if pos_n > 0 else None
    spec = float(np.mean(pm[ym == 0] < threshold)) if neg_n > 0 else None
    fpr = (1.0 - spec) if spec is not None else None
    return {
        "n": n,
        "sens": round(sens, 4) if sens is not None else None,
        "spec": round(spec, 4) if spec is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
    }


def _compute_confounder_conformal(
    probs: np.ndarray,
    mask: np.ndarray,
    cgate: ConformalUncertaintyGate,
) -> Dict[str, Any]:
    n = int(np.sum(mask))
    if n == 0:
        return {"n": 0, "decisive_fpr": None, "retake_rate_pct": None}
    status = cgate.predict_status(probs[mask])
    is_unc = status == STATUS_RETAKE
    is_dec = ~is_unc
    n_dec = int(np.sum(is_dec))
    dec_fpr = float(np.mean(status[is_dec] == STATUS_AMI)) if n_dec > 0 else None
    return {
        "n": n,
        "n_decisive": n_dec,
        "n_uncertain": int(np.sum(is_unc)),
        "retake_rate_pct": round(100.0 * float(np.mean(is_unc)), 2),
        "decisive_fpr": round(dec_fpr, 4) if dec_fpr is not None else None,
        "decisive_spec": round(1.0 - dec_fpr, 4) if dec_fpr is not None else None,
    }


def run_sweep(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Device: {device}", flush=True)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        student_path, delta_path, source_label = _resolve_checkpoints(args.v4_dir, args.v4_zip, tmp_dir)
        print(f"[+] Loaded v4 checkpoints from: {source_label}", flush=True)

        s_ckpt = torch.load(student_path, map_location=device, weights_only=False)
        d_ckpt = torch.load(delta_path, map_location=device, weights_only=False)

        in_channels = int(s_ckpt["in_channels"])
        base_channels = int(s_ckpt["base_channels"])
        leads = list(s_ckpt.get("selected_leads", ["I", "II", "V2", "V5"]))
        ckpt_fs = int(s_ckpt.get("sampling_rate", 500))

        student = EdgeStudentResNetSE(in_channels=in_channels, base_channels=base_channels).to(device)
        student.load_state_dict(s_ckpt["model_state_dict"])
        student.eval()

        emb_dim = int(d_ckpt["emb_dim"])
        hidden_dim = int(d_ckpt["hidden_dim"])
        delta_head = PersonalBaselineDeltaHead(emb_dim=emb_dim, hidden_dim=hidden_dim, dropout=0.0).to(device)
        delta_head.load_state_dict(d_ckpt["model_state_dict"])
        delta_head.eval()
        print(
            f"[+] Student: in_ch={in_channels}, base_ch={base_channels}, leads={leads}, fs={ckpt_fs} Hz | "
            f"DeltaHead: emb={emb_dim}, hidden={hidden_dim}",
            flush=True,
        )

        # Load Val (Fold 9) & Test (Fold 10) ONLY — skip Fold 1..8 for speed
        if args.mock:
            synth_dir = tmp_dir / "mock_ptbxl"
            fs = 100
            seq_len = 10 * fs
            create_synthetic_test_dataset(
                output_dir=synth_dir,
                n_patients=80,
                records_per_patient=2,
                fs=float(fs),
                n_samples=seq_len,
            )
            df_meta, scp_df = load_ptbxl_metadata(synth_dir)
            df_meta = map_diagnostic_labels(df_meta, scp_df, task="mi_vs_all")
            _, va_df, te_df = get_patient_splits(df_meta, train_folds=list(range(1, 9)), val_folds=[9], test_folds=[10])
            ptbxl_dir = synth_dir
            print(f"[+] Mock mode: va={len(va_df)}, te={len(te_df)} @ {fs} Hz (leads={leads})", flush=True)
        else:
            fs = ckpt_fs
            seq_len = 10 * fs
            ptbxl_dir = Path(args.ptbxl_dir) if args.ptbxl_dir else Path(_resolve_ptbxl_with_kagglehub())
            df_meta, scp_df = load_ptbxl_metadata(ptbxl_dir)
            df_meta = map_diagnostic_labels(df_meta, scp_df, task="mi_vs_all")
            _, va_df, te_df = get_patient_splits(df_meta, train_folds=list(range(1, 9)), val_folds=[9], test_folds=[10])
            print(f"[+] PTB-XL loaded ({ptbxl_dir}): Fold 9 val={len(va_df)}, Fold 10 test={len(te_df)} @ {fs} Hz", flush=True)

        X_va = _preload_ptbxl(va_df, ptbxl_dir, leads, fs, seq_len, "PTB-Val-F9")
        X_te = _preload_ptbxl(te_df, ptbxl_dir, leads, fs, seq_len, "PTB-Test-F10")
        y_va = va_df["target"].values.astype(np.float32)
        y_te = te_df["target"].values.astype(np.float32)
        y_va_bin = (y_va > 0.5).astype(np.int64)
        y_te_bin = (y_te > 0.5).astype(np.int64)

        # Build longitudinal pairs strictly within each split (matching v4 training)
        va_pairs = build_longitudinal_patient_pairs(va_df, X_va, y_va, split_name="PTB-Val-F9", fs=float(fs), seed=args.seed + 1)
        te_pairs = build_longitudinal_patient_pairs(te_df, X_te, y_te, split_name="PTB-Test-F10", fs=float(fs), seed=args.seed + 2)

        # Extract student embeddings & run Personal Baseline Delta head
        emb_va_c = extract_student_embeddings(student, X_va, device)
        emb_va_b = extract_student_embeddings(student, va_pairs["X_base_f16"], device)
        emb_te_c = extract_student_embeddings(student, X_te, device)
        emb_te_b = extract_student_embeddings(student, te_pairs["X_base_f16"], device)

        with torch.no_grad():
            va_logits = delta_head(
                torch.from_numpy(emb_va_c).to(device),
                torch.from_numpy(emb_va_b).to(device),
            ).squeeze(1).cpu().numpy()
            te_logits = delta_head(
                torch.from_numpy(emb_te_c).to(device),
                torch.from_numpy(emb_te_b).to(device),
            ).squeeze(1).cpu().numpy()

        temp = float(fit_temperature_scaler(va_logits, (y_va > 0.5).astype(np.float32)))
        va_probs = apply_temperature_scaling(va_logits, temp)
        te_probs = apply_temperature_scaling(te_logits, temp)
        print(f"[+] Temperature scaler (fit on Fold 9): T={temp:.6f}", flush=True)

        # Evaluation masks
        te_norm_mask, te_card_mask = _build_subset_masks(te_df, scp_df)
        conf_masks = _build_confounder_masks(te_df, scp_df)
        real_mask = te_pairs["is_real_same_patient"]
        mi_all_mask = np.ones(len(y_te_bin), dtype=bool)

        # Sweep 1: Thresholds
        thr_rows: List[Dict[str, Any]] = []
        print("\n=== SWEEP 1: Personal Baseline v4 Threshold Trade-Off (PTB-XL Fold 10) ===", flush=True)
        header = (
            f"{'Thr':>5} | {'AMI/Norm S/FPR':>16} | {'MI/All S/FPR':>16} | "
            f"{'Cardiac S/FPR':>16} | {'STTC FPR':>8} | {'CD FPR':>8} | {'HYP FPR':>8} | "
            f"{'Real(n=' + str(int(real_mask.sum())) + ') S/FPR':>18}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)

        for thr in DEFAULT_THRESHOLDS:
            ami_m = _compute_subset_metrics(y_te_bin, te_probs, te_norm_mask, thr)
            all_m = _compute_subset_metrics(y_te_bin, te_probs, mi_all_mask, thr)
            card_m = _compute_subset_metrics(y_te_bin, te_probs, te_card_mask, thr)
            real_m = _compute_subset_metrics(y_te_bin, te_probs, real_mask, thr)
            conf_res: Dict[str, Any] = {}
            for k in ("STTC", "CD", "HYP"):
                cm = conf_masks[k]
                if int(cm.sum()) > 0:
                    fpr_v = float(np.mean(te_probs[cm] >= thr))
                    conf_res[k] = {"n": int(cm.sum()), "fpr": round(fpr_v, 4), "spec": round(1.0 - fpr_v, 4)}
                else:
                    conf_res[k] = {"n": 0, "fpr": None, "spec": None}

            row = {
                "threshold": thr,
                "ami_vs_norm": ami_m,
                "mi_vs_all": all_m,
                "cardiac_only": card_m,
                "confounders": conf_res,
                "real_same_patient": real_m,
            }
            thr_rows.append(row)
            print(
                f"{thr:5.2f} | "
                f"{_fmt_pct(ami_m['sens']):>7}/{_fmt_pct(ami_m['fpr']):<8} | "
                f"{_fmt_pct(all_m['sens']):>7}/{_fmt_pct(all_m['fpr']):<8} | "
                f"{_fmt_pct(card_m['sens']):>7}/{_fmt_pct(card_m['fpr']):<8} | "
                f"{_fmt_pct(conf_res['STTC']['fpr']):>8} | "
                f"{_fmt_pct(conf_res['CD']['fpr']):>8} | "
                f"{_fmt_pct(conf_res['HYP']['fpr']):>8} | "
                f"{_fmt_pct(real_m['sens']):>8}/{_fmt_pct(real_m['fpr']):<9}",
                flush=True,
            )

        # Sweep 2: Conformal Uncertainty Gate stacked on Personal Baseline v4
        conformal_rows: List[Dict[str, Any]] = []
        print("\n=== SWEEP 2: Conformal Uncertainty Gate on Personal Baseline v4 ===", flush=True)
        for alpha in DEFAULT_ALPHAS:
            cgate = ConformalUncertaintyGate()
            fit_info = cgate.fit(va_probs, y_va_bin, alpha_pos=alpha, alpha_neg=alpha)
            ami_c = cgate.evaluate(y_te_bin[te_norm_mask], te_probs[te_norm_mask]) if int(te_norm_mask.sum()) > 0 else {"n_total": 0}
            all_c = cgate.evaluate(y_te_bin, te_probs)
            card_c = cgate.evaluate(y_te_bin[te_card_mask], te_probs[te_card_mask]) if int(te_card_mask.sum()) > 0 else {"n_total": 0}
            real_c = cgate.evaluate(y_te_bin[real_mask], te_probs[real_mask]) if int(real_mask.sum()) > 0 else {"n_total": 0}
            conf_c = {k: _compute_confounder_conformal(te_probs, conf_masks[k], cgate) for k in ("STTC", "CD", "HYP")}

            c_entry = {
                "alpha": alpha,
                "fit": fit_info,
                "ami_vs_norm": ami_c,
                "mi_vs_all": all_c,
                "cardiac_only": card_c,
                "real_same_patient": real_c,
                "confounders": conf_c,
            }
            conformal_rows.append(c_entry)

            print(
                f"\n[alpha={alpha:.2f}] Interval: [{fit_info['p_low']:.4f}, {fit_info['p_high']:.4f}] "
                f"(cal pos={fit_info['n_cal_pos']}, neg={fit_info['n_cal_neg']})",
                flush=True,
            )
            print(f"{'Subset':<18} | {'N':>5} | {'Retake%':>8} | {'Dec Sens':>9} | {'Dec FPR':>8}", flush=True)
            print("-" * 60, flush=True)
            for label, info in [
                ("AMI vs Norm", ami_c),
                ("MI vs All", all_c),
                ("Cardiac-Only", card_c),
                ("Real Same-Patient", real_c),
            ]:
                if info.get("n_total", 0) == 0:
                    print(f"{label:<18} | {0:>5} | {'—':>8} | {'—':>9} | {'—':>8}", flush=True)
                else:
                    print(
                        f"{label:<18} | {info['n_total']:>5} | "
                        f"{_fmt_raw_pct(info.get('retake_rate_pct')):>8} | "
                        f"{_fmt_pct(info.get('selective_sensitivity')):>9} | "
                        f"{_fmt_pct(info.get('selective_fpr')):>8}",
                        flush=True,
                    )
            for k in ("STTC", "CD", "HYP"):
                ci = conf_c[k]
                print(
                    f"{'Conf ' + k:<18} | {ci['n']:>5} | "
                    f"{_fmt_raw_pct(ci.get('retake_rate_pct')):>8} | "
                    f"{'—':>9} | "
                    f"{_fmt_pct(ci.get('decisive_fpr')):>8}",
                    flush=True,
                )

        report: Dict[str, Any] = {
            "source_checkpoints": source_label,
            "mock_mode": bool(args.mock),
            "device": str(device),
            "sampling_rate": fs,
            "leads": leads,
            "temperature": round(temp, 6),
            "fold9_val_n": int(len(va_df)),
            "fold10_test_n": int(len(te_df)),
            "fold10_real_same_patient": {
                "n_real_total": int(te_pairs["n_real_total"]),
                "n_real_pos": int(te_pairs["n_real_pos"]),
                "n_real_neg": int(te_pairs["n_real_neg"]),
            },
            "threshold_sweep": thr_rows,
            "conformal_sweep": conformal_rows,
        }
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(report, out_path)
        print(f"\n[+] Saved JSON report: {out_path.resolve()}", flush=True)
        return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fast Personal Baseline v4 threshold + Conformal FPR sweep.")
    p.add_argument("--v4-dir", type=str, default=None, help="Dir containing v4 .pt checkpoints.")
    p.add_argument("--v4-zip", type=str, default=None, help="Path to ISCHA_ULTIMATE_V4.zip.")
    p.add_argument("--ptbxl-dir", type=str, default=None, help="Path to PTB-XL root directory.")
    p.add_argument("--out-json", type=str, default="personal_baseline_fpr_sweep_v4.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true", help="Run smoke test on synthetic PTB-XL data.")
    return p


if __name__ == "__main__":
    run_sweep(build_arg_parser().parse_args())
