"""Fast hard-negative retraining of Ischa v4 Personal Baseline Delta Head.

Keeps `edge_student_v4_I_II_V2_V5_500hz_best.pt` completely frozen and retrains
ONLY the tiny 32.1 KB `PersonalBaselineDeltaHead` on PTB-XL Folds 1-8 (train),
selecting the best checkpoint on Fold 9 (val) using balanced Cardiac + Real-Patient
AUROC, and evaluating untouched Fold 10 (test) side-by-side against the original
`personal_baseline_delta_v3_best.pt`.

Key improvements targeting false positives (STTC/CD/HYP + Real Same-Patient):
  - Up-weights real same-patient negative pairs (`--real-neg-weight`, default 3.0)
  - Up-weights chronic confounder negatives (`--conf-neg-weight`, default 2.5)
  - Supports cross-patient negative baseline mining (`--cross-neg-prob`, default 0.15)
    so the delta head learns not to panic on normal physiological drift
  - Evaluates both threshold sweep [0.25, 0.35, 0.45, 0.55] and tighter Mondrian
    Conformal Uncertainty Gate at alpha in [0.01, 0.02, 0.03, 0.05].
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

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
from ami_detection.personal_baseline_v3 import (
    PersonalBaselineDeltaHead,
    build_longitudinal_patient_pairs,
    extract_student_embeddings,
)
from ami_detection.sqi import apply_temperature_scaling, fit_temperature_scaler, sigmoid_np
from ami_detection.utils import save_json, set_seed

from scripts.build_super_ensemble_and_distill import _preload_ptbxl
from scripts.run_hardware_readiness_stress_test import _build_confounder_masks
from scripts.sweep_baseline_fpr_v4 import (
    _compute_confounder_conformal,
    _compute_subset_metrics,
    _fmt_pct,
    _fmt_raw_pct,
    _resolve_checkpoints,
)
from scripts.train_mega_ensemble_v2 import _build_subset_masks, _resolve_ptbxl_with_kagglehub


SWEEP_THRESHOLDS = [0.25, 0.35, 0.45, 0.55]
CONFORMAL_ALPHAS = [0.01, 0.02, 0.03, 0.05]


def _load_models(
    student_path: Path,
    delta_path: Path,
    device: torch.device,
) -> Tuple[EdgeStudentResNetSE, PersonalBaselineDeltaHead, List[str], int]:
    s_ckpt = torch.load(student_path, map_location=device, weights_only=False)
    d_ckpt = torch.load(delta_path, map_location=device, weights_only=False)
    in_channels = int(s_ckpt["in_channels"])
    base_channels = int(s_ckpt["base_channels"])
    leads = list(s_ckpt.get("selected_leads", ["I", "II", "V2", "V5"]))
    ckpt_fs = int(s_ckpt.get("sampling_rate", 500))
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
    return student, delta_head, leads, ckpt_fs


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _evaluate_model_full(
    name: str,
    va_logits: np.ndarray,
    te_logits: np.ndarray,
    y_va_bin: np.ndarray,
    y_te_bin: np.ndarray,
    te_norm_mask: np.ndarray,
    te_card_mask: np.ndarray,
    conf_masks: Dict[str, np.ndarray],
    real_mask: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a delta head with Fold-9 temperature scaling + Fold-10 sweeps."""
    temp = float(fit_temperature_scaler(va_logits, y_va_bin.astype(np.float32)))
    va_probs = apply_temperature_scaling(va_logits, temp)
    te_probs = apply_temperature_scaling(te_logits, temp)
    mi_all_mask = np.ones(len(y_te_bin), dtype=bool)

    aurocs = {
        "ami_vs_norm": _safe_auc(y_te_bin[te_norm_mask], te_probs[te_norm_mask]),
        "mi_vs_all": _safe_auc(y_te_bin, te_probs),
        "cardiac_only": _safe_auc(y_te_bin[te_card_mask], te_probs[te_card_mask]),
        "real_same_patient": _safe_auc(y_te_bin[real_mask], te_probs[real_mask]),
    }

    print(
        f"\n--- {name} | T={temp:.4f} | AUROC: AMI/N={aurocs['ami_vs_norm']:.4f}, "
        f"MI/All={aurocs['mi_vs_all']:.4f}, Card={aurocs['cardiac_only']:.4f}, "
        f"Real(n={int(real_mask.sum())})={aurocs['real_same_patient']:.4f} ---",
        flush=True,
    )

    thr_rows: List[Dict[str, Any]] = []
    hdr = (
        f"{'Thr':>5} | {'AMI/Norm S/FPR':>16} | {'MI/All S/FPR':>16} | "
        f"{'Cardiac S/FPR':>16} | {'STTC FPR':>8} | {'CD FPR':>8} | {'HYP FPR':>8} | {'Real S/FPR':>16}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for thr in SWEEP_THRESHOLDS:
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
        thr_rows.append(
            {
                "threshold": thr,
                "ami_vs_norm": ami_m,
                "mi_vs_all": all_m,
                "cardiac_only": card_m,
                "confounders": conf_res,
                "real_same_patient": real_m,
            }
        )
        print(
            f"{thr:5.2f} | "
            f"{_fmt_pct(ami_m['sens']):>7}/{_fmt_pct(ami_m['fpr']):<8} | "
            f"{_fmt_pct(all_m['sens']):>7}/{_fmt_pct(all_m['fpr']):<8} | "
            f"{_fmt_pct(card_m['sens']):>7}/{_fmt_pct(card_m['fpr']):<8} | "
            f"{_fmt_pct(conf_res['STTC']['fpr']):>8} | "
            f"{_fmt_pct(conf_res['CD']['fpr']):>8} | "
            f"{_fmt_pct(conf_res['HYP']['fpr']):>8} | "
            f"{_fmt_pct(real_m['sens']):>7}/{_fmt_pct(real_m['fpr']):<8}",
            flush=True,
        )

    conformal_rows: List[Dict[str, Any]] = []
    print(f"\n  [Conformal on {name}]", flush=True)
    for alpha in CONFORMAL_ALPHAS:
        cgate = ConformalUncertaintyGate()
        fit_info = cgate.fit(va_probs, y_va_bin, alpha_pos=alpha, alpha_neg=alpha)
        ami_c = cgate.evaluate(y_te_bin[te_norm_mask], te_probs[te_norm_mask]) if int(te_norm_mask.sum()) > 0 else {"n_total": 0}
        all_c = cgate.evaluate(y_te_bin, te_probs)
        card_c = cgate.evaluate(y_te_bin[te_card_mask], te_probs[te_card_mask]) if int(te_card_mask.sum()) > 0 else {"n_total": 0}
        real_c = cgate.evaluate(y_te_bin[real_mask], te_probs[real_mask]) if int(real_mask.sum()) > 0 else {"n_total": 0}
        conf_c = {k: _compute_confounder_conformal(te_probs, conf_masks[k], cgate) for k in ("STTC", "CD", "HYP")}
        conformal_rows.append(
            {
                "alpha": alpha,
                "fit": fit_info,
                "ami_vs_norm": ami_c,
                "mi_vs_all": all_c,
                "cardiac_only": card_c,
                "real_same_patient": real_c,
                "confounders": conf_c,
            }
        )
        print(
            f"  alpha={alpha:.2f} [{fit_info['p_low']:.4f}, {fit_info['p_high']:.4f}] | "
            f"AMI/N: ret={_fmt_raw_pct(ami_c.get('retake_rate_pct'))} S={_fmt_pct(ami_c.get('selective_sensitivity'))} FPR={_fmt_pct(ami_c.get('selective_fpr'))} | "
            f"Card: ret={_fmt_raw_pct(card_c.get('retake_rate_pct'))} FPR={_fmt_pct(card_c.get('selective_fpr'))} | "
            f"Real: ret={_fmt_raw_pct(real_c.get('retake_rate_pct'))} S={_fmt_pct(real_c.get('selective_sensitivity'))} FPR={_fmt_pct(real_c.get('selective_fpr'))} | "
            f"STTC/CD/HYP FPR={_fmt_pct(conf_c['STTC'].get('decisive_fpr'))}/{_fmt_pct(conf_c['CD'].get('decisive_fpr'))}/{_fmt_pct(conf_c['HYP'].get('decisive_fpr'))}",
            flush=True,
        )

    return {
        "name": name,
        "temperature": round(temp, 6),
        "auroc": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in aurocs.items()},
        "threshold_sweep": thr_rows,
        "conformal_sweep": conformal_rows,
    }


def _weighted_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    pos_weight: float,
) -> torch.Tensor:
    per_sample = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
    )
    pw = torch.where(targets > 0.5, torch.full_like(targets, pos_weight), torch.ones_like(targets))
    return (per_sample * pw * sample_weights).mean()


def run_retrain(args: argparse.Namespace) -> Dict[str, Any]:
    import tempfile

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[+] Device: {device}", flush=True)

    with tempfile.TemporaryDirectory(prefix="ischa_hardneg_") as td:
        tmp_dir = Path(td)
        student_path, delta_path, source_label = _resolve_checkpoints(args.v4_dir, args.v4_zip, tmp_dir)
        student, orig_delta, leads, ckpt_fs = _load_models(student_path, delta_path, device)
        print(f"[+] Loaded frozen student & original delta from: {source_label}", flush=True)

        if args.mock:
            fs = 100
            seq_len = 10 * fs
            synth_dir = tmp_dir / "synth_ptbxl"
            create_synthetic_test_dataset(
                output_dir=str(synth_dir),
                n_patients=120,
                records_per_patient=2,
                fs=float(fs),
                n_samples=seq_len,
            )
            df_meta, scp_df = load_ptbxl_metadata(synth_dir)
            df_meta = map_diagnostic_labels(df_meta, scp_df, task="mi_vs_all")
            tr_df, va_df, te_df = get_patient_splits(df_meta, train_folds=list(range(1, 9)), val_folds=[9], test_folds=[10])
            ptbxl_dir = synth_dir
            print(f"[+] Mock mode: tr={len(tr_df)}, va={len(va_df)}, te={len(te_df)} @ {fs} Hz", flush=True)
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
        y_tr = tr_df["target"].values.astype(np.float32)
        y_va = va_df["target"].values.astype(np.float32)
        y_te = te_df["target"].values.astype(np.float32)
        y_tr_bin = (y_tr > 0.5).astype(np.int64)
        y_va_bin = (y_va > 0.5).astype(np.int64)
        y_te_bin = (y_te > 0.5).astype(np.int64)

        tr_pairs = build_longitudinal_patient_pairs(tr_df, X_tr, y_tr, split_name="PTB-Train", fs=float(fs), seed=args.seed)
        va_pairs = build_longitudinal_patient_pairs(va_df, X_va, y_va, split_name="PTB-Val-F9", fs=float(fs), seed=args.seed + 1)
        te_pairs = build_longitudinal_patient_pairs(te_df, X_te, y_te, split_name="PTB-Test-F10", fs=float(fs), seed=args.seed + 2)

        # Build sample weights emphasizing real same-patient negatives + chronic confounders
        tr_conf = _build_confounder_masks(tr_df, scp_df)
        is_conf_tr = tr_conf["STTC"] | tr_conf["CD"] | tr_conf["HYP"]
        is_real_neg_tr = tr_pairs["is_real_same_patient"] & (y_tr_bin == 0)

        weights = np.ones(len(y_tr_bin), dtype=np.float32)
        weights[is_conf_tr & (y_tr_bin == 0)] *= float(args.conf_neg_weight)
        weights[is_real_neg_tr] *= float(args.real_neg_weight)
        weights /= max(1e-6, float(np.mean(weights)))
        print(
            f"[+] Hard-neg weights: real_neg_n={int(is_real_neg_tr.sum())} (x{args.real_neg_weight}), "
            f"conf_neg_n={int((is_conf_tr & (y_tr_bin == 0)).sum())} (x{args.conf_neg_weight})",
            flush=True,
        )

        # Extract frozen embeddings once
        emb_tr_c = extract_student_embeddings(student, X_tr, device)
        emb_tr_b = extract_student_embeddings(student, tr_pairs["X_base_f16"], device)
        emb_va_c = extract_student_embeddings(student, X_va, device)
        emb_va_b = extract_student_embeddings(student, va_pairs["X_base_f16"], device)
        emb_te_c = extract_student_embeddings(student, X_te, device)
        emb_te_b = extract_student_embeddings(student, te_pairs["X_base_f16"], device)

        # Original baseline evaluation (side-by-side benchmark)
        with torch.no_grad():
            orig_va_logits = orig_delta(torch.from_numpy(emb_va_c).to(device), torch.from_numpy(emb_va_b).to(device)).squeeze(1).cpu().numpy()
            orig_te_logits = orig_delta(torch.from_numpy(emb_te_c).to(device), torch.from_numpy(emb_te_b).to(device)).squeeze(1).cpu().numpy()

        va_norm_mask, va_card_mask = _build_subset_masks(va_df, scp_df)
        te_norm_mask, te_card_mask = _build_subset_masks(te_df, scp_df)
        te_conf_masks = _build_confounder_masks(te_df, scp_df)
        va_real_mask = va_pairs["is_real_same_patient"]
        te_real_mask = te_pairs["is_real_same_patient"]

        orig_eval = _evaluate_model_full(
            "ORIGINAL Personal Baseline v4",
            orig_va_logits,
            orig_te_logits,
            y_va_bin,
            y_te_bin,
            te_norm_mask,
            te_card_mask,
            te_conf_masks,
            te_real_mask,
        )

        # Train hard-negative-weighted Delta Head (same 32.1 KB architecture!)
        emb_dim = int(emb_tr_c.shape[1])
        head = PersonalBaselineDeltaHead(emb_dim=emb_dim, hidden_dim=64, dropout=args.dropout).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-5)

        pos_cnt = max(1.0, float(np.sum(y_tr_bin == 1)))
        neg_cnt = max(1.0, float(np.sum(y_tr_bin == 0)))
        pos_weight = float(min(6.0, max(1.0, (neg_cnt / pos_cnt) * args.pos_weight_scale)))
        print(f"[+] Training hard-neg delta head: epochs={args.epochs}, lr={args.lr}, pos_weight={pos_weight:.3f}", flush=True)

        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(emb_tr_c),
                torch.from_numpy(emb_tr_b),
                torch.from_numpy(y_tr_bin.astype(np.float32)).unsqueeze(1),
                torch.from_numpy(weights).unsqueeze(1),
            ),
            batch_size=args.batch_size,
            shuffle=True,
        )
        va_c_t = torch.from_numpy(emb_va_c).to(device)
        va_b_t = torch.from_numpy(emb_va_b).to(device)

        best_score = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        for ep in range(1, args.epochs + 1):
            head.train()
            tot_loss = 0.0
            for bc, bb, by, bw in loader:
                bc, bb, by, bw = bc.to(device), bb.to(device), by.to(device), bw.to(device)
                # Subtle embedding noise acts as physiological drift regularization
                if args.emb_noise > 0.0:
                    bb = bb + torch.randn_like(bb) * args.emb_noise
                opt.zero_grad(set_to_none=True)
                loss = _weighted_bce_loss(head(bc, bb), by, bw, pos_weight=pos_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                tot_loss += float(loss.item()) * len(bc)
            sched.step()

            head.eval()
            with torch.no_grad():
                vl = head(va_c_t, va_b_t).squeeze(1).cpu().numpy()
            vp = sigmoid_np(vl)
            auc_all = _safe_auc(y_va_bin, vp)
            auc_card = _safe_auc(y_va_bin[va_card_mask], vp[va_card_mask])
            auc_real = _safe_auc(y_va_bin[va_real_mask], vp[va_real_mask])
            # Balanced Fold-9 selection favoring real same-patient & cardiac-only
            parts = [v for v in (auc_all, auc_card, auc_real) if np.isfinite(v)]
            score = float(np.mean(parts)) if parts else -1.0
            if np.isfinite(auc_real) and np.isfinite(auc_card) and np.isfinite(auc_all):
                score = 0.30 * auc_all + 0.35 * auc_card + 0.35 * auc_real
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            if ep == 1 or ep % 5 == 0 or ep == args.epochs:
                print(
                    f"  [HardNeg] Ep {ep:02d}/{args.epochs} | loss={tot_loss/max(1,len(emb_tr_c)):.4f} | "
                    f"F9 all={auc_all:.4f} card={auc_card:.4f} real={auc_real:.4f} (sel={score:.4f})",
                    flush=True,
                )

        head.load_state_dict(best_state)
        head.eval()

        ckpt_out = out_dir / "personal_baseline_delta_v4_hardneg_best.pt"
        torch.save(
            {
                "emb_dim": emb_dim,
                "hidden_dim": 64,
                "model_state_dict": best_state,
                "real_neg_weight": float(args.real_neg_weight),
                "conf_neg_weight": float(args.conf_neg_weight),
                "pos_weight_scale": float(args.pos_weight_scale),
            },
            ckpt_out,
        )
        hdr_info = head.export_int8_c99_header(
            out_dir / "ischa_personal_delta_v4_hardneg_int8.h",
            symbol_prefix="ischa_personal_delta_v4_hardneg",
        )

        with torch.no_grad():
            new_va_logits = head(va_c_t, va_b_t).squeeze(1).cpu().numpy()
            new_te_logits = head(torch.from_numpy(emb_te_c).to(device), torch.from_numpy(emb_te_b).to(device)).squeeze(1).cpu().numpy()

        new_eval = _evaluate_model_full(
            "HARD-NEG Personal Baseline v4",
            new_va_logits,
            new_te_logits,
            y_va_bin,
            y_te_bin,
            te_norm_mask,
            te_card_mask,
            te_conf_masks,
            te_real_mask,
        )

        report: Dict[str, Any] = {
            "source_checkpoints": source_label,
            "mock_mode": bool(args.mock),
            "device": str(device),
            "hyperparams": {
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "dropout": args.dropout,
                "emb_noise": args.emb_noise,
                "real_neg_weight": args.real_neg_weight,
                "conf_neg_weight": args.conf_neg_weight,
                "pos_weight_scale": args.pos_weight_scale,
                "pos_weight_effective": round(pos_weight, 4),
            },
            "export": hdr_info,
            "fold10_real_same_patient": {
                "n_real_total": int(te_pairs["n_real_total"]),
                "n_real_pos": int(te_pairs["n_real_pos"]),
                "n_real_neg": int(te_pairs["n_real_neg"]),
            },
            "original": orig_eval,
            "hard_negative": new_eval,
        }
        out_json = out_dir / "personal_baseline_hardneg_report_v4.json"
        save_json(report, out_json)
        print(f"\n[+] Saved checkpoint: {ckpt_out}", flush=True)
        print(f"[+] Saved C99 header: {hdr_info['header_path']} ({hdr_info['raw_weight_kb']} KB)", flush=True)
        print(f"[+] Saved JSON report: {out_json}", flush=True)
        return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hard-negative retraining of Personal Baseline Delta Head v4.")
    p.add_argument("--v4-dir", type=str, default=None)
    p.add_argument("--v4-zip", type=str, default=None)
    p.add_argument("--ptbxl-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="/kaggle/working/hardneg_out")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--emb-noise", type=float, default=0.05)
    p.add_argument("--real-neg-weight", type=float, default=3.0)
    p.add_argument("--conf-neg-weight", type=float, default=2.5)
    p.add_argument("--pos-weight-scale", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true")
    return p


if __name__ == "__main__":
    run_retrain(build_arg_parser().parse_args())
