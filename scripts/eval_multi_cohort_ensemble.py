"""Unified zero-shortcut ensemble evaluator across all Ischa checkpoints.

Supports blending any subset of:
  - M1: SiameseDeltaECG (3-Lead I, II, V2 @ 100 Hz, aux single-scan head)
  - M2: SiameseDeltaECG (4-Lead I, II, V2, V5 @ 500 Hz, aux single-scan head)
  - M3: ECG500HzResNet  (3-Lead I, II, V2 @ 500 Hz, MI head)
  - M4: ECG4Lead500HzResNetSE (4-Lead @ 500 Hz + Chapman)
  - M5: ECG4Lead500HzResNetSE (4-Lead @ 500 Hz Multi-Cohort ACS/OMI + PTB-XL + Chapman)
  - M6: ECG4Lead500HzResNetSE (4-Lead @ 500 Hz CODE-15% Pretrained + Fine-Tuned)

Simplex weights and thresholds are tuned strictly on Validation (PTB-XL Fold 9),
then evaluated on untouched Test cohorts (PTB-XL Fold 10 + optional ACS/OMI Test).
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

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
from ami_detection.siamese_delta import SiameseDeltaECG
from ami_detection.sqi import compute_calibration_metrics, sigmoid_np
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.train_4lead_resnet_chapman_gpu import ECG4Lead500HzResNetSE
from scripts.train_500hz_gpu import ECG500HzResNet
from scripts.train_mega_ensemble_v2 import (
    _build_subset_masks,
    _find_spec_threshold,
    _find_youden_threshold,
    _resolve_ptbxl_with_kagglehub,
    _safe_auroc,
)
from scripts.train_multi_cohort_acs_omi_gpu import _evaluate_acs_omi_subtypes


def _load_model_and_spec(name: str, ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    """Instantiate model matching checkpoint architecture and return inference spec."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = payload.get("model_state_dict", payload)

    if name in ("M1", "M2"):
        if name == "M1":
            in_ch = int(payload.get("in_channels", 3))
            seq_len = int(payload.get("seq_len", 1000))
            leads = list(payload.get("selected_leads", ["I", "II", "V2"]))
            fs = 100
        else:
            in_ch = int(payload.get("in_channels", 4))
            seq_len = int(payload.get("seq_len", 5000))
            leads = list(payload.get("selected_leads", ["I", "II", "V2", "V5"]))
            fs = 500
        model = SiameseDeltaECG(in_channels=in_ch, seq_len=seq_len, base_channels=int(payload.get("base_channels", 32)), dropout=0.0).to(device)
        model.load_state_dict(state)
        model.eval()
        return {"name": name, "kind": "siamese_aux", "model": model, "leads": leads, "fs": fs, "seq_len": seq_len}

    if name == "M3":
        in_ch = int(payload.get("in_channels", 3))
        leads = list(payload.get("selected_leads", ["I", "II", "V2"]))
        fs = int(payload.get("sampling_rate", 500))
        model = ECG500HzResNet(in_channels=in_ch, base_channels=int(payload.get("base_channels", 32)), dropout=0.0).to(device)
        model.load_state_dict(state)
        model.eval()
        return {"name": name, "kind": "resnet_multilabel", "model": model, "leads": leads, "fs": fs, "seq_len": fs * 10}

    # M4, M5, M6: ECG4Lead500HzResNetSE
    leads = list(payload.get("selected_leads", ["I", "II", "V2", "V5"]))
    fs = int(payload.get("sampling_rate", 500))
    model = ECG4Lead500HzResNetSE(
        in_channels=int(payload.get("in_channels", len(leads))),
        base_channels=int(payload.get("base_channels", 32)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return {"name": name, "kind": "resnet_binary", "model": model, "leads": leads, "fs": fs, "seq_len": fs * 10}


@torch.no_grad()
def _predict_spec(spec: Dict[str, Any], X: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model = spec["model"]
    kind = spec["kind"]
    outs: List[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[start : start + batch_size].astype(np.float32)).to(device)
        if kind == "siamese_aux":
            _, aux = model(bx, x_base=None, return_aux=True)
            outs.append(torch.sigmoid(aux.squeeze(1)).cpu().numpy())
        elif kind == "resnet_multilabel":
            logits = model(bx)[:, 0]
            outs.append(torch.sigmoid(logits).cpu().numpy())
        else:
            logits = model(bx).squeeze(1)
            outs.append(sigmoid_np(logits.cpu().numpy()))
    return np.concatenate(outs).ravel()


def _preload_ptbxl_for_spec(df: Any, ptbxl_dir: Path, spec: Dict[str, Any]) -> np.ndarray:
    ds = PTBXLECGDataset(
        df,
        ptbxl_dir,
        sampling_rate=spec["fs"],
        expected_channels=12,
        target_samples=spec["seq_len"],
        selected_leads=spec["leads"],
    )
    arr = np.empty((len(ds), len(spec["leads"]), spec["seq_len"]), dtype=np.float16)
    for i in range(len(ds)):
        sig, _, _ = ds[i]
        arr[i] = sig.numpy().astype(np.float16)
    return arr


def _preload_acs_for_spec(df: Any, spec: Dict[str, Any]) -> np.ndarray:
    ds = ACSOMIECGDataset(
        df,
        target_fs=spec["fs"],
        target_samples=spec["seq_len"],
        selected_leads=spec["leads"],
    )
    arr = np.empty((len(ds), len(spec["leads"]), spec["seq_len"]), dtype=np.float16)
    for i in range(len(ds)):
        sig, _, _ = ds[i]
        arr[i] = sig.numpy().astype(np.float16)
    return arr


def _optimize_simplex_weights(
    y_val: np.ndarray,
    val_preds: List[np.ndarray],
    step: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """Grid search non-negative weights summing to 1.0 on validation AUROC."""
    k = len(val_preds)
    if k == 1:
        return np.array([1.0], dtype=np.float64), _safe_auroc(y_val, val_preds[0])

    # Coarsen grid automatically if many models are passed so runtime stays <1s
    if k >= 5:
        step = max(step, 0.20)
    elif k == 4:
        step = max(step, 0.10)

    levels = int(round(1.0 / step))
    best_w = np.full(k, 1.0 / k, dtype=np.float64)
    best_auc = _safe_auroc(y_val, np.average(np.vstack(val_preds), axis=0, weights=best_w))
    stack = np.vstack(val_preds)

    for combo in product(range(levels + 1), repeat=k - 1):
        s = sum(combo)
        if s > levels:
            continue
        last = levels - s
        w = np.array((*combo, last), dtype=np.float64) / float(levels)
        blend = np.dot(w, stack)
        auc = _safe_auroc(y_val, blend)
        if np.isfinite(auc) and auc > best_auc:
            best_auc = auc
            best_w = w
    return best_w, float(best_auc)


def run_ensemble_eval(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.output_dir)
    metrics_dir = ensure_dir(out_root / "reports" / "metrics")

    print("=" * 72, flush=True)
    print(f"  MULTI-COHORT ZERO-SHORTCUT ENSEMBLE EVALUATOR | Device={device}", flush=True)
    print("=" * 72, flush=True)

    acs_dir: Optional[Path] = Path(args.acs_omi_dir) if args.acs_omi_dir else None
    ckpt_map: Dict[str, Optional[str]] = {
        "M1": args.m1_ckpt,
        "M2": args.m2_ckpt,
        "M3": args.m3_ckpt,
        "M4": args.m4_ckpt,
        "M5": args.m5_ckpt,
        "M6": args.m6_ckpt,
    }

    if args.mock:
        mock_dir = ensure_dir(out_root / "_mock_ensemble")
        ptbxl_dir = mock_dir / "ptbxl"
        acs_dir = mock_dir / "acs_omi"
        create_synthetic_test_dataset(ptbxl_dir, n_patients=30, records_per_patient=2, fs=500.0, n_samples=5000)
        create_synthetic_acs_omi_dataset(acs_dir, n_patients=25, records_per_patient=1, fs=500, duration_sec=10)
        # Create two tiny mock ResNet-SE checkpoints
        for tag, seed_val in (("M5", 11), ("M6", 22)):
            set_seed(seed_val)
            m = ECG4Lead500HzResNetSE(in_channels=4, base_channels=8, dropout=0.0)
            p = mock_dir / f"{tag}.pt"
            torch.save(
                {"model_state_dict": m.state_dict(), "in_channels": 4, "base_channels": 8, "selected_leads": ["I", "II", "V2", "V5"], "sampling_rate": 500},
                p,
            )
            ckpt_map[tag] = str(p)
    else:
        ptbxl_dir = _resolve_ptbxl_with_kagglehub(args.ptbxl_dir)

    specs: List[Dict[str, Any]] = []
    for name in ("M1", "M2", "M3", "M4", "M5", "M6"):
        path_str = ckpt_map[name]
        if not path_str:
            continue
        cp = Path(path_str)
        if not cp.exists():
            print(f"[!] Skipping {name}: checkpoint not found at {cp}", flush=True)
            continue
        spec = _load_model_and_spec(name, cp, device)
        specs.append(spec)
        print(f"[+] Loaded {name}: {cp.name} (leads={spec['leads']}, {spec['fs']} Hz)", flush=True)

    if not specs:
        raise ValueError("No valid checkpoints found. Provide at least one --m*-ckpt or use --mock.")

    meta_500, scp_df = load_ptbxl_metadata(ptbxl_dir, sampling_rate=500)
    _, va_df_500, te_df_500 = get_patient_splits(map_diagnostic_labels(meta_500, scp_df, task="mi_vs_all"))
    y_va = va_df_500["target"].to_numpy(dtype=np.float32)
    y_te = te_df_500["target"].to_numpy(dtype=np.float32)

    va_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    te_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
    val_preds: List[np.ndarray] = []
    te_preds: List[np.ndarray] = []

    for spec in specs:
        cache_key = (tuple(spec["leads"]), int(spec["fs"]))
        if cache_key not in va_cache:
            va_cache[cache_key] = _preload_ptbxl_for_spec(va_df_500, ptbxl_dir, spec)
            te_cache[cache_key] = _preload_ptbxl_for_spec(te_df_500, ptbxl_dir, spec)
        val_preds.append(_predict_spec(spec, va_cache[cache_key], device))
        te_preds.append(_predict_spec(spec, te_cache[cache_key], device))

    weights, val_ens_auc = _optimize_simplex_weights(y_va, val_preds, step=args.grid_step)
    weight_dict = {spec["name"]: round(float(w), 4) for spec, w in zip(specs, weights)}
    print(f"\n[+] Fold-9 Optimal Weights: {weight_dict} (Val MI-vs-All AUROC={val_ens_auc:.4f})", flush=True)

    va_blend = np.dot(weights, np.vstack(val_preds))
    te_blend = np.dot(weights, np.vstack(te_preds))

    va_norm_mask, va_card_mask = _build_subset_masks(va_df_500, scp_df)
    thr_fpr4_norm = (
        _find_spec_threshold(y_va[va_norm_mask], va_blend[va_norm_mask], min_spec=0.96)
        if np.sum(va_norm_mask & (y_va == 0)) > 0
        else _find_spec_threshold(y_va, va_blend, min_spec=0.96)
    )
    thr_youden_card = (
        _find_youden_threshold(y_va[va_card_mask], va_blend[va_card_mask])
        if np.sum(va_card_mask) > 0 and len(np.unique(y_va[va_card_mask])) == 2
        else _find_youden_threshold(y_va, va_blend)
    )

    te_norm_mask, te_card_mask = _build_subset_masks(te_df_500, scp_df)
    ptbxl_results: Dict[str, Any] = {}
    for cname, mask in [("ami_vs_norm", te_norm_mask), ("mi_vs_all", np.ones(len(y_te), dtype=bool)), ("cardiac_only", te_card_mask)]:
        if int(mask.sum()) == 0:
            ptbxl_results[cname] = {"n": 0}
            continue
        yc = y_te[mask]
        indiv: Dict[str, Any] = {}
        print(f"\n=== PTB-XL Fold 10: {cname} (n={int(mask.sum())}) ===", flush=True)
        for spec, pred in zip(specs, te_preds):
            m = compute_classification_metrics(yc, pred[mask], threshold=0.35)
            indiv[spec["name"]] = m
            print(
                f"  {spec['name']:10s} | AUROC={m['auroc']:.4f} | Sens@0.35={m['sensitivity']*100:.2f}% "
                f"| Spec@0.35={m['specificity']*100:.2f}% | FPR={(1-m['specificity'])*100:.2f}% | Acc={m['accuracy']*100:.2f}%",
                flush=True,
            )
        ens_035 = compute_classification_metrics(yc, te_blend[mask], threshold=0.35)
        ens_fpr4 = compute_classification_metrics(yc, te_blend[mask], threshold=thr_fpr4_norm)
        ens_youd = compute_classification_metrics(yc, te_blend[mask], threshold=thr_youden_card)
        print(
            f"  {'ENSEMBLE':10s} | AUROC={ens_035['auroc']:.4f} | Sens@0.35={ens_035['sensitivity']*100:.2f}% "
            f"| Spec@0.35={ens_035['specificity']*100:.2f}% | FPR={(1-ens_035['specificity'])*100:.2f}% | Acc={ens_035['accuracy']*100:.2f}%",
            flush=True,
        )
        ptbxl_results[cname] = {
            "n": int(mask.sum()),
            "individual_at_0_35": indiv,
            "ensemble_at_0_35": ens_035,
            "ensemble_at_fpr4_norm": ens_fpr4,
            "ensemble_at_youden_cardiac": ens_youd,
            "calibration": compute_calibration_metrics(yc, te_blend[mask]),
        }

    # Optional ACS/OMI held-out test evaluation
    acs_results: Dict[str, Any] = {"evaluated": False}
    if acs_dir is not None and acs_dir.exists():
        acs_df = index_acs_omi_dataset(acs_dir, prefer_raw=True)
        if len(acs_df) > 0:
            _, _, acs_te_df = split_acs_omi_by_patient(acs_df, seed=args.seed)
            if len(acs_te_df) > 0:
                y_acs_te = acs_te_df["target"].to_numpy(dtype=np.float32)
                sub_acs_te = acs_te_df["subtype"].astype(str).tolist()
                acs_cache: Dict[Tuple[Tuple[str, ...], int], np.ndarray] = {}
                acs_preds: List[np.ndarray] = []
                for spec in specs:
                    cache_key = (tuple(spec["leads"]), int(spec["fs"]))
                    if cache_key not in acs_cache:
                        acs_cache[cache_key] = _preload_acs_for_spec(acs_te_df, spec)
                    acs_preds.append(_predict_spec(spec, acs_cache[cache_key], device))
                acs_blend = np.dot(weights, np.vstack(acs_preds))
                overall = compute_classification_metrics(y_acs_te, acs_blend, threshold=0.35)
                subtypes_info = _evaluate_acs_omi_subtypes(y_acs_te, acs_blend, sub_acs_te, threshold=0.35)
                acs_results = {
                    "evaluated": True,
                    "n": int(len(y_acs_te)),
                    "ensemble_at_0_35": overall,
                    "subtypes_at_0_35": subtypes_info,
                }
                print(f"\n=== ACS/OMI Held-Out Test Ensemble (n={len(y_acs_te)}) ===", flush=True)
                print(
                    f"  ENSEMBLE   | AUROC={overall['auroc']:.4f} | Sens@0.35={overall['sensitivity']*100:.2f}% "
                    f"| Spec@0.35={overall['specificity']*100:.2f}% | FPR={(1-overall['specificity'])*100:.2f}%",
                    flush=True,
                )

    summary = {
        "device": str(device),
        "models_loaded": [s["name"] for s in specs],
        "weights": weight_dict,
        "val_mi_vs_all_auroc": round(val_ens_auc, 4),
        "thresholds": {"fpr4_norm": thr_fpr4_norm, "youden_cardiac": thr_youden_card},
        "ptbxl_fold10": ptbxl_results,
        "acs_omi_test": acs_results,
    }
    report_path = metrics_dir / "multi_cohort_ensemble_metrics.json"
    save_json(summary, report_path)
    print(f"\n[+] Saved ensemble report: {report_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate zero-shortcut multi-cohort ensemble.")
    parser.add_argument("--mock", action="store_true", help="Fast offline synthetic ensemble test.")
    parser.add_argument("--ptbxl-dir", type=str, default=None)
    parser.add_argument("--acs-omi-dir", type=str, default=None)
    parser.add_argument("--m1-ckpt", type=str, default=None)
    parser.add_argument("--m2-ckpt", type=str, default=None)
    parser.add_argument("--m3-ckpt", type=str, default=None)
    parser.add_argument("--m4-ckpt", type=str, default=None)
    parser.add_argument("--m5-ckpt", type=str, default=None)
    parser.add_argument("--m6-ckpt", type=str, default=None)
    parser.add_argument("--grid-step", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=".")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_ensemble_eval(args)


if __name__ == "__main__":
    main()
