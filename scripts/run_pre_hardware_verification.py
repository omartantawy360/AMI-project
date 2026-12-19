"""Pre-Hardware Complete Verification & ESP32-S3 C-Header Export.

Executes all software/ML checks required before flashing hardware:
1. Full Fold 10 (1,369 records) FP32 vs INT8 quantization parity test.
2. Validation-fitted (Fold 9) Temperature Scaling & ECE/Brier calibration on Fold 10.
3. Clinical Confounder ("AMI Mimics": STTC, CD, HYP without MI) False-Positive stress test on Fold 10.
4. Signal Quality Index (SQI) gate benchmark on clean vs corrupted ECG signals.
5. Export ready-to-include ESP32-S3 C header (`exports/esp32_s3/cardioguard_int8_weights.h`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import PTBXLECGDataset, build_dataloaders
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.sqi import (
    apply_temperature_scaling,
    assess_signal_quality,
    compute_calibration_metrics,
    fit_temperature_scaler,
    sigmoid_np,
)
from ami_detection.train_cnn import ECG1DCNN
from ami_detection.utils import ensure_dir, save_json


def load_dequantized_int8_model(
    npz_path: str,
    in_channels: int,
    device: torch.device,
) -> ECG1DCNN:
    """Reconstruct ECG1DCNN weights directly from exported INT8 .npz archive."""
    model = ECG1DCNN(in_channels=in_channels, seq_len=1000, base_channels=32).to(device)
    archive = np.load(npz_path)
    state_dict = {}
    template = model.state_dict()
    for name, ref_tensor in template.items():
        q_key = f"{name}__q"
        s_key = f"{name}__scale"
        if q_key in archive and s_key in archive:
            deq = archive[q_key].astype(np.float32) * float(archive[s_key][0])
            state_dict[name] = torch.from_numpy(deq).to(dtype=ref_tensor.dtype)
        else:
            state_dict[name] = torch.from_numpy(archive[name]).to(dtype=ref_tensor.dtype)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def predict_logits(
    model: ECG1DCNN,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference and return (y_true, raw_logits)."""
    model.eval()
    ys, logits_list = [], []
    for batch_x, batch_y, _ in loader:
        batch_x = batch_x.to(device)
        out = model(batch_x).squeeze(1)
        ys.append(batch_y.numpy())
        logits_list.append(out.cpu().numpy())
    return np.concatenate(ys).ravel(), np.concatenate(logits_list).ravel()


def build_confounder_datasets(
    metadata_df: pd.DataFrame,
    scp_df: pd.DataFrame,
    min_confidence: float = 50.0,
) -> Dict[str, pd.DataFrame]:
    """Extract Fold 10 non-MI records grouped by confounder superclass (STTC, CD, HYP)."""
    diag_map = scp_df["diagnostic_class"].dropna().to_dict()
    fold10 = metadata_df[metadata_df["strat_fold"] == 10].copy()

    buckets: Dict[str, List[int]] = {"STTC": [], "CD": [], "HYP": []}
    for ecg_id, row in fold10.iterrows():
        classes = {
            diag_map[code]
            for code, conf in row["scp_codes"].items()
            if conf >= min_confidence and code in diag_map
        }
        if "MI" in classes:
            continue
        for c in ("STTC", "CD", "HYP"):
            if c in classes:
                buckets[c].append(ecg_id)

    result = {}
    for c, ids in buckets.items():
        sub = fold10.loc[ids].copy()
        sub["target"] = 0
        result[c] = sub
    return result


def evaluate_confounders(
    model: ECG1DCNN,
    confounder_dfs: Dict[str, pd.DataFrame],
    data_dir: Path,
    selected_leads: List[str] | None,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Measure False Positive Rate (FPR) on non-MI confounders."""
    out = {}
    for name, df in confounder_dfs.items():
        if len(df) == 0:
            continue
        ds = PTBXLECGDataset(
            df,
            data_dir,
            sampling_rate=100,
            expected_channels=12,
            target_samples=1000,
            selected_leads=selected_leads,
        )
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
        _, logits = predict_logits(model, loader, device)
        probs = sigmoid_np(logits)
        out[name] = {
            "count": int(len(df)),
            "fpr_at_0_50": round(float(np.mean(probs >= 0.50)), 4),
            "fpr_at_0_30": round(float(np.mean(probs >= 0.30)), 4),
            "mean_prob": round(float(np.mean(probs)), 4),
        }
    return out


def benchmark_sqi_gate(
    test_df: pd.DataFrame,
    data_dir: Path,
    n_clean: int = 200,
) -> Dict[str, object]:
    """Benchmark SQI gate on clean Fold 10 records vs synthetic failure modes."""
    ds = PTBXLECGDataset(
        test_df.iloc[:n_clean],
        data_dir,
        sampling_rate=100,
        expected_channels=12,
        target_samples=1000,
        selected_leads=["I"],
    )
    rng = np.random.default_rng(42)
    clean_pass = 0
    for i in range(len(ds)):
        x, _, _ = ds[i]
        res = assess_signal_quality(x.numpy(), fs=100)
        if res["is_acceptable"]:
            clean_pass += 1

    # Synthetic failure modes
    sample_clean = ds[0][0].numpy()
    flatline = np.zeros_like(sample_clean)
    clipped = np.clip(sample_clean * 10.0, -0.5, 0.5)
    t = np.arange(sample_clean.shape[1]) / 100.0
    drift = sample_clean + 15.0 * np.sin(2 * np.pi * 0.1 * t)
    hf_emg = sample_clean + 3.0 * rng.normal(0.0, 1.0, size=sample_clean.shape)

    failures = {
        "flatline_rejected": not assess_signal_quality(flatline, fs=100)["is_acceptable"],
        "clipped_rejected": not assess_signal_quality(clipped, fs=100)["is_acceptable"],
        "severe_drift_rejected": not assess_signal_quality(drift, fs=100)["is_acceptable"],
        "heavy_emg_rejected": not assess_signal_quality(hf_emg, fs=100)["is_acceptable"],
    }

    return {
        "clean_records_tested": len(ds),
        "clean_pass_count": clean_pass,
        "clean_pass_rate": round(clean_pass / max(1, len(ds)), 4),
        "synthetic_corruptions": failures,
    }


def export_esp32_c_header(
    npz_path: str,
    header_path: Path,
    prefix: str,
    temperature: float,
) -> Dict[str, object]:
    """Export INT8 weights & scales into a C99 header for ESP32-S3 firmware."""
    archive = np.load(npz_path)
    lines = [
        "/* Auto-generated by CardioGuard Pre-Hardware Export Pipeline */",
        f"#ifndef CARDIOGUARD_{prefix.upper()}_H",
        f"#define CARDIOGUARD_{prefix.upper()}_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define {prefix.upper()}_TEMPERATURE {temperature:.6f}f",
        f"#define {prefix.upper()}_THRESHOLD_MEDICAL 0.30f",
        f"#define {prefix.upper()}_SQI_MIN_STD 0.0001f",
        f"#define {prefix.upper()}_SQI_MAX_CLIP_RATIO 0.15f",
        "",
    ]

    tensor_count = 0
    total_bytes = 0
    for key in archive.files:
        arr = archive[key].ravel()
        c_name = f"{prefix}_{key.replace('.', '_')}"
        tensor_count += 1
        total_bytes += int(arr.nbytes)
        if arr.dtype == np.int8:
            vals = ", ".join(str(int(v)) for v in arr)
            lines.append(f"static const int8_t {c_name}[{arr.size}] = {{ {vals} }};")
        else:
            vals = ", ".join(f"{float(v):.6e}f" for v in arr)
            lines.append(f"static const float {c_name}[{arr.size}] = {{ {vals} }};")

    lines.append("")
    lines.append(f"#endif /* CARDIOGUARD_{prefix.upper()}_H */")
    header_path.parent.mkdir(parents=True, exist_ok=True)
    header_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "header_path": str(header_path),
        "tensor_count": tensor_count,
        "raw_weight_kb": round(total_bytes / 1024.0, 2),
        "header_file_kb": round(header_path.stat().st_size / 1024.0, 2),
    }


def main():
    print("=" * 75)
    print("  CARDIOGUARD PRE-HARDWARE VERIFICATION & FIRMWARE EXPORT")
    print("=" * 75)

    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    dev = torch.device("cpu")

    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=100)
    labeled_df = map_diagnostic_labels(
        metadata_df, scp_df, task=config.labeling.task, min_confidence=config.labeling.min_confidence
    )
    train_df, val_df, test_df = get_patient_splits(labeled_df)
    confounder_dfs = build_confounder_datasets(metadata_df, scp_df, min_confidence=config.labeling.min_confidence)

    report: Dict[str, object] = {
        "test_cohort": {
            "total": int(len(test_df)),
            "ami": int((test_df["target"] == 1).sum()),
            "normal": int((test_df["target"] == 0).sum()),
        },
        "models": {},
        "confounders": {},
        "sqi_benchmark": {},
        "esp32_exports": {},
    }

    specs = [
        ("lead_I", "models/wearable_lead_I_best.pt", "models/wearable_lead_I_int8_weights.npz", ["I"], 1),
        ("reduced_3lead", "models/wearable_reduced_3lead_best.pt", "models/wearable_3lead_int8_weights.npz", ["I", "II", "V2"], 3),
    ]

    for key, ckpt_path, npz_path, leads, in_ch in specs:
        print(f"\n--- Verifying {key} ({leads}) ---", flush=True)
        val_ds = PTBXLECGDataset(
            val_df, data_dir, sampling_rate=100, expected_channels=12,
            target_samples=1000, selected_leads=leads,
        )
        test_ds = PTBXLECGDataset(
            test_df, data_dir, sampling_rate=100, expected_channels=12,
            target_samples=1000, selected_leads=leads,
        )
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

        # FP32 Model
        fp32_model = ECG1DCNN(in_channels=in_ch, seq_len=1000, base_channels=32).to(dev)
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        fp32_model.load_state_dict(ckpt["model_state_dict"])
        fp32_model.eval()

        y_val, logits_val = predict_logits(fp32_model, val_loader, dev)
        y_test, logits_fp32 = predict_logits(fp32_model, test_loader, dev)
        probs_fp32 = sigmoid_np(logits_fp32)

        # Temperature Scaling fitted on Validation Fold 9 ONLY
        temp = fit_temperature_scaler(logits_val, y_val)
        probs_cal = apply_temperature_scaling(logits_fp32, temp)

        # INT8 Model reconstructed from .npz
        int8_model = load_dequantized_int8_model(npz_path, in_ch, dev)
        _, logits_int8 = predict_logits(int8_model, test_loader, dev)
        probs_int8 = sigmoid_np(logits_int8)

        m_fp32_50 = compute_classification_metrics(y_test, probs_fp32, threshold=0.50)
        m_fp32_30 = compute_classification_metrics(y_test, probs_fp32, threshold=0.30)
        m_int8_50 = compute_classification_metrics(y_test, probs_int8, threshold=0.50)
        m_int8_30 = compute_classification_metrics(y_test, probs_int8, threshold=0.30)

        cal_before = compute_calibration_metrics(y_test, probs_fp32)
        cal_after = compute_calibration_metrics(y_test, probs_cal)

        prob_diff = np.abs(probs_fp32 - probs_int8)
        report["models"][key] = {
            "fp32_at_0_50": m_fp32_50,
            "fp32_at_0_30": m_fp32_30,
            "int8_at_0_50": m_int8_50,
            "int8_at_0_30": m_int8_30,
            "int8_parity": {
                "mean_abs_prob_diff": round(float(np.mean(prob_diff)), 6),
                "max_abs_prob_diff": round(float(np.max(prob_diff)), 6),
                "auroc_drop": round(float(m_fp32_50["auroc"] - m_int8_50["auroc"]), 6),
            },
            "calibration": {
                "fitted_temperature_fold9": round(temp, 4),
                "before_fold10": cal_before,
                "after_fold10": cal_after,
            },
        }

        print(f"  FP32 AUROC={m_fp32_50['auroc']:.4f} | INT8 AUROC={m_int8_50['auroc']:.4f} | max|dp|={np.max(prob_diff):.5f}")
        print(f"  Calibration T={temp:.3f} | ECE {cal_before['ece']:.4f} -> {cal_after['ece']:.4f} | Brier {cal_before['brier_score']:.4f} -> {cal_after['brier_score']:.4f}")

        # Confounder stress test
        conf_res = evaluate_confounders(fp32_model, confounder_dfs, data_dir, leads, dev)
        report["confounders"][key] = conf_res
        print(f"  Confounders FPR@0.50: { {k: v['fpr_at_0_50'] for k, v in conf_res.items()} }")

        # Export C Header
        c_info = export_esp32_c_header(
            npz_path,
            Path(f"exports/esp32_s3/cardioguard_{key}_int8.h"),
            prefix=f"cg_{key}",
            temperature=temp,
        )
        report["esp32_exports"][key] = c_info
        print(f"  Exported C header: {c_info['header_path']} ({c_info['raw_weight_kb']} KB weights)")

    # Also test 12-Lead CNN on confounders for reference
    cnn12 = ECG1DCNN(in_channels=12, seq_len=1000, base_channels=32).to(dev)
    ckpt12 = torch.load("models/cnn_1d_ptbxl_best.pt", map_location=dev, weights_only=False)
    cnn12.load_state_dict(ckpt12["model_state_dict"])
    report["confounders"]["12lead"] = evaluate_confounders(cnn12, confounder_dfs, data_dir, None, dev)

    # SQI Gate Benchmark
    print("\n--- Benchmarking SQI Gate ---")
    sqi_res = benchmark_sqi_gate(test_df, data_dir, n_clean=200)
    report["sqi_benchmark"] = sqi_res
    print(f"  Clean pass rate: {sqi_res['clean_pass_rate']*100:.1f}% ({sqi_res['clean_pass_count']}/{sqi_res['clean_records_tested']})")
    print(f"  Synthetic rejections: {sqi_res['synthetic_corruptions']}")

    ensure_dir("reports/metrics")
    save_json(report, Path("reports/metrics/pre_hardware_verification.json"))
    save_json(report["esp32_exports"], Path("exports/esp32_s3/firmware_manifest.json"))
    print("\n[+] Saved full report to reports/metrics/pre_hardware_verification.json")


if __name__ == "__main__":
    main()
