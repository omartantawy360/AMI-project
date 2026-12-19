"""Wearable ECG Simulation & Hardware Feasibility Experiment.

Simulates:
1. Single-Lead Wrist ECG (Lead I: Right Arm to Left Arm - Apple Watch / Smartwatch standard)
2. Reduced 3-Lead Wearable Subset (Lead I, Lead II, V2 - Smartwatch + reference / chest touch)
3. Evaluates clinical metrics degradation vs. 12-lead hospital upper bound
4. Evaluates Edge-AI / TinyML feasibility (Model parameters, FP32 vs INT8 size, inference latency)
"""

from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import build_dataloaders
from ami_detection.evaluate import evaluate_and_save_report
from ami_detection.train_cnn import ECG1DCNN, evaluate_dataloader, train_one_epoch
from ami_detection.utils import ensure_dir, set_seed


def train_and_eval_wearable(
    lead_subset: list[str],
    experiment_name: str,
    max_epochs: int = 10,
    device: str = "cpu",
) -> dict:
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    dev = torch.device(device)
    set_seed(42)

    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=config.dataset.sampling_rate)
    labeled_df = map_diagnostic_labels(
        metadata_df, scp_df, task=config.labeling.task, min_confidence=config.labeling.min_confidence
    )

    train_df, val_df, test_df = get_patient_splits(
        labeled_df,
        train_folds=config.labeling.train_folds,
        val_folds=config.labeling.val_folds,
        test_folds=config.labeling.test_folds,
    )

    in_channels = len(lead_subset)
    print(f"\n{'='*70}")
    print(f" Training Wearable Model: {experiment_name} | Leads: {lead_subset} (Channels: {in_channels})")
    print(f"{'='*70}")

    train_loader, val_loader, test_loader = build_dataloaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        dataset_dir=data_dir,
        batch_size=32,
        num_workers=0,
        sampling_rate=100,
        expected_channels=12,
        target_samples=1000,
        selected_leads=lead_subset,
    )

    model = ECG1DCNN(
        in_channels=in_channels,
        seq_len=1000,
        base_channels=32,
        dropout=0.3,
    ).to(dev)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_loss = float("inf")
    checkpoint_path = ensure_dir("models") / f"{experiment_name}_best.pt"

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, dev)
        val_loss, val_true, val_prob = evaluate_dataloader(model, val_loader, criterion, dev)
        scheduler.step(val_loss)
        dt = time.time() - t0

        print(f"Epoch {epoch:02d}/{max_epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} ({dt:.1f}s)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "leads": lead_subset,
                },
                checkpoint_path,
            )

    # Load best weights
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    # Final evaluation on held-out test set
    _, test_true, test_prob = evaluate_dataloader(model, test_loader, criterion, dev)
    test_metrics = evaluate_and_save_report(
        y_true=test_true,
        y_prob=test_prob,
        experiment_name=experiment_name,
        metrics_dir="reports/metrics",
        figures_dir="reports/figures",
        threshold=0.5,
    )

    # Hardware feasibility profiling (TinyML / Microcontroller check)
    param_count = sum(p.numel() for p in model.parameters())
    model_size_kb = (param_count * 4) / 1024  # FP32 size in KB
    int8_size_kb = (param_count * 1) / 1024   # Quantized INT8 size in KB

    # Benchmark single-sample inference latency
    dummy_input = torch.randn(1, in_channels, 1000, device=dev)
    model.eval()
    with torch.no_grad():
        for _ in range(10):  # warm-up
            _ = model(dummy_input)
        latencies = []
        for _ in range(50):
            t_start = time.perf_counter()
            _ = model(dummy_input)
            latencies.append((time.perf_counter() - t_start) * 1000.0)

    avg_latency_ms = float(np.mean(latencies))

    test_metrics["hardware_feasibility"] = {
        "parameters": param_count,
        "fp32_size_kb": model_size_kb,
        "int8_quantized_kb": int8_size_kb,
        "inference_latency_ms": avg_latency_ms,
        "fits_esp32_s3_sram": bool(int8_size_kb < 384),  # ESP32-S3 has 512KB SRAM (~384KB usable for heap)
    }

    # Save enriched json
    json_path = Path(f"reports/metrics/{experiment_name}_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    return test_metrics


def main():
    print("=" * 70)
    print("  WEARABLE AMI SIMULATION EXPERIMENTS (SINGLE-LEAD & REDUCED-LEAD)")
    print("=" * 70)

    # 1. Lead I alone (Smartwatch standard)
    metrics_lead1 = train_and_eval_wearable(
        lead_subset=["I"],
        experiment_name="wearable_lead_I",
        max_epochs=8,
    )

    # 2. Reduced 3-Leads (Lead I, Lead II, V2 - Advanced Wearable)
    metrics_reduced3 = train_and_eval_wearable(
        lead_subset=["I", "II", "V2"],
        experiment_name="wearable_reduced_3lead",
        max_epochs=8,
    )

    print("\n" + "=" * 70)
    print("  WEARABLE VS HOSPITAL COMPARATIVE SUMMARY (TEST SET FOLD 10)")
    print("=" * 70)
    print(f"{'Configuration':<25} | {'AUROC':<8} | {'Sensitivity':<11} | {'Specificity':<11} | {'F1-Score':<8}")
    print("-" * 70)
    # Load 12-lead for reference
    with open("reports/metrics/cnn_1d_ptbxl_metrics.json", "r") as f:
        m12 = json.load(f)
    print(f"{'Hospital 12-Lead (Gold)':<25} | {m12['auroc']:<8.4f} | {m12['sensitivity']:<11.4f} | {m12['specificity']:<11.4f} | {m12['f1_score']:<8.4f}")
    print(f"{'Reduced 3-Lead (I, II, V2)':<25} | {metrics_reduced3['auroc']:<8.4f} | {metrics_reduced3['sensitivity']:<11.4f} | {metrics_reduced3['specificity']:<11.4f} | {metrics_reduced3['f1_score']:<8.4f}")
    print(f"{'Smartwatch Lead I (Solo)':<25} | {metrics_lead1['auroc']:<8.4f} | {metrics_lead1['sensitivity']:<11.4f} | {metrics_lead1['specificity']:<11.4f} | {metrics_lead1['f1_score']:<8.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
