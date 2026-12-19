"""End-to-end verification script for the Multi-Tier Hybrid Wearable Strategy.

Tests:
1. Single-Lead (Lead I) with standard threshold (0.50)
2. Single-Lead (Lead I) with medical threshold (0.30)
3. Reduced 3-Lead (I, II, V2) with standard threshold (0.50)
4. Reduced 3-Lead (I, II, V2) with medical threshold (0.30)
5. Multi-Tier Hybrid Pipeline:
   - Lead I screening first
   - High confidence (p > 0.65) -> Immediate Alert
   - Low risk (p < 0.20) -> Confirmed Normal
   - Ambiguous / Gray zone (0.20 <= p <= 0.65) -> Escalate to 3-Lead (V2 Chest Touch)
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import build_dataloaders
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.train_cnn import ECG1DCNN, evaluate_dataloader
from ami_detection.utils import ensure_dir


def main():
    print("=" * 75)
    print("  RIGOROUS VERIFICATION TEST: MULTI-TIER HYBRID WEARABLE STRATEGY")
    print("  Dataset: PTB-XL Official Held-Out Test Set (Fold 10, Zero-Leakage)")
    print("=" * 75)

    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    dev = torch.device("cpu")

    # 1. Load Held-Out Test Split (Fold 10)
    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=100)
    labeled_df = map_diagnostic_labels(
        metadata_df, scp_df, task=config.labeling.task, min_confidence=config.labeling.min_confidence
    )
    train_df, val_df, test_df = get_patient_splits(labeled_df)

    print(f"\n[1/4] Test Cohort Loaded: {len(test_df)} records ({int((test_df['target'] == 1).sum())} AMI, {int((test_df['target'] == 0).sum())} Normal)")

    # 2. Load Models
    model_lead1 = ECG1DCNN(in_channels=1, seq_len=1000, base_channels=32).to(dev)
    ckpt1 = torch.load("models/wearable_lead_I_best.pt", map_location=dev, weights_only=False)
    model_lead1.load_state_dict(ckpt1["model_state_dict"])
    model_lead1.eval()

    model_3lead = ECG1DCNN(in_channels=3, seq_len=1000, base_channels=32).to(dev)
    ckpt3 = torch.load("models/wearable_reduced_3lead_best.pt", map_location=dev, weights_only=False)
    model_3lead.load_state_dict(ckpt3["model_state_dict"])
    model_3lead.eval()

    print("[2/4] Loaded Checkpoints: wearable_lead_I_best.pt & wearable_reduced_3lead_best.pt")

    # 3. Predict on Test Set for Lead I
    print("\n[3/4] Running Inference across Held-Out Test Set...")
    _, _, test_loader_1 = build_dataloaders(
        train_df, val_df, test_df, data_dir, batch_size=32, selected_leads=["I"]
    )
    _, _, test_loader_3 = build_dataloaders(
        train_df, val_df, test_df, data_dir, batch_size=32, selected_leads=["I", "II", "V2"]
    )

    criterion = nn.BCEWithLogitsLoss()
    _, y_true_1, p_lead1 = evaluate_dataloader(model_lead1, test_loader_1, criterion, dev)
    _, y_true_3, p_lead3 = evaluate_dataloader(model_3lead, test_loader_3, criterion, dev)

    assert np.array_equal(y_true_1, y_true_3), "Ground truth labels mismatch between loaders!"
    y_true = y_true_1

    # 4. Evaluate Different Pipelines
    print("\n[4/4] Calculating Exact Performance Metrics...")

    # Strategy A: Lead I @ 0.50
    mA = compute_classification_metrics(y_true, p_lead1, threshold=0.50)
    # Strategy B: Lead I @ 0.30
    mB = compute_classification_metrics(y_true, p_lead1, threshold=0.30)
    # Strategy C: 3-Lead @ 0.50
    mC = compute_classification_metrics(y_true, p_lead3, threshold=0.50)
    # Strategy D: 3-Lead @ 0.30
    mD = compute_classification_metrics(y_true, p_lead3, threshold=0.30)

    # Strategy E: Multi-Tier Hybrid Protocol
    # Step 1: Tri-Zone on Lead I
    # If p_lead1 < 0.20 -> Normal (p = p_lead1)
    # If p_lead1 > 0.65 -> AMI (p = p_lead1)
    # If 0.20 <= p_lead1 <= 0.65 -> Escalate to 3-Lead (p = p_lead3)
    p_hybrid = np.copy(p_lead1)
    ambiguous_mask = (p_lead1 >= 0.20) & (p_lead1 <= 0.65)
    p_hybrid[ambiguous_mask] = p_lead3[ambiguous_mask]

    n_ambiguous = int(np.sum(ambiguous_mask))
    n_total = len(y_true)
    pct_ambiguous = (n_ambiguous / n_total) * 100

    m_hybrid = compute_classification_metrics(y_true, p_hybrid, threshold=0.30)

    # Print Formatted Verification Table
    print("\n" + "=" * 90)
    print(f"{'Strategy / Configuration':<35} | {'Sensitivity':<11} | {'Specificity':<11} | {'False Alarm':<11} | {'Caught / Total':<14}")
    print("-" * 90)
    def pr_row(name, m):
        tp = m['confusion_matrix']['true_positives']
        fn = m['confusion_matrix']['false_negatives']
        fp = m['confusion_matrix']['false_positives']
        tn = m['confusion_matrix']['true_negatives']
        fpr = (fp / (fp + tn)) * 100
        sens = m['sensitivity'] * 100
        spec = m['specificity'] * 100
        print(f"{name:<35} | {sens:<10.1f}% | {spec:<10.1f}% | {fpr:<10.1f}% | {tp}/{tp+fn} (missed {fn})")

    pr_row("1. Smartwatch Lead I (Th=0.50)", mA)
    pr_row("2. Smartwatch Lead I (Th=0.30)", mB)
    pr_row("3. Wearable 3-Lead (Th=0.50)", mC)
    pr_row("4. Wearable 3-Lead (Th=0.30)", mD)
    pr_row("5. Multi-Tier Hybrid (Wrist -> Chest)", m_hybrid)
    print("=" * 90)

    print(f"\n[Hybrid Verification Insights]:")
    print(f"  * Total test subjects: {n_total}")
    print(f"  * Subjects resolved instantly on wrist: {n_total - n_ambiguous} ({(n_total - n_ambiguous)/n_total*100:.1f}%)")
    print(f"  * Subjects needing 15s chest check:     {n_ambiguous} ({pct_ambiguous:.1f}%)")
    print(f"  * Final Hybrid Sensitivity:             {m_hybrid['sensitivity']*100:.2f}% (Caught {m_hybrid['confusion_matrix']['true_positives']}/415)")
    print(f"  * Final Hybrid Specificity:             {m_hybrid['specificity']*100:.2f}% (False Alarm Rate: {m_hybrid['confusion_matrix']['false_positives'] / (m_hybrid['confusion_matrix']['false_positives'] + m_hybrid['confusion_matrix']['true_negatives'])*100:.2f}%)")
    print(f"  * Final Hybrid AUROC:                   {m_hybrid['auroc']:.4f}")

    # Save detailed JSON report
    report_dict = {
        "dataset": "PTB-XL Fold 10 (Held-Out Test Set)",
        "total_records": n_total,
        "positive_ami_count": int(np.sum(y_true == 1)),
        "negative_norm_count": int(np.sum(y_true == 0)),
        "hybrid_pipeline_stats": {
            "resolved_on_wrist_count": n_total - n_ambiguous,
            "resolved_on_wrist_pct": float((n_total - n_ambiguous) / n_total),
            "chest_placement_triggered_count": n_ambiguous,
            "chest_placement_triggered_pct": float(n_ambiguous / n_total),
        },
        "strategies": {
            "lead_I_th_050": mA,
            "lead_I_th_030": mB,
            "reduced_3lead_th_050": mC,
            "reduced_3lead_th_030": mD,
            "multi_tier_hybrid_th_030": m_hybrid,
        }
    }

    out_json = ensure_dir("reports/metrics") / "multi_tier_hybrid_verified_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    print(f"\n[+] Verified metrics saved to: {out_json}")

    # Generate Comparative Bar Chart
    strategies = ["Lead I (0.50)", "Lead I (0.30)", "3-Lead (0.50)", "3-Lead (0.30)", "Multi-Tier Hybrid"]
    sensitivities = [mA["sensitivity"] * 100, mB["sensitivity"] * 100, mC["sensitivity"] * 100, mD["sensitivity"] * 100, m_hybrid["sensitivity"] * 100]
    specificities = [mA["specificity"] * 100, mB["specificity"] * 100, mC["specificity"] * 100, mD["specificity"] * 100, m_hybrid["specificity"] * 100]

    x = np.arange(len(strategies))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, sensitivities, width, label="Sensitivity (Catch AMI)", color="#e53e3e")
    rects2 = ax.bar(x + width/2, specificities, width, label="Specificity (Rule Out Normal)", color="#3182ce")

    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_title("ECG AMI Detection Strategies Comparison (PTB-XL Test Fold 10)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=10, rotation=10)
    ax.set_ylim(50, 105)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    out_fig = ensure_dir("reports/figures") / "multi_tier_hybrid_comparison.png"
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"[+] Comparison plot saved to: {out_fig}")
    print("=" * 75)


if __name__ == "__main__":
    main()
