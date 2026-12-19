"""Comprehensive evaluation module for medical classification metrics and clinical diagnostics.

Calculates Sensitivity, Specificity, Precision, F1, AUROC, PR-AUC, Confusion Matrix,
and generates publication-quality diagnostic plots.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/Windows execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics

from ami_detection.utils import ensure_dir, save_json


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute clinically relevant classification metrics for binary ECG classification.

    SCIENTIFIC NOTE:
    Accuracy alone is severely misleading in medical settings. For example, if AMI prevalence
    is 10%, a naive classifier predicting 'negative' for every patient achieves 90% accuracy
    while failing to detect a single life-threatening event (0% sensitivity).
    """
    y_true = np.asarray(y_true, dtype=np.int32).flatten()
    y_prob = np.asarray(y_prob, dtype=np.float64).flatten()
    y_pred = (y_prob >= threshold).astype(np.int32)

    # Confusion matrix
    cm = metrics.confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Clinical diagnostics
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0  # Recall
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0    # PPV
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0          # NPV
    f1 = float(2 * (precision * sensitivity) / (precision + sensitivity)) if (precision + sensitivity) > 0 else 0.0
    balanced_acc = float((sensitivity + specificity) / 2.0)
    acc = float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0

    # Probabilistic metrics
    try:
        auroc = float(metrics.roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = float("nan")

    try:
        pr_auc = float(metrics.average_precision_score(y_true, y_prob))
    except ValueError:
        pr_auc = float("nan")

    brier = float(metrics.brier_score_loss(y_true, y_prob))

    total = len(y_true)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    prevalence = float(n_pos / total) if total > 0 else 0.0

    return {
        "total_records": total,
        "positive_count": n_pos,
        "negative_count": n_neg,
        "prevalence": prevalence,
        "decision_threshold": threshold,
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "negative_predictive_value": npv,
        "f1_score": f1,
        "balanced_accuracy": balanced_acc,
        "accuracy": acc,
        "auroc": auroc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "clinical_disclaimer": (
            "Retrospective evaluation on hospital-recorded dataset. "
            "Does not reflect real-time clinical efficacy or wearable wrist performance."
        ),
    }


def plot_confusion_matrix(
    cm_dict: Dict[str, int],
    output_path: Union[str, Path],
    title: str = "AMI Classification Confusion Matrix",
) -> None:
    """Plot and save confusion matrix heatmap."""
    p = Path(output_path)
    ensure_dir(p.parent)

    tn = cm_dict["true_negatives"]
    fp = cm_dict["false_positives"]
    fn = cm_dict["false_negatives"]
    tp = cm_dict["true_positives"]

    cm_matrix = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm_matrix, cmap=plt.cm.Blues, alpha=0.8)
    fig.colorbar(cax)

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm_matrix[i, j]}",
                ha="center", va="center", color="black", fontsize=14, fontweight="bold"
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Non-AMI (0)", "AMI (1)"])
    ax.set_yticklabels(["Non-AMI (0)", "AMI (1)"])
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=10)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=12, pad=15)
    plt.tight_layout()
    plt.savefig(p, dpi=200)
    plt.close(fig)


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Union[str, Path],
    title: str = "Receiver Operating Characteristic (ROC)",
) -> None:
    """Plot and save ROC curve."""
    p = Path(output_path)
    ensure_dir(p.parent)

    fpr, tpr, _ = metrics.roc_curve(y_true, y_prob)
    auroc = metrics.roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC curve (AUROC = {auroc:.3f})")
    ax.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.5, linestyle="--", label="Chance (AUROC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(p, dpi=200)
    plt.close(fig)


def plot_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Union[str, Path],
    title: str = "Precision-Recall Curve",
) -> None:
    """Plot and save Precision-Recall curve."""
    p = Path(output_path)
    ensure_dir(p.parent)

    precision, recall, _ = metrics.precision_recall_curve(y_true, y_prob)
    pr_auc = metrics.average_precision_score(y_true, y_prob)
    prevalence = np.mean(y_true)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="#2ca02c", lw=2, label=f"PR curve (PR-AUC = {pr_auc:.3f})")
    ax.axhline(prevalence, color="#7f7f7f", linestyle="--", lw=1.5, label=f"Baseline prevalence ({prevalence:.1%})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=11)
    ax.set_ylabel("Precision (PPV)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(loc="lower left", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(p, dpi=200)
    plt.close(fig)


def evaluate_and_save_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    experiment_name: str,
    metrics_dir: Union[str, Path] = "reports/metrics",
    figures_dir: Union[str, Path] = "reports/figures",
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Execute evaluation, save metrics JSON/CSV, and generate diagnostic figures."""
    m_dir = ensure_dir(metrics_dir)
    f_dir = ensure_dir(figures_dir)

    results = compute_classification_metrics(y_true, y_prob, threshold=threshold)
    results["experiment_name"] = experiment_name

    # Save metrics JSON
    json_path = m_dir / f"{experiment_name}_metrics.json"
    save_json(results, json_path)

    # Save metrics CSV (flat summary)
    flat_summary = {k: v for k, v in results.items() if not isinstance(v, dict)}
    csv_path = m_dir / f"{experiment_name}_metrics.csv"
    pd.DataFrame([flat_summary]).to_csv(csv_path, index=False)

    # Save plots
    cm_plot_path = f_dir / f"{experiment_name}_confusion_matrix.png"
    roc_plot_path = f_dir / f"{experiment_name}_roc_curve.png"
    pr_plot_path = f_dir / f"{experiment_name}_pr_curve.png"

    plot_confusion_matrix(results["confusion_matrix"], cm_plot_path)
    if len(np.unique(y_true)) > 1:
        plot_roc_curve(y_true, y_prob, roc_plot_path)
        plot_pr_curve(y_true, y_prob, pr_plot_path)

    return results
